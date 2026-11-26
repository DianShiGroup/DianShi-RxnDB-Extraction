"""Post-atom-mapping enrichment for patent Stage 5 entries.

Ported from ``patch_stage5_data_p4.py`` into the pipeline source.
Called after atom mapping and before writing ``*_full.json``.

Functions:
    apply_stage5_post_enrichment       – single-entry orchestrator
    apply_stage5_post_enrichment_batch – list wrapper
"""

from __future__ import annotations

import json
import logging
import re
import signal
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..procedure_utils import (
    compact_reindex_procedure,
    procedure_has_actions_field,
    rebuild_stage_substances_from_actions,
    remove_orphan_substances,
)

logger = logging.getLogger(__name__)

# ============================================================================
# Name-SMILES mapping (loaded lazily)
# ============================================================================

_NAME_MAP_PATH = (
    Path(__file__).resolve().parent / "merged_name_smiles_mapping.json"
)
_raw_map: Optional[Dict[str, str]] = None
_lower_map: Optional[Dict[str, str]] = None


def _load_name_maps() -> Tuple[Dict[str, str], Dict[str, str]]:
    global _raw_map, _lower_map
    if _raw_map is not None:
        return _raw_map, _lower_map  # type: ignore[return-value]
    _raw_map = {}
    _lower_map = {}
    if _NAME_MAP_PATH.is_file():
        with open(_NAME_MAP_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            for k, v in data.items():
                if isinstance(k, str) and isinstance(v, str) and v.strip():
                    _raw_map[k] = v.strip()
        for k, v in _raw_map.items():
            _lower_map[k.lower().strip()] = v
    return _raw_map, _lower_map


def _lookup_merged_smiles(name: str) -> Optional[str]:
    raw, lower = _load_name_maps()
    n = (name or "").strip()
    if not n:
        return None
    if n in raw:
        return raw[n]
    return lower.get(n.lower().strip())


# ============================================================================
# SMILES helpers
# ============================================================================

def _canonical(smi: str) -> Optional[str]:
    from rdkit import Chem
    if not smi:
        return None
    mol = Chem.MolFromSmiles(smi.strip())
    return Chem.MolToSmiles(mol) if mol else None


# ============================================================================
# Quant-yield fix
# ============================================================================

_QUANT_RE = re.compile(
    r'\b(?:quant(?:itative)?\.?)\b', re.IGNORECASE,
)


def _fix_quant_yield(proc: Dict[str, Any]) -> None:
    """Normalize ``yield_ratio`` values containing 'quant.' to '100%'."""
    for prod in proc.get("products") or []:
        if not isinstance(prod, dict):
            continue
        yr = (prod.get("yield_ratio") or "").strip()
        if yr and _QUANT_RE.search(yr):
            prod["yield_ratio"] = "100%"


def _fill_quantitative_yield(entry: Dict[str, Any]) -> None:
    """If paragraph contains 'quant.' and product has no yield, set '100%'."""
    proc = entry.get("procedure")
    if not isinstance(proc, dict):
        return
    para = proc.get("paragraph", "")
    if "quant." not in para:
        return
    for prod in proc.get("products") or []:
        if not isinstance(prod, dict):
            continue
        yr = (prod.get("yield_ratio") or "").strip()
        if not yr:
            prod["yield_ratio"] = "100%"


# ============================================================================
# Unmapped-reactants fix
# ============================================================================

def _fix_unmapped_reactants(entry: Dict[str, Any]) -> None:
    """Move reactants without mapped atoms to reagents; strip from rxn_smiles."""
    from rdkit import Chem

    rxn_smi = (entry.get("rxn_smiles") or "").strip()
    if not rxn_smi or ">>" not in rxn_smi:
        return
    proc = entry.get("procedure", {})
    substances = proc.get("substances", [])
    reactant_idxs = set(proc.get("reactants", []))
    if not reactant_idxs:
        return

    lhs = rxn_smi.split(">>")[0]
    lhs_info: Dict[str, bool] = {}
    for part in lhs.split("."):
        mol = Chem.MolFromSmiles(part)
        if mol is None:
            continue
        has_mapping = any(a.GetAtomMapNum() != 0 for a in mol.GetAtoms())
        stripped = re.sub(r':\d+', '', part)
        can = _canonical(stripped)
        if can is None:
            continue
        if can in lhs_info:
            lhs_info[can] = lhs_info[can] or has_mapping
        else:
            lhs_info[can] = has_mapping

    unmapped_idxs: List[int] = []
    for s in substances:
        if s.get("idx") not in reactant_idxs:
            continue
        smi = (s.get("smiles_std") or s.get("smiles") or "").strip()
        if not smi:
            continue
        any_mapped = False
        for frag in smi.split("."):
            fc = _canonical(frag)
            if fc and fc in lhs_info and lhs_info[fc]:
                any_mapped = True
                break
        if not any_mapped:
            unmapped_idxs.append(s["idx"])

    if not unmapped_idxs:
        return

    frags_to_strip: set = set()
    for s in substances:
        if s["idx"] not in unmapped_idxs:
            continue
        smi = (s.get("smiles_std") or s.get("smiles") or "").strip()
        if smi:
            for frag in smi.split("."):
                c = _canonical(frag)
                if c:
                    frags_to_strip.add(c)

    proc["reactants"] = [x for x in proc.get("reactants", []) if x not in unmapped_idxs]
    reagents = list(proc.get("reagents", []))
    for idx in unmapped_idxs:
        if idx not in reagents:
            reagents.append(idx)
    proc["reagents"] = sorted(reagents)
    for s in substances:
        if s["idx"] in unmapped_idxs:
            s["role"] = "reagent"

    def _strip_rxn(rxn: str) -> str:
        if not rxn or ">>" not in rxn:
            return rxn
        lhs_str, rhs_str = rxn.split(">>", 1)
        kept = []
        for part in lhs_str.split("."):
            mol = Chem.MolFromSmiles(part)
            if mol is None:
                kept.append(part)
                continue
            stripped = re.sub(r':\d+', '', part)
            can = _canonical(stripped)
            if can and can in frags_to_strip:
                continue
            kept.append(part)
        if not kept:
            return rxn
        return ".".join(kept) + ">>" + rhs_str

    for key in ("rxn_smiles", "rxn_smiles_simplified"):
        val = entry.get(key)
        if isinstance(val, str) and val.strip():
            entry[key] = _strip_rxn(val)


# ============================================================================
# Resolve false-identifier substances
# ============================================================================

def _substance_needs_name_resolve(chem: Dict[str, Any]) -> bool:
    if chem.get("is_identifier") is not False:
        return False
    if (chem.get("smiles_std") or "").strip():
        return False
    return bool((chem.get("chemical_name") or "").strip())


def resolve_false_identifier_substances(proc: Dict[str, Any]) -> int:
    """Lookup substances with is_identifier=False and empty smiles_std in the merged map."""
    substances = proc.get("substances")
    if not isinstance(substances, list):
        return 0
    n_fixed = 0
    for chem in substances:
        if not isinstance(chem, dict):
            continue
        if not _substance_needs_name_resolve(chem):
            continue
        name = (chem.get("chemical_name") or "").strip()
        smi = _lookup_merged_smiles(name)
        if not smi:
            continue
        can = _canonical(smi)
        if not can:
            continue
        chem["smiles"] = smi.strip()
        chem["smiles_std"] = can
        chem["identifier_resolve_source"] = "merged_map"
        n_fixed += 1
    return n_fixed


# ============================================================================
# Procedure quality fixes
# ============================================================================

def apply_procedure_quality_fixes(entry: Dict[str, Any]) -> None:
    """Quant yield fix; if any stage has ``actions``, rebuild/orphan; **always** compact."""
    proc = entry.get("procedure")
    if not isinstance(proc, dict):
        return
    _fix_quant_yield(proc)
    if procedure_has_actions_field(proc):
        rebuild_stage_substances_from_actions(proc)
        remove_orphan_substances(proc)
    compact_reindex_procedure(proc)


# ============================================================================
# rxn_scale / rxn_info  (large block ported verbatim from patch)
# ============================================================================

MMOL_THRESHOLDS: List[Tuple[str, float, float]] = [
    ("nano",       0.0,     0.01),
    ("micro",      0.01,    0.1),
    ("small",      0.1,     1.0),
    ("millimole",  1.0,     10.0),
    ("gram",       10.0,    100.0),
    ("large_lab",  100.0,   1000.0),
    ("pilot",      1000.0,  10000.0),
    ("production", 10000.0, float("inf")),
]

SCIFINDER_4TIER_MAP = {
    "nano":       "micro_scale",
    "micro":      "micro_scale",
    "small":      "micro_scale",
    "millimole":  "millimole_scale",
    "gram":       "gram_scale",
    "large_lab":  "large_scale",
    "pilot":      "large_scale",
    "production": "large_scale",
}

SOLVENT_VOLUME_THRESHOLDS: List[Tuple[str, float, float]] = [
    ("nano",       0.0,     0.05),
    ("micro",      0.05,    0.5),
    ("small",      0.5,     5.0),
    ("millimole",  5.0,     50.0),
    ("gram",       50.0,    500.0),
    ("large_lab",  500.0,   5000.0),
    ("pilot",      5000.0,  50000.0),
    ("production", 50000.0, float("inf")),
]

PRODUCT_MASS_THRESHOLDS: List[Tuple[str, float, float]] = [
    ("nano",       0.0,     0.5),
    ("micro",      0.5,     5.0),
    ("small",      5.0,     50.0),
    ("millimole",  50.0,    500.0),
    ("gram",       500.0,   5000.0),
    ("large_lab",  5000.0,  50000.0),
    ("pilot",      50000.0, 500000.0),
    ("production", 500000.0, float("inf")),
]

VESSEL_VOLUME_THRESHOLDS: List[Tuple[str, float, float]] = [
    ("nano",       0.0,     0.5),
    ("micro",      0.5,     2.0),
    ("small",      2.0,     10.0),
    ("millimole",  10.0,    100.0),
    ("gram",       100.0,   1000.0),
    ("large_lab",  1000.0,  5000.0),
    ("pilot",      5000.0,  50000.0),
    ("production", 50000.0, float("inf")),
]

CONFIDENCE_LEVELS = {
    "limiting_reagent_equiv_1.0":    1.0,
    "limiting_reagent_min_equiv":    0.95,
    "limiting_reagent_min_mmol":     0.9,
    "reactant_fallback_mmol":        0.85,
    "any_substance_min_mmol":        0.7,
    "product_mass":                  0.6,
    "solvent_volume":                0.5,
    "vessel_volume":                 0.3,
    "unknown":                       0.0,
}


def parse_mmol(amount_str: str) -> float:
    if not amount_str:
        return 0.0
    match = re.search(r'([\d.]+)\s*mmol', amount_str, re.IGNORECASE)
    if match:
        return float(match.group(1))
    match = re.search(r'([\d.]+)\s*(?<!m)(?<!μ)(?<!u)mol\b', amount_str, re.IGNORECASE)
    if match:
        return float(match.group(1)) * 1000.0
    match = re.search(r'([\d.]+)\s*[μu]mol', amount_str, re.IGNORECASE)
    if match:
        return float(match.group(1)) / 1000.0
    match = re.search(r'([\d.]+)\s*nmol', amount_str, re.IGNORECASE)
    if match:
        return float(match.group(1)) / 1_000_000.0
    return 0.0


def parse_volume_mL(amount_str: str) -> float:
    if not amount_str:
        return 0.0
    match = re.search(r'([\d.]+)\s*mL', amount_str, re.IGNORECASE)
    if match:
        return float(match.group(1))
    match = re.search(r'([\d.]+)\s*[μuµ]L', amount_str, re.IGNORECASE)
    if match:
        return float(match.group(1)) / 1000.0
    match = re.search(r'([\d.]+)\s*(?<![mμuµ])L\b', amount_str)
    if match:
        return float(match.group(1)) * 1000.0
    return 0.0


def parse_mass_mg(amount_str: str) -> float:
    if not amount_str:
        return 0.0
    match = re.search(r'~?([\d.]+)\s*mg', amount_str, re.IGNORECASE)
    if match:
        return float(match.group(1))
    match = re.search(r'~?([\d.]+)\s*(?<!m)(?<!k)(?<!μ)(?<!u)g\b', amount_str, re.IGNORECASE)
    if match:
        return float(match.group(1)) * 1000.0
    match = re.search(r'~?([\d.]+)\s*kg', amount_str, re.IGNORECASE)
    if match:
        return float(match.group(1)) * 1_000_000.0
    match = re.search(r'~?([\d.]+)\s*[μu]g', amount_str, re.IGNORECASE)
    if match:
        return float(match.group(1)) / 1000.0
    return 0.0


def parse_equivalence(amount_str: str) -> float:
    if not amount_str:
        return 0.0
    match = re.search(r'([\d.]+)\s*(?:equiv\.?|eq\.?)\b', amount_str, re.IGNORECASE)
    if match:
        return float(match.group(1))
    return 0.0


def parse_vessel_volume_mL(text: str) -> float:
    if not text:
        return 0.0
    patterns = [
        r'([\d.]+)\s*[- ]?mL[- ]?(?:vial|flask|tube|Schlenk|reactor|bottle|vessel|RBF|round[- ]?bottom)',
        r'(?:vial|flask|tube|Schlenk|reactor|bottle|vessel|RBF|round[- ]?bottom)\s*([\d.]+)\s*mL\b',
        r'([\d.]+)\s*[- ]?L[- ]?(?:flask|reactor|vessel|RBF|round[- ]?bottom)',
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            value = float(match.group(1))
            if 'L-' in pattern or 'L ' in pattern:
                return value * 1000.0
            return value
    return 0.0


def _classify_by_thresholds(value: float, thresholds: List[Tuple[str, float, float]]) -> str:
    if value <= 0:
        return "unknown"
    for category, lower, upper in thresholds:
        if lower <= value < upper:
            return category
    return "unknown"


def _get_mmol(substance: Dict) -> float:
    mmol = substance.get("mmol", 0)
    if isinstance(mmol, (int, float)) and mmol > 0:
        return float(mmol)
    amount_str = substance.get("amount", "")
    if amount_str:
        parsed = parse_mmol(amount_str)
        if parsed > 0:
            return parsed
    return 0.0


def _get_equiv(substance: Dict) -> float:
    equiv = substance.get("equivalence", 0)
    if isinstance(equiv, (int, float)) and equiv > 0:
        return float(equiv)
    amount_str = substance.get("amount", "")
    if amount_str:
        parsed = parse_equivalence(amount_str)
        if parsed > 0:
            return parsed
    return 0.0


def _limiting_by_equiv_and_mmol(
    participants: List[Dict[str, Any]],
) -> Tuple[Optional[Dict], str]:
    if not participants:
        return None, "unknown"
    reactants = [s for s in participants if isinstance(s, dict)]
    eq1 = [s for s in reactants if _get_equiv(s) == 1.0 and _get_mmol(s) > 0]
    if eq1:
        return min(eq1, key=_get_mmol), "limiting_reagent_equiv_1.0"
    eq_cands = [s for s in reactants if 0 < _get_equiv(s) < 900 and _get_mmol(s) > 0]
    if eq_cands:
        return min(eq_cands, key=_get_equiv), "limiting_reagent_min_equiv"
    mmol_cands = [s for s in reactants if _get_mmol(s) > 0]
    if mmol_cands:
        return min(mmol_cands, key=_get_mmol), "limiting_reagent_min_mmol"
    return None, "unknown"


def _substances_from_procedure_reactant_indices(
    substances: List[Dict[str, Any]], reactant_indices: Any,
) -> List[Dict[str, Any]]:
    if not isinstance(reactant_indices, list) or not substances:
        return []
    by_idx: Dict[int, Dict[str, Any]] = {}
    for s in substances:
        if isinstance(s, dict) and isinstance(s.get("idx"), int):
            by_idx[s["idx"]] = s
    return [by_idx[ri] for ri in reactant_indices if isinstance(ri, int) and ri in by_idx]


def find_limiting_reagent(substances: List[Dict[str, Any]]) -> Tuple[Optional[Dict], str]:
    if not substances:
        return None, "unknown"
    reactants = [s for s in substances if s.get("role") == "reactant"]
    lim, method = _limiting_by_equiv_and_mmol(reactants)
    if lim is not None:
        return lim, method
    non_cat_solv = [s for s in substances if s.get("role") in ("reactant", "reagent") and _get_mmol(s) > 0]
    if non_cat_solv:
        return min(non_cat_solv, key=_get_mmol), "reactant_fallback_mmol"
    all_with = [s for s in substances if _get_mmol(s) > 0]
    if all_with:
        return min(all_with, key=_get_mmol), "any_substance_min_mmol"
    return None, "unknown"


def _scale_confidence_for_determination_method(method: str) -> float:
    if method.startswith("procedure_reactant_indices:"):
        inner = method.split(":", 1)[1]
        base = CONFIDENCE_LEVELS.get(inner, 0.85)
        return max(min(base * 0.95, 1.0), 0.65)
    return CONFIDENCE_LEVELS.get(method, 0.5)


def find_limiting_reagent_with_procedure_index_fallback(
    substances: List[Dict[str, Any]], reactant_indices: Any,
) -> Tuple[Optional[Dict], str]:
    limiting, method = find_limiting_reagent(substances)
    if limiting is not None:
        return limiting, method
    mapped = _substances_from_procedure_reactant_indices(substances, reactant_indices)
    lim2, m2 = _limiting_by_equiv_and_mmol(mapped)
    if lim2 is not None:
        return lim2, f"procedure_reactant_indices:{m2}"
    return None, "unknown"


def _get_product_mass(products: List[Dict]) -> float:
    for product in products or []:
        production = product.get("production", "")
        if production:
            mass = parse_mass_mg(production)
            if mass > 0:
                return mass
    return 0.0


def _get_total_solvent_volume(substances: List[Dict]) -> float:
    total = 0.0
    for s in substances:
        if s.get("role") == "solvent":
            total += parse_volume_mL(s.get("amount", ""))
    return total


def _collect_fallback_info(
    substances: List[Dict], products: List[Dict], paragraph: str,
) -> Dict[str, Any]:
    info: Dict[str, Any] = {}
    pm = _get_product_mass(products)
    if pm > 0:
        info["product_mass_mg"] = round(pm, 2)
        info["product_mass_category"] = _classify_by_thresholds(pm, PRODUCT_MASS_THRESHOLDS)
    sv = _get_total_solvent_volume(substances)
    if sv > 0:
        info["total_solvent_mL"] = round(sv, 2)
        info["solvent_volume_category"] = _classify_by_thresholds(sv, SOLVENT_VOLUME_THRESHOLDS)
    try:
        vv = parse_vessel_volume_mL(paragraph or "")
    except Exception:
        vv = 0.0
    if vv > 0:
        info["vessel_volume_mL"] = round(vv, 2)
        info["vessel_volume_category"] = _classify_by_thresholds(vv, VESSEL_VOLUME_THRESHOLDS)
    return info


def _cross_validate(result: Dict[str, Any]) -> None:
    order = ["nano", "micro", "small", "millimole", "gram", "large_lab", "pilot", "production"]
    primary = result.get("scale_category", "unknown")
    if primary not in order:
        return
    pi = order.index(primary)
    fallback = result.get("fallback_info", {})
    warnings = []
    for key in ("product_mass_category", "solvent_volume_category", "vessel_volume_category"):
        fb = fallback.get(key)
        if fb and fb in order:
            diff = abs(pi - order.index(fb))
            if diff >= 2:
                warnings.append(f"Scale mismatch: primary={primary} vs {key}={fb} (diff={diff})")
    if warnings:
        result["warnings"] = warnings
        result["confidence"] = max(result["confidence"] - 0.1 * len(warnings), 0.1)


def determine_reaction_scale(entry: Dict[str, Any]) -> Dict[str, Any]:
    procedure = entry.get("procedure", entry)
    substances = procedure.get("substances", [])
    products = procedure.get("products", [])
    paragraph = procedure.get("paragraph", entry.get("paragraph", ""))

    result: Dict[str, Any] = {
        "scale_category": "unknown", "scifinder_category": "unknown",
        "scale_mmol": 0.0, "limiting_reagent_idx": None,
        "limiting_reagent_content": "", "limiting_reagent_mmol": 0.0,
        "limiting_reagent_equiv": 0.0, "determination_method": "unknown",
        "confidence": 0.0, "fallback_info": {},
    }

    limiting, method = find_limiting_reagent_with_procedure_index_fallback(
        substances, procedure.get("reactants"),
    )
    if limiting and _get_mmol(limiting) > 0:
        mmol = _get_mmol(limiting)
        cat = _classify_by_thresholds(mmol, MMOL_THRESHOLDS)
        result.update({
            "scale_category": cat,
            "scifinder_category": SCIFINDER_4TIER_MAP.get(cat, "unknown"),
            "scale_mmol": round(mmol, 6),
            "limiting_reagent_idx": limiting.get("idx"),
            "limiting_reagent_content": limiting.get("content", ""),
            "limiting_reagent_mmol": round(mmol, 6),
            "limiting_reagent_equiv": _get_equiv(limiting),
            "determination_method": method,
            "confidence": _scale_confidence_for_determination_method(method),
            "fallback_info": _collect_fallback_info(substances, products, paragraph),
        })
        _cross_validate(result)
        return result

    pm = _get_product_mass(products)
    if pm > 0:
        cat = _classify_by_thresholds(pm, PRODUCT_MASS_THRESHOLDS)
        result.update({
            "scale_category": cat,
            "scifinder_category": SCIFINDER_4TIER_MAP.get(cat, "unknown"),
            "determination_method": "product_mass",
            "confidence": CONFIDENCE_LEVELS["product_mass"],
            "fallback_info": {"product_mass_mg": round(pm, 2), "product_mass_category": cat},
        })
        return result

    sv = _get_total_solvent_volume(substances)
    if sv > 0:
        cat = _classify_by_thresholds(sv, SOLVENT_VOLUME_THRESHOLDS)
        result.update({
            "scale_category": cat,
            "scifinder_category": SCIFINDER_4TIER_MAP.get(cat, "unknown"),
            "determination_method": "solvent_volume",
            "confidence": CONFIDENCE_LEVELS["solvent_volume"],
            "fallback_info": {"total_solvent_mL": round(sv, 2), "solvent_volume_category": cat},
        })
        return result

    vv = parse_vessel_volume_mL(paragraph)
    if vv > 0:
        cat = _classify_by_thresholds(vv, VESSEL_VOLUME_THRESHOLDS)
        result.update({
            "scale_category": cat,
            "scifinder_category": SCIFINDER_4TIER_MAP.get(cat, "unknown"),
            "determination_method": "vessel_volume",
            "confidence": CONFIDENCE_LEVELS["vessel_volume"],
            "fallback_info": {"vessel_volume_mL": round(vv, 2), "vessel_volume_category": cat},
        })
        return result

    return result


def try_compute_rxn_scale_for_export(entry: Dict[str, Any]) -> Optional[str]:
    try:
        res = determine_reaction_scale(entry)
        if not isinstance(res, dict):
            return None
        cat = res.get("scale_category")
        if cat == "unknown" or not cat:
            return None
        return str(cat)
    except Exception as e:
        logger.debug("try_compute_rxn_scale_for_export failed: %s", e)
        return None


def _rxn_insight_value_to_str(val: Any) -> str:
    """将 ``get_reaction_info`` 中单字段转为展示用字符串。"""
    if val is None:
        return ""
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, (list, tuple)):
        return "; ".join(p for p in (_rxn_insight_value_to_str(x) for x in val) if p)
    return str(val).strip()


class _TimeoutError(Exception):
    """Raised when a guarded call exceeds the allowed wall-clock time."""


class _TimeoutGuard:
    """SIGALRM-based wall-clock timeout for single-threaded Linux processes.

    Usage::

        with _TimeoutGuard(seconds=30):
            result = some_potentially_slow_call()

    If the call does not finish within *seconds*, ``_TimeoutError`` is raised.
    The previous alarm (if any) is restored on exit so nested / sequential
    guards do not interfere with each other.

    Caveats:
        - Only works on the **main thread** (SIGALRM is main-thread-only).
        - Not portable to Windows (no SIGALRM); on Windows the guard is
          silently skipped so the call runs without timeout protection.
        - If the guarded code catches ``SystemExit`` / ``KeyboardInterrupt``
          itself, the alarm may not propagate as expected.
    """

    _SUPPORTED = hasattr(signal, "SIGALRM")

    def __init__(self, seconds: int = 30):
        self._seconds = seconds
        self._old_handler: Any = None
        self._old_alarm: int = 0

    def _handler(self, signum: int, frame: Any) -> None:
        raise _TimeoutError(
            f"Call exceeded {self._seconds}s timeout"
        )

    def __enter__(self) -> "_TimeoutGuard":
        if not self._SUPPORTED:
            return self
        self._old_handler = signal.signal(signal.SIGALRM, self._handler)
        self._old_alarm = signal.alarm(self._seconds)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> Any:
        if not self._SUPPORTED:
            return False
        # Cancel our alarm
        signal.alarm(0)
        # Restore previous handler
        signal.signal(signal.SIGALRM, self._old_handler)
        # Re-arm previous alarm if one was pending
        if self._old_alarm > 0:
            elapsed = self._old_alarm - signal.alarm(self._old_alarm)
            remaining = max(self._old_alarm - elapsed, 0)
            if remaining > 0:
                signal.alarm(remaining)
        # Swallow _TimeoutError so callers see it as a graceful failure
        if exc_type is _TimeoutError:
            return True
        return False


# Default timeout for rxn_insight calls (seconds)
_RXN_INSIGHT_TIMEOUT = 30


def try_compute_rxn_info_from_mapped_smiles(mapped_rxn_smiles: str) -> Optional[Dict[str, str]]:
    """对已映射的反应 SMILES 调用 rxn_insight，仅保留 ``CLASS``、``NAME`` 两键；失败或两键皆空则 ``None``。

    Wrapped in a SIGALRM timeout guard so that malformed SMILES which cause
    rxn_insight to hang are automatically interrupted after
    ``_RXN_INSIGHT_TIMEOUT`` seconds.
    """
    s = (mapped_rxn_smiles or "").strip()
    if not s or ">>" not in s:
        return None
    try:
        from rxn_insight.reaction import Reaction  # type: ignore
    except ImportError:
        logger.debug("rxn_insight not installed; skip rxn_info")
        return None
    try:
        with _TimeoutGuard(seconds=_RXN_INSIGHT_TIMEOUT):
            rxn = Reaction(s, keep_mapping=True)
            info = rxn.get_reaction_info()
        if info is None or not isinstance(info, dict):
            return None
        cl = _rxn_insight_value_to_str(info.get("CLASS"))
        nm = _rxn_insight_value_to_str(info.get("NAME"))
        if not cl and not nm:
            return None
        return {"CLASS": cl, "NAME": nm}
    except _TimeoutError:
        logger.warning(
            "rxn_insight timed out after %ds for SMILES: %s",
            _RXN_INSIGHT_TIMEOUT, s[:200],
        )
        return None
    except Exception as e:
        logger.debug("try_compute_rxn_info_from_mapped_smiles failed: %s", e)
        return None


# ============================================================================
# Title normalization & metadata stripping
# ============================================================================

_ENTRY_STRIP_KEYS = (
    "last", "next", "mol_idx", "original_step_id",
    "prev_match_info", "chain_id", "rxn_config",
    "step_id", "needs_keyword_extraction",
)


def normalize_entry_title_and_strip_fields(entry: Dict[str, Any]) -> None:
    if not isinstance(entry, dict):
        return
    bt = entry.get("base_title")
    if isinstance(bt, str) and bt.strip():
        entry["title"] = bt.strip()
    entry.pop("base_title", None)
    t = entry.get("title")
    if isinstance(t, str) and " #" in t:
        entry["title"] = t.split(" #", 1)[0].rstrip()
    for k in _ENTRY_STRIP_KEYS:
        entry.pop(k, None)


# ============================================================================
# Orchestrators
# ============================================================================

def apply_stage5_post_enrichment(entry: Dict[str, Any]) -> None:
    """Single-entry post-enrichment (called after atom mapping)."""
    if not isinstance(entry, dict):
        return

    proc = entry.get("procedure")
    if isinstance(proc, dict):
        _fix_quant_yield(proc)
        resolve_false_identifier_substances(proc)

    _fix_unmapped_reactants(entry)
    apply_procedure_quality_fixes(entry)
    _fill_quantitative_yield(entry)

    # rxn_scale
    scale = try_compute_rxn_scale_for_export(entry)
    if scale is not None:
        entry["rxn_scale"] = scale

    # rxn_info (prefer simplified, fallback to rxn_smiles)
    mapped = entry.get("rxn_smiles_simplified")
    if not (isinstance(mapped, str) and mapped.strip()):
        mapped = entry.get("rxn_smiles")
    if isinstance(mapped, str) and mapped.strip() and ">>" in mapped:
        info = try_compute_rxn_info_from_mapped_smiles(mapped)
        if info is not None:
            entry["rxn_info"] = info

    # grade
    try:
        from ...utils.reaction_grade import grade_reaction
        rank = grade_reaction(entry)
        if rank is not None:
            entry["rank"] = rank
    except Exception as e:
        logger.debug("grade_reaction failed: %s", e)

    normalize_entry_title_and_strip_fields(entry)


def apply_stage5_post_enrichment_batch(entries: List[Dict[str, Any]]) -> None:
    """Apply post-enrichment to a list of entries."""
    for entry in entries:
        try:
            apply_stage5_post_enrichment(entry)
        except Exception as e:
            logger.warning("post_enrichment error for entry %s: %s",
                           entry.get("id", "?"), e)
