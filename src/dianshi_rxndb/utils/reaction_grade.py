"""
专利 stage5 反应条目的 S / A / B / C / D / E 评级（仅对 mapping 成功条目赋级）。

**统计分母**：只对 ``atom_mapping_status == "success"`` 的反应调用
``grade_reaction``；非 success 时函数返回 ``None``，不计入比例分母。

**E**（在 success 前提下）：
- ``rxn_smiles_conf`` 为数值且 **< 0.1**（极低置信度）。

**S / A / B / C**（非 E 时按序取最高档；**不设置信度门槛**，置信度仅用于 **E**）：
- **S**：≤8 物质、SMILES 全齐、反应物均有 mmol 或 equivalence、CLASS 非空、
  NAME 非空且非 ``OtherReaction``。
- **A**：≤10 物质、SMILES 全齐、反应物 mmol/equivalence、CLASS 与 NAME 非空字符串。
- **B**：SMILES 全齐、各反应物有 amount。
- **C**：SMILES 缺 ≤1、至少一反应物有 amount。

**D**：success、非 E，且不满足 S、A、B、C。

判定顺序：**E（低置信）→ S → A → B → C → D**。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

OTHER_REACTION_NAME = "OtherReaction"

MAX_SUBSTANCES_S = 8
MAX_SUBSTANCES_A = 10
# success 且 rxn_smiles_conf 为数值并 < 该值 → E（S/A/B/C 不再看置信度）
MAX_CONF_FOR_E = 0.1


def _mapping_success(reaction: Dict[str, Any]) -> bool:
    return reaction.get("atom_mapping_status") == "success"


def _has_smiles(sub: Dict[str, Any]) -> bool:
    for key in ("smiles_std", "smiles"):
        v = sub.get(key)
        if isinstance(v, str) and v.strip():
            return True
    return False


def _get_conf(reaction: Dict[str, Any]) -> Optional[float]:
    if "rxn_smiles_conf" not in reaction:
        return None
    c = reaction["rxn_smiles_conf"]
    if not isinstance(c, (int, float)):
        return None
    return float(c)


def _count_substances(procedure: Dict[str, Any]) -> int:
    subs = procedure.get("substances")
    if not isinstance(subs, list):
        return 0
    return len(subs)


def _missing_smiles_count(procedure: Dict[str, Any]) -> int:
    subs = procedure.get("substances")
    if not isinstance(subs, list):
        return 0
    return sum(1 for s in subs if isinstance(s, dict) and not _has_smiles(s))


def _reactant_indices(procedure: Dict[str, Any]) -> List[int]:
    idxs = procedure.get("reactants")
    if not isinstance(idxs, list):
        return []
    out: List[int] = []
    for i in idxs:
        if isinstance(i, int):
            out.append(i)
    return out


def _get_reactant_dicts(procedure: Dict[str, Any]) -> List[Dict[str, Any]]:
    subs = procedure.get("substances")
    if not isinstance(subs, list):
        return []
    ridx = _reactant_indices(procedure)
    out: List[Dict[str, Any]] = []
    for i in ridx:
        if 0 <= i < len(subs) and isinstance(subs[i], dict):
            out.append(subs[i])
    return out


def _has_amount(sub: Dict[str, Any]) -> bool:
    a = sub.get("amount")
    if a is None:
        return False
    if isinstance(a, str) and not a.strip():
        return False
    if isinstance(a, (int, float)):
        return True
    return True


def _has_mmol_or_equivalence(sub: Dict[str, Any]) -> bool:
    if sub.get("mmol") is not None:
        return True
    e = sub.get("equivalence")
    if e is None:
        return False
    if isinstance(e, (int, float)):
        return True
    if isinstance(e, str) and e.strip():
        return True
    return False


def _all_reactants_have_mmol_or_equivalence(procedure: Dict[str, Any]) -> bool:
    rs = _get_reactant_dicts(procedure)
    if not rs:
        return False
    return all(_has_mmol_or_equivalence(r) for r in rs)


def _all_reactants_have_amount(procedure: Dict[str, Any]) -> bool:
    rs = _get_reactant_dicts(procedure)
    if not rs:
        return False
    return all(_has_amount(r) for r in rs)


def _some_reactant_has_amount(procedure: Dict[str, Any]) -> bool:
    rs = _get_reactant_dicts(procedure)
    if not rs:
        return False
    return any(_has_amount(r) for r in rs)


def _class_name_for_s(reaction: Dict[str, Any]) -> tuple[bool, bool]:
    """(class_ok, name_ok_for_s) — NAME 需存在且非 OtherReaction。"""
    ri = reaction.get("rxn_info")
    if not isinstance(ri, dict):
        return False, False
    cl = ri.get("CLASS")
    nm = ri.get("NAME")
    class_ok = isinstance(cl, str) and bool(cl.strip())
    name_ok = isinstance(nm, str) and bool(nm.strip()) and nm.strip() != OTHER_REACTION_NAME
    return class_ok, name_ok


def _class_name_exist(reaction: Dict[str, Any]) -> bool:
    """CLASS、NAME 均为非空字符串（A 档）。"""
    ri = reaction.get("rxn_info")
    if not isinstance(ri, dict):
        return False
    cl = ri.get("CLASS")
    nm = ri.get("NAME")
    return isinstance(cl, str) and bool(cl.strip()) and isinstance(nm, str) and bool(nm.strip())


def reaction_s_flags(reaction: Dict[str, Any]) -> Dict[str, Any]:
    """分解 S 条件各项，便于调试。"""
    proc = reaction.get("procedure")
    if not isinstance(proc, dict):
        return {"valid_procedure": False, "meets_s": False}

    n = _count_substances(proc)
    miss = _missing_smiles_count(proc)
    conf = _get_conf(reaction)
    class_ok, name_ok = _class_name_for_s(reaction)
    stoich_ok = _all_reactants_have_mmol_or_equivalence(proc)
    all_smiles = miss == 0 and n > 0
    le8 = n <= MAX_SUBSTANCES_S
    meets = bool(
        _mapping_success(reaction)
        and le8
        and all_smiles
        and stoich_ok
        and class_ok
        and name_ok
    )
    return {
        "valid_procedure": True,
        "mapping_success": _mapping_success(reaction),
        "n_substances": n,
        "n_substances_le_8": le8,
        "missing_smiles": miss,
        "all_smiles": all_smiles,
        "reactants_mmol_or_equivalence_ok": stoich_ok,
        "rxn_smiles_conf": conf,
        "class_ok": class_ok,
        "name_ok_not_other": name_ok,
        "meets_s": meets,
    }


def is_grade_s(reaction: Dict[str, Any]) -> bool:
    return bool(reaction_s_flags(reaction)["meets_s"])


def _meets_a(reaction: Dict[str, Any], proc: Dict[str, Any]) -> bool:
    if not _mapping_success(reaction):
        return False
    n = _count_substances(proc)
    if n > MAX_SUBSTANCES_A or n == 0:
        return False
    if _missing_smiles_count(proc) != 0:
        return False
    if not _all_reactants_have_mmol_or_equivalence(proc):
        return False
    if not _class_name_exist(reaction):
        return False
    return True


def _meets_b(reaction: Dict[str, Any], proc: Dict[str, Any]) -> bool:
    if not _mapping_success(reaction):
        return False
    if _missing_smiles_count(proc) != 0:
        return False
    if not _all_reactants_have_amount(proc):
        return False
    return True


def _meets_c(reaction: Dict[str, Any], proc: Dict[str, Any]) -> bool:
    if not _mapping_success(reaction):
        return False
    if _missing_smiles_count(proc) > 1:
        return False
    if not _some_reactant_has_amount(proc):
        return False
    return True


def grade_reaction(reaction: Dict[str, Any]) -> Optional[str]:
    """
    仅对 ``atom_mapping_status == "success"`` 返回 ``S``|``A``|``B``|``C``|``D``|``E``；
    非 success 返回 ``None``（不参与 S–E 统计分母）。

    success 时：若 ``rxn_smiles_conf`` 为数值且 ``< MAX_CONF_FOR_E`` → ``E``；
    否则按 S→A→B→C 取最高档；皆不满足 → ``D``。
    """
    if not _mapping_success(reaction):
        return None

    c = _get_conf(reaction)
    if c is not None and c < MAX_CONF_FOR_E:
        return "E"

    proc = reaction.get("procedure")
    if not isinstance(proc, dict):
        return "D"

    if is_grade_s(reaction):
        return "S"
    if _meets_a(reaction, proc):
        return "A"
    if _meets_b(reaction, proc):
        return "B"
    if _meets_c(reaction, proc):
        return "C"
    return "D"


def iter_stage5_reactions(data: List[Any]) -> List[Dict[str, Any]]:
    """从 stage5 根列表中取出带 procedure 的反应 dict。"""
    out: List[Dict[str, Any]] = []
    for item in data:
        if isinstance(item, dict) and isinstance(item.get("procedure"), dict):
            out.append(item)
    return out
