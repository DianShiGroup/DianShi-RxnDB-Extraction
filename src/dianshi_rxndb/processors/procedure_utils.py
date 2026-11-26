"""Shared utilities for procedure-level data manipulation.

Used by record_filter (Stage 3), atom_mapping_processor (Stage 5),
and post_processor (post-enrichment).
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set


_ROLE_KEYS = ("reactants", "reagents", "catalyst", "solvent")


def remap_action_text(text: str, idx_map: Dict[int, int]) -> str:
    """Replace ``$old$`` references in action_text with ``$new$``."""
    def _repl(m: re.Match) -> str:
        old = int(m.group(1))
        new = idx_map.get(old)
        return f"${new}$" if new is not None else m.group(0)
    return re.sub(r'\$(\d+)\$', _repl, text)


def update_role_lists(
    proc: Dict[str, Any],
    idx_map: Dict[int, int],
    removed_idxs: Set[int],
) -> None:
    """Remap idx values in top-level role lists and drop removed indices."""
    for key in _ROLE_KEYS:
        lst = proc.get(key)
        if not isinstance(lst, list):
            continue
        new_lst: List[int] = []
        seen: set = set()
        for idx in lst:
            if not isinstance(idx, int):
                continue
            if idx in removed_idxs:
                mapped = idx_map.get(idx)
                if mapped is not None and mapped not in seen:
                    new_lst.append(mapped)
                    seen.add(mapped)
            else:
                final = idx_map.get(idx, idx)
                if final not in seen:
                    new_lst.append(final)
                    seen.add(final)
        proc[key] = sorted(new_lst)


def update_stages(
    proc: Dict[str, Any],
    idx_map: Dict[int, int],
    removed_idxs: Set[int],
) -> None:
    """Remap ``stages[].substances`` and ``$N$`` in action_text."""
    stages = proc.get("stages")
    if not isinstance(stages, list):
        return
    for stage in stages:
        if not isinstance(stage, dict):
            continue
        stage_subs = stage.get("substances")
        if isinstance(stage_subs, list):
            new_subs: List[int] = []
            seen: set = set()
            for idx in stage_subs:
                if not isinstance(idx, int):
                    continue
                if idx in removed_idxs:
                    continue
                mapped = idx_map.get(idx, idx)
                if mapped not in seen:
                    new_subs.append(mapped)
                    seen.add(mapped)
            stage["substances"] = new_subs
        actions = stage.get("actions")
        if not isinstance(actions, list):
            continue
        for action in actions:
            if not isinstance(action, dict):
                continue
            text = action.get("action_text", "")
            if not text or "$" not in text:
                continue
            if idx_map:
                text = remap_action_text(text, idx_map)
            action["action_text"] = text


def compact_reindex_procedure(proc: Dict[str, Any]) -> None:
    """Renumber ``substances[].idx`` to contiguous 0..N-1 and propagate changes.

    Updates role lists (reactants/reagents/catalyst/solvent) when present.
    If ``stages`` is a list, remaps ``stages[].substances`` idx values when
    that field is a list. Remaps ``$N$`` in ``action_text`` only for stages
    where ``actions`` is a list of dicts (see ``update_stages``).
    """
    substances = proc.get("substances")
    if not isinstance(substances, list):
        return
    old_to_new: Dict[int, int] = {}
    for new_idx, s in enumerate(substances):
        old_idx = s.get("idx")
        if isinstance(old_idx, int) and old_idx != new_idx:
            old_to_new[old_idx] = new_idx
        s["idx"] = new_idx
    if not old_to_new:
        return
    update_role_lists(proc, old_to_new, set())
    update_stages(proc, old_to_new, set())


def remove_substance_by_idx(
    proc: Dict[str, Any],
    target_idx: int,
) -> None:
    """Remove a single substance by idx and compact-reindex the procedure."""
    substances = proc.get("substances")
    if not isinstance(substances, list):
        return
    proc["substances"] = [s for s in substances if s.get("idx") != target_idx]
    removed = {target_idx}
    update_role_lists(proc, {}, removed)
    update_stages(proc, {}, removed)
    compact_reindex_procedure(proc)


def remove_substances_by_idxs(
    proc: Dict[str, Any],
    target_idxs: Set[int],
) -> None:
    """Remove multiple substances and compact-reindex once."""
    if not target_idxs:
        return
    substances = proc.get("substances")
    if not isinstance(substances, list):
        return
    proc["substances"] = [s for s in substances if s.get("idx") not in target_idxs]
    update_role_lists(proc, {}, target_idxs)
    update_stages(proc, {}, target_idxs)
    compact_reindex_procedure(proc)


_HYDROGEN_NAMES = frozenset({"hydrogen", "h2", "hydrogen gas"})
_HYDROGEN_SMILES = frozenset({"[H][H]", "[HH]"})


def _is_hydrogen(sub: Dict[str, Any]) -> bool:
    content = (sub.get("content") or "").strip().lower()
    chem = (sub.get("chemical_name") or "").strip().lower()
    if content in _HYDROGEN_NAMES or chem in _HYDROGEN_NAMES:
        return True
    for key in ("smiles_std", "smiles"):
        smi = (sub.get(key) or "").strip()
        if smi in _HYDROGEN_SMILES:
            return True
    return False


def procedure_has_actions_field(proc: Dict[str, Any]) -> bool:
    """True if at least one ``stages[]`` dict contains the key ``actions``."""
    stages = proc.get("stages")
    if not isinstance(stages, list):
        return False
    for stage in stages:
        if isinstance(stage, dict) and "actions" in stage:
            return True
    return False


def remove_orphan_substances(proc: Dict[str, Any]) -> None:
    """Remove substances not referenced in any stage action_text.

    A substance is considered orphan (workup-only) if its idx does not
    appear in any ``stages[].substances`` list.  Hydrogen is excluded.

    Call ``rebuild_stage_substances_from_actions`` before this function
    so ``stages[].substances`` reflects ``$N$`` in actions when present;
    when actions lack refs, that rebuild keeps existing stage idx lists.
    """
    substances = proc.get("substances")
    if not isinstance(substances, list):
        return
    stages = proc.get("stages")
    if not isinstance(stages, list):
        return

    referenced: set = set()
    for stage in stages:
        if not isinstance(stage, dict):
            continue
        for idx in (stage.get("substances") or []):
            if isinstance(idx, int):
                referenced.add(idx)

    orphan_idxs: Set[int] = set()
    for s in substances:
        if not isinstance(s, dict):
            continue
        idx = s.get("idx")
        if not isinstance(idx, int):
            continue
        if idx in referenced:
            continue
        if _is_hydrogen(s):
            continue
        orphan_idxs.add(idx)

    if orphan_idxs:
        remove_substances_by_idxs(proc, orphan_idxs)


def rebuild_stage_substances_from_actions(proc: Dict[str, Any]) -> None:
    """Rebuild ``stages[].substances`` from ``$N$`` refs in action_text.

    If ``actions`` is missing/invalid or no ``$N$`` refs are found, keep any
    existing ``stage[\"substances\"]`` list (e.g. upstream Stage2 data) instead
    of clearing it, so downstream orphan removal does not wipe all materials.
    """
    stages = proc.get("stages")
    if not isinstance(stages, list):
        return
    for stage in stages:
        if not isinstance(stage, dict):
            continue
        actions = stage.get("actions")
        if not isinstance(actions, list):
            if not isinstance(stage.get("substances"), list):
                stage["substances"] = []
            continue
        referenced: set = set()
        for action in actions:
            if not isinstance(action, dict):
                continue
            text = action.get("action_text", "")
            if not text or "$" not in text:
                continue
            for m in re.finditer(r'\$(-?\d+)\$', text):
                idx = int(m.group(1))
                if idx >= 0:
                    referenced.add(idx)
        if referenced:
            stage["substances"] = sorted(referenced)
        elif not isinstance(stage.get("substances"), list):
            stage["substances"] = []


def sync_substance_roles_from_idx_lists(procedure: Dict[str, Any]) -> None:
    """论文管线 ``_sync_substance_roles_from_idx_lists``（reactant > solvent > catalyst > reagent）。

    与 ``scripts/patch_stage5_data_p4.py`` 保持一致：对不在四列表中的孤立 substance，
    按其已有 ``role`` 反向加入对应列表，并重建四列表。
    """
    substances = procedure.get("substances")
    if not isinstance(substances, list):
        return
    idx_to_role: Dict[int, str] = {}

    def _assign(idxs: Any, role: str) -> None:
        if not isinstance(idxs, list):
            return
        for x in idxs:
            if not isinstance(x, int):
                continue
            prev = idx_to_role.get(x)
            if prev is None:
                idx_to_role[x] = role
                continue
            order = {"reagent": 0, "catalyst": 1, "solvent": 2, "reactant": 3}
            if order.get(role, 0) > order.get(prev, 0):
                idx_to_role[x] = role

    _assign(procedure.get("reagents"), "reagent")
    _assign(procedure.get("catalyst"), "catalyst")
    _assign(procedure.get("reactants"), "reactant")
    _assign(procedure.get("solvent"), "solvent")

    listed_idxs: Set[int] = set()
    for key in ("reactants", "reagents", "catalyst", "solvent"):
        lst = procedure.get(key)
        if isinstance(lst, list):
            for x in lst:
                if isinstance(x, int):
                    listed_idxs.add(x)

    for chem in substances:
        if not isinstance(chem, dict):
            continue
        i = chem.get("idx")
        if not isinstance(i, int):
            continue
        r = idx_to_role.get(i)
        if r is not None:
            chem["role"] = r
        elif i not in listed_idxs:
            existing_role = (chem.get("role") or "").strip()
            if existing_role:
                idx_to_role[i] = existing_role
                chem["role"] = existing_role

    final_role_lists: Dict[str, List[int]] = {
        k: [] for k in ("reactants", "reagents", "catalyst", "solvent")
    }
    role_key_map = {
        "reactant": "reactants",
        "reagent": "reagents",
        "catalyst": "catalyst",
        "solvent": "solvent",
    }
    for idx, role in idx_to_role.items():
        key = role_key_map.get(role)
        if key:
            final_role_lists[key].append(idx)
    for key in final_role_lists:
        procedure[key] = sorted(final_role_lists[key])
