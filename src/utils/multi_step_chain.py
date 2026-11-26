#!/usr/bin/env python3
"""
多步反应链发现与 step_id / title 重分配模块

功能：
1. 读取 stage5 _full.json 中的所有反应
2. 通过 base title 识别"同族"反应
3. 通过主分子 iupac_name / id 与 substance content 的名称匹配，构建依赖链
4. 重新分配连续的 step_id (1, 2, 3, ...)
5. 将 title 改写为 base_title + #N（如有多条路径）
6. 直接修改传入的反应列表并返回，同时返回 overview 信息
"""

import json
import re
import logging
from pathlib import Path
from collections import defaultdict, OrderedDict
from typing import List, Dict, Optional, Tuple


def natural_sort_key(s):
    """自然排序键：EXAMPLE 3 排在 EXAMPLE 32 之前"""
    return [int(text) if text.isdigit() else text.lower()
            for text in re.split(r'([0-9]+)', str(s))]


def extract_base_title(title: str) -> str:
    """
    提取 base title（stage5 加后缀之前的 title）。
    
    例如：
      "Example 1: Preparation of (4-bromo-2-methylphenyl)methanamine" → "Example 1"
      "EXAMPLE 6: Oleic acid-..." → "EXAMPLE 6"
      "EXAMPLE 66" → "EXAMPLE 66"
    """
    patterns = [
        # "Examples 2-362", "Examples 1-50" (复数 + 范围)
        r'^((?:Reference\s+|Comparative\s+|Working\s+)?'
        r'(?:Examples|EXAMPLES|Compounds|Preparations|Schemes|Procedures|Steps)'
        r'\s+\d+\s*[-–—]\s*\d+)',
        # "Example 1", "EXAMPLE 1", "Example 1A", "Example 1.1", "Ex. 1"
        r'^((?:Reference\s+|Comparative\s+|Working\s+)?'
        r'(?:Example|EXAMPLE|Ex\.?|Preparation|Scheme|Synthesis|Procedure|Compound|Step)'
        r'\s*\.?\s*\d+[a-zA-Z]?(?:[.\-]\d+)?)',
    ]
    for pat in patterns:
        match = re.match(pat, title, re.IGNORECASE)
        if match:
            return match.group(1).strip()
    
    if ': ' in title:
        base = title.split(': ')[0].strip()
        if base:
            return base
    
    return title.strip()


def normalize_name(name: str) -> str:
    """标准化名称用于比较"""
    if not name:
        return ''
    return re.sub(r'\s+', ' ', name.lower().strip())


def normalize_name_stripped(name: str) -> str:
    """去除所有括号后的名称标准化"""
    if not name:
        return ''
    s = name.lower().strip()
    s = re.sub(r'[\s\[\]\(\)\{\}]', '', s)
    return s


def normalize_alphanum(name: str) -> str:
    """只保留字母和数字的名称标准化"""
    if not name:
        return ''
    return re.sub(r'[^a-z0-9]', '', name.lower().strip())


def _strip_trailing_id(name: str) -> str:
    """去掉名称尾部的 compound id 后缀"""
    if not name:
        return name
    m = re.search(r'\s+\((\d+[a-zA-Z]?|[a-zA-Z])\)\s*$', name)
    if m:
        return name[:m.start()].strip()
    return name


def names_match(product_name: str, substance_ref: str, min_prefix_len: int = 12) -> bool:
    """
    检查产物名称是否匹配 substance 引用。
    支持五级匹配策略。
    """
    if not product_name or not substance_ref:
        return False
    
    pn = normalize_name(product_name)
    sr = normalize_name(substance_ref)
    
    if not pn or not sr:
        return False
    
    # 策略1: 精确匹配
    if pn == sr:
        return True
    
    # 策略1b: 去掉尾部 (id) 后精确匹配
    sr_no_id = normalize_name(_strip_trailing_id(substance_ref))
    pn_no_id = normalize_name(_strip_trailing_id(product_name))
    if sr_no_id and pn == sr_no_id:
        return True
    if pn_no_id and pn_no_id == sr:
        return True
    if sr_no_id and pn_no_id and pn_no_id == sr_no_id and len(pn_no_id) >= min_prefix_len:
        return True
    
    # 策略2: 前缀匹配（处理截断）
    shorter = min(len(pn), len(sr))
    longer = max(len(pn), len(sr))
    if shorter >= min_prefix_len and shorter >= 0.90 * longer:
        if pn[:shorter] == sr[:shorter]:
            return True
    
    # 策略3: 去括号后匹配
    pn_s = normalize_name_stripped(product_name)
    sr_s = normalize_name_stripped(substance_ref)
    if pn_s and sr_s:
        shorter_s = min(len(pn_s), len(sr_s))
        longer_s = max(len(pn_s), len(sr_s))
        if shorter_s >= max(min_prefix_len, 20) and shorter_s >= 0.90 * longer_s:
            if pn_s == sr_s:
                return True
            if pn_s in sr_s or sr_s in pn_s:
                return True
    
    # 策略4: 只保留字母数字后匹配
    pn_a = normalize_alphanum(product_name)
    sr_a = normalize_alphanum(substance_ref)
    if pn_a and sr_a:
        shorter_a = min(len(pn_a), len(sr_a))
        longer_a = max(len(pn_a), len(sr_a))
        if shorter_a >= max(min_prefix_len, 20) and shorter_a >= 0.90 * longer_a:
            if pn_a == sr_a:
                return True
            if pn_a in sr_a or sr_a in pn_a:
                return True
    
    return False


def smiles_match(product_smiles: str, substance_smiles: str) -> bool:
    """检查产物 SMILES 是否匹配 substance SMILES"""
    if not product_smiles or not substance_smiles:
        return False
    return product_smiles.strip() == substance_smiles.strip()


def id_matches(product_id: str, substance_content: str, is_identifier: bool) -> bool:
    """检查产物 id 是否匹配 substance content"""
    if not product_id or not substance_content:
        return False
    
    pid = product_id.strip()
    sc = substance_content.strip()
    
    if pid == sc:
        return True
    
    if is_identifier:
        if sc == pid:
            return True
        if re.match(r'^' + re.escape(pid) + r'$', sc):
            return True
    
    m = re.search(r'\s+\((\d+[a-zA-Z]?|[a-zA-Z])\)\s*$', sc)
    if m and m.group(1) == pid:
        return True
    
    return False


def get_product_smiles(reaction: dict) -> str:
    """获取反应产物的标准化 SMILES"""
    smiles = reaction.get('smiles_from_txt_std', '') or ''
    if smiles:
        return smiles.strip()
    proc = reaction.get('procedure', {})
    if isinstance(proc, dict):
        for prod in proc.get('products', []):
            if isinstance(prod, dict):
                s = prod.get('smiles_std', '') or prod.get('smiles', '') or ''
                if s:
                    return s.strip()
    return ''


def build_dependency_graph(reactions: list) -> Tuple[dict, dict]:
    """构建依赖图：边 i→j 表示反应 i 的产物出现在反应 j 的 substances 中。"""
    n = len(reactions)
    edges = defaultdict(list)
    edge_info = {}
    
    for i in range(n):
        product_iupac = reactions[i].get('iupac_name', '') or ''
        product_id = reactions[i].get('id', '') or ''
        product_smiles = get_product_smiles(reactions[i])
        
        if not product_iupac and not product_id and not product_smiles:
            continue
        
        for j in range(n):
            if i == j:
                continue
            
            substances = reactions[j].get('procedure', {}).get('substances', [])
            matched = False
            match_type = ''
            match_content = ''
            
            for sub in substances:
                if not isinstance(sub, dict):
                    continue
                content = sub.get('content', '') or ''
                chem_name = sub.get('chemical_name', '') or ''
                is_id = sub.get('is_identifier', False)
                
                if product_smiles:
                    sub_smiles = sub.get('smiles_std', '') or sub.get('smiles', '') or ''
                    if smiles_match(product_smiles, sub_smiles):
                        matched = True
                        match_type = 'smiles→smiles'
                        match_content = sub_smiles
                        break
                
                if not matched and product_iupac:
                    if names_match(product_iupac, content):
                        matched = True
                        match_type = 'iupac→content'
                        match_content = content
                        break
                    if names_match(product_iupac, chem_name):
                        matched = True
                        match_type = 'iupac→chemical_name'
                        match_content = chem_name
                        break
                
                if not matched and product_id:
                    if id_matches(product_id, content, is_id):
                        matched = True
                        match_type = 'id→content'
                        match_content = content
                        break
            
            if matched:
                if j not in edges[i]:
                    edges[i].append(j)
                    edge_info[(i, j)] = {
                        'match_type': match_type,
                        'product_ref': product_iupac or product_id or product_smiles,
                        'substance_ref': match_content
                    }
    
    return edges, edge_info


def find_chains(reactions: list, edges: dict) -> list:
    """从依赖图中找出所有连续链。"""
    n = len(reactions)
    
    in_degree = defaultdict(int)
    for i, targets in edges.items():
        for j in targets:
            in_degree[j] += 1
    
    roots = []
    for i in range(n):
        if in_degree.get(i, 0) == 0 and len(edges.get(i, [])) > 0:
            roots.append(i)
    
    chains = []
    visited = set()
    
    for root in roots:
        if root in visited:
            continue
        
        chain = [root]
        visited.add(root)
        current = root
        
        while True:
            successors = [j for j in edges.get(current, []) if j not in visited]
            if not successors:
                break
            
            if len(successors) > 1:
                successors.sort(key=lambda j: in_degree.get(j, 0))
            
            next_node = successors[0]
            chain.append(next_node)
            visited.add(next_node)
            current = next_node
        
        if len(chain) > 1:
            chains.append(chain)
    
    for i in range(n):
        if i in visited:
            continue
        if not edges.get(i, []):
            continue
        
        chain = [i]
        visited.add(i)
        current = i
        
        while True:
            successors = [j for j in edges.get(current, []) if j not in visited]
            if not successors:
                break
            next_node = successors[0]
            chain.append(next_node)
            visited.add(next_node)
            current = next_node
        
        if len(chain) > 1:
            chains.append(chain)
    
    return chains


def topo_sort_component(nodes, edges, sort_key_func):
    """对连通分量内的节点进行拓扑排序"""
    node_set = set(nodes)
    in_deg = defaultdict(int)
    adj = defaultdict(list)
    
    for i in nodes:
        for j in edges.get(i, []):
            if j in node_set:
                adj[i].append(j)
                in_deg[j] += 1
    
    queue = sorted([n for n in nodes if in_deg.get(n, 0) == 0], key=sort_key_func)
    
    result = []
    while queue:
        node = queue.pop(0)
        result.append(node)
        for j in adj.get(node, []):
            in_deg[j] -= 1
            if in_deg[j] == 0:
                queue.append(j)
                queue.sort(key=sort_key_func)
    
    visited = set(result)
    remaining = sorted([n for n in nodes if n not in visited], key=sort_key_func)
    result.extend(remaining)
    
    return result


def _reachable(start: int, target: int, adj: dict, node_set: set, exclude: set = None) -> bool:
    """检查从 start 是否可以通过 adj 到达 target（BFS）"""
    if start == target:
        return True
    visited = {start}
    queue = [start]
    while queue:
        cur = queue.pop(0)
        for nxt in adj.get(cur, []):
            if nxt not in node_set or nxt in visited:
                continue
            if exclude and nxt in exclude:
                continue
            if nxt == target:
                return True
            visited.add(nxt)
            queue.append(nxt)
    return False


def assign_dag_step_ids(chain_nodes: list, edges: dict, edge_info: dict, rxn_list: list) -> dict:
    """基于 DAG 拓扑结构为链中的节点分配智能 step_id。"""
    node_set = set(chain_nodes)
    
    topo_pos = {n: idx for idx, n in enumerate(chain_nodes)}
    
    in_edges = defaultdict(list)
    out_edges = defaultdict(list)
    for i in chain_nodes:
        for j in edges.get(i, []):
            if j in node_set:
                if topo_pos[i] < topo_pos[j]:
                    out_edges[i].append(j)
                    in_edges[j].append(i)
    
    all_chain_edges = set()
    for i in chain_nodes:
        for j in edges.get(i, []):
            if j in node_set and topo_pos[i] < topo_pos[j]:
                all_chain_edges.add((i, j))
    
    convergent_nodes = {n for n in chain_nodes if len(in_edges[n]) > 1}
    divergent_nodes = {n for n in chain_nodes if len(out_edges[n]) > 1}
    
    result = {}
    current_main = 0
    assigned = set()
    
    for node in chain_nodes:
        if node in assigned:
            continue
        
        is_parallel_precursor = False
        convergent_target = None
        for succ in out_edges.get(node, []):
            if succ in convergent_nodes:
                is_parallel_precursor = True
                convergent_target = succ
                break
        
        if is_parallel_precursor and convergent_target is not None:
            parallel_group = [p for p in in_edges[convergent_target] if p in node_set and p not in assigned]
            parallel_group.sort(key=lambda n: topo_pos.get(n, 999))
            
            if len(parallel_group) > 1:
                has_internal_order = False
                for pi in parallel_group:
                    for pj in parallel_group:
                        if pi != pj and _reachable(pi, pj, out_edges, node_set):
                            has_internal_order = True
                            break
                    if has_internal_order:
                        break
                
                if not has_internal_order:
                    current_main += 1
                    for letter_idx, p_node in enumerate(parallel_group):
                        letter = chr(ord('a') + letter_idx)
                        result[p_node] = f"{current_main}-{letter}"
                        assigned.add(p_node)
                    continue
        
        is_branch_product = False
        divergent_source = None
        for pred in in_edges.get(node, []):
            if pred in divergent_nodes:
                is_branch_product = True
                divergent_source = pred
                break
        
        if is_branch_product and divergent_source is not None:
            branch_group = [s for s in out_edges[divergent_source] if s in node_set and s not in assigned]
            branch_group.sort(key=lambda n: topo_pos.get(n, 999))
            
            if len(branch_group) > 1:
                has_internal_order = False
                for bi in branch_group:
                    for bj in branch_group:
                        if bi != bj and (bi, bj) in all_chain_edges:
                            has_internal_order = True
                            break
                    if has_internal_order:
                        break
                
                if not has_internal_order:
                    current_main += 1
                    for letter_idx, b_node in enumerate(branch_group):
                        letter = chr(ord('A') + letter_idx)
                        result[b_node] = f"{current_main}-{letter}"
                        assigned.add(b_node)
                    continue
        
        if node not in assigned:
            current_main += 1
            result[node] = str(current_main)
            assigned.add(node)
    
    return result


def split_topo_into_subchains(sorted_nodes, edge_info):
    """将拓扑排序后的节点列表按直接依赖边拆分为连续子链。"""
    if not sorted_nodes:
        return []
    
    all_edges = set(edge_info.keys())
    
    subchains = []
    remaining = list(sorted_nodes)
    
    while remaining:
        current_chain = [remaining[0]]
        prev_info_map = {}
        next_remaining = []
        
        for pos in range(1, len(remaining)):
            node = remaining[pos]
            
            found = False
            for prev_node in reversed(current_chain):
                edge_key = (prev_node, node)
                if edge_key in edge_info:
                    found = True
                    prev_info_map[node] = edge_info[edge_key]
                    break
            
            if found:
                current_chain.append(node)
            else:
                next_remaining.append(node)
        
        still_remaining = []
        for node in next_remaining:
            found = False
            for chain_node in current_chain:
                edge_key = (node, chain_node)
                if edge_key in edge_info:
                    found = True
                    prev_info_map[node] = {
                        'match_type': edge_info[edge_key]['match_type'] + '(parallel)',
                        'product_ref': edge_info[edge_key]['product_ref'],
                        'substance_ref': edge_info[edge_key]['substance_ref'],
                    }
                    break
            
            if found:
                current_chain.append(node)
            else:
                still_remaining.append(node)
        
        topo_pos = {n: idx for idx, n in enumerate(sorted_nodes)}
        current_chain.sort(key=lambda n: topo_pos.get(n, 999))
        
        subchains.append((list(current_chain), dict(prev_info_map)))
        remaining = still_remaining
    
    return subchains


def _append_uncovered_to_chains(
    uncovered_in_comp, covered_in_comp,
    sub_rxn_list, sub_idx_list, sub_edges, sub_edge_info,
    result_chains, gidx_to_chain_idx, covered_indices,
    orig_title
):
    """将混合连通分量中的未覆盖节点追加到已有链中（不重新计算已有节点的 step_id）"""
    for uc_li in uncovered_in_comp:
        uc_gidx = sub_idx_list[uc_li]
        
        # 找到与该未覆盖节点有直接边的已覆盖节点所在的链
        target_chain_idx = None
        best_match_info = None
        
        # 优先：已覆盖 → 未覆盖（未覆盖是下游）
        for cv_li in covered_in_comp:
            if uc_li in sub_edges.get(cv_li, []):
                ci = gidx_to_chain_idx.get(sub_idx_list[cv_li])
                if ci is not None:
                    target_chain_idx = ci
                    best_match_info = sub_edge_info.get((cv_li, uc_li))
                    break
        
        # 其次：未覆盖 → 已覆盖（未覆盖是上游）
        if target_chain_idx is None:
            for cv_li in covered_in_comp:
                if cv_li in sub_edges.get(uc_li, []):
                    ci = gidx_to_chain_idx.get(sub_idx_list[cv_li])
                    if ci is not None:
                        target_chain_idx = ci
                        best_match_info = sub_edge_info.get((uc_li, cv_li))
                        break
        
        # 兜底：同分量中任意已覆盖节点的链
        if target_chain_idx is None:
            for cv_li in covered_in_comp:
                ci = gidx_to_chain_idx.get(sub_idx_list[cv_li])
                if ci is not None:
                    target_chain_idx = ci
                    break
        
        if target_chain_idx is None:
            continue
        
        target_chain = result_chains[target_chain_idx]
        
        # 为新节点分配 step_id
        # 检查原始 step_id 是否有 ab 后缀（如 3-b）
        orig_sid = sub_rxn_list[uc_li].get('step_id', '')
        ab_match = re.match(r'^(\d+)-([A-Za-z]+)$', orig_sid)
        
        if ab_match:
            # 有 ab 后缀：找同组兄弟在链中的 step_id，保持同主编号
            ab_main = ab_match.group(1)
            ab_suffix = ab_match.group(2)
            sibling_dag_main = None
            for cv_li in covered_in_comp:
                cv_sid = sub_rxn_list[cv_li].get('step_id', '')
                cv_ab = re.match(r'^(\d+)-([A-Za-z]+)$', cv_sid)
                if cv_ab and cv_ab.group(1) == ab_main:
                    cv_gidx = sub_idx_list[cv_li]
                    for s in target_chain['steps']:
                        if s['global_idx'] == cv_gidx:
                            m_num = re.match(r'^(\d+)', s['dag_step_id'])
                            if m_num:
                                sibling_dag_main = m_num.group(1)
                            break
                    break
            
            if sibling_dag_main:
                new_step_id = f"{sibling_dag_main}-{ab_suffix}"
            else:
                # 找链中最大主编号 + 1
                max_num = _max_main_num(target_chain)
                new_step_id = f"{max_num + 1}-{ab_suffix}"
        else:
            # 无 ab 后缀：分配链中最大主编号 + 1
            max_num = _max_main_num(target_chain)
            new_step_id = str(max_num + 1)
        
        target_chain['steps'].append({
            'global_idx': uc_gidx,
            'local_idx': uc_li,
            'dag_step_id': new_step_id,
            'prev_match_info': best_match_info,
        })
        covered_indices.add(uc_gidx)
        gidx_to_chain_idx[uc_gidx] = target_chain_idx
        target_chain['num_steps'] = len(target_chain['steps'])
        target_chain['steps'].sort(key=lambda s: natural_sort_key(s.get('dag_step_id', '')))
        
        if not target_chain.get('is_same_title_multistep'):
            target_chain['is_same_title_multistep'] = True
            target_chain['original_title'] = orig_title


def _max_main_num(chain):
    """获取链中已有 step_id 的最大主编号"""
    max_num = 0
    for s in chain['steps']:
        m = re.match(r'^(\d+)', s['dag_step_id'])
        if m:
            max_num = max(max_num, int(m.group(1)))
    return max_num


def discover_multi_step_chains(all_reactions: List[Dict], logger: logging.Logger = None) -> Tuple[List[Dict], List[Dict], Dict]:
    """
    发现多步反应链并重分配 step_id，同时修改 title 为 base_title + #N。
    
    这是核心入口函数，在 stage5 完成后调用。
    
    Args:
        all_reactions: stage5 输出的所有反应列表（会被就地修改）
        logger: 日志记录器
    
    Returns:
        (all_reactions, result_chains, overview)
        - all_reactions: 修改后的反应列表（step_id 和 title 已更新）
        - result_chains: 多步链信息列表
        - overview: 概览字典 {title_key: {step_id: "line|status|name"}}
    """
    if logger is None:
        logger = logging.getLogger(__name__)
    
    logger.info("开始多步反应链发现与 step_id/title 重分配...")
    
    # 按 base title 分组
    groups = defaultdict(list)
    for idx, rxn in enumerate(all_reactions):
        title = rxn.get('title', '')
        base = extract_base_title(title)
        groups[base].append((idx, rxn))
    
    result_chains = []
    covered_indices = set()
    
    for base_title, members in sorted(groups.items(), key=lambda item: natural_sort_key(item[0])):
        if len(members) <= 1:
            continue
        
        reactions = [m[1] for m in members]
        global_indices = [m[0] for m in members]
        
        orig_titles = set(m[1].get('title', '') for m in members)
        
        if len(orig_titles) == 1:
            # Case A: 同一原始 title 内的多步反应
            orig_title = list(orig_titles)[0]
            sorted_members = sorted(members, key=lambda x: natural_sort_key(x[1].get('step_id', '')))
            
            rxn_list = [m[1] for m in sorted_members]
            idx_list = [m[0] for m in sorted_members]
            
            edges, edge_info = build_dependency_graph(rxn_list)
            
            uf_parent = list(range(len(rxn_list)))
            
            def uf_find(x):
                while uf_parent[x] != x:
                    uf_parent[x] = uf_parent[uf_parent[x]]
                    x = uf_parent[x]
                return x
            
            def uf_union(x, y):
                px, py = uf_find(x), uf_find(y)
                if px != py:
                    uf_parent[px] = py
            
            for i, targets in edges.items():
                for j in targets:
                    uf_union(i, j)
            
            letter_suffix_pat = re.compile(r'^(\d+)-([A-Za-z]+)$')
            ab_groups = defaultdict(list)
            
            for local_idx, rxn in enumerate(rxn_list):
                sid = rxn.get('step_id', '')
                m = letter_suffix_pat.match(sid)
                if m:
                    ab_groups[m.group(1)].append(local_idx)
            
            for main_num, indices in ab_groups.items():
                for i in range(1, len(indices)):
                    uf_union(indices[0], indices[i])
            
            components = defaultdict(list)
            for i in range(len(rxn_list)):
                components[uf_find(i)].append(i)
            
            for comp_root, comp_members in components.items():
                if len(comp_members) < 2:
                    continue
                
                comp_sorted = topo_sort_component(
                    comp_members, edges,
                    sort_key_func=lambda i: natural_sort_key(rxn_list[i].get('step_id', ''))
                )
                
                subchains = split_topo_into_subchains(comp_sorted, edge_info)
                
                for sub_nodes, sub_prev_info in subchains:
                    if len(sub_nodes) < 2:
                        continue
                    
                    dag_step_ids = assign_dag_step_ids(sub_nodes, edges, edge_info, rxn_list)
                    
                    chain_data = {
                        'base_title': base_title,
                        'original_title': orig_title,
                        'is_same_title_multistep': True,
                        'chain_id': len(result_chains) + 1,
                        'num_steps': len(sub_nodes),
                        'steps': []
                    }
                    
                    for pos, local_idx in enumerate(sub_nodes):
                        global_idx = idx_list[local_idx]
                        chain_data['steps'].append({
                            'global_idx': global_idx,
                            'local_idx': local_idx,
                            'dag_step_id': dag_step_ids.get(local_idx, str(pos + 1)),
                            'prev_match_info': sub_prev_info.get(local_idx),
                        })
                        covered_indices.add(global_idx)
                    
                    chain_data['steps'].sort(key=lambda s: natural_sort_key(s.get('dag_step_id', '')))
                    result_chains.append(chain_data)
        else:
            # Case B: 跨 title 的链发现
            edges, edge_info = build_dependency_graph(reactions)
            chains = find_chains(reactions, edges)
            
            for chain_idx, chain in enumerate(chains):
                dag_step_ids = assign_dag_step_ids(chain, edges, edge_info, reactions)
                
                chain_data = {
                    'base_title': base_title,
                    'chain_id': len(result_chains) + 1,
                    'num_steps': len(chain),
                    'steps': []
                }
                
                for pos, rxn_idx in enumerate(chain):
                    chain_data['steps'].append({
                        'global_idx': global_indices[rxn_idx],
                        'local_idx': rxn_idx,
                        'dag_step_id': dag_step_ids.get(rxn_idx, str(pos + 1)),
                        'prev_match_info': edge_info.get((chain[pos - 1], rxn_idx)) if pos > 0 else None,
                    })
                    covered_indices.add(global_indices[rxn_idx])
                
                chain_data['steps'].sort(key=lambda s: natural_sort_key(s.get('dag_step_id', '')))
                result_chains.append(chain_data)
            
            # Phase 2: 未覆盖的同 title 多步反应
            # 构建 global_idx → chain index 的反查表，用于将遗漏节点追加到已有链
            gidx_to_chain_idx = {}
            for ci, ch in enumerate(result_chains):
                for s in ch['steps']:
                    gidx_to_chain_idx[s['global_idx']] = ci
            
            sub_by_title = defaultdict(list)
            for local_idx, (global_idx, rxn) in enumerate(members):
                orig_t = rxn.get('title', '')
                sub_by_title[orig_t].append((global_idx, rxn))
            
            for orig_title, sub_members in sorted(sub_by_title.items(), key=lambda item: natural_sort_key(item[0])):
                if len(sub_members) <= 1:
                    continue
                
                uncovered = [m for m in sub_members if m[0] not in covered_indices]
                if not uncovered:
                    continue
                
                sub_rxn_list = [m[1] for m in sub_members]
                sub_idx_list = [m[0] for m in sub_members]
                
                sub_edges, sub_edge_info = build_dependency_graph(sub_rxn_list)
                
                uf2_parent = list(range(len(sub_rxn_list)))
                
                def uf2_find(x):
                    while uf2_parent[x] != x:
                        uf2_parent[x] = uf2_parent[uf2_parent[x]]
                        x = uf2_parent[x]
                    return x
                
                def uf2_union(x, y):
                    px, py = uf2_find(x), uf2_find(y)
                    if px != py:
                        uf2_parent[px] = py
                
                for i, targets in sub_edges.items():
                    for j in targets:
                        uf2_union(i, j)
                
                sub_ab_groups = defaultdict(list)
                for li, rxn in enumerate(sub_rxn_list):
                    sid = rxn.get('step_id', '')
                    m = re.match(r'^(\d+)-([A-Za-z]+)$', sid)
                    if m:
                        sub_ab_groups[m.group(1)].append(li)
                
                for mn, indices in sub_ab_groups.items():
                    for i in range(1, len(indices)):
                        uf2_union(indices[0], indices[i])
                
                sub_comps = defaultdict(list)
                for i in range(len(sub_rxn_list)):
                    sub_comps[uf2_find(i)].append(i)
                
                for comp_root, comp_members in sub_comps.items():
                    if len(comp_members) < 2:
                        continue
                    
                    if all(sub_idx_list[li] in covered_indices for li in comp_members):
                        continue
                    
                    # 区分已覆盖和未覆盖的节点
                    covered_in_comp = [li for li in comp_members if sub_idx_list[li] in covered_indices]
                    uncovered_in_comp = [li for li in comp_members if sub_idx_list[li] not in covered_indices]
                    
                    if covered_in_comp and uncovered_in_comp:
                        # 混合情况：部分节点已在 Phase 1 的链中
                        # 逐个将未覆盖节点追加到与其有直接依赖的已覆盖节点所在的链
                        _append_uncovered_to_chains(
                            uncovered_in_comp, covered_in_comp,
                            sub_rxn_list, sub_idx_list, sub_edges, sub_edge_info,
                            result_chains, gidx_to_chain_idx, covered_indices,
                            orig_title
                        )
                        continue
                    
                    # 纯未覆盖的连通分量：创建新链
                    comp_sorted = topo_sort_component(
                        comp_members, sub_edges,
                        sort_key_func=lambda i: natural_sort_key(sub_rxn_list[i].get('step_id', ''))
                    )
                    
                    subchains = split_topo_into_subchains(comp_sorted, sub_edge_info)
                    
                    for sub_nodes, sub_prev_info in subchains:
                        if len(sub_nodes) < 2:
                            continue
                        
                        dag_step_ids = assign_dag_step_ids(sub_nodes, sub_edges, sub_edge_info, sub_rxn_list)
                        
                        chain_data = {
                            'base_title': base_title,
                            'original_title': orig_title,
                            'is_same_title_multistep': True,
                            'chain_id': len(result_chains) + 1,
                            'num_steps': len(sub_nodes),
                            'steps': []
                        }
                        
                        for pos, li in enumerate(sub_nodes):
                            chain_data['steps'].append({
                                'global_idx': sub_idx_list[li],
                                'local_idx': li,
                                'dag_step_id': dag_step_ids.get(li, str(pos + 1)),
                                'prev_match_info': sub_prev_info.get(li),
                            })
                            covered_indices.add(sub_idx_list[li])
                        
                        chain_data['steps'].sort(key=lambda s: natural_sort_key(s.get('dag_step_id', '')))
                        result_chains.append(chain_data)
    
    # ===== 应用结果：修改 all_reactions 中的 step_id 和 title =====
    logger.info(f"发现 {len(result_chains)} 条多步链，涉及 {len(covered_indices)} 个反应")
    
    # 1. 先为每个反应标记 chain_id 和新的 step_id
    for chain in result_chains:
        for step_info in chain['steps']:
            gidx = step_info['global_idx']
            rxn = all_reactions[gidx]
            rxn['original_step_id'] = rxn.get('step_id', '')
            rxn['step_id'] = step_info['dag_step_id']
            rxn['chain_id'] = chain['chain_id']
            rxn['base_title'] = chain['base_title']
            if step_info.get('prev_match_info'):
                rxn['prev_match_info'] = step_info['prev_match_info']
    
    # 2. 构建 overview 并重写 title
    # 收集所有条目
    all_entries = []
    
    for chain in result_chains:
        is_same_title = chain.get('is_same_title_multistep', False)
        if is_same_title:
            raw_key = chain.get('original_title', chain['base_title'])
        else:
            raw_key = chain['base_title']
        all_entries.append((raw_key, 'chain', chain))
    
    for idx, rxn in enumerate(all_reactions):
        if idx not in covered_indices:
            raw_key = rxn.get('title', '')
            all_entries.append((raw_key, 'single', {'global_idx': idx}))
    
    # 规范化 title key
    base_count = defaultdict(int)
    normalized_entries = []
    
    for raw_key, entry_type, data in all_entries:
        base = extract_base_title(raw_key)
        base_count[base] += 1
        normalized_entries.append((base, raw_key, entry_type, data))
    
    conflicting_bases = {b for b, c in base_count.items() if c > 1}
    
    def _min_source_line(entry_tuple):
        base, raw_key, entry_type, data = entry_tuple
        if entry_type == 'chain':
            lines = []
            for s in data.get('steps', []):
                gidx = s['global_idx']
                sl = all_reactions[gidx].get('source_lines', {})
                if isinstance(sl, dict):
                    ml = sl.get('main_entry', 0)
                    if ml:
                        lines.append(ml)
            return min(lines) if lines else 0
        else:
            gidx = data['global_idx']
            sl = all_reactions[gidx].get('source_lines', {})
            return sl.get('main_entry', 0) if isinstance(sl, dict) else 0
    
    normalized_entries.sort(key=lambda e: (natural_sort_key(e[0]), _min_source_line(e)))
    
    # 分配最终 key 并重写 title
    base_seq = defaultdict(int)
    overview = OrderedDict()
    
    for base, raw_key, entry_type, data in normalized_entries:
        if base in conflicting_bases:
            base_seq[base] += 1
            title_key = f"{base} #{base_seq[base]}"
        else:
            title_key = base
        
        if title_key not in overview:
            overview[title_key] = OrderedDict()
        
        if entry_type == 'chain':
            chain = data
            for step_info in chain['steps']:
                gidx = step_info['global_idx']
                rxn = all_reactions[gidx]
                
                # 🔥 重写 title 为 title_key
                rxn['title'] = title_key
                
                step_id = step_info['dag_step_id']
                
                iupac = rxn.get('iupac_name', '') or ''
                prod_id = rxn.get('id', '') or ''
                name_field = iupac if iupac else prod_id
                
                status = rxn.get('atom_mapping_status', 'unknown')
                status_field = 'success' if status == 'success' else 'failed'
                
                source_lines = rxn.get('source_lines', {})
                main_line = source_lines.get('main_entry', 0) if isinstance(source_lines, dict) else 0
                
                overview[title_key][step_id] = f"{main_line}|{status_field}|{name_field}"
        else:
            gidx = data['global_idx']
            rxn = all_reactions[gidx]
            
            # 🔥 重写 title 为 title_key
            rxn['title'] = title_key
            
            # 🔥 单步反应的 step_id 重置为 '1'
            step_id = '1'
            rxn['step_id'] = step_id
            
            iupac = rxn.get('iupac_name', '') or ''
            prod_id = rxn.get('id', '') or ''
            name_field = iupac if iupac else prod_id
            
            status = rxn.get('atom_mapping_status', 'unknown')
            status_field = 'success' if status == 'success' else 'failed'
            
            source_lines = rxn.get('source_lines', {})
            main_line = source_lines.get('main_entry', 0) if isinstance(source_lines, dict) else 0
            
            overview[title_key][step_id] = f"{main_line}|{status_field}|{name_field}"
    
    # 按 title 自然排序
    sorted_overview = OrderedDict()
    for tk in sorted(overview.keys(), key=natural_sort_key):
        sorted_overview[tk] = overview[tk]
    
    n_multi = sum(1 for c in result_chains)
    n_single = sum(1 for idx in range(len(all_reactions)) if idx not in covered_indices)
    logger.info(f"多步链发现完成: {n_multi} 条多步链, {n_single} 个单步反应")
    logger.info(f"overview 包含 {len(sorted_overview)} 个 title 组")
    
    return all_reactions, result_chains, sorted_overview
