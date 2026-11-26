#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据结构辅助函数
用于处理新的substances结构（idx列表）
"""

from typing import List, Dict, Optional


def get_substances_by_idx(substances: List[Dict], idx_list: List[int]) -> List[Dict]:
    """通过idx列表获取完整的化合物对象
    
    Args:
        substances: substances数组
        idx_list: idx列表
        
    Returns:
        化合物对象列表
    """
    if not substances or not idx_list:
        return []
    
    idx_to_substance = {s.get('idx'): s for s in substances if isinstance(s, dict) and 'idx' in s}
    return [idx_to_substance[idx] for idx in idx_list if idx in idx_to_substance]


def get_substance_by_idx(substances: List[Dict], idx: int) -> Optional[Dict]:
    """通过idx获取单个化合物对象
    
    Args:
        substances: substances数组
        idx: 目标idx
        
    Returns:
        化合物对象，如果未找到返回None
    """
    if not substances:
        return None
    
    for substance in substances:
        if isinstance(substance, dict) and substance.get('idx') == idx:
            return substance
    return None


def get_idx_to_substance_map(substances: List[Dict]) -> Dict[int, Dict]:
    """创建idx到化合物对象的映射
    
    Args:
        substances: substances数组
        
    Returns:
        idx到化合物对象的字典
    """
    return {s.get('idx'): s for s in substances if isinstance(s, dict) and 'idx' in s}


def get_substances_by_role(substances: List[Dict], role: str) -> List[Dict]:
    """根据role字段获取化合物对象列表
    
    Args:
        substances: substances数组
        role: 角色 ('reactant', 'catalyst', 'reagent', 'solvent')
        
    Returns:
        匹配的化合物对象列表
    """
    if not substances:
        return []
    
    return [s for s in substances if isinstance(s, dict) and s.get('role') == role]


def update_role_field_to_idx_list(procedure: Dict, substances: List[Dict]) -> Dict:
    """将角色字段从对象列表转换为idx列表（向后兼容）
    
    Args:
        procedure: procedure字典
        substances: substances数组
        
    Returns:
        更新后的procedure字典
    """
    if not isinstance(procedure, dict):
        return procedure
    
    # 创建SMILES到idx的映射
    smiles_to_idx = {}
    for substance in substances:
        if isinstance(substance, dict):
            smiles = substance.get('smiles_std', '').strip()
            idx = substance.get('idx')
            if smiles and idx is not None:
                smiles_to_idx[smiles] = idx
    
    # 转换各个角色字段
    for role_field in ['reactants', 'catalyst', 'reagents', 'solvent']:
        role_data = procedure.get(role_field, [])
        if not role_data:
            continue
        
        # 检查是否已经是idx列表
        if role_data and isinstance(role_data[0], int):
            continue  # 已经是idx列表，跳过
        
        # 转换为idx列表
        idx_list = []
        for item in role_data:
            if isinstance(item, dict):
                # 先尝试直接获取idx
                idx = item.get('idx')
                if idx is not None:
                    idx_list.append(idx)
                else:
                    # 尝试通过SMILES查找
                    smiles = item.get('smiles_std', '').strip()
                    if smiles and smiles in smiles_to_idx:
                        idx_list.append(smiles_to_idx[smiles])
        
        procedure[role_field] = idx_list
    
    return procedure


def legacy_get_chemicals_from_role(procedure: Dict, role_field: str, substances: List[Dict] = None) -> List[Dict]:
    """兼容性函数：获取角色字段的化合物对象列表
    
    优先使用idx列表+substances，如果不存在则回退到旧格式
    
    Args:
        procedure: procedure字典
        role_field: 角色字段名 ('reactants', 'catalyst', 'reagents', 'solvent')
        substances: substances数组（可选，如果提供则使用新格式）
        
    Returns:
        化合物对象列表
    """
    role_data = procedure.get(role_field, [])
    if not role_data:
        return []
    
    # 检查格式
    if isinstance(role_data[0], int):
        # 新格式：idx列表
        if substances is None:
            # 尝试从procedure中获取substances
            substances = procedure.get('substances', [])
        return get_substances_by_idx(substances, role_data)
    else:
        # 旧格式：对象列表
        return role_data
