#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import gc
import json
import re
import copy
import time
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Set, Optional, Any
from datetime import datetime
from collections import Counter
from itertools import combinations, product

import torch
from rxnmapper import BatchedMapper
from importlib.metadata import version
from ...utils.artifact_cache import cache, current_runtime, failure, write_json
from rdkit import Chem
from ...utils.common import setup_logger, ensure_dir
from ...utils.structure_helpers import (
    get_substances_by_idx,
    get_idx_to_substance_map,
    get_substances_by_role
)
from ..procedure_utils import (
    remove_substance_by_idx,
    compact_reindex_procedure,
    sync_substance_roles_from_idx_lists,
)


def _smiles_pair_equal(a: str, b: str) -> bool:
    a = (a or "").strip()
    b = (b or "").strip()
    if not a or not b:
        return False
    if a == b:
        return True
    ca = Chem.MolToSmiles(Chem.MolFromSmiles(a)) if Chem.MolFromSmiles(a) else None
    cb = Chem.MolToSmiles(Chem.MolFromSmiles(b)) if Chem.MolFromSmiles(b) else None
    return bool(ca and cb and ca == cb)


def check_substance_same_as_main_molecule(
    entry: Dict, procedure: Dict
) -> Tuple[bool, str, int]:
    """Check if any substance in procedure duplicates the main target molecule.

    Returns (ok, reason, dup_idx).  ok=True means no duplicate found.
    When ok=False, dup_idx is the idx of the offending substance.
    """
    if not isinstance(entry, dict) or not isinstance(procedure, dict):
        return True, "", -1
    products = procedure.get("products") or []
    if not products or not isinstance(products[0], dict):
        return True, "", -1
    substances = procedure.get("substances") or []
    if not isinstance(substances, list):
        return True, "", -1

    prod = products[0]
    main_id = (entry.get("id") or "").strip().lower()
    main_iupac = (entry.get("iupac_name") or "").strip().lower()
    main_smi_std = (entry.get("smiles_from_txt_std") or "").strip()
    main_smi_raw = (entry.get("smiles_from_txt") or "").strip()

    prod_name = (prod.get("chemical_name") or "").strip().lower()
    prod_content = (prod.get("content") or "").strip().lower()
    prod_std = (prod.get("smiles_std") or "").strip()
    prod_raw = (prod.get("smiles") or "").strip()

    def _norm(s: str) -> str:
        return " ".join((s or "").lower().split())

    generic = frozenset({"target compound", "target", ""})

    for chem in substances:
        if not isinstance(chem, dict):
            continue
        idx = chem.get("idx", -1)
        c = (chem.get("content") or "").strip().lower()
        n = (chem.get("chemical_name") or "").strip().lower()
        c_norm, n_norm = _norm(c), _norm(n)
        r_std = (chem.get("smiles_std") or "").strip()
        r_smi = (chem.get("smiles") or "").strip()

        mi = _norm(main_iupac)
        pn = _norm(prod_name) if prod_name and prod_name not in generic else ""
        prod_content_ok = bool(prod_content) and prod_content not in generic
        pcn = _norm(prod_content) if prod_content_ok else ""

        same = (
            (r_std and prod_std and _smiles_pair_equal(r_std, prod_std))
            or (r_std and main_smi_std and _smiles_pair_equal(r_std, main_smi_std))
            or (
                (not r_std) and r_smi and prod_raw and (not prod_std)
                and _smiles_pair_equal(r_smi, prod_raw)
            )
            or (
                (not r_std) and r_smi and main_smi_raw and (not main_smi_std)
                and _smiles_pair_equal(r_smi, main_smi_raw)
            )
            or (bool(main_id) and (c == main_id or n == main_id))
            or (bool(main_iupac) and bool(mi) and (c_norm == mi or n_norm == mi))
            or (bool(pn) and (c_norm == pn or n_norm == pn))
            or (
                prod_content_ok
                and (
                    (bool(pcn) and (c_norm == pcn or n_norm == pcn))
                    or c == prod_content
                    or n == prod_content
                )
            )
        )
        if same:
            return False, f"substance same as main target molecule (idx={idx})", idx

    return True, "", -1


def clear_gpu_memory():
    """清理 GPU 显存"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        gc.collect()


class AtomMappingProcessor:
    """原子映射处理器 - Pipeline Stage5（专利项目简化版本）
    
    使用 RXNMapper（一种先进的原子映射算法）对每条反应进行验证：
    
    核心功能：
    1. 原子映射验证：
       - 使用 RXNMapper 进行原子映射
       - 计算产物中的原子是否全部来自反应物（missing_atoms = 0）
       - 只有当 confidence > 0 且 missing_atoms == 0 时才认为映射成功
    
    2. 正确区分反应物与试剂：
       - 反应物（reactants）：参与原子映射的分子（有原子映射编号）
       - 试剂（reagents）：不参与原子映射的分子（无原子映射编号或被移除）
       - 通过 adjust_chemical_roles() 方法根据原子映射结果自动重新分类
    
    3. 化学合理性验证：
       - 检查原子守恒（产物原子数不能超过反应物）
       - 移除未参与映射的分子
       - 清理无效的原子映射标记
    
    专利项目简化：
    - 移除了多步反应依赖关系提取（专利数据已自带）
    - 移除了依赖关系图可视化
    - 专注于原子映射验证功能
    
    输出：
    - xxx_full.json：包含所有分子及其原子映射状态
    """
    
    def __init__(self, batch_size=8, use_cpu=False, confidence_threshold=0.001, extra_search=True):
        self.logger = setup_logger("AtomMappingProcessor")
        self.batch_size = batch_size
        self.use_cpu = use_cpu
        self.confidence_threshold = confidence_threshold
        self.extra_search = extra_search
        self.rxn_mapper = None
        self.mapping_trace = []

    def _cached_mapping(self, reaction):
        key = {"schema": "dev-check-mapper-v1", "reaction": reaction,
               "packages": {p: version(p) for p in ("rxnmapper", "rdkit", "torch", "transformers")}}
        store = cache("atom_mapping")
        result = store.get(key) if store else None
        cached = result is not None
        context = current_runtime()
        if cached and context:
            context.stats["mapping_cache_hits"] += 1
        if result is None:
            if self.rxn_mapper is None:
                self._initialize_mapper()
            try:
                result = next(self.rxn_mapper.map_reactions_with_info([reaction]))
            except Exception as error:
                failure("stage5", "RXNMapper runtime exception: " + str(error))
                raise
            result = dict(result, confidence=float(result.get("confidence", 0)))
            if context:
                context.stats["mapping_requests"] += 1
            if store and result.get("confidence", 0) > 0:
                store.put(key, result)
        self.mapping_trace.append({"reaction": reaction, "cached": cached,
                                   "confidence": result.get("confidence")})
        return result

    def _initialize_mapper(self):
        batch_size = self.batch_size
        use_cpu = self.use_cpu
        confidence_threshold = self.confidence_threshold
        self.logger = setup_logger("AtomMappingProcessor")
        self.use_cpu = use_cpu
        self.confidence_threshold = confidence_threshold  # 🔥 置信度阈值
        
        # Hide devices before any CUDA cleanup can initialize the runtime.
        if use_cpu:
            self.logger.info("强制使用 CPU 进行原子映射")
            os.environ['CUDA_VISIBLE_DEVICES'] = ''
        else:
            clear_gpu_memory()
        
        # 尝试初始化 RXNMapper，如果 GPU OOM 则回退到 CPU
        try:
            self.rxn_mapper = BatchedMapper(batch_size=batch_size)
            self.logger.info(f"RXNMapper 初始化成功，batch_size={batch_size}")
        except RuntimeError as e:
            if "CUDA" in str(e) or "out of memory" in str(e):
                self.logger.warning(f"GPU 显存不足，回退到 CPU 模式: {e}")
                os.environ['CUDA_VISIBLE_DEVICES'] = ''
                # 清理后重试
                clear_gpu_memory()
                self.rxn_mapper = BatchedMapper(batch_size=batch_size)
                self.logger.info(f"RXNMapper 初始化成功（CPU模式），batch_size={batch_size}")
            else:
                raise

    def check_atom_conservation(self, reaction_smiles):
        """检查反应中原子守恒"""
        try:
            reactants, products = reaction_smiles.split('>>')
            reactant_mols = [Chem.MolFromSmiles(smi) for smi in reactants.split('.')]
            product_mols = [Chem.MolFromSmiles(smi) for smi in products.split('.')]
            
            if any(mol is None for mol in reactant_mols + product_mols):
                return False, "无法解析SMILES"
            
            reactant_atoms = Counter()
            for mol in reactant_mols:
                for atom in mol.GetAtoms():
                    reactant_atoms[atom.GetSymbol()] += 1
                    
            product_atoms = Counter()
            for mol in product_mols:
                for atom in mol.GetAtoms():
                    product_atoms[atom.GetSymbol()] += 1
            
            for atom, count in product_atoms.items():
                if atom not in reactant_atoms or count > reactant_atoms[atom]:
                    return False, f"原子守恒失败: {atom}"
            
            return True, "反应有效"
        except:
            return False, "原子守恒检查失败"

    def get_canonical_smiles(self, smiles):
        """将SMILES转换为canonical格式"""
        mol = Chem.MolFromSmiles(smiles)
        return Chem.MolToSmiles(mol, canonical=True) if mol else None

    def canonicalize_reaction_smiles(self, reaction_smiles):
        """将反应SMILES转换为canonical格式"""
        try:
            reactants, products = reaction_smiles.split('>>')
            canonical_reactants = [self.get_canonical_smiles(r) for r in reactants.split('.')]
            canonical_products = [self.get_canonical_smiles(p) for p in products.split('.')]
            
            if any(x is None for x in canonical_reactants + canonical_products):
                return None
                
            canonical_reactants.sort()
            canonical_products.sort()
            return f"{'.'.join(canonical_reactants)}>>{'.'.join(canonical_products)}"
        except:
            return None

    def get_smiles_from_chemicals(self, chemicals: List[Dict]) -> List[str]:
        """从化学物质列表中提取标准化的SMILES"""
        return [item.get('smiles_std', '') for item in chemicals if isinstance(item, dict) and item.get('smiles_std')]
    
    def calculate_missing_atoms(self, mapped_rxn: str) -> int:
        """计算产物中未在反应物中出现的原子数量
        
        Args:
            mapped_rxn: 带原子映射的反应SMILES
            
        Returns:
            missing_atoms: 产物中缺失的原子数量（0表示所有产物原子都在反应物中）
        """
        if not mapped_rxn or '>>' not in mapped_rxn:
            return -1
        
        try:
            reactants, products = mapped_rxn.split('>>')
            
            # 提取反应物中的原子映射编号
            reactant_mappings = set(re.findall(r':(\d+)', reactants))
            
            # 提取产物中的原子映射编号
            product_mappings = set(re.findall(r':(\d+)', products))
            
            # 计算产物中未在反应物中出现的原子数
            missing_atoms = len(product_mappings - reactant_mappings)
            
            return missing_atoms
        except Exception as e:
            self.logger.warning(f"计算missing_atoms时出错: {e}")
            return -1
    
    def cleanup_aam(self, mapped_rxn: str) -> str:
        """清理反应物中未在产物中出现的原子映射标记
        
        Args:
            mapped_rxn: 带原子映射的反应SMILES
            
        Returns:
            清理后的反应SMILES
        """
        if not mapped_rxn or '>>' not in mapped_rxn:
            return mapped_rxn
        
        try:
            # 移除分组元素
            mapped_rxn = re.sub(r'\|f:\d\.\d\|', '', mapped_rxn)
            
            reactants, products = mapped_rxn.split('>>')
            
            # 查找反应物中的原子映射，如果不在产物中则移除
            for match in re.finditer(r'(?<=[^\*])(:\d+)\]', reactants):
                mapping = match.group()
                if mapping not in products:
                    reactants = reactants.replace(mapping, ']', 1)
            
            return f"{reactants}>>{products}"
        except Exception as e:
            self.logger.warning(f"清理原子映射时出错: {e}")
            return mapped_rxn

    def calculate_stoichiometry_ratios(self, substances: List[Dict], max_ratio: int = 6) -> List[int]:
        """根据equivalence或mmol字段计算化学计量比
        
        Args:
            substances: 所有物质列表（substances数组）
            max_ratio: 最大比例系数，默认6
            
        Returns:
            List[int]: 每个化合物的化学计量比（向上取整后的整数，最大不超过max_ratio）
        """
        if not substances:
            return []
        
        # 提取equivalence和mmol值
        equivalence_values = [chem.get('equivalence', 0) for chem in substances]
        mmol_values = [chem.get('mmol', 0) for chem in substances]
        
        # 统计非0数量
        equivalence_nonzero_count = sum(1 for v in equivalence_values if v != 0)
        mmol_nonzero_count = sum(1 for v in mmol_values if v != 0)
        
        # 选择非0数量更多的字段
        if equivalence_nonzero_count >= mmol_nonzero_count and equivalence_nonzero_count > 0:
            values = equivalence_values
            field_name = "equivalence"
        elif mmol_nonzero_count > 0:
            values = mmol_values
            field_name = "mmol"
        else:
            # 都是0，返回全1
            return [1] * len(substances)
        
        # 获取非0值中的最小值
        nonzero_values = [v for v in values if v != 0]
        if not nonzero_values:
            return [1] * len(substances)
        
        min_value = min(nonzero_values)
        
        # 将0值替换为最小值
        adjusted_values = [v if v != 0 else min_value for v in values]
        
        # 除以最小值
        normalized_values = [v / min_value for v in adjusted_values]
        
        # 向上取整
        ratios = [int(np.ceil(v)) for v in normalized_values]
        
        # 限制最大比例不超过max_ratio
        ratios = [min(r, max_ratio) for r in ratios]
        
        self.logger.debug(f"使用{field_name}字段计算化学计量比: {values} -> {ratios}")
        
        return ratios
    
    def _is_reactant_mapped(self, reactant_smiles: str, mapped_rxn: str) -> bool:
        """判断反应物是否被原子映射
        
        规则：反应物分子中只要有一个原子被映射到就算被映射
        支持处理被RXNMapper分解的盐类反应物（如Br.NCCCBr被分解成Br.和NCCCBr）
        
        Args:
            reactant_smiles: 反应物的SMILES
            mapped_rxn: 带原子映射的反应SMILES
            
        Returns:
            bool: True表示反应物被映射，False表示未被映射
        """
        if not mapped_rxn or '>>' not in mapped_rxn:
            return False
        
        try:
            reactants_part, products_part = mapped_rxn.split('>>')
            
            # 提取产物中的所有原子映射编号
            product_mappings = set(re.findall(r':(\d+)', products_part))
            if not product_mappings:
                return False
            
            # 将反应物SMILES按'.'分割成多个部分（处理盐类，如Br.NCCCBr）
            reactant_parts = reactant_smiles.split('.')
            
            # 将mapped_rxn的反应物部分按'.'分割
            reactant_molecules = reactants_part.split('.')
            
            # 对于反应物的每个部分，检查它是否在mapped_rxn中出现
            # 如果至少有一个部分在mapped_rxn中出现，且该部分的原子映射编号在产物中出现，则认为反应物被映射
            for reactant_part in reactant_parts:
                if not reactant_part.strip():
                    continue
                
                # 解析反应物部分的SMILES
                try:
                    reactant_mol = Chem.MolFromSmiles(reactant_part)
                    if not reactant_mol:
                        continue
                    
                    # 获取反应物部分的canonical SMILES
                    canonical_reactant_part = Chem.MolToSmiles(reactant_mol, canonical=True)
                    
                    # 检查mapped_rxn中的每个反应物分子
                    for reactant_mol_str in reactant_molecules:
                        # 去掉原子映射编号，获取canonical SMILES
                        reactant_mol_str_no_mapping = re.sub(r':\d+', '', reactant_mol_str)
                        
                        try:
                            mol_no_mapping = Chem.MolFromSmiles(reactant_mol_str_no_mapping)
                            if mol_no_mapping:
                                canonical_mapped_reactant = Chem.MolToSmiles(mol_no_mapping, canonical=True)
        
                                # 如果SMILES匹配（完全匹配或部分匹配）
                                if canonical_mapped_reactant == canonical_reactant_part:
                                    # 提取该反应物分子的所有原子映射编号
                                    reactant_mappings = set(re.findall(r':(\d+)', reactant_mol_str))
                                    # 如果该反应物的原子映射编号在产物中出现，则认为被映射
                                    if reactant_mappings & product_mappings:
                                        return True
                        except:
                            continue
                except:
                    continue
            
            # 如果上面的方法没有找到匹配，尝试匹配完整的反应物SMILES（向后兼容）
            try:
                reactant_mol = Chem.MolFromSmiles(reactant_smiles)
                if reactant_mol:
                    canonical_reactant = Chem.MolToSmiles(reactant_mol, canonical=True)
                    
                    for reactant_mol_str in reactant_molecules:
                        reactant_mol_str_no_mapping = re.sub(r':\d+', '', reactant_mol_str)
                        try:
                            mol_no_mapping = Chem.MolFromSmiles(reactant_mol_str_no_mapping)
                            if mol_no_mapping:
                                canonical_mapped_reactant = Chem.MolToSmiles(mol_no_mapping, canonical=True)
                                if canonical_mapped_reactant == canonical_reactant:
                                    reactant_mappings = set(re.findall(r':(\d+)', reactant_mol_str))
                                    if reactant_mappings & product_mappings:
                                        return True
                        except:
                            continue
            except:
                pass
            
            return False
            
        except Exception as e:
            self.logger.debug(f"判断反应物是否被映射时出错: {e}")
            return False
    
    def _remove_unmapped_reactants_and_remap(self, chemicals_subset: List[Dict], ratios: List[int], 
                                             products_str: str, config_name: str) -> Dict:
        """去掉未被映射的反应物，重新进行原子映射
        
        Args:
            chemicals_subset: 使用的化合物子集
            ratios: 化学计量比列表
            products_str: 产物SMILES字符串
            config_name: 配置名称
            
        Returns:
            Dict: 映射结果（包含mapped_rxn, confidence, cleaned_rxn, missing_atoms, participating_ids, ratios, config）
        """
        # 先进行一次映射
        result = self._try_mapping_internal(ratios, config_name, chemicals_subset, products_str)
        if not result or result['missing_atoms'] != 0:
            return result
        
        mapped_rxn = result['mapped_rxn']
        
        # 识别未被映射的反应物
        unmapped_indices = []
        for i, chem in enumerate(chemicals_subset):
            if i >= len(ratios) or ratios[i] == 0:
                continue
            
            smiles = chem.get('smiles_std', '')
            if not smiles:
                continue
            
            # 判断该反应物是否被映射
            if not self._is_reactant_mapped(smiles, mapped_rxn):
                unmapped_indices.append(i)
        
        # 如果没有未被映射的反应物，直接返回原结果
        if not unmapped_indices:
            return result
        
        # 去掉未被映射的反应物，重新映射
        self.logger.debug(f"[{config_name}] 发现 {len(unmapped_indices)} 个未被映射的反应物，去掉后重新映射")
        
        # 创建新的chemicals_subset和ratios（去掉未被映射的）
        new_chemicals = [chem for i, chem in enumerate(chemicals_subset) if i not in unmapped_indices]
        new_ratios = [ratios[i] for i in range(len(ratios)) if i not in unmapped_indices]
        
        # 重新映射
        new_config_name = f"{config_name}_filtered"
        filtered_result = self._try_mapping_internal(new_ratios, new_config_name, new_chemicals, products_str)
        
        # 🔴 修复：将返回的ratios映射回原始的chemicals_subset的顺序
        if filtered_result:
            # 创建映射：new_chemicals的索引 -> chemicals_subset的索引
            new_to_original_index = {}
            new_idx = 0
            for orig_idx, chem in enumerate(chemicals_subset):
                if orig_idx not in unmapped_indices:
                    new_to_original_index[new_idx] = orig_idx
                    new_idx += 1
            
            # 将filtered_result中的ratios映射回原始顺序
            filtered_ratios = filtered_result.get('ratios', [])
            original_ratios = [0] * len(chemicals_subset)  # 初始化为全0
            for new_idx, ratio in enumerate(filtered_ratios):
                if new_idx in new_to_original_index:
                    orig_idx = new_to_original_index[new_idx]
                    original_ratios[orig_idx] = ratio
            
            # 更新filtered_result中的ratios
            filtered_result['ratios'] = original_ratios
            
            # 🔴 注意：used_chemicals和used_ratios不需要映射回原始顺序
            # 因为它们已经基于new_chemicals构建，只包含实际参与反应的chemicals（已过滤掉未映射的）
            # 这是正确的，因为后续处理只需要知道哪些chemicals实际参与了反应
            # participating_ids也是基于idx字段的，不需要修改
        
        return filtered_result
    
    def _generate_simplified_mapping(self, substances: List[Dict], products_chemicals: List[Dict], procedure: Dict = None) -> Tuple[str, float]:
        """生成简化版本的反应SMILES（所有反应物比例为1:1:1）
        
        Args:
            substances: 所有物质列表（substances数组）
            products_chemicals: 产物化学物质列表
            procedure: procedure 字典（用于获取 reactants 的 idx）
            
        Returns:
            Tuple[str, float]: (简化版反应SMILES, 置信度)，失败时返回 ('', 0.0)
        """
        try:
            # 获取产物的SMILES
            products_smiles = self.get_smiles_from_chemicals(products_chemicals)
            products_str = '.'.join(filter(None, products_smiles))
            
            if not products_str:
                return '', 0.0
            
            # 从procedure中获取reactants的idx列表
            if not procedure or not isinstance(procedure, dict):
                return '', 0.0
            
            reactants_idx_list = procedure.get('reactants', [])
            if not reactants_idx_list:
                return '', 0.0
            
            # 通过idx列表获取reactants对象
            reactants = get_substances_by_idx(substances, reactants_idx_list)
            if not reactants:
                return '', 0.0
            
            # 提取reactants的SMILES
            reactants_smiles = self.get_smiles_from_chemicals(reactants)
            if not reactants_smiles:
                return '', 0.0
            
            # 构建反应SMILES（所有反应物比例为1）
            reactants_str = '.'.join(filter(None, reactants_smiles))
            if not reactants_str:
                return '', 0.0
            
            reaction_smiles = f"{reactants_str}>>{products_str}"
            
            # 标准化反应SMILES
            canonical_rxn = self.canonicalize_reaction_smiles(reaction_smiles)
            if not canonical_rxn:
                return '', 0.0
            
            # 🔥 简化版本跳过原子守恒检查，直接让RXNMapper尝试映射
            # 原因：1:1:1比例可能不满足原子守恒，但RXNMapper仍可能给出有用的映射结果
            
            # 使用RXNMapper进行原子映射（带重试机制）
            result = None
            max_retries = 3
            last_error = None
            for attempt in range(max_retries):
                try:
                    result = self._cached_mapping(canonical_rxn)
                    if result.get('confidence', 0) > 0:
                        break
                    if attempt < max_retries - 1:
                        self.logger.debug(f"[simplified] RXNMapper confidence=0，重试 {attempt + 2}/{max_retries}")
                    time.sleep(0.5)
                except Exception as e:
                    last_error = e
                    if attempt < max_retries - 1:
                        self.logger.debug(f"[simplified] RXNMapper 调用失败，重试 {attempt + 2}/{max_retries}: {e}")
                        time.sleep(1.0)
                    else:
                        raise
            
            if result is None:
                if last_error:
                    raise last_error
                return '', 0.0
            
            mapped_rxn = result['mapped_rxn']
            confidence = result['confidence']
            cleaned_rxn = self.cleanup_aam(mapped_rxn)
            
            return cleaned_rxn, confidence
            
        except Exception as e:
            self.logger.debug(f"[simplified] 简化版原子映射失败: {e}")
            return '', 0.0
    
    def _try_mapping_internal(self, ratios: List[int], config_name: str, chemicals_subset: List[Dict], 
                              products_str: str, max_retries: int = 3) -> Dict:
        """内部映射函数（简化版try_mapping）
            
            Args:
                ratios: 化学计量比列表
                config_name: 配置名称
            chemicals_subset: 使用的化合物子集
            products_str: 产物SMILES字符串
                max_retries: 最大重试次数
        
        Returns:
            Dict: 映射结果，如果失败返回None
        """
        try:
            # 构建smiles_list和index_mapping
            smiles_list_for_build = []
            index_mapping = []
            
            for i, chem in enumerate(chemicals_subset):
                smiles = chem.get('smiles_std', '')
                if smiles:
                    smiles_list_for_build.append(smiles)
                    index_mapping.append(i)
            
            # 确保ratios长度与chemicals_subset长度一致
            if len(ratios) < len(chemicals_subset):
                ratios = ratios + [0] * (len(chemicals_subset) - len(ratios))
            elif len(ratios) > len(chemicals_subset):
                ratios = ratios[:len(chemicals_subset)]
            
            # 提取对应非空SMILES的ratios
            ratios_for_build = [ratios[i] for i in index_mapping] if index_mapping else []
            
            # 确保ratios_for_build长度与smiles_list_for_build长度一致
            if len(ratios_for_build) != len(smiles_list_for_build):
                if len(ratios_for_build) > len(smiles_list_for_build):
                    ratios_for_build = ratios_for_build[:len(smiles_list_for_build)]
                else:
                    ratios_for_build = ratios_for_build + [0] * (len(smiles_list_for_build) - len(ratios_for_build))
            
            # 构建反应物字符串
            reactants_list = []
            for i, smiles in enumerate(smiles_list_for_build):
                ratio = ratios_for_build[i] if i < len(ratios_for_build) else 1
                reactants_list.extend([smiles] * ratio)
            reactants_str = '.'.join(reactants_list)
            
            if not reactants_str:
                return None
            
            # 构建反应SMILES
            reaction_smiles = f"{reactants_str}>>{products_str}"
            
            # 标准化反应SMILES
            canonical_rxn = self.canonicalize_reaction_smiles(reaction_smiles)
            if not canonical_rxn:
                return None
            
            # 检查原子守恒
            is_valid, msg = self.check_atom_conservation(canonical_rxn)
            if not is_valid:
                self.logger.debug(f"[{config_name}] 原子守恒检查失败: {msg}")
                return None
            
            # 使用RXNMapper进行原子映射（带重试机制）
            result = None
            last_error = None
            for attempt in range(max_retries):
                try:
                    result = self._cached_mapping(canonical_rxn)
                    if result.get('confidence', 0) > 0:
                        break
                    if attempt < max_retries - 1:
                        self.logger.debug(f"[{config_name}] RXNMapper confidence=0，重试 {attempt + 2}/{max_retries}")
                        time.sleep(0.5)
                except Exception as e:
                    last_error = e
                    if attempt < max_retries - 1:
                        self.logger.debug(f"[{config_name}] RXNMapper 调用失败，重试 {attempt + 2}/{max_retries}: {e}")
                        time.sleep(1.0)
                    else:
                        raise
            
            if result is None:
                if last_error:
                    raise last_error
                return None
            
            mapped_rxn = result['mapped_rxn']
            confidence = result['confidence']
            missing_atoms = self.calculate_missing_atoms(mapped_rxn)
            cleaned_rxn = self.cleanup_aam(mapped_rxn)
            
            # 构建participating_ids和使用的chemicals信息
            participating_ids = []
            used_chemicals = []  # 记录使用的chemicals（按顺序，只包含ratio>0的）
            used_ratios = []  # 对应的ratios
            for i, ratio in enumerate(ratios_for_build):
                if ratio > 0 and i < len(index_mapping):
                    original_index = index_mapping[i]
                    if original_index < len(chemicals_subset):
                        chem = chemicals_subset[original_index]
                        chem_idx = chem.get('idx', -1)
                        if chem_idx != -1:
                            participating_ids.append(chem_idx)
                            # 记录使用的chemical和ratio
                            used_chemicals.append(chem.copy())  # 复制以避免修改原始数据
                            used_ratios.append(ratio)
            
            return {
                'config': config_name,
                'ratios': ratios_for_build.copy(),
                'mapped_rxn': mapped_rxn,
                'confidence': confidence,
                'cleaned_rxn': cleaned_rxn,
                'missing_atoms': missing_atoms,
                'participating_ids': participating_ids,
                'used_chemicals': used_chemicals,  # 🔴 新增：使用的chemicals列表
                'used_ratios': used_ratios  # 🔴 新增：对应的ratios
            }
            
        except Exception as e:
            self.logger.debug(f"[{config_name}] 原子映射失败: {e}")
            return None
        
    def map_reaction_simple(self, substances: List[Dict], products_chemicals: List[Dict], procedure: Dict = None) -> Tuple[str, float, str, int, List[int], List[int], str, List[Dict], List[int]]:
        """原子映射：新的组合策略
        
        阶段1：仅反应物（Reactants）
        - 步骤1.1：1:1:1尝试，去掉未被映射的反应物后重新映射 → conf1
        - 如果conf1 > 0.7，直接返回
        - 步骤1.2：如果1:1:1不满足原子守恒，对比例≥2的反应物尝试比例=2 → conf2
        - 如果conf2 > 0.8，直接返回
        - score计算：conf1存在则score=conf1+0.2，否则conf2存在则score=conf2，否则score=0
        
        阶段2：加入reagents
        - 0/1组合（跳过阶段1已尝试的）
        - score = conf - 0.05 * reagent_count
        - 如果有score > 0.7的，选取score最大的返回
        
        阶段3：加入catalyst
        - 0/1组合（至少1个catalyst，跳过阶段1和2已尝试的）
        - score = conf - 0.05 * reagent_count - 0.1 * catalyst_count
        - 返回score最大的
        
        Args:
            substances: 所有物质列表（substances数组）
            products_chemicals: 产物化学物质列表
            procedure: procedure 字典（用于识别 reactants, reagents, catalyst的idx）
            
        Returns:
            Tuple[str, float, str, int, List[int], List[int], str]: (映射后的反应, 置信度, 清理后的反应, 缺失原子数, 参与反应的分子idx列表, 最优ratios, 配置名称)
        """
        # ========== 初始化 ==========
        # 获取产物的SMILES
        products_smiles = self.get_smiles_from_chemicals(products_chemicals)
        products_str = '.'.join(filter(None, products_smiles))
        
        if not products_str:
            return '', 0.0, '', -1, [], [], '', [], []
        
        # 创建idx到substance的映射
        idx_to_substance = get_idx_to_substance_map(substances)
        
        # 识别reactants, reagents, catalyst, solvent
        reactants_only_chemicals = []
        reagents_chemicals = []
        catalyst_chemicals = []
        solvent_chemicals = []
        
        if procedure and isinstance(procedure, dict):
            # 获取reactants的idx列表，并转换为完整对象
            reactants_idx_list = procedure.get('reactants', [])
            if reactants_idx_list:
                reactants_only_chemicals = get_substances_by_idx(substances, reactants_idx_list)
            
            # 获取reagents的idx列表，并转换为完整对象
            reagents_idx_list = procedure.get('reagents', [])
            if reagents_idx_list:
                reagents_chemicals = get_substances_by_idx(substances, reagents_idx_list)
            
            # 获取catalyst的idx列表，并转换为完整对象
            catalyst_idx_list = procedure.get('catalyst', [])
            if catalyst_idx_list:
                catalyst_chemicals = get_substances_by_idx(substances, catalyst_idx_list)
            
            # 获取solvent的idx列表，并转换为完整对象
            solvent_idx_list = procedure.get('solvent', [])
            if solvent_idx_list:
                solvent_chemicals = get_substances_by_idx(substances, solvent_idx_list)
        
        if not self.extra_search and not reactants_only_chemicals:
            return '', 0.0, '', -1, [], [], 'stage1_1:1:1', [], []

        # 记录已尝试的组合（用于跳过）
        tried_combinations = set()  # 存储tuple(ratios)作为key
        
        # ========== 阶段1：仅反应物（Reactants） ==========
        conf1 = None
        conf2 = None
        stage1_score = -float('inf')  # 初始化为负无穷，用于排序
        stage1_best_result = None
        
        if reactants_only_chemicals and len(reactants_only_chemicals) > 0:
            self.logger.info(f"========== 阶段1：仅反应物尝试（{len(reactants_only_chemicals)} 个化合物）==========")
            
            # 步骤1.1：1:1:1尝试
            ratios_1_1_1 = [1] * len(reactants_only_chemicals)
            combo_key = tuple(ratios_1_1_1)
            tried_combinations.add(combo_key)
            
            result = self._remove_unmapped_reactants_and_remap(
                reactants_only_chemicals, ratios_1_1_1, products_str, "stage1_1:1:1"
            )
            
            if not self.extra_search:
                if result:
                    return (result['mapped_rxn'], result['confidence'], result['cleaned_rxn'],
                            result['missing_atoms'], result['participating_ids'], result['ratios'],
                            result['config'], result.get('used_chemicals', []), result.get('used_ratios', []))
                return '', 0.0, '', -1, [], [], 'stage1_1:1:1', [], []
            if result and result['missing_atoms'] == 0:
                conf1 = result['confidence']
                stage1_best_result = result
                if conf1 > 0.7:
                    self.logger.info(f"阶段1步骤1.1找到高置信度结果 (conf1={conf1:.4f} > 0.7)，直接返回")
                    return result['mapped_rxn'], result['confidence'], result['cleaned_rxn'], result['missing_atoms'], result['participating_ids'], result['ratios'], result['config'], result.get('used_chemicals', []), result.get('used_ratios', [])
            
            # 步骤1.2：如果1:1:1不满足原子守恒（missing_atoms > 0或result为None），对每个反应物分别尝试设置为2
            if not result or (result and result['missing_atoms'] > 0):
                missing_atoms_str = result['missing_atoms'] if result else 'None'
                self.logger.info(f"阶段1步骤1.1不满足原子守恒 (missing_atoms={missing_atoms_str})，尝试步骤1.2：对每个反应物分别尝试设置为2")
                
                # 对每个反应物分别尝试设置为2（其他为1），完全不看计量
                best_conf2 = 0.0
                best_result2 = None
                
                for i in range(len(reactants_only_chemicals)):
                    # 创建新的ratios：该位置为2，其他为1
                    new_ratios = [1] * len(reactants_only_chemicals)
                    new_ratios[i] = 2
                    
                    combo_key = tuple(new_ratios)
                    if combo_key in tried_combinations:
                        continue
                    tried_combinations.add(combo_key)
                    
                    result2 = self._remove_unmapped_reactants_and_remap(
                        reactants_only_chemicals, new_ratios, products_str, f"stage1_ratio2_pos{i}"
                    )
                    
                    if result2 and result2['missing_atoms'] == 0:
                        if result2['confidence'] > best_conf2:
                            best_conf2 = result2['confidence']
                            best_result2 = result2
                        
                        if best_conf2 > 0.8:
                            self.logger.info(f"阶段1步骤1.2找到高置信度结果 (conf2={best_conf2:.4f} > 0.8)，直接返回")
                            return best_result2['mapped_rxn'], best_result2['confidence'], best_result2['cleaned_rxn'], best_result2['missing_atoms'], best_result2['participating_ids'], best_result2['ratios'], best_result2['config'], best_result2.get('used_chemicals', []), best_result2.get('used_ratios', [])
                
                if best_result2:
                    conf2 = best_conf2
                    stage1_best_result = best_result2
            
            # 计算阶段1的score
            if conf1 is not None:
                stage1_score = conf1 + 0.2
                # stage1_best_result已经在步骤1.1中设置
            elif conf2 is not None:
                stage1_score = conf2
                # stage1_best_result已经在步骤1.2中设置
            else:
                stage1_score = -float('inf')
                
        # ========== 阶段2：加入reagents ==========
        stage2_best_result = None
        stage2_best_score = -float('inf')
        
        # 构建reactants+reagents集合
        all_chemicals_stage2 = reactants_only_chemicals + reagents_chemicals
        
        if reagents_chemicals and len(all_chemicals_stage2) > 0:
            self.logger.info(f"========== 阶段2：加入reagents尝试（{len(all_chemicals_stage2)} 个化合物，其中{len(reagents_chemicals)}个reagents）==========")
            
            # 0/1组合（每个化合物最多出现1次）
            num_chemicals = len(all_chemicals_stage2)
            max_combo_size = min(num_chemicals, 8)  # 限制最多8个化合物，避免组合爆炸
            
            if num_chemicals <= max_combo_size:
                total_combos = 2 ** num_chemicals - 1
                self.logger.info(f"阶段2：开始尝试0/1组合（{num_chemicals}个化合物，共{total_combos}种组合）")
                
                combo_count = 0
                num_reactants = len(reactants_only_chemicals)
                for combo_tuple in product([0, 1], repeat=num_chemicals):
                    combo_ratios = list(combo_tuple)
                    if sum(combo_ratios) == 0:  # 排除全0
                        continue
                    
                    # 检查是否只包含reactants（没有reagents）
                    # 如果前num_reactants个位置之后的所有位置都是0，说明没有reagents参与
                    has_reagents = sum(combo_ratios[num_reactants:]) > 0
                    
                    if not has_reagents:
                        # 只包含reactants，检查是否在阶段1尝试过
                        reactants_only_ratios = combo_ratios[:num_reactants]
                        combo_key = tuple(reactants_only_ratios)
                        if combo_key in tried_combinations:
                            continue  # 阶段1已尝试过，跳过
                    
                    # 记录这个组合（使用完整的ratios）
                    combo_key_full = tuple(combo_ratios)
                    tried_combinations.add(combo_key_full)
                    combo_count += 1
                    
                    # 尝试映射
                    result = self._try_mapping_internal(combo_ratios, f"stage2_combo_{combo_count}", all_chemicals_stage2, products_str)
                    
                    if result and result['missing_atoms'] == 0:
                        conf = result['confidence']
                        
                        # 计算reagent数量（在all_chemicals_stage2中，前len(reactants_only_chemicals)个是reactants，后面的是reagents）
                        reagent_count = sum(1 for i in range(len(reactants_only_chemicals), num_chemicals) if i < len(combo_ratios) and combo_ratios[i] > 0)
                        
                        # score = conf - 0.05 * reagent_count
                        score = conf - 0.05 * reagent_count
                        
                        if score > stage2_best_score:
                            stage2_best_score = score
                            stage2_best_result = result
                        
                        if combo_count <= 10 or combo_count % 50 == 0:
                            self.logger.debug(f"阶段2组合 {combo_ratios}: conf={conf:.4f}, reagent_count={reagent_count}, score={score:.4f}")
                
                self.logger.info(f"阶段2：共尝试{combo_count}种组合，找到{len([r for r in [stage2_best_result] if r])}个有效结果")
                
                # 决策：如果有score > 0.7的，选取score最大的返回
                if stage2_best_result and stage2_best_score > 0.7:
                    self.logger.info(f"阶段2找到score > 0.7的结果 (score={stage2_best_score:.4f})，直接返回")
                    return stage2_best_result['mapped_rxn'], stage2_best_result['confidence'], stage2_best_result['cleaned_rxn'], stage2_best_result['missing_atoms'], stage2_best_result['participating_ids'], stage2_best_result['ratios'], stage2_best_result['config'], stage2_best_result.get('used_chemicals', []), stage2_best_result.get('used_ratios', [])
            else:
                self.logger.warning(f"阶段2：化合物数量({num_chemicals})过多，跳过0/1组合策略（限制≤{max_combo_size}）")
        
        # ========== 阶段2.5：加入solvent ==========
        stage2_5_best_result = None
        stage2_5_best_score = -float('inf')
        
        # 构建reactants+reagents+solvent集合
        all_chemicals_stage2_5 = reactants_only_chemicals + reagents_chemicals + solvent_chemicals
        
        if solvent_chemicals and len(all_chemicals_stage2_5) > len(all_chemicals_stage2):
            self.logger.info(f"========== 阶段2.5：加入solvent尝试（{len(all_chemicals_stage2_5)} 个化合物，其中{len(solvent_chemicals)}个solvent）==========")
            
            # 0/1组合（每个化合物最多出现1次）
            num_chemicals = len(all_chemicals_stage2_5)
            max_combo_size = min(num_chemicals, 8)  # 限制最多8个化合物，避免组合爆炸
            
            if num_chemicals <= max_combo_size:
                total_combos = 2 ** num_chemicals - 1
                self.logger.info(f"阶段2.5：开始尝试0/1组合（{num_chemicals}个化合物，共{total_combos}种组合）")
                
                combo_count = 0
                num_reactants = len(reactants_only_chemicals)
                num_reactants_reagents = len(all_chemicals_stage2)
                for combo_tuple in product([0, 1], repeat=num_chemicals):
                    combo_ratios = list(combo_tuple)
                    if sum(combo_ratios) == 0:  # 排除全0
                        continue
                    
                    # 检查是否只包含reactants（没有reagents和solvent）
                    # 如果前num_reactants个位置之后的所有位置都是0，说明没有reagents和solvent参与
                    has_reagents_or_solvent = sum(combo_ratios[num_reactants:]) > 0
                    
                    if not has_reagents_or_solvent:
                        # 只包含reactants，检查是否在阶段1尝试过
                        reactants_only_ratios = combo_ratios[:num_reactants]
                        combo_key = tuple(reactants_only_ratios)
                        if combo_key in tried_combinations:
                            continue  # 阶段1已尝试过，跳过
                    
                    # 检查是否只包含reactants+reagents（没有solvent）
                    # 如果前num_reactants_reagents个位置之后的所有位置都是0，说明没有solvent参与
                    has_solvent = sum(combo_ratios[num_reactants_reagents:]) > 0
                    
                    if not has_solvent:
                        # 只包含reactants+reagents，检查是否在阶段2尝试过
                        reactants_reagents_only_ratios = combo_ratios[:num_reactants_reagents]
                        combo_key = tuple(reactants_reagents_only_ratios)
                        if combo_key in tried_combinations:
                            continue  # 阶段2已尝试过，跳过
                    
                    # 记录这个组合（使用完整的ratios）
                    combo_key_full = tuple(combo_ratios)
                    tried_combinations.add(combo_key_full)
                    combo_count += 1
                    
                    # 尝试映射
                    result = self._try_mapping_internal(combo_ratios, f"stage2_5_combo_{combo_count}", all_chemicals_stage2_5, products_str)
                    
                    if result and result['missing_atoms'] == 0:
                        conf = result['confidence']
                        
                        # 计算reagent和solvent数量
                        reagent_count = sum(1 for i in range(len(reactants_only_chemicals), num_reactants_reagents) if i < len(combo_ratios) and combo_ratios[i] > 0)
                        solvent_count = sum(1 for i in range(num_reactants_reagents, num_chemicals) if i < len(combo_ratios) and combo_ratios[i] > 0)
                        
                        # score = conf - 0.05 * reagent_count - 0.05 * solvent_count
                        score = conf - 0.05 * reagent_count - 0.05 * solvent_count
                        
                        if score > stage2_5_best_score:
                            stage2_5_best_score = score
                            stage2_5_best_result = result
                        
                        if combo_count <= 10 or combo_count % 50 == 0:
                            self.logger.debug(f"阶段2.5组合 {combo_ratios}: conf={conf:.4f}, reagent_count={reagent_count}, solvent_count={solvent_count}, score={score:.4f}")
                
                self.logger.info(f"阶段2.5：共尝试{combo_count}种组合，找到{len([r for r in [stage2_5_best_result] if r])}个有效结果")
                
                # 决策：如果有score > 0.7的，选取score最大的返回
                if stage2_5_best_result and stage2_5_best_score > 0.7:
                    self.logger.info(f"阶段2.5找到score > 0.7的结果 (score={stage2_5_best_score:.4f})，直接返回")
                    return stage2_5_best_result['mapped_rxn'], stage2_5_best_result['confidence'], stage2_5_best_result['cleaned_rxn'], stage2_5_best_result['missing_atoms'], stage2_5_best_result['participating_ids'], stage2_5_best_result['ratios'], stage2_5_best_result['config'], stage2_5_best_result.get('used_chemicals', []), stage2_5_best_result.get('used_ratios', [])
            else:
                self.logger.warning(f"阶段2.5：化合物数量({num_chemicals})过多，跳过0/1组合策略（限制≤{max_combo_size}）")
        
        # ========== 阶段3：加入catalyst ==========
        stage3_best_result = None
        stage3_best_score = -float('inf')
        
        # 构建reactants+reagents+solvent+catalyst集合
        all_chemicals_stage3 = reactants_only_chemicals + reagents_chemicals + solvent_chemicals + catalyst_chemicals
        
        # 确定前一个阶段的化合物数量（如果有solvent则用stage2.5，否则用stage2）
        prev_stage_chemicals_count = len(all_chemicals_stage2_5) if solvent_chemicals and len(all_chemicals_stage2_5) > 0 else len(all_chemicals_stage2)
        
        if catalyst_chemicals and len(all_chemicals_stage3) > prev_stage_chemicals_count:
            self.logger.info(f"========== 阶段3：加入catalyst尝试（{len(all_chemicals_stage3)} 个化合物，其中{len(catalyst_chemicals)}个catalyst）==========")
            
            # 0/1组合（至少要有1个catalyst参与）
            num_chemicals = len(all_chemicals_stage3)
            num_reactants_reagents = len(all_chemicals_stage2)
            num_reactants_reagents_solvent = len(all_chemicals_stage2_5) if (solvent_chemicals and len(all_chemicals_stage2_5) > 0) else num_reactants_reagents
            num_catalysts = len(catalyst_chemicals)
            
            max_combo_size = min(num_chemicals, 8)  # 限制最多8个化合物
            
            if num_chemicals <= max_combo_size:
                total_combos = 2 ** num_chemicals - 1
                self.logger.info(f"阶段3：开始尝试0/1组合（{num_chemicals}个化合物，共{total_combos}种组合，至少1个catalyst）")
                
                combo_count = 0
                valid_combo_count = 0
                for combo_tuple in product([0, 1], repeat=num_chemicals):
                    combo_ratios = list(combo_tuple)
                    if sum(combo_ratios) == 0:  # 排除全0
                        continue
                
                    # 检查是否至少有一个catalyst参与
                    catalyst_participating = sum(1 for i in range(num_reactants_reagents_solvent, num_chemicals) if i < len(combo_ratios) and combo_ratios[i] > 0)
                    if catalyst_participating == 0:
                        continue  # 没有catalyst参与，跳过（阶段2和阶段2.5已经遍历过）
                    
                    # 检查是否只包含reactants（没有reagents、solvent和catalyst）
                    num_reactants = len(reactants_only_chemicals)
                    has_reagents_solvent_or_catalyst = sum(combo_ratios[num_reactants:]) > 0
                    if not has_reagents_solvent_or_catalyst:
                        # 只包含reactants，检查是否在阶段1尝试过
                        reactants_only_ratios = combo_ratios[:num_reactants]
                        combo_key = tuple(reactants_only_ratios)
                        if combo_key in tried_combinations:
                            continue  # 阶段1已尝试过，跳过
                    
                    # 检查是否只包含reactants+reagents（没有solvent和catalyst）
                    if num_reactants_reagents < num_chemicals:
                        has_solvent_or_catalyst = sum(combo_ratios[num_reactants_reagents:]) > 0
                        if not has_solvent_or_catalyst:
                            # 只包含reactants+reagents，检查是否在阶段2尝试过
                            reactants_reagents_only_ratios = combo_ratios[:num_reactants_reagents]
                            combo_key = tuple(reactants_reagents_only_ratios)
                            if combo_key in tried_combinations:
                                continue  # 阶段2已尝试过，跳过
                    
                    # 检查是否只包含reactants+reagents+solvent（没有catalyst）
                    if solvent_chemicals and num_reactants_reagents_solvent < num_chemicals:
                        has_catalyst = sum(combo_ratios[num_reactants_reagents_solvent:]) > 0
                        if not has_catalyst:
                            # 只包含reactants+reagents+solvent，检查是否在阶段2.5尝试过
                            reactants_reagents_solvent_only_ratios = combo_ratios[:num_reactants_reagents_solvent]
                            combo_key = tuple(reactants_reagents_solvent_only_ratios)
                            if combo_key in tried_combinations:
                                continue  # 阶段2.5已尝试过，跳过
                    
                    # 记录这个组合（使用完整的ratios）
                    combo_key_full = tuple(combo_ratios)
                    tried_combinations.add(combo_key_full)
                    combo_count += 1
                    
                    # 尝试映射
                    result = self._try_mapping_internal(combo_ratios, f"stage3_combo_{combo_count}", all_chemicals_stage3, products_str)
                    
                    if result and result['missing_atoms'] == 0:
                        valid_combo_count += 1
                        conf = result['confidence']
                        
                        # 计算reagent、solvent和catalyst数量
                        reagent_count = sum(1 for i in range(len(reactants_only_chemicals), num_reactants_reagents) if i < len(combo_ratios) and combo_ratios[i] > 0)
                        solvent_count = sum(1 for i in range(num_reactants_reagents, num_reactants_reagents_solvent) if i < len(combo_ratios) and combo_ratios[i] > 0) if solvent_chemicals else 0
                        catalyst_count = catalyst_participating
                        
                        # score = conf - 0.05 * reagent_count - 0.05 * solvent_count - 0.1 * catalyst_count
                        score = conf - 0.05 * reagent_count - 0.05 * solvent_count - 0.1 * catalyst_count
                        
                        if score > stage3_best_score:
                            stage3_best_score = score
                            stage3_best_result = result
                        
                        if combo_count <= 10 or combo_count % 50 == 0:
                            self.logger.debug(f"阶段3组合 {combo_ratios}: conf={conf:.4f}, reagent_count={reagent_count}, solvent_count={solvent_count}, catalyst_count={catalyst_count}, score={score:.4f}")
                
                self.logger.info(f"阶段3：共尝试{combo_count}种组合（至少1个catalyst），找到{valid_combo_count}个有效结果")
            else:
                self.logger.warning(f"阶段3：化合物数量({num_chemicals})过多，跳过0/1组合策略（限制≤{max_combo_size}）")
        
        # ========== 最终决策 ==========
        self.logger.info(f"========== 最终决策 ==========")
        
        # 收集所有阶段的结果和score
        candidates = []
        
        if stage1_best_result and stage1_score > -float('inf'):
            candidates.append({
                'result': stage1_best_result,
                'score': stage1_score,
                'conf': stage1_best_result['confidence'],
                'stage': 1
            })
            self.logger.info(f"阶段1候选: conf={stage1_best_result['confidence']:.4f}, score={stage1_score:.4f}")
        
        if stage2_best_result and stage2_best_score > -float('inf'):
            candidates.append({
                'result': stage2_best_result,
                'score': stage2_best_score,
                'conf': stage2_best_result['confidence'],
                'stage': 2
            })
            self.logger.info(f"阶段2候选: conf={stage2_best_result['confidence']:.4f}, score={stage2_best_score:.4f}")
        
        if stage2_5_best_result and stage2_5_best_score > -float('inf'):
            candidates.append({
                'result': stage2_5_best_result,
                'score': stage2_5_best_score,
                'conf': stage2_5_best_result['confidence'],
                'stage': 2.5
            })
            self.logger.info(f"阶段2.5候选: conf={stage2_5_best_result['confidence']:.4f}, score={stage2_5_best_score:.4f}")
        
        if stage3_best_result and stage3_best_score > -float('inf'):
            candidates.append({
                'result': stage3_best_result,
                'score': stage3_best_score,
                'conf': stage3_best_result['confidence'],
                'stage': 3
            })
            self.logger.info(f"阶段3候选: conf={stage3_best_result['confidence']:.4f}, score={stage3_best_score:.4f}")
        
        if not candidates:
            self.logger.warning("所有阶段都没有找到有效结果（missing_atoms=0）")
            return '', 0.0, '', -1, [], [], '', [], []
        
        # 按score排序，选择最优的
        candidates.sort(key=lambda x: x['score'], reverse=True)
        best_candidate = candidates[0]
        
        self.logger.info(f"最终选择: 阶段{best_candidate['stage']}, conf={best_candidate['conf']:.4f}, score={best_candidate['score']:.4f}")
        self.logger.info(f"最终配置: {best_candidate['result']['config']}")
        self.logger.info(f"化学计量比: {best_candidate['result']['ratios']}")
        self.logger.info(f"参与反应的分子idx: {best_candidate['result']['participating_ids']}")
        
        return best_candidate['result']['mapped_rxn'], best_candidate['result']['confidence'], best_candidate['result']['cleaned_rxn'], best_candidate['result']['missing_atoms'], best_candidate['result']['participating_ids'], best_candidate['result']['ratios'], best_candidate['result']['config'], best_candidate['result'].get('used_chemicals', []), best_candidate['result'].get('used_ratios', [])

    def add_idx_to_chemicals(self, chemicals: List[Dict], start_idx: int = 0) -> List[Dict]:
        """为化学物质列表添加索引字段"""
        for i, chemical in enumerate(chemicals):
            chemical['idx'] = start_idx + i
        return chemicals
    
    def convert_ratios_to_reactants_order(self, optimal_ratios: List[int], chemicals_subset: List[Dict], reactants: List[Dict]) -> List[int]:
        """将optimal_ratios（对应chemicals_subset的顺序）转换为对应reactants字段顺序的比例
        
        Args:
            optimal_ratios: 比例列表（对应chemicals_subset的顺序）
            chemicals_subset: 使用的化合物子集（如reactants_only_chemicals或substances）
            reactants: 反应物列表（需要转换为这个顺序）
            
        Returns:
            对应reactants顺序的比例列表（只包含比例>0的反应物）
        """
        if not optimal_ratios or not reactants or not chemicals_subset:
            return []
        
        # 创建chemicals_subset的idx到ratio的映射
        idx_to_ratio = {}
        for i, chem in enumerate(chemicals_subset):
            if i < len(optimal_ratios):
                chem_idx = chem.get('idx', -1)
                if chem_idx != -1:
                    # 累加相同idx的比例（处理重复情况）
                    idx_to_ratio[chem_idx] = idx_to_ratio.get(chem_idx, 0) + optimal_ratios[i]
        
        # 创建SMILES到ratio的映射（用于fallback）
        smiles_to_ratio = {}
        for i, chem in enumerate(chemicals_subset):
            if i < len(optimal_ratios):
                chem_smiles = chem.get('smiles_std', '').strip()
                if chem_smiles:
                    # 累加相同SMILES的比例
                    smiles_to_ratio[chem_smiles] = smiles_to_ratio.get(chem_smiles, 0) + optimal_ratios[i]
        
        # 🔴 按照reactants的顺序，获取对应的比例（只包含比例>0的）
        reactants_ratios = []
        for reactant in reactants:
            reactant_idx = reactant.get('idx', -1)
            ratio_value = 0
            
            # 优先使用idx匹配
            if reactant_idx != -1 and reactant_idx in idx_to_ratio:
                ratio_value = idx_to_ratio[reactant_idx]
            else:
                # 如果找不到idx，尝试通过SMILES匹配
                reactant_smiles = reactant.get('smiles_std', '').strip()
                if reactant_smiles and reactant_smiles in smiles_to_ratio:
                    ratio_value = smiles_to_ratio[reactant_smiles]
            
            # 🔴 只添加比例>0的反应物
            if ratio_value > 0:
                reactants_ratios.append(ratio_value)
        
        # 🔴 如果所有比例都是0，返回空列表（而不是默认值）
        if not reactants_ratios:
            self.logger.warning(f"所有reactants的比例都是0，返回空列表")
        
        return reactants_ratios
    

    def update_product_names(self, entry: Dict) -> Dict:
        """将products中content为'target compound'的chemical_name更新为分子的iupac_name"""
        if not isinstance(entry, dict):
            return entry
        
        procedure = entry.get('procedure')
        if not isinstance(procedure, dict):
            return entry
        
        products = procedure.get('products', [])
        if not products:
            return entry
        
        # 获取当前分子的iupac_name
        iupac_name = entry.get('iupac_name', '')
        if not iupac_name:
            return entry
        
        # 更新products中的chemical_name（检查content字段）
        for product in products:
            if isinstance(product, dict):
                content = product.get('content', '').strip().lower()
                if content == 'target compound':
                    product['chemical_name'] = iupac_name
                    self.logger.debug(f"Updated product chemical_name to IUPAC name for molecule {entry.get('id', 'unknown')}")
        
        return entry
    
    def _strip_unmapped_lhs_from_entry(self, entry: Dict) -> None:
        """LHS 剥旁观：与 ``patch_stage5_data_p4._strip_unmapped_from_rxn_smiles`` 一致，须在首次角色重算前调用。"""
        procedure = entry.get('procedure')
        if not isinstance(procedure, dict):
            return
        substances = procedure.get('substances', [])
        if not isinstance(substances, list):
            return
        reactant_all_frags: Set[str] = set()
        for s in substances:
            if not isinstance(s, dict):
                continue
            if s.get('role') != 'reactant':
                continue
            s_smi = (s.get('smiles_std') or '').strip()
            if not s_smi:
                continue
            for frag in s_smi.split('.'):
                fc = self._canonical_for_role_check(frag)
                if fc:
                    reactant_all_frags.add(fc)

        def _strip_unmapped_from_lhs(rxn: str) -> str:
            if not rxn or '>>' not in rxn:
                return rxn
            lhs_str, rhs_str = rxn.split('>>', 1)
            kept = []
            for part in lhs_str.split('.'):
                if ':' in part:
                    kept.append(part)
                    continue
                stripped = re.sub(r':\d+', '', part)
                can = self._canonical_for_role_check(stripped)
                if can and can in reactant_all_frags:
                    kept.append(part)
            if not kept:
                return rxn
            return '.'.join(kept) + '>>' + rhs_str

        for key in ('rxn_smiles', 'rxn_smiles_simplified'):
            val = entry.get(key)
            if isinstance(val, str) and val.strip():
                entry[key] = _strip_unmapped_from_lhs(val)

    def _reassign_roles_from_mapped_rxn_lhs(self, entry: Dict) -> None:
        """按 ``patch_stage5_data_p4.reassign_roles_from_existing_rxn_smiles`` 逻辑更新 role 与四列表（不含 strip）。"""
        procedure = entry.get('procedure')
        if not isinstance(procedure, dict):
            return
        substances = procedure.get('substances', [])
        if not isinstance(substances, list):
            return

        idx_to_substance = get_idx_to_substance_map(substances)
        rxn_smi = (
            entry.get('rxn_smiles_simplified')
            or entry.get('rxn_smiles')
            or ''
        ).strip()
        lhs_canonical_counter: Counter = Counter()
        if '>>' in rxn_smi:
            lhs = rxn_smi.split('>>')[0]
            for part in lhs.split('.'):
                if ':' not in part:
                    continue
                c = self._canonical_for_role_check(part)
                if c:
                    lhs_canonical_counter[c] += 1

        reactant_idxs: Set[int] = set()
        for idx, sub in idx_to_substance.items():
            smi = (sub.get('smiles_std') or '').strip()
            if not smi:
                continue
            matched_canonicals: List[str] = []
            for frag in smi.split('.'):
                c = self._canonical_for_role_check(frag)
                if c and lhs_canonical_counter.get(c, 0) > 0:
                    matched_canonicals.append(c)
            if matched_canonicals:
                for c in matched_canonicals:
                    lhs_canonical_counter[c] -= 1
                reactant_idxs.add(idx)

        ROLE_PRIORITY = {'reactant': 3, 'solvent': 2, 'catalyst': 1, 'reagent': 0}
        idx_to_role: Dict[int, str] = {}

        def _assign(idxs: Any, role: str) -> None:
            if not isinstance(idxs, list):
                return
            for x in idxs:
                if not isinstance(x, int):
                    continue
                prev = idx_to_role.get(x)
                if prev is None or ROLE_PRIORITY.get(role, 0) > ROLE_PRIORITY.get(prev, 0):
                    idx_to_role[x] = role

        _assign(procedure.get('reagents'), 'reagent')
        _assign(procedure.get('catalyst'), 'catalyst')
        _assign(procedure.get('solvent'), 'solvent')

        original_reactants: Set[int] = set()
        for x in procedure.get('reactants') or []:
            if isinstance(x, int):
                original_reactants.add(x)
        for s in substances:
            if isinstance(s, dict) and isinstance(s.get('idx'), int):
                if (s.get('role') or '').strip() == 'reactant':
                    original_reactants.add(s['idx'])
        for idx in original_reactants:
            if idx not in reactant_idxs:
                prev = idx_to_role.get(idx)
                if prev is None or ROLE_PRIORITY.get('reagent', 0) > ROLE_PRIORITY.get(prev, 0):
                    idx_to_role[idx] = 'reagent'

        for idx in reactant_idxs:
            idx_to_role[idx] = 'reactant'

        for chem in substances:
            if not isinstance(chem, dict):
                continue
            i = chem.get('idx')
            if not isinstance(i, int):
                continue
            r = idx_to_role.get(i)
            if r is not None:
                chem['role'] = r

        final_role_lists: Dict[str, List[int]] = {
            'reactants': [], 'reagents': [], 'catalyst': [], 'solvent': []
        }
        role_key_map = {
            'reactant': 'reactants', 'reagent': 'reagents',
            'catalyst': 'catalyst', 'solvent': 'solvent'
        }
        for idx, role in idx_to_role.items():
            key = role_key_map.get(role)
            if key:
                final_role_lists[key].append(idx)
        for key in final_role_lists:
            procedure[key] = sorted(final_role_lists[key])

    def adjust_chemical_roles(self, entry: Dict) -> Dict:
        """根据原子映射结果调整化学物质的角色分类（与 ``patch_stage5_data_p4`` Phase 5 对齐）。

        顺序：按映射重算角色 → strip LHS 旁观 → ``sync_substance_roles_from_idx_lists``
        → 再按映射重算一次 → 再 strip 一次。

        strip 必须在 reassign 之后执行，否则 reactant_frags 会包含后来被降级为
        reagent 的物质，导致其无映射旁观片段被错误保留。

        规则与补丁一致：LHS 中带 : 的片段为「参与映射」；``procedure['reactants']`` 以及
        ``role=='reactant'`` 的物质若未匹配 LHS 映射则降为 reagent。
        """
        if not isinstance(entry, dict):
            return entry

        procedure = entry.get('procedure')
        if not isinstance(procedure, dict):
            return entry

        substances = procedure.get('substances', [])
        if not substances:
            entry.pop('rxn_reactants', None)
            entry.pop('rxn_reactants_pred', None)
            return entry

        self._reassign_roles_from_mapped_rxn_lhs(entry)
        self._strip_unmapped_lhs_from_entry(entry)
        sync_substance_roles_from_idx_lists(procedure)
        self._reassign_roles_from_mapped_rxn_lhs(entry)
        self._strip_unmapped_lhs_from_entry(entry)

        entry.pop('rxn_reactants', None)
        entry.pop('rxn_reactants_pred', None)

        self.logger.debug(
            '角色重分配结果 - reactants: %s个, reagents: %s个, catalyst: %s个, solvent: %s个',
            len(procedure.get('reactants') or []),
            len(procedure.get('reagents') or []),
            len(procedure.get('catalyst') or []),
            len(procedure.get('solvent') or []),
        )

        return entry

    def _canonical_for_role_check(self, smi: str) -> Optional[str]:
        """Canonicalize SMILES for role reassignment fragment matching, stripping atom map numbers."""
        from rdkit import Chem
        s = (smi or '').strip()
        if not s:
            return None
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            return None
        # 去掉原子映射编号后再 canonicalize，确保带映射和不带映射的同一分子能匹配
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)
        return Chem.MolToSmiles(mol) if mol else None
    
    def _validate_reactants_smiles(self, entry: Dict) -> Tuple[bool, List[str]]:
        """
        检查 reactants 中是否所有化合物都有有效的 SMILES
        
        Args:
            entry: 分子条目
            
        Returns:
            Tuple[bool, List[str]]: (是否全部有效, 缺失SMILES的化合物名称列表)
        """
        procedure = entry.get('procedure')
        if not isinstance(procedure, dict):
            return True, []  # 没有procedure，视为有效
        
        # 🔴 修改：从substances通过idx列表获取reactants
        substances = procedure.get('substances', [])
        reactants_idx_list = procedure.get('reactants', [])
        
        if not reactants_idx_list:
            return True, []  # 没有reactants，视为有效
        
        # 通过idx列表获取完整的reactants对象
        reactants = get_substances_by_idx(substances, reactants_idx_list)
        
        missing_smiles_compounds = []
        
        for chem in reactants:
            if not isinstance(chem, dict):
                continue
            
            smiles_std = chem.get('smiles_std', '').strip()
            if not smiles_std:
                # 记录缺失SMILES的化合物
                compound_name = chem.get('chemical_name', '') or chem.get('content', '') or 'unknown'
                missing_smiles_compounds.append(compound_name)
        
        is_valid = len(missing_smiles_compounds) == 0
        return is_valid, missing_smiles_compounds
    
    def _clean_non_reactants_empty_smiles(self, entry: Dict) -> Dict:
        """
        清理 reactants 以外的字段中 SMILES 缺失的化合物
        
        ⚠️ 注意：此方法已被禁用，不再删除 smiles_std 为空的化合物
        保留所有化合物（包括空 SMILES），确保数据完整性
        
        规则（已禁用）：
        1. 对于 catalyst、ligand、reagents、input 字段：
           - 不再移除 smiles_std 为空字符串的化合物
        2. 对于 solvent 字段：
           - 不再移除 smiles_std 为空字符串的溶剂
        3. 不处理 reactants 字段（已在前面验证）
        
        Args:
            entry: 分子条目（会原地修改）
            
        Returns:
            Dict: 修改后的条目（实际上不做任何修改，保留所有化合物）
        """
        # 🔴 已禁用：不再删除任何化合物，保留所有数据
        # 即使 smiles_std 为空，也保留化合物
        return entry
    
    def _clean_empty_smiles_chemicals(self, molecules: List[Dict]):
        """
        清理procedure中空SMILES的化合物，并删除空字段
        
        ⚠️ 注意：此方法已被禁用，不再删除 smiles_std 为空的化合物
        保留所有化合物（包括空 SMILES），确保数据完整性
        
        规则（已禁用）：
        1. 对于 reactants、catalyst、ligand、reagents 字段：
           - 不再移除 smiles_std 为空字符串的化合物
        
        Args:
            molecules: 分子列表（会原地修改，但实际上不做任何修改）
        """
        # 🔴 已禁用：不再删除任何化合物，保留所有数据
        # 即使 smiles_std 为空，也保留化合物
        pass

    def analyze_paper_reactions(self, json_file: Path, output_dir: Path) -> Tuple[int, int, int]:
        """分析单个文献的反应映射情况
        
        Returns:
            Tuple[int, int, int]: (成功映射数, 总反应数, 总分子数)
        """
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
            if not isinstance(data, list):
                return 0, 0, 0
                
            success_count = total_count = 0
            total_molecules = len(data)
            # 移除可能的 _final 或 _full 后缀，避免重复添加
            paper_doi = json_file.stem
            if paper_doi.endswith('_final'):
                paper_doi = paper_doi[:-6]  # 移除 '_final'
            elif paper_doi.endswith('_full'):
                paper_doi = paper_doi[:-5]  # 移除 '_full'
            
            ensure_dir(output_dir)
            
            # 专利项目简化版本：移除多步反应依赖关系分析
            # 专利数据已自带多步反应信息，无需重复提取
            all_molecules_with_status = []  # 保存所有分子及其状态
            
            # 添加进度统计
            processed_count = 0
            
            self.logger.info(f"开始处理 {len(data)} 个分子的原子映射...")
            
            for entry in data:
                if not isinstance(entry, dict):
                    continue
                
                processed_count += 1
                entry_id = str(entry.get('id', ''))
                
                # 每处理10个分子输出一次进度
                if processed_count % 10 == 0 or processed_count == len(data):
                    self.logger.info(f"进度: {processed_count}/{len(data)} ({processed_count/len(data)*100:.1f}%) - 当前成功: {success_count}/{total_count}")
                
                # 更新product的chemical_name（如果是"target compound"则替换为iupac_name）
                entry = self.update_product_names(entry)
                    
                procedure = entry.get('procedure', {})
                if not isinstance(procedure, dict):
                    continue
                
                # 添加索引
                substances = procedure.get('substances', [])
                self.add_idx_to_chemicals(substances, 0)
                
                # 🔴 修复：同步更新其他字段的 idx（只处理对象列表，跳过 idx 列表）
                for category in ['reactants', 'reagents', 'catalyst', 'products']:
                    chemicals = procedure.get(category, [])
                    if not chemicals:
                        continue
                    
                    # 检查第一个元素：如果是整数，说明是 idx 列表，跳过
                    if isinstance(chemicals[0], int):
                        continue  # 已经是 idx 列表，不需要更新
                    
                    # 如果是对象列表，更新 idx
                    for chemical in chemicals:
                        if not isinstance(chemical, dict):
                            continue
                        chemical_smiles = chemical.get('smiles_std', '')
                        if chemical_smiles:
                            for substance in substances:
                                if isinstance(substance, dict) and substance.get('smiles_std', '') == chemical_smiles:
                                    chemical['idx'] = substance.get('idx', -1)
                                    break
                
                products_chemicals = procedure.get('products', [])
                total_count += 1
                
                # 创建带状态的entry副本
                entry_with_status = copy.deepcopy(entry)
                
                # # ========== 预处理：检查 general procedure 和模糊引用 ==========
                # # 检查 paragraph 字段是否包含模糊的方法/示例引用
                # paragraph = procedure.get('paragraph', '')
                # if isinstance(paragraph, str):
                #     # 定义需要检测的模糊引用模式
                #     vague_patterns = [
                #         r'general procedure',           # General Procedure
                #         r'\bmethod\s+[IVX\d]+\b',      # Method I, Method 4, Method IV
                #         r'\bexample\s+\d+[a-z]?\b',    # Example 33, Example 15d
                #         r'\bexample\s+\d+\([a-z]\)',   # Example 3(d)
                #     ]
                    
                #     paragraph_lower = paragraph.lower()
                #     found_vague_ref = False
                #     matched_pattern = None
                    
                #     for pattern in vague_patterns:
                #         if re.search(pattern, paragraph_lower):
                #             found_vague_ref = True
                #             # 提取匹配的文本用于日志
                #             match = re.search(pattern, paragraph_lower)
                #             if match:
                #                 matched_pattern = match.group()
                #             break
                    
                #     if found_vague_ref:
                #         entry_with_status['atom_mapping_status'] = 'failed'
                #         entry_with_status['atom_mapping_failure_reason'] = f'paragraph contains vague reference: {matched_pattern}'
                #         self.logger.warning(f"分子 {entry_id}: paragraph contains vague reference '{matched_pattern}', skip atom mapping")
                #         all_molecules_with_status.append(entry_with_status)
                #         continue
                # # ========== 预处理结束 ==========
                
                # ========== 预处理：验证 SMILES 有效性 ==========
                # 步骤1：检查 reactants 中是否所有化合物都有有效的 SMILES
                reactants_valid, missing_compounds = self._validate_reactants_smiles(entry_with_status)
                
                if not reactants_valid:
                    # reactants 中有化合物缺少 SMILES，直接标记为失败
                    entry_with_status['atom_mapping_status'] = 'failed'
                    entry_with_status['atom_mapping_failure_reason'] = f'reactants have no SMILES: {", ".join(missing_compounds)}'
                    self.logger.warning(f"分子 {entry_id}: reactants have no SMILES ({', '.join(missing_compounds)}), pass the atom mapping")
                    all_molecules_with_status.append(entry_with_status)
                    continue
                
                # 步骤2：清理 is_identifier=True 且 smiles_std 为空的化合物
                # ⚠️ 注意：reactants 字段不清理，保留所有化合物（包括空 SMILES）
                # 其他字段（input、reagents、catalyst、ligand）清理 is_identifier=True 且 smiles_std 为空的化合物
                procedure = entry_with_status.get('procedure', {})
                
                # 清理函数：移除 is_identifier=True 且 smiles_std 为空的化合物
                def clean_identifier_without_smiles(chemicals_list):
                    """移除 is_identifier=True 且 smiles_std 为空的化合物"""
                    if not chemicals_list:
                        return chemicals_list
                    
                    cleaned = []
                    removed_count = 0
                    for chem in chemicals_list:
                        if not isinstance(chem, dict):
                            cleaned.append(chem)
                            continue
                        
                        is_identifier = chem.get('is_identifier', False)
                        smiles_std = chem.get('smiles_std', '').strip()
                        
                        # 只移除 is_identifier=True 且 smiles_std 为空的化合物
                        if is_identifier and not smiles_std:
                            removed_count += 1
                            compound_name = chem.get('chemical_name', '') or chem.get('content', '') or 'unknown'
                            self.logger.debug(f"移除 is_identifier=True 且无 SMILES 的化合物: {compound_name}")
                        else:
                            cleaned.append(chem)
                    
                    if removed_count > 0:
                        self.logger.info(f"清理了 {removed_count} 个 is_identifier=True 且无 SMILES 的化合物")
                    
                    return cleaned
                
                # 清理各个字段（⚠️ 不包括 reactants！）
                for field in ['input', 'reagents', 'catalyst']:
                    if field in procedure:
                        procedure[field] = clean_identifier_without_smiles(procedure[field])
                
                # 清理 stages 中的 input
                stages = procedure.get('stages', [])
                if stages:
                    for stage in stages:
                        if isinstance(stage, dict) and 'substances' in stage:
                            stage['substances'] = clean_identifier_without_smiles(stage['substances'])
                
                # 更新 entry_with_status
                entry_with_status['procedure'] = procedure
                
                # 重新获取清理后的数据
                substances = procedure.get('substances', [])
                products_chemicals = procedure.get('products', [])
                
                # 🔥 重新添加索引（因为清理操作可能改变了 input 列表）
                self.add_idx_to_chemicals(substances, 0)
                
                # 🔴 新增：步骤2.5 - 过滤掉不在input中的化合物（从reactants、reagents、catalyst中）
                substance_idxs = {chem.get('idx', -1) for chem in substances if isinstance(chem, dict) and 'idx' in chem}
                input_smiles_set = {chem.get('smiles_std', '').strip() for chem in substances if isinstance(chem, dict) and chem.get('smiles_std', '').strip()}
                
                removed_from_reactants = 0
                removed_from_reagents = 0
                removed_from_catalyst = 0
                
                # 过滤reactants中不在input中的化合物
                # 🔴 修改：通过idx列表获取reactants对象
                reactants_idx_list = procedure.get('reactants', [])
                original_reactants = get_substances_by_idx(substances, reactants_idx_list)
                filtered_reactants_idx = []
                for chem in original_reactants:
                    if not isinstance(chem, dict):
                        continue
                    idx = chem.get('idx', -1)
                    smiles = chem.get('smiles_std', '').strip()
                    # 如果idx在input中，或者smiles在input中，保留
                    if (idx != -1 and idx in substance_idxs) or (smiles and smiles in input_smiles_set):
                        filtered_reactants_idx.append(idx)
                    else:
                        removed_from_reactants += 1
                        compound_name = chem.get('chemical_name', '') or chem.get('content', '') or 'unknown'
                        self.logger.debug(f"过滤掉不在input中的reactants化合物: {compound_name} (idx={idx}, smiles={smiles})")
                
                # 过滤reagents中不在input中的化合物
                # 🔴 修改：通过idx列表获取reagents对象
                reagents_idx_list = procedure.get('reagents', [])
                reagents = get_substances_by_idx(substances, reagents_idx_list)
                filtered_reagents_idx = []
                for chem in reagents:
                    if not isinstance(chem, dict):
                        continue
                    idx = chem.get('idx', -1)
                    smiles = chem.get('smiles_std', '').strip()
                    # 如果idx在input中，或者smiles在input中，保留
                    if (idx != -1 and idx in substance_idxs) or (smiles and smiles in input_smiles_set):
                        filtered_reagents_idx.append(idx)
                    else:
                        removed_from_reagents += 1
                        compound_name = chem.get('chemical_name', '') or chem.get('content', '') or 'unknown'
                        self.logger.debug(f"过滤掉不在input中的reagents化合物: {compound_name} (idx={idx}, smiles={smiles})")
                
                # 过滤catalyst中不在input中的化合物
                # 🔴 修改：通过idx列表获取catalyst对象
                catalyst_idx_list = procedure.get('catalyst', [])
                catalyst = get_substances_by_idx(substances, catalyst_idx_list)
                filtered_catalyst_idx = []
                for chem in catalyst:
                    if not isinstance(chem, dict):
                        continue
                    idx = chem.get('idx', -1)
                    smiles = chem.get('smiles_std', '').strip()
                    # 如果idx在input中，或者smiles在input中，保留
                    if (idx != -1 and idx in substance_idxs) or (smiles and smiles in input_smiles_set):
                        filtered_catalyst_idx.append(idx)
                    else:
                        removed_from_catalyst += 1
                        compound_name = chem.get('chemical_name', '') or chem.get('content', '') or 'unknown'
                        self.logger.debug(f"过滤掉不在input中的catalyst化合物: {compound_name} (idx={idx}, smiles={smiles})")
                
                # 更新procedure（使用idx列表）
                procedure['reactants'] = filtered_reactants_idx
                procedure['reagents'] = filtered_reagents_idx
                procedure['catalyst'] = filtered_catalyst_idx
                entry_with_status['procedure'] = procedure
                
                total_removed = removed_from_reactants + removed_from_reagents + removed_from_catalyst
                if total_removed > 0:
                    self.logger.info(f"分子 {entry_id}: 过滤了 {total_removed} 个不在input中的化合物 (reactants: {removed_from_reactants}, reagents: {removed_from_reagents}, catalyst: {removed_from_catalyst})")
                
                # ========== 步骤3：移除与产物 SMILES 相同的 input 化合物 ==========
                # 获取产物的 SMILES（用于检测自引用）
                product_smiles_set = set()
                for prod in products_chemicals:
                    if isinstance(prod, dict):
                        prod_smiles_std = prod.get('smiles_std', '').strip()
                        if prod_smiles_std:
                            product_smiles_set.add(prod_smiles_std)
                
                # 过滤掉与产物 SMILES 相同的 input 化合物
                if product_smiles_set:
                    original_input_count = len(substances)
                    substances = [
                        chem for chem in substances 
                        if chem.get('smiles_std', '').strip() not in product_smiles_set
                    ]
                    removed_count = original_input_count - len(substances)
                    if removed_count > 0:
                        self.logger.info(f"分子 {entry_id}: 移除了 {removed_count} 个与产物 SMILES 相同的 input 化合物")
                        # 更新 procedure 中的 input
                        procedure['substances'] = substances
                        # 重新添加索引
                        self.add_idx_to_chemicals(substances, 0)
                        # 🔴 修复：同步更新 reactants, reagents, catalyst（处理 idx 列表和对象列表两种情况）
                        for category in ['reactants', 'reagents', 'catalyst']:
                            chemicals = procedure.get(category, [])
                            if not chemicals:
                                continue
                            
                            # 检查第一个元素：如果是整数，说明是 idx 列表
                            if isinstance(chemicals[0], int):
                                # idx 列表：通过 substances 查找对应的 idx，过滤掉与产物相同的
                                filtered_idx_list = []
                                for idx in chemicals:
                                    # 在 substances 中查找对应的化合物
                                    found_chem = None
                                    for substance in substances:
                                        if isinstance(substance, dict) and substance.get('idx', -1) == idx:
                                            found_chem = substance
                                            break
                                    # 如果找到且不在产物中，保留 idx
                                    if found_chem and found_chem.get('smiles_std', '').strip() not in product_smiles_set:
                                        filtered_idx_list.append(idx)
                                procedure[category] = filtered_idx_list
                            else:
                                # 对象列表：直接过滤
                                procedure[category] = [
                                    chem for chem in chemicals 
                                    if isinstance(chem, dict) and chem.get('smiles_std', '').strip() not in product_smiles_set
                                ]
                        # 同步更新 stages 中的 input
                        stages = procedure.get('stages', [])
                        if stages:
                            for stage in stages:
                                if isinstance(stage, dict) and 'substances' in stage:
                                    stage['substances'] = [
                                        chem for chem in stage['substances']
                                        if isinstance(chem, dict) and chem.get('smiles_std', '').strip() not in product_smiles_set
                                    ]
                        # 同步更新 entry_with_status 中的 procedure
                        entry_with_status['procedure'] = procedure
                
                # ========== 步骤4：同步更新其他字段的 idx ==========
                # 🔥 注意：必须在移除与产物相同的化合物之后执行，因为移除操作会重新添加索引
                # 重新获取最新的 substances（可能已被步骤3更新）
                substances = procedure.get('substances', [])
                
                # 🔴 修复：同步更新其他字段的 idx（只处理对象列表，跳过 idx 列表）
                for category in ['reactants', 'reagents', 'catalyst']:
                    chemicals = procedure.get(category, [])
                    if not chemicals:
                        continue
                    
                    # 检查第一个元素：如果是整数，说明是 idx 列表，跳过
                    if isinstance(chemicals[0], int):
                        continue  # 已经是 idx 列表，不需要更新
                    
                    # 如果是对象列表，更新 idx
                    for chemical in chemicals:
                        if not isinstance(chemical, dict):
                            continue
                        chemical_smiles = chemical.get('smiles_std', '')
                        # 如果 smiles_std 为空，尝试通过其他字段匹配
                        if not chemical_smiles:
                            # 对于空 SMILES 的化合物，尝试通过 content 或 chemical_name 匹配
                            content = chemical.get('content', '')
                            chem_name = chemical.get('chemical_name', '')
                            for substance in substances:
                                if not isinstance(substance, dict):
                                    continue
                                input_content = substance.get('content', '')
                                input_chem_name = substance.get('chemical_name', '')
                                if (content and content == input_content) or (chem_name and chem_name == input_chem_name):
                                    chemical['idx'] = substance.get('idx', -1)
                                    break
                        else:
                            # 有 SMILES 的化合物，通过 smiles_std 匹配
                            for substance in substances:
                                if isinstance(substance, dict) and substance.get('smiles_std', '') == chemical_smiles:
                                    chemical['idx'] = substance.get('idx', -1)
                                    break
                
                # ========== 🔥 重新获取过滤后的数据，用于原子映射 ==========
                procedure = entry_with_status.get('procedure', {})
                substances = procedure.get('substances', [])
                products_chemicals = procedure.get('products', [])
                
                # Remove substances that duplicate the main target molecule (loop)
                while True:
                    ok, reason, dup_idx = check_substance_same_as_main_molecule(entry_with_status, procedure)
                    if ok:
                        break
                    self.logger.info(f"分子 {entry_id}: {reason} — removing and re-checking")
                    remove_substance_by_idx(procedure, dup_idx)
                    substances = procedure.get('substances', [])

                # 二次验证：确认没有反应物与产物的 SMILES 相同
                input_smiles_set = set(chem.get('smiles_std', '').strip() for chem in substances if chem.get('smiles_std', '').strip())
                product_smiles_set_final = set(chem.get('smiles_std', '').strip() for chem in products_chemicals if chem.get('smiles_std', '').strip())
                overlap = input_smiles_set & product_smiles_set_final
                if overlap:
                    self.logger.warning(f"⚠️ 分子 {entry_id}: 检测到反应物与产物 SMILES 重复: {overlap}")
                # ========== 预处理结束 ==========
                
                try:
                    # 使用原子映射算法（两阶段反应物优先策略）
                    mapped_rxn, confidence, cleaned_reaction, missing_atoms, participating_reactant_ids, optimal_ratios, config_name, used_chemicals, used_ratios = self.map_reaction_simple(substances, products_chemicals, procedure)
                    
                    # 🔥 判断是否映射成功：置信度 >= confidence_threshold 且 缺失原子数 = 0
                    if confidence >= self.confidence_threshold and missing_atoms == 0:
                        # 标记成功状态
                        # 注意：participating_reactant_ids现在是从map_reaction_simple直接返回的，
                        # 确保与cleaned_reaction中的反应物完全一致
                        
                        # 🔴 根据used_chemicals和used_ratios更新reactants和rxn_ratios
                        procedure = entry_with_status.get('procedure', {})
                        # 🔴 修改：通过idx列表获取reactants对象
                        reactants_idx_list = procedure.get('reactants', [])
                        original_reactants = get_substances_by_idx(substances, reactants_idx_list)
                        # 🔴 修改：通过idx列表获取reagents对象
                        reagents_idx_list = procedure.get('reagents', [])
                        reagents = get_substances_by_idx(substances, reagents_idx_list)
                        # 🔴 修改：通过idx列表获取catalyst对象
                        catalyst_idx_list = procedure.get('catalyst', [])
                        catalyst = get_substances_by_idx(substances, catalyst_idx_list)
                        
                        # 创建SMILES到原始角色的映射
                        smiles_to_role = {}
                        for reactant in original_reactants:
                            if isinstance(reactant, dict):
                                smiles = reactant.get('smiles_std', '').strip()
                                if smiles:
                                    smiles_to_role[smiles] = 'reactant'
                        for reagent in reagents:
                            if isinstance(reagent, dict):
                                smiles = reagent.get('smiles_std', '').strip()
                                if smiles:
                                    smiles_to_role[smiles] = 'reagent'
                        for cat in catalyst:
                            if isinstance(cat, dict):
                                smiles = cat.get('smiles_std', '').strip()
                                if smiles:
                                    smiles_to_role[smiles] = 'catalyst'
                        
                        # 🔴 修复：按照original_reactants的顺序构建new_reactants和new_ratios
                        # 创建used_chemicals的SMILES到ratio的映射
                        used_chem_to_ratio = {}
                        for used_chem, ratio in zip(used_chemicals, used_ratios):
                            if ratio <= 0:
                                continue
                            chem_smiles = used_chem.get('smiles_std', '').strip()
                            if chem_smiles:
                                used_chem_to_ratio[chem_smiles] = ratio
                        
                        new_reactants = []  # 新的reactants列表（包括从reagents移过来的）
                        new_ratios = []  # 对应的ratios
                        
                        # 🔴 首先按照original_reactants的顺序添加reactants
                        for orig_reactant in original_reactants:
                            if not isinstance(orig_reactant, dict):
                                continue
                            reactant_smiles = orig_reactant.get('smiles_std', '').strip()
                            if not reactant_smiles:
                                continue
                            
                            # 检查这个reactant是否在used_chemicals中
                            if reactant_smiles in used_chem_to_ratio:
                                new_reactants.append(orig_reactant.copy())
                                new_ratios.append(used_chem_to_ratio[reactant_smiles])
                        
                        # 🔴 然后添加reagents中参与反应的（按照reagents的原始顺序）
                        for orig_reagent in reagents:
                            if not isinstance(orig_reagent, dict):
                                continue
                            reagent_smiles = orig_reagent.get('smiles_std', '').strip()
                            if not reagent_smiles:
                                continue
                            
                            # 检查这个reagent是否在used_chemicals中
                            if reagent_smiles in used_chem_to_ratio:
                                new_reactants.append(orig_reagent.copy())
                                new_ratios.append(used_chem_to_ratio[reagent_smiles])
                                self.logger.info(f"分子 {entry_id}: 将reagent {reagent_smiles[:50]}...添加到reactants（ratio={used_chem_to_ratio[reagent_smiles]}）")
                        
                        # 🔴 修复：更新procedure中的reactants（转换为idx列表）
                        if new_reactants:
                            new_reactants_idx = [chem.get('idx', -1) for chem in new_reactants if isinstance(chem, dict) and chem.get('idx', -1) != -1]
                            procedure['reactants'] = new_reactants_idx
                            entry_with_status['procedure'] = procedure
                            self.logger.info(f"更新reactants的idx列表: {new_reactants_idx}")
                        
                        reactants_ratios = new_ratios
                        self.logger.info(f"更新reactants和ratios: 原始reactants数量={len(original_reactants)}, 新reactants数量={len(new_reactants)}, ratios={reactants_ratios}, config={config_name}")
                        
                        entry_with_status.update({
                            'atom_mapping_status': 'success',
                            'rxn_smiles': cleaned_reaction,
                            'rxn_smiles_conf': confidence,
                            'rxn_missing_atoms': missing_atoms,
                            'rxn_reactants': participating_reactant_ids,
                            'rxn_reactants_pred': [],
                            'rxn_ratios': reactants_ratios,  # 🔴 修改：保存对应reactants顺序的ratios
                            'rxn_config': config_name  # 🔴 新增：保存配置名称
                        })
                        entry_with_status = self.adjust_chemical_roles(entry_with_status)
                        success_count += 1
                        self.logger.info(f"✅ 分子 {entry_id}: 原子映射成功 (confidence={confidence:.4f}, missing_atoms={missing_atoms}, threshold={self.confidence_threshold})")
                        
                        # 🔥 新增：生成简化版本的反应SMILES（所有比例为1）
                        # 检查是否所有比例都不超过1（即都是0或1）
                        all_ratios_le_1 = all(r <= 1 for r in reactants_ratios)
                        
                        if all_ratios_le_1:
                            # 所有比例都不超过1，直接复用原结果
                            entry_with_status['rxn_smiles_simplified'] = cleaned_reaction
                            entry_with_status['rxn_smiles_conf_simplified'] = confidence
                            self.logger.info(f"分子 {entry_id}: 比例都≤1，复用原结果作为simplified版本")
                        else:
                            # 存在比例>1，需要重新生成简化版本
                            self.logger.info(f"分子 {entry_id}: 存在比例>1 ({reactants_ratios})，生成简化版本（比例全为1）")
                            # 更新procedure后再生成简化版本
                            updated_procedure = entry_with_status.get('procedure', {})
                            simplified_rxn, simplified_conf = self._generate_simplified_mapping(
                                substances, products_chemicals, updated_procedure
                            )
                            entry_with_status['rxn_smiles_simplified'] = simplified_rxn
                            entry_with_status['rxn_smiles_conf_simplified'] = simplified_conf
                            if simplified_rxn:
                                self.logger.info(f"分子 {entry_id}: 简化版本生成成功 (confidence={simplified_conf:.4f})")
                            else:
                                self.logger.warning(f"分子 {entry_id}: 简化版本生成失败")
                    else:
                        # 标记失败状态
                        entry_with_status['atom_mapping_status'] = 'failed'
                        entry_with_status['rxn_missing_atoms'] = missing_atoms
                        
                        # 🔥 区分失败原因：置信度低于阈值 vs 缺失原子 vs 无法生成反应SMILES
                        should_try_simplified = True  # 默认尝试生成简化版本
                        
                        if not cleaned_reaction and confidence == 0.0:
                            # 检查产物是否有SMILES
                            product_has_smiles = any(
                                prod.get('smiles_std', '').strip() 
                                for prod in products_chemicals if isinstance(prod, dict)
                            )
                            if not product_has_smiles:
                                # 获取产物的 id 和 iupac_name
                                product_id = entry.get('id', 'unknown')
                                product_iupac = entry.get('iupac_name', 'unknown')
                                entry_with_status['atom_mapping_failure_reason'] = f'product has no SMILES (id={product_id}, iupac_name={product_iupac})'
                                should_try_simplified = False  # 产物没有SMILES，不尝试
                                self.logger.warning(f"❌ 分子 {entry_id}: 产物没有SMILES (id={product_id}, iupac_name={product_iupac})")
                            else:
                                entry_with_status['atom_mapping_failure_reason'] = 'no valid reaction SMILES generated'
                                self.logger.warning(f"❌ 分子 {entry_id}: 无法生成有效的反应SMILES")
                        elif confidence < self.confidence_threshold:
                            # 置信度低于阈值
                            entry_with_status['atom_mapping_failure_reason'] = f'confidence below threshold (confidence={confidence:.4f} < threshold={self.confidence_threshold}, missing_atoms={missing_atoms})'
                            self.logger.warning(f"❌ 分子 {entry_id}: 置信度低于阈值 (confidence={confidence:.4f} < threshold={self.confidence_threshold})")
                        elif missing_atoms > 0:
                            # 缺失原子
                            entry_with_status['atom_mapping_failure_reason'] = f'missing atoms in product (confidence={confidence:.4f}, missing_atoms={missing_atoms})'
                            self.logger.warning(f"❌ 分子 {entry_id}: 产物中存在缺失原子 (confidence={confidence:.4f}, missing_atoms={missing_atoms})")
                        else:
                            # 其他原因
                            entry_with_status['atom_mapping_failure_reason'] = f'atom mapping failed (confidence={confidence:.4f}, missing_atoms={missing_atoms})'
                            self.logger.warning(f"❌ 分子 {entry_id}: 原子映射失败 (confidence={confidence:.4f}, missing_atoms={missing_atoms})")
                        
                        # 🔥 新增：除了"product has no SMILES"和"reactants have no SMILES"之外，都尝试生成简化版本
                        if should_try_simplified and self.extra_search:
                            self.logger.info(f"分子 {entry_id}: 尝试用简化版本（reactants全部比例为1）生成反应SMILES")
                            simplified_rxn, simplified_conf = self._generate_simplified_mapping(
                                substances, products_chemicals, procedure
                            )
                            # 🔴 只有在生成成功时才保留字段，失败时不添加这两个字段
                            if simplified_rxn and simplified_conf > 0:
                                entry_with_status['rxn_smiles_simplified'] = simplified_rxn
                                entry_with_status['rxn_smiles_conf_simplified'] = simplified_conf
                                self.logger.info(f"分子 {entry_id}: 简化版本生成成功 (confidence={simplified_conf:.4f})")
                            else:
                                self.logger.warning(f"分子 {entry_id}: 简化版本生成失败，不保留simplified字段")
                    
                except Exception as e:
                    # 标记异常状态
                    entry_with_status['atom_mapping_status'] = 'failed'
                    entry_with_status['atom_mapping_failure_reason'] = f'atom mapping exception: {str(e)}'
                    self.logger.error(f"❌ 分子 {entry_id}: 原子映射异常 - {str(e)}")
                
                all_molecules_with_status.append(entry_with_status)
            
            # 不再清理空SMILES的化合物，保留所有化合物数据
            self.logger.info("保留所有化合物（包括空SMILES），只在reactants中有空SMILES时标记失败")
            
            # Post-enrichment: quant yield, unmapped reactants, rxn_scale/info, rank, etc.
            from .post_processor import apply_stage5_post_enrichment_batch
            self.logger.info("Running post-enrichment on all molecules...")
            apply_stage5_post_enrichment_batch(all_molecules_with_status)
            self.logger.info("✓ Post-enrichment complete")

            # 只保存一个完整文件（包含所有分子及其状态）
            full_output_file = output_dir / f"{paper_doi}_full.json"
            with open(full_output_file, 'w', encoding='utf-8') as f:
                json.dump(all_molecules_with_status, f, ensure_ascii=False, indent=2)
            
            self.logger.info(f"保存完整结果: {total_molecules} 个分子 (文件: {paper_doi}_full.json)")
            self.logger.info(f"  - 成功映射: {success_count} 个")
            self.logger.info(f"  - 失败/跳过: {total_molecules - success_count} 个")
            success_rate = (success_count/total_molecules*100) if total_molecules > 0 else 0
            self.logger.info(f"  - 成功率: {success_rate:.2f}%")
                    
            return success_count, total_count, total_molecules
        except Exception as e:
            self.logger.error(f"处理文件 {json_file} 时出错: {str(e)}")
            return 0, 0, 0

def process_atom_mapping(input_file: Path, output_dir: Path, batch_size: int = 8, use_cpu: bool = False, confidence_threshold: float = 0.001, extra_search=True) -> Path:
    """Process atom mapping - Stage5 main function
    
    Args:
        input_file: Input JSON file path
        output_dir: Output directory path
        batch_size: RXNMapper batch size (default: 8, 降低以减少显存使用)
        enable_visualization: Whether to generate dependency graph visualization (default: True)
        use_cpu: 是否强制使用 CPU 进行原子映射（当 GPU 显存不足时设为 True）
        confidence_threshold: 置信度阈值，低于此值判定为失败 (default: 0.001)
    
    Returns:
        Path to the output _full.json file
    """
    logger = setup_logger("AtomMappingStage5")
    logger.info(f"Starting Stage5 atom mapping processing: {input_file}")
    logger.info(f"Configuration: batch_size={batch_size}, use_cpu={use_cpu}, confidence_threshold={confidence_threshold}")
    
    # 清理 GPU 显存
    clear_gpu_memory()
    
    try:
        ensure_dir(output_dir)
        processor = AtomMappingProcessor(batch_size=batch_size, use_cpu=use_cpu, confidence_threshold=confidence_threshold, extra_search=extra_search)
        success_count, total_count, total_molecules = processor.analyze_paper_reactions(input_file, output_dir)
        write_json(output_dir / (input_file.stem + "_mapping_trace.json"), processor.mapping_trace)
        
        overall_rate = (success_count / total_count * 100) if total_count > 0 else 0
        
        logger.info(f"Stage5处理完成:")
        logger.info(f"  总分子数: {total_molecules}")
        logger.info(f"  成功映射: {success_count}")
        logger.info(f"  成功率: {overall_rate:.2f}%")
        logger.info(f"  输出目录: {output_dir}")
        
        # 移除可能的 _final 或 _full 后缀，避免重复添加
        paper_doi = input_file.stem
        if paper_doi.endswith('_final'):
            paper_doi = paper_doi[:-6]
        elif paper_doi.endswith('_full'):
            paper_doi = paper_doi[:-5]
        
        return output_dir / f"{paper_doi}_full.json"
        
    except Exception as e:
        logger.error(f"Stage5处理过程出错: {str(e)}")
        raise

def main():
    """Test/CLI function"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Atom Mapping Processor - Stage5")
    parser.add_argument('input_file', type=str, help='Input JSON file path')
    parser.add_argument('output_dir', type=str, help='Output directory path')
    parser.add_argument('--batch_size', type=int, default=32, help='RXNMapper batch size')
    
    args = parser.parse_args()
    
    result = process_atom_mapping(Path(args.input_file), Path(args.output_dir), args.batch_size)
    print(f"Processing completed, output file: {result}")


if __name__ == "__main__":
    main() 
