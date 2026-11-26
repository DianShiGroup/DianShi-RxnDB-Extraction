import json
import copy
from ...utils.artifact_cache import file_digest, write_json
import re
import os
import logging
from pathlib import Path
from tqdm import tqdm

from ...utils.common import (
    load_json_safe, save_json_safe, setup_logger
)
from ..procedure_utils import (
    compact_reindex_procedure,
    procedure_has_actions_field,
    remove_substances_by_idxs,
    remove_orphan_substances,
    rebuild_stage_substances_from_actions,
    sync_substance_roles_from_idx_lists,
    update_role_lists,
    update_stages,
)

# 设置日志
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

def count_words(text: str) -> int:
    """计算文本中的单词数"""
    if not isinstance(text, str) or not text.strip():
        return 0
    # 简单的单词计数，按空格分割
    return len(text.split())

def check_brackets_matching(text: str) -> bool:
    """检查括号是否匹配
    
    Args:
        text: 待检查的文本
    
    Returns:
        bool: 括号是否匹配
    """
    if not text:
        return True
    
    stack = []
    pairs = {'(': ')', '[': ']', '{': '}'}
    
    for char in text:
        if char in pairs:
            stack.append(char)
        elif char in pairs.values():
            if not stack:
                return False
            if pairs[stack[-1]] != char:
                return False
            stack.pop()
    
    return len(stack) == 0

def validate_substance_structure(substances: list, item_id: str) -> tuple:
    """验证 substances 数组的基础结构
    
    检查规则:
    1. idx 必须从 0 开始连续递增
    2. idx 不能重复
    3. 必填字段：idx, content, chemical_name, is_identifier, role
    4. 只能包含允许的字段（可以缺少可选字段，但不能有额外字段）
    5. content 有效性（仅 warning）
    
    Args:
        substances: substances 数组
        item_id: 条目的ID（用于日志）
    
    Returns:
        tuple: (是否通过, 是否有 warning)
    """
    if not isinstance(substances, list):
        logger.warning(f"❌ Item {item_id}: 'substances' is not a list")
        return False, False
    
    if len(substances) == 0:
        logger.warning(f"❌ Item {item_id}: 'substances' is empty")
        return False, False
    
    has_warning = False
    seen_idx = set()
    allowed_fields = {'idx', 'content', 'amount', 'chemical_name', 'is_identifier', 
                      'equivalence', 'mmol', 'role', 'smiles', 'smiles_std', 'smiles_src'}
    required_fields = {'idx', 'content', 'chemical_name', 'is_identifier', 'role'}
    valid_roles = {'reactant', 'catalyst', 'reagent', 'solvent'}
    
    for i, substance in enumerate(substances):
        if not isinstance(substance, dict):
            logger.warning(f"❌ Item {item_id}: substance at position {i} is not a dict")
            return False, has_warning
        
        # 检查 idx
        idx = substance.get('idx')
        if idx is None:
            logger.warning(f"❌ Item {item_id}: substance at position {i} missing 'idx' field")
            return False, has_warning
        
        if not isinstance(idx, int):
            logger.warning(f"❌ Item {item_id}: substance idx {idx} is not an integer")
            return False, has_warning
        
        # 检查 idx 连续性
        if idx != i:
            logger.warning(f"❌ Item {item_id}: substance idx {idx} at position {i} (expected {i})")
            return False, has_warning
        
        # 检查 idx 唯一性
        if idx in seen_idx:
            logger.warning(f"❌ Item {item_id}: duplicate idx {idx} in substances")
            return False, has_warning
        seen_idx.add(idx)
        
        # 检查必填字段
        missing_fields = required_fields - set(substance.keys())
        if missing_fields:
            logger.warning(f"❌ Item {item_id}: substance idx {idx} missing required fields: {missing_fields}")
            return False, has_warning
        
        # 检查额外字段
        extra_fields = set(substance.keys()) - allowed_fields
        if extra_fields:
            logger.warning(f"❌ Item {item_id}: substance idx {idx} has extra fields: {extra_fields}")
            return False, has_warning
        
        # 检查 content 有效性（仅 warning，不做任何修改）
        content = substance.get('content', '')
        if not content or not isinstance(content, str):
            logger.warning(f"⚠️ Item {item_id}: substance idx {idx} has empty or invalid content")
            has_warning = True
        # 注意：不再对 content 做任何清空处理，保留原始内容
        
        # 检查 chemical_name（自动修正）
        chemical_name = substance.get('chemical_name', '')
        if not chemical_name or not isinstance(chemical_name, str):
            # 自动复制 content 到 chemical_name
            content = substance.get('content', '')
            if content:
                logger.warning(f"⚠️ Item {item_id}: substance idx {idx} has empty chemical_name, copying from content: '{content}'")
                substance['chemical_name'] = content
                has_warning = True
            else:
                logger.warning(f"❌ Item {item_id}: substance idx {idx} has empty or invalid chemical_name and content")
                return False, has_warning
        
        # 检查 is_identifier 类型
        is_identifier = substance.get('is_identifier')
        if not isinstance(is_identifier, bool):
            logger.warning(f"❌ Item {item_id}: substance idx {idx} is_identifier is not boolean")
            return False, has_warning
        
        # 检查 role（自动修正无效的 role 为 'reagent'）
        role = substance.get('role', '')
        if role not in valid_roles:
            logger.warning(f"⚠️ Item {item_id}: substance idx {idx} has invalid role: '{role}', converting to 'reagent'")
            substance['role'] = 'reagent'
            has_warning = True
        
        # 检查 equivalence 和 mmol 类型（如果存在）
        if 'equivalence' in substance:
            equiv = substance['equivalence']
            if not isinstance(equiv, (int, float)):
                logger.warning(f"❌ Item {item_id}: substance idx {idx} equivalence is not numeric")
                return False, has_warning
            if equiv < 0:
                logger.warning(f"❌ Item {item_id}: substance idx {idx} equivalence is negative: {equiv}")
                return False, has_warning
        
        if 'mmol' in substance:
            mmol = substance['mmol']
            if not isinstance(mmol, (int, float)):
                logger.warning(f"❌ Item {item_id}: substance idx {idx} mmol is not numeric")
                return False, has_warning
            if mmol < 0:
                logger.warning(f"❌ Item {item_id}: substance idx {idx} mmol is negative: {mmol}")
                return False, has_warning
        
        # 检查 is_identifier=true 时的括号（自动去除）
        if is_identifier and content:
            if content.startswith('(') and content.endswith(')'):
                # 去除外层括号
                cleaned_content = content[1:-1].strip()
                # 同时去除 "example" 或 "Example" 前缀
                if cleaned_content.lower().startswith('example '):
                    cleaned_content = cleaned_content[8:].strip()
                
                logger.warning(f"⚠️ Item {item_id}: substance idx {idx} with is_identifier=true has outer parentheses: '{content}', removing to '{cleaned_content}'")
                substance['content'] = cleaned_content
                substance['chemical_name'] = cleaned_content
                has_warning = True
    
    return True, has_warning

def validate_role_fields(procedure: dict, item_id: str) -> bool:
    """验证角色字段的完整性和一致性
    
    检查规则:
    1. 角色字段必须是数组类型
    2. 角色字段中的 idx 必须存在于 substances 中
    3. 同一个 idx 不能出现在多个角色字段中（互斥性）
    4. substances 中的每个 idx 必须出现在某个角色字段中（完整性）
    5. substance 的 role 必须与其所在的角色字段一致
    6. reactants 不能为空
    
    Args:
        procedure: procedure 字典
        item_id: 条目的ID（用于日志）
    
    Returns:
        bool: 验证是否通过
    """
    substances = procedure.get('substances', [])
    reactants = procedure.get('reactants', [])
    reagents = procedure.get('reagents', [])
    catalyst = procedure.get('catalyst', [])
    solvent = procedure.get('solvent', [])
    
    # 1. 检查类型
    if not all(isinstance(field, list) for field in [reactants, reagents, catalyst, solvent]):
        logger.warning(f"❌ Item {item_id}: One or more role fields is not a list")
        return False
    
    # 2. 收集 substances 中的 idx 和 role
    substance_indices = set()
    substance_roles = {}
    
    for substance in substances:
        if isinstance(substance, dict):
            idx = substance.get('idx')
            if idx is not None:
                substance_indices.add(idx)
                substance_roles[idx] = substance.get('role', '')
    
    # 3. 收集角色字段中的 idx
    role_field_indices = {
        'reactants': set(reactants),
        'reagents': set(reagents),
        'catalyst': set(catalyst),
        'solvent': set(solvent)
    }
    
    all_role_indices = set()
    for indices in role_field_indices.values():
        all_role_indices.update(indices)
    
    # 4. 检查角色字段中的 idx 是否存在于 substances
    missing_in_substances = all_role_indices - substance_indices
    if missing_in_substances:
        logger.warning(f"❌ Item {item_id}: role fields reference idx {missing_in_substances} that don't exist in substances")
        return False
    
    # 5. 检查互斥性
    seen_indices = {}
    for field_name, indices in role_field_indices.items():
        for idx in indices:
            if idx in seen_indices:
                logger.warning(f"❌ Item {item_id}: idx {idx} appears in both '{seen_indices[idx]}' and '{field_name}'")
                return False
            seen_indices[idx] = field_name
    
    # 6. 检查完整性
    missing_in_roles = substance_indices - all_role_indices
    if missing_in_roles:
        logger.warning(f"❌ Item {item_id}: substances contain idx {missing_in_roles} not referenced in any role field")
        return False
    
    # 7. 检查 role 一致性（自动修正：将 idx 移动到正确的角色列表）
    role_field_mapping = {
        'reactants': 'reactant',
        'reagents': 'reagent',
        'catalyst': 'catalyst',
        'solvent': 'solvent'
    }
    
    # 反向映射：role -> field_name
    role_to_field = {
        'reactant': 'reactants',
        'reagent': 'reagents',
        'catalyst': 'catalyst',
        'solvent': 'solvent'
    }
    
    has_role_mismatch = False
    for field_name, indices in role_field_indices.items():
        expected_role = role_field_mapping[field_name]
        for idx in list(indices):  # 使用 list() 创建副本，避免修改时出错
            actual_role = substance_roles.get(idx, '')
            if actual_role != expected_role:
                logger.warning(f"⚠️ Item {item_id}: idx {idx} has role '{actual_role}' but appears in '{field_name}', moving to correct field")
                has_role_mismatch = True
                
                # 从当前角色列表中移除
                if idx in procedure[field_name]:
                    procedure[field_name].remove(idx)
                
                # 添加到正确的角色列表
                correct_field = role_to_field.get(actual_role)
                if correct_field and idx not in procedure[correct_field]:
                    procedure[correct_field].append(idx)
    
    # 如果有修正，重新收集角色字段索引
    if has_role_mismatch:
        role_field_indices = {
            'reactants': set(procedure.get('reactants', [])),
            'reagents': set(procedure.get('reagents', [])),
            'catalyst': set(procedure.get('catalyst', [])),
            'solvent': set(procedure.get('solvent', []))
        }
        # 更新 reactants 变量（使用修正后的值）
        reactants = procedure.get('reactants', [])
    
    # 8. 检查 reactants 非空
    if not reactants or len(reactants) == 0:
        logger.warning(f"❌ Item {item_id}: reactants is empty")
        return False
    
    return True

def validate_products(procedure: dict, item_id: str, main_iupac_name: str) -> tuple:
    """验证 products 数组
    
    检查规则:
    1. products 必须非空
    2. 必填字段：content, chemical_name, is_identifier
    3. 只能包含允许的字段
    4. products 与 substances 不能重叠
    5. yield_ratio 不能超过 100%
    6. product chemical_name 应与主分子 iupac_name 一致（不一致则修正并 warning）
    
    Args:
        procedure: procedure 字典
        item_id: 条目的ID（用于日志）
        main_iupac_name: 主分子的 iupac_name
    
    Returns:
        tuple: (是否通过, 是否有修改)
    """
    products = procedure.get('products', [])
    substances = procedure.get('substances', [])
    
    # 1. 检查非空
    if not products or not isinstance(products, list) or len(products) == 0:
        logger.warning(f"❌ Item {item_id}: products is empty")
        return False, False
    
    has_modification = False
    allowed_fields = {'content', 'production', 'yield_ratio', 'conversion_rate', 
                      'stereo_selectivity', 'ee', 'dr', 'rr', 'appearance', 
                      'chemical_name', 'is_identifier', 'smiles', 'smiles_std', 'smiles_src'}
    required_fields = {'content', 'chemical_name', 'is_identifier'}
    
    # 收集 substances 的 content 和 chemical_name
    substance_names = set()
    for substance in substances:
        if isinstance(substance, dict):
            if substance.get('content'):
                substance_names.add(substance['content'].strip().lower())
            if substance.get('chemical_name'):
                substance_names.add(substance['chemical_name'].strip().lower())
    
    for i, product in enumerate(products):
        if not isinstance(product, dict):
            logger.warning(f"❌ Item {item_id}: product at position {i} is not a dict")
            return False, has_modification
        
        # 2. 检查必填字段（自动修正：从 content 复制到 chemical_name）
        missing_fields = required_fields - set(product.keys())
        if missing_fields:
            # 如果缺少 chemical_name，尝试从 content 复制
            if 'chemical_name' in missing_fields and 'content' in product:
                content = product.get('content', '').strip()
                if content:
                    logger.warning(f"⚠️ Item {item_id}: product at position {i} missing chemical_name, copying from content: '{content}'")
                    product['chemical_name'] = content
                    missing_fields.remove('chemical_name')
                    has_modification = True
            
            # 如果还有其他必填字段缺失，返回错误
        if missing_fields:
            logger.warning(f"❌ Item {item_id}: product at position {i} missing required fields: {missing_fields}")
            return False, has_modification
        
        # 3. 检查额外字段（自动删除）
        extra_fields = set(product.keys()) - allowed_fields
        if extra_fields:
            logger.warning(f"⚠️ Item {item_id}: product at position {i} has extra fields: {extra_fields}, removing them")
            for field in extra_fields:
                del product[field]
            has_modification = True
        
        # 4. 检查与 substances 重叠（仅 warning）
        product_content = product.get('content', '').strip().lower()
        product_chem_name = product.get('chemical_name', '').strip().lower()
        
        if product_content in substance_names or product_chem_name in substance_names:
            logger.warning(f"⚠️ Item {item_id}: product at position {i} overlaps with substances")
            # 不过滤，仅警告
        
        # 5. 检查 yield_ratio
        yield_ratio = product.get('yield_ratio', '')
        if yield_ratio and isinstance(yield_ratio, str):
            # 提取数字
            import re
            match = re.search(r'(\d+(?:\.\d+)?)', yield_ratio)
            if match:
                yield_value = float(match.group(1))
                if yield_value > 100:
                    logger.warning(f"⚠️ Item {item_id}: product yield_ratio {yield_ratio} exceeds 100%, capping at 100%")
                    product['yield_ratio'] = '100%'
                    has_modification = True
        
        # 6. 检查 chemical_name 与 main_iupac_name 一致性（静默同步）
        if main_iupac_name and main_iupac_name.strip():
            if product_chem_name != main_iupac_name.strip().lower():
                # 直接同步，不报 warning
                product['chemical_name'] = main_iupac_name
                has_modification = True
    
    return True, has_modification

def validate_stages(procedure: dict, item_id: str) -> None:
    """验证 stages 数组（仅 warning）
    
    检查规则:
    1. stages 应该非空
    2. stage_id 应该连续
    3. stage substances 中的 idx 应该存在于顶层 substances
    4. actions 结构检查（如果存在）
    
    Args:
        procedure: procedure 字典
        item_id: 条目的ID（用于日志）
    """
    stages = procedure.get('stages', [])
    
    if not stages or not isinstance(stages, list) or len(stages) == 0:
        logger.warning(f"⚠️ Item {item_id}: stages is empty")
        return
    
    substances = procedure.get('substances', [])
    substance_indices = {s.get('idx') for s in substances if isinstance(s, dict) and s.get('idx') is not None}
    
    for i, stage in enumerate(stages):
        if not isinstance(stage, dict):
            logger.warning(f"⚠️ Item {item_id}: stage at position {i} is not a dict")
            continue
        
        # 检查 stage_id
        stage_id = stage.get('stage_id', '')
        expected_stage_id = f'stage_{i+1}'
        if stage_id != expected_stage_id:
            logger.warning(f"⚠️ Item {item_id}: stage at position {i} has stage_id '{stage_id}' (expected '{expected_stage_id}')")
        
        # 检查 stage substances
        stage_substances = stage.get('substances', [])
        if isinstance(stage_substances, list):
            for idx in stage_substances:
                if idx not in substance_indices:
                    logger.warning(f"⚠️ Item {item_id}: stage {stage_id} references non-existent idx {idx}")
        
        # 检查 actions（如果存在）
        actions = stage.get('actions', [])
        if actions and isinstance(actions, list):
            for j, action in enumerate(actions):
                if not isinstance(action, dict):
                    logger.warning(f"⚠️ Item {item_id}: stage {stage_id} action at position {j} is not a dict")
                    continue
                
                # 检查必填字段
                if 'action_id' not in action:
                    logger.warning(f"⚠️ Item {item_id}: stage {stage_id} action at position {j} missing action_id")
                elif action['action_id'] != j + 1:
                    logger.warning(f"⚠️ Item {item_id}: stage {stage_id} action_id {action['action_id']} at position {j} (expected {j+1})")
                
                if 'action_type' not in action:
                    logger.warning(f"⚠️ Item {item_id}: stage {stage_id} action at position {j} missing action_type")
                
                if 'action_text' not in action:
                    logger.warning(f"⚠️ Item {item_id}: stage {stage_id} action at position {j} missing action_text")

def validate_chemical_name_quality(procedure: dict, item_id: str) -> None:
    """验证化学名称质量（仅 warning）
    
    检查规则:
    1. 特殊字符检查
    2. 盐比例检查
    3. amount 信息检查
    
    注意：括号匹配检查已移除
    
    Args:
        procedure: procedure 字典
        item_id: 条目的ID（用于日志）
    """
    substances = procedure.get('substances', [])
    
    for substance in substances:
        if not isinstance(substance, dict):
            continue
        
        idx = substance.get('idx', '?')
        chemical_name = substance.get('chemical_name', '')
        
        if not chemical_name:
            continue
        
        # 1. 特殊字符检查
        special_chars = ['&lt;', '&gt;', '&amp;', '&#x27;', '&#39;', '&nbsp;', 
                         '{circumflex over', '{sup ', '{sub ', '\\n', '\\t']
        for char in special_chars:
            if char in chemical_name:
                logger.warning(f"⚠️ Item {item_id}: substance idx {idx} chemical_name contains special character '{char}': '{chemical_name}'")
                break
        
        # 2. 盐比例检查
        import re
        if re.search(r'\(\d+:\d+\)$', chemical_name):
            logger.warning(f"⚠️ Item {item_id}: substance idx {idx} chemical_name ends with salt ratio: '{chemical_name}'")
        
        # 3. amount 信息检查
        if re.search(r'\d+\.?\d*\s*(mg|g|mL|mmol|mol|equiv)', chemical_name):
            logger.warning(f"⚠️ Item {item_id}: substance idx {idx} chemical_name contains amount info: '{chemical_name}'")

def validate_compound_fields(procedure: dict, item_id: str) -> bool:
    """验证化合物字段的完整性和一致性（保留用于向后兼容）
    
    这是旧版本的验证函数，现在调用新的细分验证函数
    
    Args:
        procedure: procedure字典
        item_id: 条目的ID（用于日志）
    
    Returns:
        bool: 验证是否通过
    """
    # 1. 验证 substances 结构
    substances = procedure.get('substances', [])
    structure_valid, has_warning = validate_substance_structure(substances, item_id)
    if not structure_valid:
        return False
    
    # 2. 验证角色字段
    if not validate_role_fields(procedure, item_id):
        return False
    
    # 3. 验证 products
    main_iupac_name = ''  # 这里无法获取主分子的 iupac_name，在 judge 函数中处理
    products_valid, _ = validate_products(procedure, item_id, main_iupac_name)
    if not products_valid:
        return False
    
    # 4. 验证 stages（仅 warning）
    validate_stages(procedure, item_id)
    
    # 5. 验证化学名称质量（仅 warning）
    validate_chemical_name_quality(procedure, item_id)
    
    return True

def judge(jsond: dict) -> tuple:
    """判断单个数据项的有效性
    
    过滤规则：
    1. procedure 字段必须存在
    2. procedure 的单词数必须 >= 10
    3. 如果 procedure 是字典格式（解析后的反应结构）：
       - input 字段必须存在且非空
       - input 列表中至少有一个有效的化学物质（有 content 或 chemical_name）
       - products 字段必须存在且非空
       - products 列表中至少有一个有效的产物（有 content 或 chemical_name）
    4. id 和 iupac_name 至少有一个非空
    5. id 中不能包含空格
    6. iupac_name 不再进行 AI 验证（直接使用原始值，不修正）
    
    Args:
        jsond: 待判断的数据项
    
    Returns:
        tuple: (是否有效, 修正后的iupac_name)
    """
    # 检查procedure字段是否存在
    if 'procedure' not in jsond:
        logger.debug(f"Item missing 'procedure' field: {jsond.get('id', 'unknown')}")
        return False, ''
    
    # 检查 paragraph 字数：小于 3 的直接过滤（过短的 procedure 无实际意义）
    procedure_val = jsond['procedure']
    paragraph_text = ''
    if isinstance(procedure_val, dict):
        paragraph_text = procedure_val.get('paragraph', '')
    elif isinstance(procedure_val, str):
        paragraph_text = procedure_val
    if isinstance(paragraph_text, str) and count_words(paragraph_text) < 3:
        logger.debug(f"Filtered: Item {jsond.get('id', 'unknown')} paragraph too short ({count_words(paragraph_text)} words < 3)")
        return False, ''
    
    # 检查解析后的反应结构（如果procedure是字典格式）
    if isinstance(jsond['procedure'], dict):
        # 1. 检查 substances 字段：必须存在且非空（严格检查）
        substances_field = jsond['procedure'].get('substances', [])
        # 检查 substances 是否为空：None、空列表、或不存在
        if substances_field is None or (isinstance(substances_field, list) and len(substances_field) == 0):
            logger.debug(f"Filtered: Item {jsond.get('id', 'unknown')} has empty 'substances' field")
            return False, ''
        
        # 2. 检查 substances 列表中是否有有效的化学物质
        # 至少要有一个元素包含 content 或 chemical_name 字段
        if isinstance(substances_field, list):
            has_valid_input = False
            for item in substances_field:
                if isinstance(item, dict):
                    content = item.get('content', '').strip()
                    chem_name = item.get('chemical_name', '').strip()
                    if content or chem_name:
                        has_valid_input = True
                        break
            
            if not has_valid_input:
                logger.debug(f"Filtered: Item {jsond.get('id', 'unknown')} has no valid input chemicals in substances")
                return False, ''
        
        # 3. 🔥 新增：检查 reactants 字段是否为空（必须过滤）
        reactants_field = jsond['procedure'].get('reactants', [])
        # 检查 reactants 是否为空：None、空列表、或不存在
        if reactants_field is None or (isinstance(reactants_field, list) and len(reactants_field) == 0):
            logger.debug(f"Filtered: Item {jsond.get('id', 'unknown')} has empty 'reactants' field")
            return False, ''
        
        # 4. 新的详细验证流程
        procedure = jsond['procedure']
        item_id = jsond.get('id', 'unknown')
        
        # 4.1 验证 substances 结构
        structure_valid, has_warning = validate_substance_structure(substances_field, item_id)
        if not structure_valid:
            logger.debug(f"Filtered: Item {item_id} failed substances structure validation")
            return False, ''
        
        # 4.2 验证角色字段
        if not validate_role_fields(procedure, item_id):
            logger.debug(f"Filtered: Item {item_id} failed role fields validation")
            return False, ''
        
        # 4.3 验证 products
        main_iupac_name = jsond.get('iupac_name', '')
        products_valid, has_modification = validate_products(procedure, item_id, main_iupac_name)
        if not products_valid:
            logger.debug(f"Filtered: Item {item_id} failed products validation")
            return False, ''
        
        # 如果 products 被修改（如同步 chemical_name），更新原始数据
        if has_modification:
            jsond['procedure']['products'] = procedure['products']
        
        # 4.4 验证 stages（仅 warning）
        validate_stages(procedure, item_id)
        
        # 4.5 验证化学名称质量（仅 warning）
        validate_chemical_name_quality(procedure, item_id)

    try:
        if not isinstance(jsond, dict):
            logger.warning(f"Invalid input type: {type(jsond)}")
            return False, ""

        # 直接进行字段完整性检查，跳过 AI 验证环节
        # 过滤条件：id字段和iupac_name字段必须存在一个非空
        id_exists = jsond.get('id') and jsond['id'].strip() != ""
        iupac_exists = jsond.get('iupac_name') and jsond['iupac_name'].strip() != ""
        if not (id_exists or iupac_exists):
            return False, ''
        
        # 返回原始的 iupac_name（不通过 AI 修正）
        return True, jsond.get('iupac_name', '')

    except Exception as e:
        logger.error(f"Error processing item: {str(e)}")
        return False, ''

def judge_all(data: list, include_audit=False) -> tuple:
    """处理所有数据
    
    Args:
        data: 待处理的数据列表
    
    Returns:
        tuple: (有效数据列表, 无效数据列表)
    """
    logger.info(f"Processing {len(data)} items...")
    
    # 检查输入数据中是否包含stages字段
    has_stages = False
    if data and isinstance(data[0], dict) and 'procedure' in data[0]:
        if isinstance(data[0]['procedure'], dict) and 'stages' in data[0]['procedure']:
            has_stages = True
            logger.info(f"✓ 检测到新格式数据（包含stages字段）")
    
    originals = copy.deepcopy(data)
    audit = []
    # 顺序处理数据
    results = []
    for item in tqdm(data, desc="Filter处理进度", ncols=100, unit="项"):
        try:
            result = judge(item)
            results.append(result)
        except Exception as item_error:
            logger.warning(f"处理单个项目失败: {item_error}")
            results.append((False, ''))

    # 分离有效和无效数据
    valid_data = []
    invalid_data = []

    for is_valid, item, original in zip(results, data, originals):
        if is_valid[0]:
            item['iupac_name'] = is_valid[1]
            # 应用后处理规则
            processed_items = process_item(item)
            for pi in processed_items:
                try:
                    fix_substance_quality_issues(pi)
                except Exception as qe:
                    logger.debug("fix_substance_quality_issues error: %s", qe)
            valid_data.extend(processed_items)
            audit.append({"original": original, "valid": True, "outputs": copy.deepcopy(processed_items), "reason": None})
        else:
            invalid_data.append(item)
            audit.append({"original": original, "valid": False, "outputs": [], "reason": "native_quality_filter"})

    logger.info(f"Results: {len(valid_data)} valid items, {len(invalid_data)} invalid items")
    
    # 验证输出数据中stages字段是否被保留
    if has_stages and valid_data:
        if isinstance(valid_data[0].get('procedure'), dict) and 'stages' in valid_data[0]['procedure']:
            logger.info(f"✓ stages字段已成功保留在输出数据中")
        else:
            logger.warning(f"⚠ stages字段在处理过程中丢失了！")

    return (valid_data, invalid_data, audit) if include_audit else (valid_data, invalid_data)

def process_item(item):
    """处理单个数据项的后处理规则
    
    Args:
        item: 需要处理的数据项
    
    Returns:
        list: 处理后的数据项列表（可能包含多个item）
    """
    # 创建item的深拷贝以避免修改原始数据
    processed_items = []
    
    # 1. 替换中文引号为英文引号
    if isinstance(item.get('id'), str):
        item['id'] = item['id'].replace('’', '\'').replace('‘', '\'').replace('′', '\'')
    if isinstance(item.get('iupac_name'), str):
        item['iupac_name'] = item['iupac_name'].replace('’', '\'').replace('‘', '\'').replace('′', '\'')
    
    # 2. 去除横杠前后的空格
    if isinstance(item.get('iupac_name'), str):
        item['iupac_name'] = re.sub(r'\s*-\s*', '-', item['iupac_name'])
    
    # 3. 处理13C-和14C-的情况
    if isinstance(item.get('id'), str):
        item['id'] = re.sub(r'13C-', '[13C]-', item['id'])
        item['id'] = re.sub(r'14C-', '[14C]-', item['id'])
    
    # 4. 处理` and `的情况
    if isinstance(item.get('iupac_name'), str) and ' and ' in item['iupac_name']:
        iupac_names = item['iupac_name'].split(' and ')
        for iupac_name in iupac_names:
            new_item = item.copy()
            new_item['iupac_name'] = iupac_name.strip()
            processed_items.append(new_item)
    else:
        processed_items.append(item)
    

    
    return processed_items



def has_iupac_name(item):
    """检查记录是否有iupac_name"""
    return item.get('iupac_name') and len(item.get('iupac_name', '').strip()) > 0

# def deduplicate_by_id(data_list):
#     """根据 ID + IUPAC_NAME 组合去重
#     规则：
#     1. 按 id + iupac_name 组合分组（多步合成中不同步骤有相同id但不同iupac_name，应保留）
#     2. 如果组合完全相同（id和iupac_name都一样）：保留最后一个记录
#     3. 保持原始顺序不变
    
#     Args:
#         data_list: 需要去重的数据列表
    
#     Returns:
#         list: 去重后的数据列表（保持原始顺序）
#     """
#     if not data_list:
#         return data_list
    
#     # 按 id + iupac_name 组合分组，同时记录原始索引
#     grouped_records = {}
    
#     for idx, item in enumerate(data_list):
#         id_val = item.get('id', '').strip()
#         iupac_val = item.get('iupac_name', '').strip()
        
#         # 使用 id + iupac_name 的组合作为唯一标识
#         # 这样多步合成中不同步骤（相同id但不同iupac_name）不会被误删
#         if id_val or iupac_val:
#             combined_key = f"{id_val}|||{iupac_val}"
#         else:
#             # 如果都没有，使用索引作为唯一标识，这样每个记录都会被保留
#             combined_key = f"__no_key_{idx}__"
        
#         if combined_key not in grouped_records:
#             grouped_records[combined_key] = []
        
#         grouped_records[combined_key].append((idx, item))
    
#     # 记录每个组合应该保留的记录索引
#     selected_indices = set()
    
#     for combined_key, records in grouped_records.items():
#         # 按索引倒序排序（从后往前）
#         records.sort(key=lambda x: x[0], reverse=True)
        
#         # 保留最后一条记录（索引最大的）
#         selected_idx = records[0][0]
#         selected_indices.add(selected_idx)
    
#     # 按原始顺序构建结果，只包含被选中的记录
#     deduplicated_data = []
#     for idx, item in enumerate(data_list):
#         if idx in selected_indices:
#             deduplicated_data.append(item)
    
#     return deduplicated_data

# def deduplicate_by_iupac_name(data_list):
#     """根据 iupac_name 去重
#     规则：
#     1. 按 iupac_name 分组（去除空格，忽略大小写）
#     2. 如果多个记录有相同的 iupac_name：
#        - 删除 id 为空的记录
#        - 保留所有有 id 的记录（即使 id 不同也都保留）
#        - 如果都没有 id，保留最后一个记录
#     3. 保持原始顺序不变
    
#     Args:
#         data_list: 需要去重的数据列表
    
#     Returns:
#         list: 去重后的数据列表（保持原始顺序）
#     """
#     if not data_list:
#         return data_list
    
#     # 按 iupac_name 分组，同时记录原始索引
#     grouped_records = {}
    
#     for idx, item in enumerate(data_list):
#         iupac_name = item.get('iupac_name', '').strip()
        
#         # 如果没有 iupac_name，使用索引作为唯一标识，这样每个记录都会被保留
#         if not iupac_name:
#             iupac_key = f"__no_iupac_{idx}__"
#         else:
#             # 标准化 iupac_name：去除所有空格，转换为小写
#             iupac_key = iupac_name.replace(' ', '').lower()
        
#         if iupac_key not in grouped_records:
#             grouped_records[iupac_key] = []
        
#         grouped_records[iupac_key].append((idx, item))
    
#     # 记录每个 iupac_name 应该保留的记录索引
#     selected_indices = set()
    
#     for iupac_key, records in grouped_records.items():
#         # 如果只有一条记录，直接保留
#         if len(records) == 1:
#             selected_indices.add(records[0][0])
#             continue
        
#         # 检查是否有记录包含 id
#         records_with_id = [(idx, record) for idx, record in records 
#                           if record.get('id') and record['id'].strip() != ""]
#         records_without_id = [(idx, record) for idx, record in records 
#                              if not record.get('id') or record['id'].strip() == ""]
        
#         # 如果有 id 的记录存在，保留所有有 id 的记录，去掉 id 为空的记录
#         if records_with_id:
#             # 保留所有有 id 的记录（即使 id 不同）
#             for idx, record in records_with_id:
#                 selected_indices.add(idx)
#         else:
#             # 如果都没有 id，保留最后一个
#             records_without_id.sort(key=lambda x: x[0], reverse=True)
#             selected_idx = records_without_id[0][0]
#             selected_indices.add(selected_idx)
    
#     # 按原始顺序构建结果，只包含被选中的记录
#     deduplicated_data = []
#     for idx, item in enumerate(data_list):
#         if idx in selected_indices:
#             deduplicated_data.append(item)
    
#     return deduplicated_data

# ========================================================================
# Substance quality fixes (ported from patch_stage5_data_p4.py)
# ========================================================================

_INERT_GAS_NAMES = frozenset({
    "nitrogen", "argon", "n2", "ar", "nitrogen gas", "argon gas",
})
_INERT_GAS_SMILES = frozenset({"[N]=[N]", "N#N", "[Ar]"})


def _canonical(smi: str):
    from rdkit import Chem
    if not smi:
        return None
    mol = Chem.MolFromSmiles(smi.strip())
    return Chem.MolToSmiles(mol) if mol else None


def _is_inert_gas(sub: dict) -> bool:
    content = (sub.get("content") or "").strip().lower()
    chem = (sub.get("chemical_name") or "").strip().lower()
    if content in _INERT_GAS_NAMES or chem in _INERT_GAS_NAMES:
        return True
    smi = (sub.get("smiles_std") or "").strip()
    if smi:
        c = _canonical(smi)
        if c and c in _INERT_GAS_SMILES:
            return True
    return False


def _merge_duplicate_substances(proc: dict) -> None:
    """Merge substances sharing the same content (case-insensitive) or canonical SMILES."""
    substances = proc.get("substances")
    if not isinstance(substances, list) or len(substances) < 2:
        return

    idx_remap: dict = {}
    to_remove: set = set()

    # Pass 1: group by content
    content_groups: dict = {}
    for s in substances:
        key = (s.get("content") or "").strip().lower()
        if key:
            content_groups.setdefault(key, []).append(s)

    for group in content_groups.values():
        if len(group) <= 1:
            continue
        keep = group[0]
        amounts = []
        for s in group:
            a = (s.get("amount") or "").strip()
            if a and a not in amounts:
                amounts.append(a)
        if len(amounts) > 1:
            keep["amount"] = " / ".join(amounts)
        total_mmol = sum(float(s.get("mmol") or 0) for s in group)
        if total_mmol > 0:
            keep["mmol"] = round(total_mmol, 6)
        for s in group[1:]:
            idx_remap[s["idx"]] = keep["idx"]
            to_remove.add(s["idx"])

    # Pass 2: same canonical SMILES but different name
    remaining = [s for s in substances if s["idx"] not in to_remove]
    smiles_groups: dict = {}
    for s in remaining:
        smi = (s.get("smiles_std") or "").strip()
        if smi:
            c = _canonical(smi)
            if c:
                smiles_groups.setdefault(c, []).append(s)

    for group in smiles_groups.values():
        if len(group) <= 1:
            continue
        keep = group[0]
        amounts = []
        for s in group:
            a = (s.get("amount") or "").strip()
            if a and a not in amounts:
                amounts.append(a)
        if len(amounts) > 1:
            keep["amount"] = " / ".join(amounts)
        for s in group[1:]:
            idx_remap[s["idx"]] = keep["idx"]
            to_remove.add(s["idx"])

    if not to_remove:
        return
    proc["substances"] = [s for s in substances if s["idx"] not in to_remove]
    update_role_lists(proc, idx_remap, to_remove)
    update_stages(proc, idx_remap, to_remove)


def fix_substance_quality_issues(item: dict) -> None:
    """Substance quality fixes with optional ``actions``-gated steps.

    **Always** runs ``compact_reindex_procedure`` at the end so ``substances[].idx``
    are contiguous ``0..n-1`` (and role lists / stage idx refs / ``action_text``
    ``$N$`` propagate when present — see ``procedure_utils.compact_reindex_procedure``).

    Role sync, dedup, inert removal, rebuild of ``stages[].substances`` from
    ``action_text``, and orphan removal run **only** when some stage dict
    contains an ``actions`` key and ``substances`` is non-empty.
    """
    proc = item.get("procedure")
    if not isinstance(proc, dict):
        return
    substances = proc.get("substances")
    if not isinstance(substances, list):
        return

    if procedure_has_actions_field(proc) and len(substances) > 0:
        sync_substance_roles_from_idx_lists(proc)

        _merge_duplicate_substances(proc)

        inert_to_remove: set = set()
        for s in proc.get("substances", []):
            idx = s.get("idx")
            if not isinstance(idx, int):
                continue
            if _is_inert_gas(s):
                logger.debug("Removing inert gas: %s", s.get("content"))
                inert_to_remove.add(idx)
        if inert_to_remove:
            remove_substances_by_idxs(proc, inert_to_remove)

        compact_reindex_procedure(proc)
        rebuild_stage_substances_from_actions(proc)
        remove_orphan_substances(proc)

    compact_reindex_procedure(proc)


def get_folder_name(file_path: str) -> str:
    """从文件路径中提取文件名（不含扩展名）"""
    return os.path.splitext(os.path.basename(file_path))[0]

def filter_identity():
    return {"schema": "dev-check-v1", "implementation": file_digest(Path(__file__)),
            "procedure_utils": file_digest(Path(__file__).resolve().parents[1] / "procedure_utils.py")}


def filter_json(file_path: str, output_dir: str, max_concurrent: int = 30, min_text_length: int = 200, max_id_length: int = 20):
    """主处理函数
    
    Args:
        file_path: 输入JSON文件路径
        output_dir: 输出目录路径
        max_concurrent: 最大并发数（已废弃，保留以兼容接口）
        min_text_length: procedure文本长度的最小值（已废弃，保留以兼容接口）
        max_id_length: id的最大长度（已废弃，保留以兼容接口）
        
    Returns:
        str: 输出文件路径
    """
    try:
        # 转换Path对象为字符串
        if isinstance(file_path, Path):
            file_path = str(file_path)
        if isinstance(output_dir, Path):
            output_dir = str(output_dir)
            
        # 确保输出目录存在
        os.makedirs(output_dir, exist_ok=True)

        logger.info(f"Processing file: {file_path}")

        # 获取文件夹名称作为输出文件名
        folder_name = get_folder_name(file_path)
        logger.info(f"Using folder name: {folder_name}")

        # 读取数据
        data = load_json_safe(file_path)
        if data is None:
            raise ValueError("Failed to load input file")

        if not isinstance(data, list):
            raise ValueError("Input data must be a list")

        logger.info(f"Loaded {len(data)} items")

        # 处理数据
        valid_data, invalid_data, audit = judge_all(data, include_audit=True)
        # 去重处理
        if valid_data:
            # 🔥 ID 去重已禁用：允许出现多条 id 相同的数据
            # valid_data = deduplicate_by_id(valid_data)
            # logger.info(f"After ID deduplication: {len(valid_data)} items")
            # 🔥 IUPAC 去重已禁用：允许出现多条 IUPAC 相同的数据
            # valid_data = deduplicate_by_iupac_name(valid_data)
            # logger.info(f"After IUPAC name deduplication: {len(valid_data)} items")
            pass  # 去重逻辑已禁用，保留 if 语句块结构

        write_json(Path(output_dir) / (folder_name + "_audit.json"), {
            "identity": filter_identity(), "records": audit,
            "before_deduplication": valid_data, "after_name_deduplication": valid_data,
            "deduplication_enabled": False,
        })
        output_file = os.path.join(output_dir, f"{folder_name}.json")

        # 保存有效数据（即使为空列表也保存，确保文件存在）
        if not save_json_safe(valid_data if valid_data else [], output_file):
            logger.error(f"Failed to save valid data to: {output_file}")
            raise IOError(f"Failed to save output file: {output_file}")
        else:
            logger.info(f"Saved valid data to: {output_file} ({len(valid_data)} items)")

        # 记录无效数据到日志
        if invalid_data:
            logger.info(f"Filtered out {len(invalid_data)} invalid items")
            if logger.level <= logging.DEBUG:
                for item in invalid_data:
                    logger.debug(json.dumps(item, ensure_ascii=False))

        return output_file

    except Exception as e:
        logger.error(f"Error processing file: {str(e)}")
        raise

def main():
    import argparse

    parser = argparse.ArgumentParser(description="过滤JSON文件中的数据条目")
    parser.add_argument('input_file', type=str, help='输入JSON文件路径')
    parser.add_argument('output_dir', type=str, help='输出目录路径')
    parser.add_argument('--max_concurrent', type=int, default=30,
                       help='最大并发数')
    parser.add_argument('--min_text_length', type=int, default=200,
                       help='procedure文本长度的最小值')
    parser.add_argument('--max_id_length', type=int, default=20,
                       help='id的最大长度')

    args = parser.parse_args()

    # 运行处理函数
    filter_json(
        args.input_file,
        args.output_dir,
        args.max_concurrent
    )

if __name__ == "__main__":
    main()