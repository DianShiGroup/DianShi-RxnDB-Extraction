import os
import shutil
import contextvars
from ...utils.artifact_cache import cache, cached_chat, current_runtime, file_digest, write_json
_cross_record = contextvars.ContextVar("stage4_cross_record_mapping", default=True)
_idt_structures = contextvars.ContextVar("stage4_idt_structures", default=True)
_async_runner = contextvars.ContextVar("stage4_async_runner", default=None)
import json
import subprocess
import re
import time
import logging
import httpx
import urllib3
from pathlib import Path
from dianshi_rxndb.paths import REPO_ROOT
from typing import List, Dict, Any, Optional, Set
from concurrent.futures import ThreadPoolExecutor, as_completed

from rdkit import Chem
from tqdm import tqdm
from datetime import datetime
import openai
import asyncio

from ...utils.common import setup_logger, load_json, save_json, ensure_dir
from ...core.config import config

# ============================================================
# Token 统计功能（参考 reaction_extractor.py）
# ============================================================
ENABLE_TOKEN_STATS = config.get("distill.enable_token_stats", False)

if ENABLE_TOKEN_STATS:
    from dianshi_rxndb.tokenization.counter import init_token_counter, record_deepseek_call, save_token_stats, print_token_summary, get_token_counter
    # 初始化token计数器
    init_token_counter(verbose=True)
    
    def record_api_call(prompt: str, response_text: str, source_file: str):
        """记录API调用（仅在启用token stats时）"""
        record_deepseek_call(prompt, response_text, source_file)
    
    def get_token_counter_instance():
        """获取token counter实例（仅在启用token stats时）"""
        return get_token_counter()
else:
    # 简单的token counter替代品（使用估算方法，不记录统计）
    class SimpleTokenCounter:
        """简单的token计数器，使用估算方法，不记录统计信息"""
        def count_tokens(self, text: str) -> int:
            """计算文本的token数量（估算方法）"""
            if not text or not text.strip():
                return 1
            # 估算方法：中文字符按1:1计算，英文按4:1计算
            chinese_chars = sum(1 for char in text if '\u4e00' <= char <= '\u9fff')
            other_chars = len(text) - chinese_chars
            estimated_tokens = chinese_chars + max(1, other_chars // 4)
            return estimated_tokens
    
    _simple_token_counter = SimpleTokenCounter()
    
    def record_api_call(prompt: str, response_text: str, source_file: str):
        """空函数，不记录API调用"""
        pass
    
    def get_token_counter_instance():
        """返回简单的token counter实例"""
        return _simple_token_counter

# ============================================================
# 辅助函数：统一设置 SMILES 字段
# ============================================================

def set_smiles_fields(target: Dict, smiles: str, smiles_std: str, source: str, is_main_molecule: bool = True):
    """统一设置 SMILES 相关字段
    
    Args:
        target: 目标字典（主分子的 entry 或 procedure 中的 item）
        smiles: 原始 SMILES
        smiles_std: 标准化 SMILES
        source: SMILES 来源
        is_main_molecule: 是否是主分子
    """
    if is_main_molecule:
        # 主分子：使用 smiles_from_txt 字段
        target['smiles_from_txt'] = smiles
        target['smiles_from_txt_std'] = smiles_std
        target['smiles_src'] = source
    else:
        # 非主分子（procedure 中的化合物）：直接使用 smiles 字段
        target['smiles'] = smiles
        target['smiles_std'] = smiles_std
        target['smiles_src'] = source

# ============================================================
# DeepSeek API 配置和客户端创建（复制自 reaction_extractor.py）
# ============================================================

def get_deepseek_config_for_iupac(model_name=None):
    from ..text.reaction_extractor import get_deepseek_config
    return get_deepseek_config(model_name)

def create_deepseek_client_for_iupac(model_name: str = None) -> openai.AsyncOpenAI:
    """创建DeepSeek AsyncOpenAI客户端（IUPAC转换专用）
    
    Args:
        model_name: 模型名称
    
    Returns:
        AsyncOpenAI客户端实例
    """
    deepseek_config = get_deepseek_config_for_iupac(model_name)
    disable_proxy = deepseek_config.get("disable_proxy", False)
    
    # 从配置文件读取 LLM 超时时间
    llm_timeout = config.get("distill.llm_timeout", 600.0)
    
    # 创建异步HTTP客户端
    async_http_client = httpx.AsyncClient(
        verify=True,
        timeout=httpx.Timeout(llm_timeout),
        limits=httpx.Limits(max_keepalive_connections=100, max_connections=200),
        trust_env=not disable_proxy
    )
    
    client = openai.AsyncOpenAI(
        base_url=deepseek_config["base_url"],
        api_key=deepseek_config["api_key"],
        timeout=llm_timeout,
        max_retries=0,
        http_client=async_http_client
    )
    
    return client

def parse_response_to_dict_for_iupac(response_text: str) -> tuple[int, Dict]:
    """将response结果解析为字典格式（IUPAC转换专用）
    
    Returns:
        tuple: (状态值, 数据)
            状态值 0: 成功
            状态值 1: 失败且需要重试
            状态值 2: 失败且无需重试
    """
    if not response_text or not response_text.strip():
        return 2, {}

    # 清理文本 - 移除 markdown 代码块标记
    cleaned_text = response_text.strip()
    cleaned_text = re.sub(r'^```json\s*', '', cleaned_text)
    cleaned_text = re.sub(r'^```\s*', '', cleaned_text)
    cleaned_text = re.sub(r'\s*```$', '', cleaned_text)
    cleaned_text = cleaned_text.strip()
    
    # 尝试提取 JSON 内容
    first_bracket = min(
        (cleaned_text.find('[') if cleaned_text.find('[') != -1 else len(cleaned_text)),
        (cleaned_text.find('{') if cleaned_text.find('{') != -1 else len(cleaned_text))
    )
    
    if first_bracket < len(cleaned_text):
        if cleaned_text[first_bracket] == '[':
            last_bracket = cleaned_text.rfind(']')
            if last_bracket != -1:
                cleaned_text = cleaned_text[first_bracket:last_bracket+1]
        elif cleaned_text[first_bracket] == '{':
            last_bracket = cleaned_text.rfind('}')
            if last_bracket != -1:
                cleaned_text = cleaned_text[first_bracket:last_bracket+1]

    # 尝试解析JSON
    try:
        result = json.loads(cleaned_text)
        return 0, result
    except json.JSONDecodeError as e:
        if "Expecting property name" in str(e) or "Expecting value" in str(e):
            return 2, {}
        return 1, {}

async def call_llm_for_iupac(model: str, prompt: str, client: openai.AsyncOpenAI, source_file: str = "structure_resolver") -> tuple[str, int]:
    """使用 DeepSeek 模型调用 LLM（IUPAC转换专用）
    
    Args:
        model: 模型名称
        prompt: 完整的提示词
        client: AsyncOpenAI客户端实例
        source_file: 来源文件名（用于token统计）
    
    Returns:
        tuple: (API响应文本, HTTP状态码)
    """
    logger = logging.getLogger('IUPACConverter')
    
    system_message = (
        "You are an expert in the field of chemical literature. "
        "CRITICAL: Your response MUST contain ONLY valid JSON format. "
        "Do NOT include any explanatory text, comments, or markdown formatting. "
        "Return ONLY the raw JSON array or object as specified in the prompt."
    )
    
    try:
        deepseek_config = get_deepseek_config_for_iupac(model)
        
        messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": prompt}
        ]
        
        # 异步调用 API
        response_text = await cached_chat(client, {
            "model": deepseek_config["model"], "messages": messages,
            "max_tokens": 8192, "temperature": 0,
        })
        
        # 🔥 记录 API 调用（用于 token 统计）
        record_api_call(prompt, response_text, source_file)
        
        return response_text, 200
    
    except Exception as e:
        logger.error(f"API请求失败: {str(e)}")
        http_status = 999
        
        if hasattr(e, 'status_code') and e.status_code is not None:
            http_status = e.status_code
        elif hasattr(e, 'response'):
            response = e.response
            if hasattr(response, 'status_code') and response.status_code is not None:
                http_status = response.status_code
        
        return "", http_status

# ============================================================
# 原有的工具函数
# ============================================================

def standardize_smiles(smiles: str) -> str:
    """使用RDKit标准化SMILES字符串"""
    if not smiles:
        return ""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return ""
        return Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
    except:
        return ""

def standardize_temperature(temp_str: str) -> str:
    """标准化温度字符串，将°C、°F等替换为degC、degF
    
    Args:
        temp_str: 原始温度字符串
        
    Returns:
        str: 标准化后的温度字符串
    """
    if not temp_str or not isinstance(temp_str, str):
        return temp_str
    
    # 替换各种温度符号为deg格式
    standardized = temp_str
    
    # 处理各种可能的格式（从特殊符号转为degC/degF格式）
    patterns = [
        (r'°C', 'degC'),
        (r'℃', 'degC'),
        (r'°F', 'degF'),
        (r'℉', 'degF'),
        (r'°K', 'K'),
        # 保持已有的degC格式不变（但统一为无空格）
        (r'deg\s+C', 'degC'),
        (r'deg\s+F', 'degF'),
        (r'deg\s+K', 'K'),
    ]
    
    for pattern, replacement in patterns:
        standardized = re.sub(pattern, replacement, standardized)
    
    return standardized

def is_valid_smiles(smiles: str) -> bool:
    if not isinstance(smiles, str) or not smiles.strip() or any(c.isspace() for c in smiles):
        return False
    try:
        return Chem.MolFromSmiles(smiles) is not None
    except Exception:
        return False

# CIR功能已移除，现在使用OPSIN进行转换

def generate_name_variants(name: str) -> List[str]:
    """生成化学名称的变体列表，用于重试转换
    
    当原始名称转换失败时，尝试以下变体：
    1. 原始名称
    2. 去掉所有空格
    3. 用连字符替换空格
    4. 去掉多余空格（多个空格变一个）
    
    Args:
        name: 原始化学名称
        
    Returns:
        List[str]: 名称变体列表（不重复）
    """
    if not name or not isinstance(name, str):
        return []
    
    name = name.strip()
    variants = [name]  # 原始名称
    
    # 如果名称包含空格，生成变体
    if ' ' in name:
        # 变体1：去掉所有空格
        no_space = name.replace(' ', '')
        if no_space and no_space not in variants:
            variants.append(no_space)
        
        # 变体2：用连字符替换空格
        hyphen_replaced = name.replace(' ', '-')
        if hyphen_replaced and hyphen_replaced not in variants:
            variants.append(hyphen_replaced)
        
        # 变体3：规范化空格（多个空格变一个）
        normalized = ' '.join(name.split())
        if normalized and normalized not in variants:
            variants.append(normalized)
        
        # 变体4：去掉数字和字母之间的空格（如 "ethyl 2-chloro" -> "ethyl 2-chloro" 保持不变，但 "2 -chloro" -> "2-chloro"）
        # 处理类似 "1 H-" 变成 "1H-" 的情况
        import re
        digit_letter_fixed = re.sub(r'(\d)\s+([A-Za-z])', r'\1\2', name)
        if digit_letter_fixed and digit_letter_fixed not in variants:
            variants.append(digit_letter_fixed)
        
        # 变体5：去掉连字符周围的空格（如 "ethyl - chloro" -> "ethyl-chloro"）
        hyphen_fixed = re.sub(r'\s*-\s*', '-', name)
        if hyphen_fixed and hyphen_fixed not in variants:
            variants.append(hyphen_fixed)
    
    return variants


def convert_name_to_smiles(name: str, opsin_jar: str, timeout: int = 60, use_pubchem: bool = True) -> Optional[str]:
    """
    使用OPSIN和PubChemPy将化合物名称转换为SMILES
    
    包含重试机制：
    1. 如果原始名称转换失败且包含空格，会尝试多种变体
    2. 如果超时，会自动重试最多2次
    
    Args:
        name: 化合物名称
        opsin_jar: OPSIN JAR文件路径
        timeout: OPSIN超时时间（秒），默认60秒
        use_pubchem: 当OPSIN失败时是否使用PubChemPy
    
    Returns:
        Optional[str]: SMILES字符串，失败返回None（不返回错误信息）
    """
    if not name or not isinstance(name, str) or not name.strip():
        return None
    
    logger = logging.getLogger('IUPACConverter')
    
    # 生成名称变体列表
    name_variants = generate_name_variants(name)
    
    # 对每个变体尝试转换
    for variant in name_variants:
        if not variant or not variant.strip():
            continue
            
        # 第一步：使用OPSIN转换（使用特定的Java路径），带重试机制
        store = cache("names")
        key = {"schema": "dev-check-opsin-v1", "name": variant,
               "opsin": file_digest(opsin_jar), "source": "opsin"}
        hit = store.get(key) if store else None
        if hit is not None:
            if current_runtime():
                current_runtime().stats["opsin_cache_hits"] += 1
            if hit.get("smiles"):
                return hit["smiles"]
            continue
        max_retries = 2  # 最多重试2次（总共最多3次尝试）
        for retry in range(max_retries + 1):
            try:
                result = subprocess.run(
                    [shutil.which('java') or '/share/spark/jdk-11.0.25/bin/java', '-jar', opsin_jar, '-osmi', '/dev/stdin'],
                    input=variant.encode(),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    timeout=timeout
                )
                output = result.stdout.decode().strip()
                context = current_runtime()
                if context:
                    context.stats["opsin_requests"] += 1
                    context.conversions.append({"name": variant, "source": "opsin",
                                                "smiles": output if is_valid_smiles(output) else None})
                if store and result.returncode == 0:
                    store.put(key, {"smiles": output if is_valid_smiles(output) else None})
                # 确保输出是有效的SMILES而不是错误信息
                if output and is_valid_smiles(output):
                    return output
                # 如果不是超时错误，直接跳出重试循环
                break
            except subprocess.TimeoutExpired as e:
                # 超时异常：记录日志并重试
                if retry < max_retries:
                    logger.warning(f"OPSIN conversion timeout ({timeout}s) for name: '{variant}', retrying ({retry + 1}/{max_retries})...")
                else:
                    logger.warning(f"OPSIN conversion timeout ({timeout}s) for name: '{variant}', max retries reached, error: {e}")
                # 如果还有重试次数，继续循环；否则跳出
                if retry == max_retries:
                    break
            except Exception as e:
                # 其他异常：记录日志但不重试
                logger.debug(f"OPSIN conversion failed for name: '{variant}', error: {e}")
                break
    
    return None

def load_stage_mapping(json_file_path: Path, stage_name: str) -> Dict[str, str]:
    """加载指定stage的ID到IUPAC映射
    
    Args:
        json_file_path: 当前处理的JSON文件路径
        stage_name: stage名称，如 "stage2" 或 "stage3"
        
    Returns:
        Dict[str, str]: id到iupac_name的映射字典
    """
    try:
        # 构建stage文件路径：从当前文件路径推断processed目录
        # 假设当前文件在 processed/stageX/ 目录下
        current_path = Path(json_file_path)
        processed_dir = current_path.parent.parent if current_path.parent.name.startswith('stage') else current_path.parent
        
        # 查找processed目录
        while processed_dir.name != 'processed' and processed_dir.parent != processed_dir:
            if (processed_dir / 'processed').exists():
                processed_dir = processed_dir / 'processed'
                break
            processed_dir = processed_dir.parent
        
        if processed_dir.name != 'processed':
            return {}
        
        # 构建stage文件路径
        stage_dir = processed_dir / stage_name
        if not stage_dir.exists():
            return {}
        
        # 获取DOI文件名
        doi_name = current_path.name if current_path.is_file() else current_path.stem + '.json'
        stage_file = stage_dir / doi_name
        
        if not stage_file.exists():
            return {}
        
        # 加载并解析映射
        with open(stage_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        mapping = {}
        if isinstance(data, list):
            for entry in data:
                if isinstance(entry, dict):
                    entry_id = entry.get('id', '').strip()
                    iupac_name = entry.get('iupac_name', '').strip()
                    if entry_id and iupac_name:
                        mapping[entry_id.lower()] = iupac_name
        
        return mapping
    except Exception as e:
        # 静默处理错误
        return {}

def create_enhanced_compound_mapping(data: List[Dict], current_entry: Dict = None, json_file_path: Path = None) -> Dict[str, str]:
    """创建增强的化合物指代符到iupac_name的映射（专利简化版：不使用characterization mapping）
    
    策略（优先级从高到低）：
    1. 从stage2加载所有映射（包含更多指代符，但可能未去重）
    2. 从stage3加载映射（已去重）
    3. 对于stage2中一个ID对应多个IUPAC的情况：
       - 如果chemical_name已被解析（!= content）→ 保持不变
       - 如果chemical_name未被解析（== content）→ 使用stage3的映射
    
    Args:
        data: 当前处理的数据列表
        current_entry: 当前条目
        json_file_path: 当前处理的JSON文件路径
        
    Returns:
        Dict[str, str]: 增强的映射字典
            - 普通映射: {id_lower: iupac_name}
            - 特殊标记: 
              * '_multi_mapping': {id_lower: [iupac1, iupac2, ...]}  # stage2中有多个映射的ID
              * '_stats': {...}  # 统计信息
    """
    mapping = {}
    
    # 处理当前分子的映射
    if current_entry and isinstance(current_entry, dict):
        current_iupac = current_entry.get('iupac_name', '').strip()
        current_id = current_entry.get('id', '').strip()
        
        if current_iupac:
            mapping['current_iupac'] = current_iupac
            if current_id:
                mapping['current_id'] = current_id
                mapping[current_id.lower()] = current_iupac
    
    if not _cross_record.get():
        return mapping

    # 尝试加载stage2和stage3的映射
    stage2_mapping = {}
    stage3_mapping = {}
    
    if json_file_path:
        stage2_mapping = load_stage_mapping(json_file_path, 'stage2')
        stage3_mapping = load_stage_mapping(json_file_path, 'stage3')
    
    # 分析stage2映射，找出一个ID对应多个IUPAC的情况
    stage2_multi_mapping = {}  # {id_lower: [iupac1, iupac2, ...]}
    
    if stage2_mapping:
        # 重新扫描stage2以检测多对一的情况
        try:
            if json_file_path:
                current_path = Path(json_file_path)
                processed_dir = current_path.parent.parent if current_path.parent.name.startswith('stage') else current_path.parent
                
                while processed_dir.name != 'processed' and processed_dir.parent != processed_dir:
                    if (processed_dir / 'processed').exists():
                        processed_dir = processed_dir / 'processed'
                        break
                    processed_dir = processed_dir.parent
                
                if processed_dir.name == 'processed':
                    stage2_dir = processed_dir / 'stage2'
                    doi_name = current_path.name if current_path.is_file() else current_path.stem + '.json'
                    stage2_file = stage2_dir / doi_name
                    
                    if stage2_file.exists():
                        with open(stage2_file, 'r', encoding='utf-8') as f:
                            stage2_data = json.load(f)
                        
                        if isinstance(stage2_data, list):
                            for entry in stage2_data:
                                if isinstance(entry, dict):
                                    entry_id = entry.get('id', '').strip().lower()
                                    iupac_name = entry.get('iupac_name', '').strip()
                                    if entry_id and iupac_name:
                                        if entry_id not in stage2_multi_mapping:
                                            stage2_multi_mapping[entry_id] = []
                                        if iupac_name not in stage2_multi_mapping[entry_id]:
                                            stage2_multi_mapping[entry_id].append(iupac_name)
        except Exception:
            pass
    
    # 构建最终映射
    # 统计信息
    resolved_by_stage3 = 0  # 通过stage3解决的冲突数
    used_last_occurrence = 0  # 使用stage2最后出现的映射数
    
    # 1. 先添加stage2的映射作为基础（优先级最高）
    for id_lower, iupac in stage2_mapping.items():
        mapping[id_lower] = iupac
    
    # 2. 对于有冲突的ID（stage2中对应多个IUPAC），使用优先级策略解决
    # 优先级：stage3 mapping > stage2最后出现
    multi_mapping_ids = {}
    for id_lower, iupac_list in stage2_multi_mapping.items():
        if len(iupac_list) > 1:
            # 记录有多个映射的ID及其所有可能的IUPAC
            multi_mapping_ids[id_lower] = iupac_list
            
            # 使用stage3的映射（已去重）
            if id_lower in stage3_mapping:
                mapping[id_lower] = stage3_mapping[id_lower]
                resolved_by_stage3 += 1
            # 最后使用stage2中最后出现的
            else:
                mapping[id_lower] = iupac_list[-1]
                used_last_occurrence += 1
    
    # 3. 添加stage3中独有的映射（stage2中没有的）
    stage3_only = 0
    for id_lower, iupac in stage3_mapping.items():
        if id_lower not in stage2_mapping:
            mapping[id_lower] = iupac
            stage3_only += 1
    
    # 4. 最后添加当前data中的映射（确保当前批次的数据被包含）
    for entry in data:
        if not isinstance(entry, dict):
            continue
        entry_id = entry.get('id', '').strip()
        iupac_name = entry.get('iupac_name', '').strip()
        if entry_id and iupac_name:
            # 只有当前映射不存在时才添加，避免覆盖优质映射
            id_lower = entry_id.lower()
            if id_lower not in mapping:
                mapping[id_lower] = iupac_name
    
    # 保存多映射信息到mapping中（供后续智能处理使用）
    if multi_mapping_ids:
        mapping['_multi_mapping'] = multi_mapping_ids
    
    # 保存统计信息到mapping中（用于调试）
    mapping['_stats'] = {
        'stage2_count': len(stage2_mapping),
        'stage3_count': len(stage3_mapping),
        'conflicts_resolved_by_stage3': resolved_by_stage3,
        'conflicts_used_last_occurrence': used_last_occurrence,
        'stage3_only_mappings': stage3_only,
        'multi_mapping_ids_count': len(multi_mapping_ids),
        'total_mappings': len([k for k in mapping.keys() if not k.startswith('_')])
    }
    
    return mapping

def is_special_reference(text: str) -> bool:
    """检查文本是否匹配指代符模式
    
    ⚠️ 注意：此函数已不再主动使用！
    - 现在直接信任上游 LLM 提取的 is_identifier 字段
    - 此函数仅作为工具函数保留，用于特殊情况的兜底判断
    """
    if not text or not isinstance(text, str):
        return False
        
    text_lower = text.strip().lower()
    original_text = text.strip()
    
    # 排除常见的化学式和化学缩写
    chemical_exclusions = [
        r'^[A-Z][a-z]?[0-9]*[A-Z]*[a-z]*[0-9]*$',  # 化学式如 SOCl2, H2O, NaCl
        r'^[A-Z]{2,4}$',  # 常见缩写如 DMF, THF, DCM
        r'^[A-Z][a-z]{1,3}[0-9]*$',  # 如 Et3N, Bu4N
    ]
    
    for exclusion in chemical_exclusions:
        if re.match(exclusion, original_text):
            return False
    
    # 指代符模式
    reference_patterns = [
        # 特殊指代符
        r'^target\s+compound$', r'^title\s+compound$', 
        r'^desired\s+compound$', r'^final\s+compound$',
        # 普通指代符
        r'^\d+[a-z]*$',  # 1, 1a, 2b
        r'^[A-Z]\d+[a-z\-]*$',  # S1, P2a, S1-2
        r'^compound\s+\d+[a-z]*$',  # compound 1, compound 1a
        r'^compound\s+[A-Z]\d+[a-z\-]*$',  # compound S1, compound P2a
    ]
    
    return any(re.match(pattern, text_lower) for pattern in reference_patterns)

def extract_identifier_from_content(content: str) -> str:
    """从content中提取实际的指代符标识"""
    if not content or not isinstance(content, str):
        return content
    
    content = content.strip()
    
    # 特殊指代符直接返回
    if is_special_reference(content):
        return content
    
    # 普通指代符通过空格分隔取最后部分
    if ' ' in content:
        return content.split()[-1]
    
    return content

def resolve_reference_to_iupac(text: str, compound_mapping: Dict[str, str]) -> str:
    """将指代符解析为对应的IUPAC名称"""
    if not text or not isinstance(text, str):
        return text
        
    text_lower = text.strip().lower()
    
    # 特殊指代符指向当前分子
    current_molecule_keywords = ['title compound', 'target compound', 'desired compound', 'final compound']
    if text_lower in current_molecule_keywords:
        return compound_mapping.get('current_iupac', text)
    
    # 普通指代符查找映射
    return compound_mapping.get(text_lower, text)

def set_target_compound_info(item: Dict, compound_mapping: Dict[str, str], name_to_smiles_func) -> bool:
    """设置target compound信息，返回是否成功设置"""
    if 'current_iupac' not in compound_mapping:
        item['smiles'] = ""
        item['smiles_std'] = ""
        return True
    
    item['content'] = "target compound"
    item['chemical_name'] = compound_mapping['current_iupac']
    item['is_identifier'] = True
    
    # 转换SMILES
    result = name_to_smiles_func(compound_mapping['current_iupac'])
    # 检查返回值类型
    if isinstance(result, tuple) and len(result) == 2:
        smiles, source = result
    else:
        smiles = result
        source = None
    
    if smiles:
        item['smiles'] = smiles
        item['smiles_std'] = standardize_smiles(smiles)
        if source:
            item['smiles_src'] = source
    else:
        item['smiles'] = ""
        item['smiles_std'] = ""
    
    return True

def process_identifier(item: Dict, content: str, compound_mapping: Dict[str, str], name_to_smiles_func, smiles_cache_mapping: Dict[str, tuple] = None) -> bool:
    """处理指代符，返回是否成功处理
    
    优先级策略：
    1. 从 smiles_cache_mapping 查找：获取最近遇到的该ID的SMILES（动态维护）
    2. 如果content在stage2中只有唯一映射 → 直接使用
    3. 如果content在stage2中有多个映射：
       - 如果chemical_name已被解析（!= content）→ 保持不变
       - 如果chemical_name未被解析（== content）→ 使用stage3的映射
    
    Args:
        smiles_cache_mapping: {id_lower: (smiles, smiles_std, chemical_name)} 动态缓存
    """
    extracted_identifier = extract_identifier_from_content(content)
    explicit_name = item.get('chemical_name', '').strip()
    if (not _cross_record.get() and explicit_name and
            explicit_name.lower() not in (content.lower().strip(), extracted_identifier.lower().strip())):
        result = name_to_smiles_func(explicit_name)
        smiles, source = result if isinstance(result, tuple) else (result, 'opsin')
        item['is_identifier'] = False
        if smiles:
            item['smiles'] = smiles
            item['smiles_std'] = standardize_smiles(smiles)
            item['smiles_src'] = source
        return bool(smiles)
    
    # 🔥 从动态缓存中查找最近遇到的该ID的映射（优先使用最近的同id分子，避免全局映射覆盖问题）
    if smiles_cache_mapping and isinstance(smiles_cache_mapping, dict):
        extracted_identifier_lower = extracted_identifier.lower().strip()
        
        # 查找缓存中的映射
        if extracted_identifier_lower in smiles_cache_mapping:
            cached_data = smiles_cache_mapping[extracted_identifier_lower]
            if cached_data and len(cached_data) >= 2:  # (smiles, smiles_std, chemical_name)
                cached_smiles = cached_data[0]
                cached_smiles_std = cached_data[1]
                cached_chemical_name = cached_data[2] if len(cached_data) > 2 else None
                
                if cached_smiles_std:
                    # 情况1：缓存中有有效的SMILES → 直接复用
                    item['content'] = extracted_identifier
                    
                    if cached_chemical_name:
                        item['chemical_name'] = cached_chemical_name
                        item['is_identifier'] = False  # 🔴 已替换为真实chemical_name，设为False防止后续被污染
                    else:
                        item['chemical_name'] = extracted_identifier
                        item['is_identifier'] = True
                    
                    item['smiles'] = cached_smiles if cached_smiles else ""
                    item['smiles_std'] = cached_smiles_std
                    
                    return True  # 成功处理，直接返回
                
                elif cached_chemical_name:
                    # 情况2：缓存中无SMILES但有chemical_name → 用缓存的name尝试转换
                    # 🔴 关键：这确保了同Example内的上一个id=4的iupac_name被优先使用，
                    #    而不是fallback到全局compound_mapping中被后面entry覆盖的错误映射
                    item['content'] = extracted_identifier
                    item['is_identifier'] = False  # 🔴 已替换为真实chemical_name，设为False防止后续被污染
                    item['chemical_name'] = cached_chemical_name
                    
                    result = name_to_smiles_func(cached_chemical_name)
                    if isinstance(result, tuple) and len(result) == 2:
                        smiles, source = result
                    else:
                        smiles = result
                        source = None
                    
                    if smiles:
                        item['smiles'] = smiles
                        item['smiles_std'] = standardize_smiles(smiles)
                        if source:
                            item['smiles_src'] = source
                    else:
                        item['smiles'] = ""
                        item['smiles_std'] = ""
                    
                    return True  # 已使用缓存的chemical_name处理，直接返回
    
    # 如果缓存中没有该ID的任何信息，继续原流程（使用全局compound_mapping）
    
    if is_special_reference(content):
        # 特殊指代符
        if content.lower().strip() in ['title compound', 'target compound', 'desired compound', 'final compound']:
            return set_target_compound_info(item, compound_mapping, name_to_smiles_func)
        else:
            # 其他特殊指代符保持原样，强制设置chemical_name = content
            item['chemical_name'] = content
            item['smiles'] = ""
            item['smiles_std'] = ""
            return True
    else:
        # 普通指代符
        item['content'] = extracted_identifier
        extracted_identifier_lower = extracted_identifier.lower().strip()
        
        # 检查当前的chemical_name状态
        current_chemical_name = item.get('chemical_name', '').strip()
        is_already_resolved = (current_chemical_name and 
                              current_chemical_name.lower() != extracted_identifier_lower)
        
        # 检查是否在多映射列表中
        multi_mapping = compound_mapping.get('_multi_mapping', {})
        has_multiple_mappings = extracted_identifier_lower in multi_mapping
        
        # 决定是否需要更新映射
        should_update_mapping = True
        if has_multiple_mappings and is_already_resolved:
            # 如果在stage2中有多个映射，且chemical_name已经被解析过，保持不变
            should_update_mapping = False
        
        if should_update_mapping:
            # 尝试映射（优先使用stage2的映射）
            resolved_name = resolve_reference_to_iupac(extracted_identifier, compound_mapping)
            if resolved_name != extracted_identifier:
                # 找到映射，使用映射的化学名称
                item['chemical_name'] = resolved_name
                result = name_to_smiles_func(resolved_name)
                # 检查返回值类型
                if isinstance(result, tuple) and len(result) == 2:
                    smiles, source = result
                else:
                    smiles = result
                    source = None
            else:
                # 无法找到映射
                # 🔴 关键修复：如果current_chemical_name已经是有效的IUPAC名（不等于identifier），保留它
                if is_already_resolved:
                    # chemical_name已经是有效的IUPAC名，保留并尝试转换
                    result = name_to_smiles_func(current_chemical_name)
                    # 检查返回值类型
                    if isinstance(result, tuple) and len(result) == 2:
                        smiles, source = result
                    else:
                        smiles = result
                        source = None
                else:
                    # chemical_name本身就是identifier，无更多信息
                    item['chemical_name'] = extracted_identifier
                    smiles = None
                    source = None
        else:
            # 保持当前的chemical_name，尝试转换SMILES
            if current_chemical_name:
                result = name_to_smiles_func(current_chemical_name)
                # 检查返回值类型
                if isinstance(result, tuple) and len(result) == 2:
                    smiles, source = result
                else:
                    smiles = result
                    source = None
            else:
                smiles = None
                source = None
        
        if smiles:
            item['smiles'] = smiles
            item['smiles_std'] = standardize_smiles(smiles)
            if source:
                item['smiles_src'] = source
        else:
            item['smiles'] = ""
            item['smiles_std'] = ""
        
        return True

def process_chemical_name(item: Dict, chemical_name: str, name_to_smiles_func) -> bool:
    """处理化学名称，返回是否成功处理"""
    result = name_to_smiles_func(chemical_name)
    
    # 检查返回值类型：如果是tuple，说明包含source信息
    if isinstance(result, tuple) and len(result) == 2:
        smiles, source = result
    else:
        # 旧版函数，只返回smiles
        smiles = result
        source = None
    
    if smiles:
        item['smiles'] = smiles
        item['smiles_std'] = standardize_smiles(smiles)
        if source:
            item['smiles_src'] = source
        return True
    else:
        item['smiles'] = ""
        item['smiles_std'] = ""
        return False

def process_content_fallback(item: Dict, content: str, compound_mapping: Dict[str, str], name_to_smiles_func):
    """处理content字段的后备逻辑
    
    注意：直接信任上游的 is_identifier 字段，不再使用正则表达式重新判断
    优先级策略：优先使用stage2的映射，但如果有多个映射且chemical_name已解析，保持不变
    """
    content_lower = content.strip().lower()
    
    # 检查特殊关键词
    title_compound_keywords = ['title compound', 'target compound', 'desired compound', 'final compound']
    target_keywords = ['title', 'target', 'desired', 'final']
    
    # 特别检查 "target compound" 并设置 is_identifier
    if content_lower == "target compound":
        item['is_identifier'] = True
        set_target_compound_info(item, compound_mapping, name_to_smiles_func)
    elif content_lower in title_compound_keywords:
        set_target_compound_info(item, compound_mapping, name_to_smiles_func)
    elif any(keyword in content_lower for keyword in target_keywords) and 'current_iupac' in compound_mapping:
        set_target_compound_info(item, compound_mapping, name_to_smiles_func)
    elif not item.get('chemical_name'):
        # 直接读取 is_identifier 字段（信任上游 LLM 的判断）
        is_identifier = item.get('is_identifier', False)
        
        if is_identifier:
            # 是指代符，尝试消解
            extracted_identifier = extract_identifier_from_content(content)
            item['content'] = extracted_identifier
            
            if not is_special_reference(content):
                # 应用优先级策略
                resolved_content = resolve_reference_to_iupac(extracted_identifier, compound_mapping)
                if resolved_content != extracted_identifier:
                    # 找到映射，使用映射的化学名称
                    item['chemical_name'] = resolved_content
                    result = name_to_smiles_func(resolved_content)
                    # 检查返回值类型
                    if isinstance(result, tuple) and len(result) == 2:
                        smiles, source = result
                    else:
                        smiles = result
                        source = None
                else:
                    # 无法找到映射，强制设置chemical_name = content
                    item['chemical_name'] = extracted_identifier
                    smiles = None
                    source = None
            else:
                # 特殊指代符，强制设置chemical_name = content
                item['chemical_name'] = content
                smiles = None
                source = None
        else:
            # 不是指代符，直接作为化学名称转换
            item['chemical_name'] = content
            result = name_to_smiles_func(content)
            # 检查返回值类型
            if isinstance(result, tuple) and len(result) == 2:
                smiles, source = result
            else:
                smiles = result
                source = None
        
        if smiles:
            item['smiles'] = smiles
            item['smiles_std'] = standardize_smiles(smiles)
            if source:
                item['smiles_src'] = source
        else:
            item['smiles'] = ""
            item['smiles_std'] = ""

def process_chemical_list(chemical_list: List[Dict], compound_mapping: Dict[str, str], opsin_jar: str, convert_func=None, is_products=False, smiles_cache_mapping: Dict[str, tuple] = None) -> List[Dict]:
    """处理化学物质列表，解析指代符并转换为SMILES
    
    Args:
        smiles_cache_mapping: {id_lower: (smiles, smiles_std, chemical_name)} 动态SMILES缓存
    """
    if not isinstance(chemical_list, list):
        return chemical_list
    
    # 使用提供的转换函数或默认函数
    name_to_smiles_func = convert_func if convert_func else lambda name: convert_name_to_smiles(name, opsin_jar)
    
    # 特殊情况：处理products字段 - 只保留一个产物，content为"target compound"
    if is_products:
        # 只保留第一个产物并强制设置为target compound
        if len(chemical_list) > 0:
            # 创建一个新的单元素列表
            product = chemical_list[0] if isinstance(chemical_list[0], dict) else {}
            
            # 强制设置content为"target compound"
            product['content'] = "target compound"
            product['is_identifier'] = True
            
            # 设置chemical_name：优先使用iupac_name，其次使用当前识别的chemical_name，最后使用id
            if 'current_iupac' in compound_mapping:
                product['chemical_name'] = compound_mapping['current_iupac']
            elif product.get('chemical_name'):
                # 保留原有的chemical_name
                pass
            elif 'current_id' in compound_mapping:
                product['chemical_name'] = compound_mapping['current_id']
            else:
                product['chemical_name'] = "target compound"
            
            # 设置SMILES
            if 'current_smiles' in compound_mapping:
                product['smiles'] = compound_mapping['current_smiles']
                product['smiles_std'] = compound_mapping['current_smiles_std']
            else:
                # 尝试从chemical_name转换SMILES
                result = name_to_smiles_func(product['chemical_name'])
                # 检查返回值类型
                if isinstance(result, tuple) and len(result) == 2:
                    smiles, source = result
                else:
                    smiles = result
                    source = None
                
                if smiles:
                    product['smiles'] = smiles
                    product['smiles_std'] = standardize_smiles(smiles)
                    if source:
                        product['smiles_src'] = source
                else:
                    product['smiles'] = ""
                    product['smiles_std'] = ""
            
            return [product]
        else:
            return []
    
    for item in chemical_list:
        if not isinstance(item, dict):
            continue
        
        content = item.get('content', '')
        chemical_name = item.get('chemical_name', '')
        is_identifier = item.get('is_identifier', False)
        smiles_converted = False
        
        # 检查是否为 "target compound" 并设置 is_identifier
        if content and content.strip().lower() == "target compound":
            item['is_identifier'] = True
            is_identifier = True
        
        # 处理指代符
        if is_identifier and content:
            # 如果是主分子的指代符，直接使用主分子的SMILES
            if content.strip().lower() == compound_mapping.get('current_id', '').lower().strip():
                if 'current_smiles' in compound_mapping:
                    item['smiles'] = compound_mapping['current_smiles']
                    item['smiles_std'] = compound_mapping['current_smiles_std']
                    smiles_converted = True
            else:
                smiles_converted = process_identifier(item, content, compound_mapping, name_to_smiles_func, smiles_cache_mapping)
        
        # 处理化学名称
        if chemical_name and not is_identifier and not smiles_converted:
            smiles_converted = process_chemical_name(item, chemical_name, name_to_smiles_func)
        
        # 后备处理content字段
        if content and (not chemical_name or not smiles_converted):
            process_content_fallback(item, content, compound_mapping, name_to_smiles_func)
        
        # 确保必要字段存在
        for field in ['smiles', 'smiles_std', 'is_identifier']:
            if field not in item:
                item[field] = "" if field != 'is_identifier' else False

    return chemical_list

def remove_self_references(procedure: Dict, current_molecule_id: str, current_molecule_smiles: str = None, current_molecule_smiles_std: str = None) -> Dict:
    """
    移除procedure中指向自身的化学物质引用，防止分子自己合成自己
    
    使用两种方式检测自引用：
    1. 基于ID：检查content是否与当前分子ID一致
    2. 基于SMILES：检查SMILES是否与当前分子的SMILES一致（更可靠）
    
    Args:
        procedure: 反应过程字典
        current_molecule_id: 当前分子的ID
        current_molecule_smiles: 当前分子的SMILES（原始）
        current_molecule_smiles_std: 当前分子的标准化SMILES
        
    Returns:
        Dict: 清理后的procedure字典
    """
    if not isinstance(procedure, dict):
        return procedure
    
    current_id_lower = current_molecule_id.lower().strip() if current_molecule_id else ""
    
    # 需要检查的字段列表 (新结构：procedure顶层不再有'input')
    fields_to_check = ['reactants', 'catalyst', 'reagents']
    
    removed_by_id = 0
    removed_by_smiles = 0
    
    for field in fields_to_check:
        if field in procedure and isinstance(procedure[field], list):
            # 过滤掉指向自身的化学物质
            original_count = len(procedure[field])
            filtered_list = []
            
            for item in procedure[field]:
                if isinstance(item, dict):
                    should_remove = False
                    
                    # 方法1：基于ID检查
                    if current_id_lower:
                        content = item.get('content', '').strip().lower()
                        if content == current_id_lower:
                            should_remove = True
                            removed_by_id += 1
                    
                    # 方法2：基于SMILES检查（更可靠）
                    if not should_remove and (current_molecule_smiles or current_molecule_smiles_std):
                        item_smiles = item.get('smiles', '').strip()
                        item_smiles_std = item.get('smiles_std', '').strip()
                        
                        # 检查原始SMILES或标准化SMILES是否匹配
                        if item_smiles or item_smiles_std:
                            # 使用标准化SMILES比较（更准确）
                            if current_molecule_smiles_std and item_smiles_std:
                                if item_smiles_std == current_molecule_smiles_std:
                                    should_remove = True
                                    removed_by_smiles += 1
                            # 如果没有标准化SMILES，使用原始SMILES比较
                            elif current_molecule_smiles and item_smiles:
                                if item_smiles == current_molecule_smiles:
                                    should_remove = True
                                    removed_by_smiles += 1
                    
                    if not should_remove:
                        filtered_list.append(item)
                else:
                    # 非字典项直接保留
                    filtered_list.append(item)
            
            procedure[field] = filtered_list
            
            # 记录移除统计（可选日志）
            if len(filtered_list) < original_count:
                removed_items = original_count - len(filtered_list)
                # 可以在这里添加日志
                # print(f"移除了 {removed_items} 个自引用项目 (分子ID: {current_molecule_id}, 字段: {field}, 按ID: {removed_by_id}, 按SMILES: {removed_by_smiles})")
    
    return procedure

def process_procedure_chemicals(entry: Dict, compound_mapping: Dict[str, str], opsin_jar: str, convert_func=None, smiles_cache_mapping: Dict[str, tuple] = None) -> Dict:
    """处理单个条目中procedure字段的化学物质
    
    Args:
        smiles_cache_mapping: {id_lower: (smiles, smiles_std, chemical_name)} 动态SMILES缓存
    """
    if not isinstance(entry, dict):
        return entry
    
    procedure = entry.get('procedure')
    if not isinstance(procedure, dict):
        return entry
    
    # 获取当前分子的ID和SMILES
    current_molecule_id = entry.get('id', '')
    current_molecule_smiles = entry.get('smiles_from_txt', '')
    current_molecule_smiles_std = entry.get('smiles_from_txt_std', '')
    
    # 第一步：移除自引用，防止分子自己合成自己
    # 使用ID和SMILES双重检测
    procedure = remove_self_references(
        procedure, 
        current_molecule_id,
        current_molecule_smiles,
        current_molecule_smiles_std
    )
    
    # 确保修改被应用到原entry中
    entry['procedure'] = procedure
    
    # 处理列表字段（只处理substances和products，不处理catalyst、reagents、solvent）
    # substances: 参与反应的物质，需要SMILES
    # products: 产物，需要SMILES（跟随主分子）
    if 'substances' in procedure:
        procedure['substances'] = process_chemical_list(
            procedure['substances'], compound_mapping, opsin_jar, convert_func, False, smiles_cache_mapping)
    
    if 'products' in procedure:
        procedure['products'] = process_chemical_list(
            procedure['products'], compound_mapping, opsin_jar, convert_func, True, smiles_cache_mapping)
    
    # 标准化procedure顶层的温度字段
    if 'temperature' in procedure and procedure['temperature']:
        procedure['temperature'] = standardize_temperature(procedure['temperature'])
    
    if 'cooling_heating_condition' in procedure and procedure['cooling_heating_condition']:
        procedure['cooling_heating_condition'] = standardize_temperature(procedure['cooling_heating_condition'])
    
    # 仅处理 stages 中的温度字段（stages 的 substances 不参与 smiles 转换）
    if 'stages' in procedure and isinstance(procedure['stages'], list):
        for stage in procedure['stages']:
            if not isinstance(stage, dict):
                continue
            if 'temperature' in stage and stage['temperature']:
                stage['temperature'] = standardize_temperature(stage['temperature'])
            if 'cooling_heating_condition' in stage and stage['cooling_heating_condition']:
                stage['cooling_heating_condition'] = standardize_temperature(stage['cooling_heating_condition'])
    
    return entry

def process_solvent_field(solvent_data: Dict, compound_mapping: Dict[str, str]) -> Dict:
    """处理solvent字段，只进行指代符解析"""
    if not isinstance(solvent_data, dict):
        return solvent_data
    
    content = solvent_data.get('content', '')
    if not content:
        return solvent_data
    
    if '/' in content:
        # 处理多个溶剂
        names = [name.strip() for name in content.split('/')]
        resolved_names = [resolve_reference_to_iupac(name, compound_mapping) for name in names]
        solvent_data['content'] = ' / '.join(resolved_names)
    else:
        # 单一溶剂
        resolved_name = resolve_reference_to_iupac(content, compound_mapping)
        if resolved_name != content:
            solvent_data['content'] = resolved_name
    
    return solvent_data


async def generate_synonyms_with_llm(chemical_name: str, client: openai.AsyncOpenAI, model: str = "deepseek-v3-0324") -> List[Dict[str, str]]:
    """使用 LLM 生成化学名称的同义词
    
    Args:
        chemical_name: 化学名称
        client: OpenAI 异步客户端
        model: 模型名称
        
    Returns:
        List[Dict[str, str]]: 同义词列表，格式为 [{"name": "synonym", "confidence": "high/medium/low"}, ...]
    """
    logger = logging.getLogger('IUPACConverter')
    
    try:
        # 加载 prompt 模板
        prompt_path = REPO_ROOT / 'prompts' / 'generate_chemical_synonyms.txt'
        with open(prompt_path, 'r', encoding='utf-8') as f:
            prompt_template = f.read()
        
        # 构建输入文本
        input_text = f"Chemical Name: {chemical_name}"
        full_prompt = prompt_template + '\n' + input_text
        
        # 调用 LLM（带重试）
        max_retries = 3
        retry_delays = [30, 60, 120]
        
        for attempt in range(max_retries):
            try:
                # 🔥 使用独立的 LLM 调用函数
                response, http_status = await call_llm_for_iupac(model, full_prompt, client, "generate_synonyms")
                
                # 🔥 使用独立的解析函数
                status, result_json = parse_response_to_dict_for_iupac(response)
                
                if status == 0 and result_json:
                    synonyms = result_json.get('synonyms', [])
                    reasoning = result_json.get('reasoning', '')
                    
                    # 🔥 检查是否是无效输入（LLM 返回空列表）
                    if isinstance(synonyms, list) and len(synonyms) == 0:
                        logger.info(f"LLM 判断 '{chemical_name}' 不是有效的化学名称，跳过同义词生成")
                        logger.info(f"原因: {reasoning}")
                        return []  # 返回空列表，表示不处理
                    
                    # 🔥 验证同义词格式（允许1-3个，质量优先）
                    if isinstance(synonyms, list) and 1 <= len(synonyms) <= 3:
                        valid_synonyms = []
                        for syn in synonyms:
                            if isinstance(syn, dict) and 'name' in syn and 'confidence' in syn:
                                valid_synonyms.append({
                                    'name': syn['name'],
                                    'confidence': syn['confidence']
                                })
                        
                        if len(valid_synonyms) >= 1:
                            # 🔥 返回有效的同义词（1-3个都可以）
                            return valid_synonyms
                
                # 解析失败，重试
                if attempt < max_retries - 1:
                    logger.debug(f"同义词生成解析失败 (尝试 {attempt+1}/{max_retries}), status={status}")
                    await asyncio.sleep(retry_delays[attempt])
                    continue
                else:
                    logger.warning(f"同义词生成失败，达到最大重试次数")
                    return []
                
            except Exception as e:
                logger.warning(f"LLM 调用失败 (尝试 {attempt+1}/{max_retries}): {e}")
                if attempt < max_retries - 1:
                    await asyncio.sleep(retry_delays[attempt])
                    continue
                return []
        
        return []
    
    except Exception as e:
        logger.error(f"generate_synonyms_with_llm 出错: {e}")
        return []



def convert_synonyms_to_smiles_with_voting(synonyms: List[Dict[str, str]], opsin_jar: str) -> tuple[Optional[str], Optional[str], Optional[int], Optional[str], List[Dict]]:
    """将同义词转换为SMILES并使用多数投票法则选择最佳结果
    
    Args:
        synonyms: 同义词列表，格式为 [{"name": "synonym", "confidence": "high/medium/low"}, ...]
        opsin_jar: OPSIN JAR文件路径
        
    Returns:
        tuple: (smiles, smiles_std, best_weight, best_conf, all_conversion_details) 
               最终选择的SMILES、标准化SMILES、权重、置信度、所有转换详情列表，失败返回 (None, None, None, None, [])
    """
    logger = logging.getLogger('IUPACConverter')
    
    # 置信度权重
    confidence_weights = {
        'high': 3,
        'medium': 2,
        'low': 1
    }
    
    # 存储每个同义词的转换结果
    conversion_results = []  # [(synonym, confidence, smiles, smiles_std), ...]
    
    # 🔥 新增：存储所有转换详情（用于调试）
    all_conversion_details = []
    
    for syn_dict in synonyms:
        synonym = syn_dict.get('name', '').strip()
        confidence = syn_dict.get('confidence', 'low')
        
        if not synonym:
            continue
        
        # 使用OPSIN转换
        smiles = convert_name_to_smiles(synonym, opsin_jar, timeout=60, use_pubchem=False)
        
        if smiles and is_valid_smiles(smiles):
            smiles_std = standardize_smiles(smiles)
            conversion_results.append((synonym, confidence, smiles, smiles_std))
            logger.debug(f"同义词 '{synonym}' ({confidence}) 转换为: {smiles_std}")
            
            # 🔥 记录转换成功的详情
            all_conversion_details.append({
                'synonym': synonym,
                'confidence': confidence,
                'smiles': smiles,
                'smiles_std': smiles_std,
                'conversion_status': 'success'
            })
        else:
            logger.debug(f"同义词 '{synonym}' ({confidence}) 转换失败")
            
            # 🔥 记录转换失败的详情
            all_conversion_details.append({
                'synonym': synonym,
                'confidence': confidence,
                'smiles': None,
                'smiles_std': None,
                'conversion_status': 'failed'
            })
    
    if not conversion_results:
        logger.debug("所有同义词转换均失败")
        return None, None, None, None, all_conversion_details
    
    # 多数投票：统计每个 smiles_std 的加权票数
    vote_counts = {}  # {smiles_std: (total_weight, max_confidence)}
    
    for synonym, confidence, smiles, smiles_std in conversion_results:
        weight = confidence_weights.get(confidence, 1)
        
        if smiles_std in vote_counts:
            # 累加权重，更新最高置信度
            old_weight, old_conf = vote_counts[smiles_std]
            new_weight = old_weight + weight
            # 保留置信度更高的
            new_conf = confidence if confidence_weights.get(confidence, 0) > confidence_weights.get(old_conf, 0) else old_conf
            vote_counts[smiles_std] = (new_weight, new_conf)
        else:
            vote_counts[smiles_std] = (weight, confidence)
    
    # 找出得票最高的 smiles_std
    if not vote_counts:
        return None, None, None, None, all_conversion_details
    
    # 按票数排序（票数相同时按置信度排序）
    sorted_results = sorted(
        vote_counts.items(),
        key=lambda x: (x[1][0], confidence_weights.get(x[1][1], 0)),
        reverse=True
    )
    
    best_smiles_std = sorted_results[0][0]
    best_weight, best_conf = sorted_results[0][1]
    
    # 找到对应的原始SMILES（使用第一个匹配的）
    best_smiles = None
    for synonym, confidence, smiles, smiles_std in conversion_results:
        if smiles_std == best_smiles_std:
            best_smiles = smiles
            break
    
    # 🔥 不在这里打印，让调用者决定何时打印
    return best_smiles, best_smiles_std, best_weight, best_conf, all_conversion_details

async def process_single_failed_entry_with_synonyms(entry: Dict, opsin_jar: str,
                                                      client: openai.AsyncOpenAI, model: str,
                                                      synonym_cache: Dict[str, List[Dict[str, str]]]) -> Dict:
    """异步处理单个失败的化合物：生成同义词并转换为SMILES
    
    Args:
        entry: 分子条目
        opsin_jar: OPSIN JAR文件路径
        client: OpenAI 异步客户端
        model: 模型名称
        synonym_cache: 同义词缓存，避免重复请求LLM
    
    Returns:
        处理结果字典: {'entry': entry, 'success': bool, 'smiles': str, 'smiles_std': str, 'source': str}
    """
    logger = logging.getLogger('IUPACConverter')
    chemical_name = entry.get('chemical_name', '').strip()
    
    result = {
        'entry': entry,
        'success': False,
        'smiles': None,
        'smiles_std': None,
        'source': 'synonym_voting'
    }
    
    if not chemical_name:
        return result
    
    # 🔥 跳过 is_identifier=True 的条目（指代符）
    if entry.get('is_identifier', False):
        logger.debug(f"跳过指代符 '{chemical_name}'（is_identifier=True）")
        return result
    
    try:
        # 检查缓存
        if chemical_name in synonym_cache:
            synonyms = synonym_cache[chemical_name]
            logger.debug(f"从缓存获取同义词: {chemical_name}")
        else:
            # 使用LLM生成同义词
            synonyms = await generate_synonyms_with_llm(chemical_name, client, model)
            
            if not synonyms:
                # 🔥 LLM 判断这不是有效的化学名称，或者无法生成同义词
                logger.info(f"跳过 '{chemical_name}'（LLM 判断为无效化学名称或无法生成同义词）")
                return result
            
            # 缓存同义词
            synonym_cache[chemical_name] = synonyms
        
        # 转换同义词为SMILES并投票
        smiles, smiles_std, best_weight, best_conf, conversion_details = convert_synonyms_to_smiles_with_voting(synonyms, opsin_jar)
        
        # 🔥 打印完整的同义词转换结果（只在首次处理时打印，缓存时不打印）
        logger.info(f"=" * 80)
        logger.info(f"化学名称: {chemical_name}")
        logger.info(f"同义词转换详情:")
        for detail in conversion_details:
            syn_name = detail.get('synonym', 'N/A')
            syn_conf = detail.get('confidence', 'N/A')
            syn_status = detail.get('conversion_status', 'N/A')
            syn_smiles_std = detail.get('smiles_std', 'None')
            logger.info(f"  - {syn_name} ({syn_conf}) -> {syn_status}: {syn_smiles_std}")
        
        if smiles and smiles_std:
            logger.info(f"✓ 多数投票选择: {smiles_std} (权重={best_weight}, 置信度={best_conf})")
            logger.info(f"=" * 80)
            # ⚠️ 注意：这里不直接设置，由调用者根据是否是主分子来设置
            # entry 的字段会在外层设置
            result['success'] = True
            result['smiles'] = smiles
            result['smiles_std'] = smiles_std
        else:
            logger.info(f"✗ 转换失败")
            logger.info(f"=" * 80)
            logger.debug(f"同义词投票失败: {chemical_name}")
    
    except Exception as e:
        logger.warning(f"处理 '{chemical_name}' 的同义词失败: {e}")
    
    return result


async def process_failed_entries_with_synonyms_async(entries: List[Dict], opsin_jar: str,
                                                      client: openai.AsyncOpenAI, model: str, max_concurrent: int = 30) -> List[Dict]:
    """异步批量处理失败的化合物：去重后并行生成同义词和转换SMILES
    
    Args:
        entries: 需要处理的分子条目列表
        opsin_jar: OPSIN JAR文件路径
        client: OpenAI 异步客户端
        model: 模型名称
        max_concurrent: 最大并发数（默认30，参考 reaction_extractor.py）
    
    Returns:
        处理结果列表
    """
    logger = logging.getLogger('IUPACConverter')
    
    if not entries:
        return []
    
    # 去重：按chemical_name去重（避免重复调用LLM）
    # 🔥 关键：使用有序字典来保持原始顺序
    from collections import OrderedDict
    unique_entries = OrderedDict()  # {chemical_name: [entry1, entry2, ...]}
    entry_to_index = {}  # 记录每个entry在原始列表中的索引
    
    for idx, entry in enumerate(entries):
        chemical_name = entry.get('chemical_name', '').strip()
        if chemical_name:
            if chemical_name not in unique_entries:
                unique_entries[chemical_name] = []
            unique_entries[chemical_name].append(entry)
            entry_to_index[id(entry)] = idx
    
    logger.info(f"开始同义词投票处理: {len(entries)} 个条目，{len(unique_entries)} 个唯一化学名称")
    
    # 共享同义词缓存
    synonym_cache = {}
    
    # 🔥 创建并发控制信号量（参考 reaction_extractor.py）
    semaphore = asyncio.Semaphore(max_concurrent)
    
    async def process_with_semaphore(representative_entry):
        """带并发控制的处理函数"""
        async with semaphore:
            return await process_single_failed_entry_with_synonyms(
                representative_entry, opsin_jar, client, model, synonym_cache
            )
    
    # 创建异步任务（只为每个唯一的chemical_name创建一个任务）
    tasks = []
    representative_entries = []  # 每个chemical_name的代表条目
    
    for chemical_name, entry_list in unique_entries.items():
        # 使用第一个条目作为代表
        representative_entry = entry_list[0]
        representative_entries.append((chemical_name, entry_list, representative_entry))
        
        task = process_with_semaphore(representative_entry)
        tasks.append(task)
    
    # 批量执行（带进度条）
    try:
        from tqdm.asyncio import tqdm as async_tqdm
        results = await async_tqdm.gather(*tasks, desc="同义词投票处理")
    except ImportError:
        results = await asyncio.gather(*tasks, return_exceptions=True)
    
    # 🔥 关键：创建结果映射（chemical_name -> result）
    result_map = {}
    for i, (chemical_name, entry_list, _) in enumerate(representative_entries):
        result = results[i]
        result_map[chemical_name] = result
    
    # 🔥 关键：按照原始输入顺序返回结果
    all_results = []
    success_count = 0
    
    for entry in entries:
        chemical_name = entry.get('chemical_name', '').strip()
        result = result_map.get(chemical_name, {})
        
        if isinstance(result, dict) and result.get('success'):
                all_results.append({
                    'entry': entry,
                    'success': True,
                'smiles': result.get('smiles'),
                'smiles_std': result.get('smiles_std'),
                    'source': 'synonym_voting'
                })
                success_count += 1
        else:
            # 失败，保持原样
                all_results.append({
                    'entry': entry,
                    'success': False,
                    'smiles': None,
                    'smiles_std': None,
                    'source': 'synonym_voting'
                })
    
    logger.info(f"同义词投票处理完成: {success_count}/{len(entries)} 个条目成功")
    
    return all_results


def is_simple_salt_molecule(smiles_part: str) -> bool:
    """判断是否是简单的小分子（如卤化物盐）
    
    判断标准：字符串长度不超过2
    
    Args:
        smiles_part: SMILES片段
        
    Returns:
        bool: 是否是简单小分子
    """
    if not smiles_part:
        return False
    return len(smiles_part.strip()) <= 2


def try_extract_single_molecule_from_simple_salt(candidate_string: str) -> Optional[str]:
    """尝试识别简单盐形式并返回完整的 SMILES
    
    适用场景：
    - txt 中包含恰好一个点号
    - 其中一个部分是简单小分子（长度<=2，如 Cl, Br 等）
    - 另一个部分是有效的 SMILES
    - 返回完整的 SMILES（包括小分子，如 Cl.CCO）
    
    ⚠️ 注意：
    - 只处理恰好一个点号的情况
    - 多个点号的情况应该由 LLM 处理
    - 返回完整的盐形式，不是只返回大分子部分
    
    Args:
        candidate_string: 候选 SMILES 字符串
        
    Returns:
        Optional[str]: 完整的 SMILES（如果符合简单盐形式），失败返回 None
    """
    candidate_stripped = candidate_string.strip()
    
    # 检查是否恰好包含一个点号
    if candidate_stripped.count('.') != 1:
        return None
    
    # 分割成两部分
    parts = candidate_stripped.split('.')
    if len(parts) != 2:
        return None
    
    part1, part2 = parts[0].strip(), parts[1].strip()
    
    # 检查是否有一个是简单小分子，另一个不是
    part1_is_simple = is_simple_salt_molecule(part1)
    part2_is_simple = is_simple_salt_molecule(part2)
    
    # 必须恰好一个是简单小分子，另一个不是
    if part1_is_simple and not part2_is_simple:
        # part1 是简单小分子，part2 是大分子
        if is_valid_smiles(part1) and is_valid_smiles(part2):
            # 🔥 返回完整的 SMILES（包括小分子）
            return candidate_stripped
    elif part2_is_simple and not part1_is_simple:
        # part2 是简单小分子，part1 是大分子
        if is_valid_smiles(part1) and is_valid_smiles(part2):
            # 🔥 返回完整的 SMILES（包括小分子）
            return candidate_stripped
    
    return None


# 🔥 Optimization 3 已移除：不再使用"两个大分子选取后面那个"的启发式规则
# 原因：这个规则不够可靠，可能导致错误选择






# ========== 名称->SMILES 大映射（merged JSON，已含原预设并合并 pistachio） ==========
_NAME_SMILES_MAPPING_CACHE = None

def get_name_smiles_mapping() -> Dict[str, str]:
    """懒加载 merged_name_smiles_mapping.json（与原先预设同位置：molecule 目录下，已合并原 PRESET）"""
    global _NAME_SMILES_MAPPING_CACHE
    if _NAME_SMILES_MAPPING_CACHE is None:
        p = Path(__file__).parent / "merged_name_smiles_mapping.json"
        if p.exists():
            try:
                with open(p, "r", encoding="utf-8") as f:
                    _NAME_SMILES_MAPPING_CACHE = json.load(f)
            except Exception:
                _NAME_SMILES_MAPPING_CACHE = {}
        else:
            _NAME_SMILES_MAPPING_CACHE = {}
    return _NAME_SMILES_MAPPING_CACHE

def lookup_name_in_mapping(name: str, mapping: Dict[str, str]) -> Optional[str]:
    """在名称映射中查找 SMILES，尝试 exact / 标准化 / 小写。"""
    if not name or not mapping:
        return None
    n = name.strip()
    if not n:
        return None
    smi = mapping.get(n)
    if smi is not None and smi and is_valid_smiles(smi):
        return smi
    n2 = " ".join(n.split())
    if n2 != n:
        smi = mapping.get(n2)
        if smi is not None and smi and is_valid_smiles(smi):
            return smi
    smi = mapping.get(n.lower())
    if smi is not None and smi and is_valid_smiles(smi):
        return smi
    return None


def process_batch(entries: List[Dict[str, Any]], opsin_jar: str, json_file_path: Path = None, 
                  api_client: openai.AsyncOpenAI = None, model: str = "gpt-4o-mini", 
                  synonym_results_cache: Dict[str, Dict] = None) -> tuple[List[Dict[str, Any]], int, int, int, int, int, int, int, Dict[str, int], int, int, int, int]:
    success = fail = valid_inputs = 0
    opsin_success = txt_success = synonym_success = 0
    main_total = main_missing = 0
    proc_total = proc_missing = 0
    if synonym_results_cache is None:
        synonym_results_cache = {}
    # 用于累积所有条目的映射统计
    accumulated_mapping_stats = {
        'stage2_count': 0,
        'stage3_count': 0,
        'conflicts_resolved_by_stage3': 0,
        'conflicts_used_last_occurrence': 0,
        'stage3_only_mappings': 0,
        'total_mappings': 0
    }
    
    # SMILES转换缓存
    smiles_cache = {}
    
    def cached_convert_name_to_smiles_with_source(name: str) -> tuple[Optional[str], Optional[str]]:
        """带缓存的SMILES转换函数"""
        if not name:
            return None, None
        
        # 检查缓存
        if name in smiles_cache:
            return smiles_cache[name]
        
        # 大映射直接查（与原先预设同位置，已合并到 merged JSON）
        name_mapping = get_name_smiles_mapping()
        smi = lookup_name_in_mapping(name, name_mapping)
        if smi:
            result = (smi, 'name_mapping')
            smiles_cache[name] = result
            return result
        
        # 使用OPSIN转换
        smiles = convert_name_to_smiles(name, opsin_jar)
        result = (smiles, 'opsin' if smiles else None)
        smiles_cache[name] = result
        return result
    
    # 创建动态SMILES缓存
    smiles_cache_mapping = {}
    
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        
        # 创建增强的化合物映射
        compound_mapping = create_enhanced_compound_mapping(entries, entry, json_file_path)
        
        # 提取并累积映射统计信息
        if '_stats' in compound_mapping and accumulated_mapping_stats['total_mappings'] == 0:
            stats = compound_mapping['_stats']
            for key in accumulated_mapping_stats:
                if key in stats:
                    accumulated_mapping_stats[key] = stats[key]
        
        # 初始化SMILES字段
        entry['smiles_from_txt'] = ""
        entry['smiles_from_txt_std'] = ""
        entry['smiles_src'] = ""
        
        # 统计所有主分子
        valid_inputs += 1
        
        # 处理主分子SMILES - 仅OPSIN转换
        compound_name = None
        for field in ['name', 'iupac_name']:
            if entry.get(field):
                compound_name = entry[field]
                break
        
        if compound_name and compound_name.strip():
            smiles, source = cached_convert_name_to_smiles_with_source(compound_name)
            if smiles:
                set_smiles_fields(entry, smiles, standardize_smiles(smiles), source if source else "opsin", is_main_molecule=True)
                success += 1
                
                if source == 'opsin':
                    opsin_success += 1
            else:
                fail += 1
        else:
            fail += 1
        
        # 更新compound_mapping，加入主分子的SMILES
        if entry['smiles_from_txt']:
            compound_mapping['current_smiles'] = entry['smiles_from_txt']
            compound_mapping['current_smiles_std'] = entry['smiles_from_txt_std']
        
        # 更新动态SMILES缓存（🔴 即使SMILES转换失败也要记录iupac_name，确保后续substance引用能拿到正确的chemical_name）
        current_id = entry.get('id', '').strip().lower()
        if current_id:
            current_chemical_name = entry.get('iupac_name', '').strip()
            if not current_chemical_name:
                current_chemical_name = entry.get('name', '').strip()
            
            if entry.get('smiles_from_txt_std'):
                # SMILES转换成功：记录完整信息
                smiles_cache_mapping[current_id] = (
                    entry['smiles_from_txt'],
                    entry['smiles_from_txt_std'],
                    current_chemical_name
                )
            elif current_chemical_name:
                # SMILES转换失败但有iupac_name：记录chemical_name（SMILES留空）
                # 这样后续同id的substance至少能用正确的chemical_name去转换
                smiles_cache_mapping[current_id] = (
                    '',
                    '',
                    current_chemical_name
                )
        
        # 处理procedure字段
        entry = process_procedure_chemicals(entry, compound_mapping, opsin_jar, cached_convert_name_to_smiles_with_source, smiles_cache_mapping if _cross_record.get() else {})
    
    # ========== 同义词投票阶段 ==========
    synonym_success = 0
    
    # 收集所有字段中未解析的化合物
    all_failed_items = []
    
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        
        # 检查主分子
        if not entry.get('smiles_from_txt', '').strip():
            entry_id = entry.get('id', '').strip()
            iupac_name = entry.get('iupac_name', '').strip()
            
            if iupac_name:
                temp_item = {
                    'chemical_name': iupac_name,
                    'content': entry_id,
                    'is_identifier': False
                }
                all_failed_items.append((entry, temp_item, 'main'))
        
        # 检查procedure字段
        procedure = entry.get('procedure', {})
        if isinstance(procedure, dict):
            if 'substances' in procedure and isinstance(procedure['substances'], list):
                for item in procedure['substances']:
                    if isinstance(item, dict):
                        if (not item.get('smiles', '').strip() and 
                            not item.get('smiles_std', '').strip() and
                            item.get('chemical_name', '').strip()):
                            all_failed_items.append((entry, item, 'procedure.substances'))
    
    if all_failed_items and api_client:
        logger = logging.getLogger('IUPACConverter')
        
        try:
            items_to_process = [item for _, item, _ in all_failed_items]
            
            # 先从缓存中获取已有的结果
            results = []
            items_need_processing = []
            items_need_processing_indices = []
            
            for i, item in enumerate(items_to_process):
                chemical_name = item.get('chemical_name', '').strip()
                if chemical_name in synonym_results_cache:
                    cached_result = synonym_results_cache[chemical_name].copy()
                    cached_result['entry'] = item
                    results.append(cached_result)
                else:
                    items_need_processing.append(item)
                    items_need_processing_indices.append(i)
                    results.append(None)
            
            if items_need_processing:
                new_results = _run_async(
                    process_failed_entries_with_synonyms_async(items_need_processing, opsin_jar, api_client, model)
                )
                
                for idx, new_result in zip(items_need_processing_indices, new_results):
                    chemical_name = items_need_processing[items_need_processing_indices.index(idx)].get('chemical_name', '').strip()
                    if chemical_name and new_result['success']:
                        cache_entry = {
                            'success': new_result['success'],
                            'smiles': new_result['smiles'],
                            'smiles_std': new_result['smiles_std'],
                            'source': new_result['source']
                        }
                        synonym_results_cache[chemical_name] = cache_entry
                    results[idx] = new_result
            
            # 更新统计信息和SMILES字段
            for i, (entry, item, field_path) in enumerate(all_failed_items):
                result = results[i]
                
                if result and result['success']:
                    is_main = (field_path == 'main')
                    
                    if is_main:
                        set_smiles_fields(entry, result['smiles'], result['smiles_std'], 'synonym_voting', is_main_molecule=True)
                        success += 1
                        fail -= 1
                        synonym_success += 1
                    else:
                        set_smiles_fields(item, result['smiles'], result['smiles_std'], 'synonym_voting', is_main_molecule=False)
                        
        except Exception as e:
            logger = logging.getLogger('IUPACConverter')
            logger.error(f"同义词投票处理失败: {e}", exc_info=True)
    
    # 🔥 让 products 跟随主分子的 SMILES（强制同步，确保主分子和 product 的 SMILES 一致）
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        
        main_smiles = entry.get('smiles_from_txt', '').strip()
        main_smiles_std = entry.get('smiles_from_txt_std', '').strip()
        main_smiles_src = entry.get('smiles_src', '').strip()
        
        procedure = entry.get('procedure', {})
        if not isinstance(procedure, dict):
            continue
        
        # 只要主分子有 SMILES，就强制同步到第一个 product（无论 product 是否已有 SMILES）
        if main_smiles and main_smiles_std and 'products' in procedure:
            products = procedure['products']
            if isinstance(products, list) and len(products) > 0:
                first_product = products[0]
                if isinstance(first_product, dict):
                    # 强制覆盖 product 的 SMILES，确保与主分子一致
                    set_smiles_fields(first_product, main_smiles, main_smiles_std, main_smiles_src, is_main_molecule=False)
    
    # 处理 "hydrogen" 的特殊规则
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        
        procedure = entry.get('procedure', {})
        if not isinstance(procedure, dict):
            continue
        
        for field_name in ['substances', 'products']:
            if field_name not in procedure:
                continue
            
            items = procedure[field_name]
            if not isinstance(items, list):
                continue
            
            for item in items:
                if not isinstance(item, dict):
                    continue
                
                chemical_name = item.get('chemical_name', '').strip().lower()
                
                if chemical_name == 'hydrogen':
                    current_smiles = item.get('smiles', '').strip()
                    current_smiles_std = item.get('smiles_std', '').strip()
                    
                    if not current_smiles or not current_smiles_std:
                        item['smiles'] = '[H][H]'
                        item['smiles_std'] = '[H][H]'
                        item['smiles_src'] = 'opsin'
    
    # 统计主分子和procedure字段的SMILES缺失情况
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        
        # 统计主分子
        main_total += 1
        main_smiles_std = entry.get('smiles_from_txt_std', '').strip() or entry.get('smiles_std', '').strip()
        if not main_smiles_std:
            main_missing += 1
        
        # 统计procedure字段
        procedure = entry.get('procedure', {})
        if not isinstance(procedure, dict):
            continue
        
        for field_name in ['substances', 'products']:
            if field_name not in procedure:
                continue
            
            items = procedure[field_name]
            if not isinstance(items, list):
                continue
            
            for item in items:
                if not isinstance(item, dict):
                    continue
                
                chemical_name = item.get('chemical_name', '').strip()
                if not chemical_name:
                    continue
                
                proc_total += 1
                item_smiles_std = item.get('smiles_std', '').strip()
                if not item_smiles_std:
                    proc_missing += 1
    
    return entries, success, fail, valid_inputs, opsin_success, txt_success, synonym_success, accumulated_mapping_stats, main_total, main_missing, proc_total, proc_missing


def collect_missing_identifiers(data: List[Dict], logger) -> Set[str]:
    """收集所有缺失SMILES的标识符（主分子ID + is_identifier=True的substance content）
    
    Args:
        data: 处理后的数据列表
        logger: 日志记录器
        
    Returns:
        Set[str]: 缺失SMILES的标识符集合
    """
    missing_identifiers = set()
    
    for entry in data:
        if not isinstance(entry, dict):
            continue
        
        # 收集主分子ID（如果缺失SMILES）
        entry_id = entry.get('id', '').strip()
        smiles_std = entry.get('smiles_from_txt_std', '').strip()
        if entry_id and not smiles_std:
            missing_identifiers.add(entry_id)
            logger.debug(f"收集缺失SMILES的主分子ID: {entry_id}")
        
        # 收集procedure中is_identifier=True且缺失SMILES的substance
        procedure = entry.get('procedure', {})
        if not isinstance(procedure, dict):
            continue
        
        # 检查procedure.substances
        if 'substances' in procedure and isinstance(procedure['substances'], list):
            for item in procedure['substances']:
                if isinstance(item, dict):
                    is_identifier = item.get('is_identifier', False)
                    content = item.get('content', '').strip()
                    item_smiles_std = item.get('smiles_std', '').strip()
                    
                    if is_identifier and content and not item_smiles_std:
                        missing_identifiers.add(content)
                        logger.debug(f"收集缺失SMILES的substance标识符: {content}")
    
    return missing_identifiers


def fill_missing_smiles_from_mapping(data: List[Dict], nested_mapping: Dict[str, Dict[str, str]], logger) -> tuple[int, int]:
    """使用IDT-SMILES映射填充缺失的SMILES（带缓存和单分子判断）
    
    功能：
    1. 根据 mol_num 进行缓存：只使用当前 mol_num 及之前的映射（如当前是 00032，只用 00001-00032）
    2. 保持最新：如果同一个指代符在多个映射中出现，使用更靠近当前 mol_num 的映射（后面的覆盖前面的）
    3. 单分子填充判断：如果主分子的 mol_num 对应的指代符列表只有单个 SMILES，则把该 SMILES 作为主分子的 smiles_from_txt
    4. 正确设置字段：主分子填充到 smiles_from_txt，substances 填充到 smiles
    
    Args:
        data: 要填充的数据列表
        nested_mapping: 嵌套的映射字典 {image_name: {idt: smiles}}
        logger: 日志记录器
        
    Returns:
        tuple: (主分子填充数量, substance填充数量)
    """
    main_filled = 0
    substance_filled = 0
    
    # 🔥 新增：标准化IDT的辅助函数
    def normalize_idt(idt: str) -> str:
        """标准化IDT：循环去掉外层括号（含方括号），转换为小写"""
        if not idt:
            return ""
        idt = idt.strip()
        changed = True
        while changed:
            changed = False
            if idt.startswith('(') and idt.endswith(')'):
                idt = idt[1:-1].strip()
                changed = True
            if idt.startswith('[') and idt.endswith(']'):
                idt = idt[1:-1].strip()
                changed = True
        return idt.lower()
    
    # 从图片名称中提取 mol_num 并按数字排序
    def extract_mol_num_from_image(image_name: str) -> int:
        """从图片名称提取 mol_num 数字部分"""
        try:
            parts = image_name.split('-C')
            if len(parts) >= 2:
                num_str = parts[-1].lstrip('0') or '0'
                return int(num_str)
        except (ValueError, AttributeError):
            pass
        return 0
    
    # 从图片名称中提取 mol_num 字符串（如 C00002）
    def extract_mol_num_str_from_image(image_name: str) -> str:
        """从图片名称提取 mol_num 字符串部分 (如 C00002)"""
        try:
            parts = image_name.split('-C')
            if len(parts) >= 2:
                return 'C' + parts[-1]
        except:
            pass
        return ""
    
    # 构建 mol_num -> image_name 映射
    mol_num_to_image = {}
    for image_name in nested_mapping.keys():
        mol_num_str = extract_mol_num_str_from_image(image_name)
        if mol_num_str:
            mol_num_to_image[mol_num_str] = image_name
    
    # 按 mol_num 数字排序所有图片名称
    sorted_image_names = sorted(
        nested_mapping.keys(),
        key=extract_mol_num_from_image
    )
    
    last_mol_num = None
    cumulative_cache = {}  # {idt: smiles} 累积缓存
    
    for entry in data:
        if not isinstance(entry, dict):
            continue
        
        mol_num = entry.get('mol_num', '').strip()
        
        # 更新累积缓存：只使用当前 mol_num 及之前的映射
        if mol_num and mol_num != last_mol_num:
            # 处理包含斜杠的 mol_num（如 "C00192/C00193"）
            mol_nums = [m.strip() for m in mol_num.split('/')]
            
            # 找到所有需要包含的 mol_num 的最大值
            max_num = 0
            for single_mol_num in mol_nums:
                # 提取数字部分用于比较
                try:
                    current_num = int(single_mol_num.lstrip('C').lstrip('0') or '0')
                    max_num = max(max_num, current_num)
                except (ValueError, AttributeError):
                    continue
            
            # 重新构建累积缓存：只包含 <= max_num 的所有映射（后面的覆盖前面的）
            cumulative_cache = {}
            for image_name in sorted_image_names:
                image_num = extract_mol_num_from_image(image_name)
                
                if image_num <= max_num:
                    # 后面的覆盖前面的（实现"最近定义"优先）
                    if image_name in nested_mapping:
                        # 🔥 使用标准化的IDT作为key
                        for idt, smiles in nested_mapping[image_name].items():
                            normalized_idt = normalize_idt(idt)
                            if normalized_idt:
                                cumulative_cache[normalized_idt] = smiles
                            # 🔥 对 Compound 类前缀，也注册去前缀后的 key
                            stripped = _extract_stripped_id(normalized_idt)
                            if stripped:
                                cumulative_cache[stripped] = smiles
            
            last_mol_num = mol_num
        
        # ========== 处理主分子 ==========
        entry_id = entry.get('id', '').strip()
        smiles_std = entry.get('smiles_from_txt_std', '').strip()
        
        if entry_id and not smiles_std and mol_num:
            # 1. 先尝试单分子填充判断
            first_mol_num = mol_num.split('/')[0].strip()
            # 确保格式一致：如果没有 "C" 前缀，添加它（保持前导零）
            if not first_mol_num.startswith('C'):
                first_mol_num = 'C' + first_mol_num
            
            if first_mol_num in mol_num_to_image:
                image_name = mol_num_to_image[first_mol_num]
                if image_name in nested_mapping:
                    mol_smiles_dict = nested_mapping[image_name]
                    
                    # 获取所有非空的 SMILES
                    mol_smiles_list = [s for s in mol_smiles_dict.values() if s]
                    
                    # 如果只有一个分子，直接使用它的 SMILES
                    if len(mol_smiles_list) == 1:
                        smiles = mol_smiles_list[0]
                        smiles_std_result = standardize_smiles(smiles)
                        if smiles_std_result:
                            set_smiles_fields(entry, smiles, smiles_std_result, "idt_single_mol", is_main_molecule=True)
                            main_filled += 1
                            logger.info(f"单分子匹配: 主分子 {entry_id} (mol_num={mol_num}) -> {smiles}")
                            # 单分子填充成功，跳过后续的缓存匹配
                            continue
            
            # 2. 使用累积缓存匹配（标准化IDT进行查找）
            normalized_entry_id = normalize_idt(entry_id)
            if normalized_entry_id and normalized_entry_id in cumulative_cache:
                mapped_smiles = cumulative_cache[normalized_entry_id]
                if mapped_smiles:
                    smiles_std_result = standardize_smiles(mapped_smiles)
                    if smiles_std_result:
                        set_smiles_fields(entry, mapped_smiles, smiles_std_result, "idt_match", is_main_molecule=True)
                        main_filled += 1
                        logger.info(f"通过IDT匹配填充主分子 {entry_id} 的SMILES: {mapped_smiles}")
        
        # ========== 处理procedure中的substance SMILES ==========
        procedure = entry.get('procedure', {})
        if not isinstance(procedure, dict):
            continue
        
        # 填充procedure.substances
        if 'substances' in procedure and isinstance(procedure['substances'], list):
            for item in procedure['substances']:
                if isinstance(item, dict):
                    is_identifier = item.get('is_identifier', False)
                    content = item.get('content', '').strip()
                    item_smiles_std = item.get('smiles_std', '').strip()
                    
                    if is_identifier and content and not item_smiles_std:
                        # 使用累积缓存匹配（标准化IDT进行查找）
                        normalized_content = normalize_idt(content)
                        if normalized_content and normalized_content in cumulative_cache:
                            mapped_smiles = cumulative_cache[normalized_content]
                            if mapped_smiles:
                                smiles_std_result = standardize_smiles(mapped_smiles)
                                if smiles_std_result:
                                    set_smiles_fields(item, mapped_smiles, smiles_std_result, "idt_match", is_main_molecule=False)
                                    substance_filled += 1
                                    logger.debug(f"通过IDT匹配填充substance {content} 的SMILES: {mapped_smiles}")
    
    return main_filled, substance_filled


def calculate_detailed_statistics(data: List[Dict], logger) -> Dict[str, Any]:
    """计算详细的 SMILES 转换统计信息
    
    统计维度：
    1. 主分子：有/无指代符（ID）的 SMILES 转换成功率
    2. Substances：is_identifier 为 True/False 的 SMILES 转换成功率
    
    Args:
        data: 处理后的数据列表
        logger: 日志记录器
        
    Returns:
        Dict: 详细统计信息
    """
    # 主分子统计
    main_with_id_total = 0  # 有 ID 的主分子总数
    main_with_id_success = 0  # 有 ID 且有 SMILES 的主分子数
    main_without_id_total = 0  # 无 ID 的主分子总数
    main_without_id_success = 0  # 无 ID 且有 SMILES 的主分子数
    
    # Substances 统计
    sub_identifier_total = 0  # is_identifier=True 的 substances 总数
    sub_identifier_success = 0  # is_identifier=True 且有 SMILES 的 substances 数
    sub_non_identifier_total = 0  # is_identifier=False 的 substances 总数
    sub_non_identifier_success = 0  # is_identifier=False 且有 SMILES 的 substances 数
    
    for entry in data:
        if not isinstance(entry, dict):
            continue
        
        # ========== 统计主分子 ==========
        entry_id = entry.get('id', '').strip()
        smiles_std = entry.get('smiles_from_txt_std', '').strip()
        
        # 判断是否有 ID：直接看 id 字段是否为空
        has_id = bool(entry_id)
        
        if has_id:
            main_with_id_total += 1
            if smiles_std:
                main_with_id_success += 1
        else:
            main_without_id_total += 1
            if smiles_std:
                main_without_id_success += 1
        
        # ========== 统计 Substances ==========
        procedure = entry.get('procedure', {})
        if not isinstance(procedure, dict):
            continue
        
        # 统计 procedure.substances
        if 'substances' in procedure and isinstance(procedure['substances'], list):
            for item in procedure['substances']:
                if not isinstance(item, dict):
                    continue
                
                is_identifier = item.get('is_identifier', False)
                item_smiles_std = item.get('smiles_std', '').strip()
                
                if is_identifier:
                    sub_identifier_total += 1
                    if item_smiles_std:
                        sub_identifier_success += 1
                else:
                    sub_non_identifier_total += 1
                    if item_smiles_std:
                        sub_non_identifier_success += 1
    
    # 计算成功率
    main_with_id_rate = (main_with_id_success / main_with_id_total * 100) if main_with_id_total > 0 else 0
    main_without_id_rate = (main_without_id_success / main_without_id_total * 100) if main_without_id_total > 0 else 0
    sub_identifier_rate = (sub_identifier_success / sub_identifier_total * 100) if sub_identifier_total > 0 else 0
    sub_non_identifier_rate = (sub_non_identifier_success / sub_non_identifier_total * 100) if sub_non_identifier_total > 0 else 0
    
    stats = {
        'main_with_id': {
            'total': main_with_id_total,
            'success': main_with_id_success,
            'rate': main_with_id_rate
        },
        'main_without_id': {
            'total': main_without_id_total,
            'success': main_without_id_success,
            'rate': main_without_id_rate
        },
        'sub_identifier': {
            'total': sub_identifier_total,
            'success': sub_identifier_success,
            'rate': sub_identifier_rate
        },
        'sub_non_identifier': {
            'total': sub_non_identifier_total,
            'success': sub_non_identifier_success,
            'rate': sub_non_identifier_rate
        }
    }
    
    # 打印详细统计信息
    logger.info("")
    logger.info("=" * 80)
    logger.info("详细 SMILES 转换统计")
    logger.info("=" * 80)
    logger.info("")
    logger.info("【主分子统计】")
    logger.info(f"  有 ID 的主分子: {main_with_id_success}/{main_with_id_total} ({main_with_id_rate:.2f}%) 转换成功")
    logger.info(f"  无 ID 的主分子: {main_without_id_success}/{main_without_id_total} ({main_without_id_rate:.2f}%) 转换成功")
    logger.info("")
    logger.info("【Substances 统计】")
    logger.info(f"  is_identifier=True:  {sub_identifier_success}/{sub_identifier_total} ({sub_identifier_rate:.2f}%) 转换成功")
    logger.info(f"  is_identifier=False: {sub_non_identifier_success}/{sub_non_identifier_total} ({sub_non_identifier_rate:.2f}%) 转换成功")
    logger.info("=" * 80)
    
    return stats


def fill_with_global_mapping(data: List[Dict], idt_data: Dict[str, List[Dict]], logger) -> tuple[int, int]:
    """使用全局映射进行最终补全（不考虑 mol_num 顺序，使用所有映射）
    
    这是最后的兜底策略：对于仍然缺失 SMILES 的主分子和 substances，
    使用全局所有的映射尝试补全（后面的覆盖前面的）
    
    Args:
        data: 要填充的数据列表
        idt_data: IDT预匹配数据 {image_name: [{index, idt, smiles, ...}, ...]}
        logger: 日志记录器
        
    Returns:
        tuple: (主分子填充数量, substance填充数量)
    """
    if not _cross_record.get():
        return (0, 0)
    main_filled = 0
    substance_filled = 0
    
    def normalize_idt(idt: str) -> str:
        """标准化IDT：循环去掉外层括号（含方括号），转换为小写"""
        if not idt:
            return ""
        idt = idt.strip()
        changed = True
        while changed:
            changed = False
            if idt.startswith('(') and idt.endswith(')'):
                idt = idt[1:-1].strip()
                changed = True
            if idt.startswith('[') and idt.endswith(']'):
                idt = idt[1:-1].strip()
                changed = True
        return idt.lower()
    
    def extract_mol_num_from_image(image_name: str) -> int:
        """从图片名称提取 mol_num 数字部分"""
        try:
            parts = image_name.split('-C')
            if len(parts) >= 2:
                num_str = parts[-1].lstrip('0') or '0'
                return int(num_str)
        except (ValueError, AttributeError):
            pass
        return 0
    
    # 从新格式构建 {image_name: {idt: smiles}} 映射
    nested_mapping = _build_idt_smiles_mapping_from_idt_data(idt_data)
    
    # 按 mol_num 数字排序所有图片名称
    sorted_image_names = sorted(
        nested_mapping.keys(),
        key=extract_mol_num_from_image
    )
    
    # 构建全局映射：包含所有映射（后面的覆盖前面的）
    # 🔥 同时注册去 Compound 前缀后的 key
    global_mapping = {}
    for image_name in sorted_image_names:
        for idt, smiles in nested_mapping[image_name].items():
            normalized_idt = normalize_idt(idt)
            if normalized_idt:
                global_mapping[normalized_idt] = smiles
            stripped = _extract_stripped_id(normalized_idt)
            if stripped:
                global_mapping[stripped] = smiles
    
    logger.info(f"  构建全局映射: {len(global_mapping)} 个指代符")
    
    for entry in data:
        if not isinstance(entry, dict):
            continue
        
        # 🔥 使用 _match_in_cache 填充主分子（支持 chemical_name 优先匹配）
        entry_id = entry.get('id', '').strip()
        smiles_std = entry.get('smiles_from_txt_std', '').strip()
        
        if entry_id and not smiles_std:
            matched = _match_in_cache(entry_id, entry_id, global_mapping)
            if matched:
                smiles_std_result = standardize_smiles(matched)
                if smiles_std_result:
                    set_smiles_fields(entry, matched, smiles_std_result, "idt_global", is_main_molecule=True)
                    main_filled += 1
                    logger.debug(f"全局映射填充主分子 {entry_id} 的SMILES: {matched[:50]}")
        
        # 🔥 使用 _fill_subs_with_cache 填充 substances（支持 chemical_name 匹配）
        procedure = entry.get('procedure', {})
        if not isinstance(procedure, dict):
            continue
        
        substance_filled += _fill_subs_with_cache(procedure.get('substances', []), global_mapping, "idt_global", logger)
    
    return main_filled, substance_filled


def fill_with_single_molecule_match(data: List[Dict], idt_data: Dict[str, List[Dict]], logger) -> tuple[int, int]:
    """使用单分子匹配策略填充SMILES
    
    如果某个图片只有一个分子（列表长度=1），直接使用它的 SMILES
    
    注意：此函数只填充主分子的 SMILES，不填充 substance，因为：
    - 主分子的 mol_num 对应图片编号，可以通过图片匹配 SMILES
    - substance 中的化合物通常是反应物/试剂，没有对应的 mol_num
    
    Args:
        data: 要填充的数据列表
        idt_data: IDT预匹配数据 {image_name: [{index, idt, smiles, ...}, ...]}
        logger: 日志记录器
        
    Returns:
        tuple: (主分子填充数量, substance填充数量) - substance填充数量始终为0
    """
    main_filled = 0
    substance_filled = 0  # 保持为0，仅为兼容接口
    
    # 从图片名称中提取 mol_num
    def extract_mol_num_from_image(image_name: str) -> str:
        """从图片名称提取 mol_num 部分 (如 00002，不包含 'C' 前缀)"""
        try:
            parts = image_name.split('-C')
            if len(parts) >= 2:
                return parts[-1]  # 返回数字部分，不包含 'C'
        except:
            pass
        return ""
    
    # 构建 mol_num -> (image_name, smiles) 映射（仅单分子图）
    mol_num_to_single_smiles = {}
    for image_name, mol_list in idt_data.items():
        if not isinstance(mol_list, list) or len(mol_list) != 1:
            continue
        mol = mol_list[0]
        if mol is None or not isinstance(mol, dict):
            continue
        smiles = mol.get('smiles') or ''  # smiles 可能为 None
        if not smiles:
            continue
        mol_num = extract_mol_num_from_image(image_name)
        if mol_num:
            mol_num_to_single_smiles[mol_num] = smiles
    
    logger.info(f"  构建单分子映射: {len(mol_num_to_single_smiles)} 个图片")
    
    for entry in data:
        if not isinstance(entry, dict):
            continue
        
        mol_num = entry.get('mol_num', '').strip()
        
        # 只处理主分子
        smiles_std = entry.get('smiles_from_txt_std', '').strip()
        
        if not smiles_std and mol_num:
            # 处理包含斜杠的 mol_num（如 "C00192/C00193"）
            first_mol_num = mol_num.split('/')[0].strip()
            
            if first_mol_num in mol_num_to_single_smiles:
                smiles = mol_num_to_single_smiles[first_mol_num]
                smiles_std_result = standardize_smiles(smiles)
                if smiles_std_result:
                    set_smiles_fields(entry, smiles, smiles_std_result, "idt_single_mol", is_main_molecule=True)
                    main_filled += 1
                    entry_id = entry.get('id', '').strip() or 'N/A'
                    logger.info(f"单分子匹配: 主分子 {entry_id} (mol_num={mol_num}) -> {smiles}")
    
    return main_filled, substance_filled


# ============================================================
# IDT 补全辅助函数（从 idt_smiles_refill.py 迁移）
# ============================================================

# Compound 类前缀：去掉后保留纯指代符
_REMOVABLE_PREFIXES = [
    'compound', 'cpd', 'cpd.',
    'example', 'ex', 'ex.',
]

# Intermediate 前缀正则（用于识别 is_identifier）
_INTERMEDIATE_PREFIX_RE = re.compile(
    r'^(?:intermediate|int\.?)\s+(.+)$',
    re.IGNORECASE
)
# 纯字母且长度 >= 4 的视为化学名称词，不是指代符
_CHEM_WORD_PATTERN = re.compile(r'^[a-z]{4,}$', re.IGNORECASE)


def _normalize_idt(idt: str) -> str:
    """标准化 IDT 标识符：循环去掉外层括号（含方括号），转小写，strip"""
    if not idt or not isinstance(idt, str):
        return ""
    idt = idt.strip()
    # 循环剥离外层括号和方括号，处理嵌套情况如 ((1a)) → 1a
    changed = True
    while changed:
        changed = False
        if idt.startswith('(') and idt.endswith(')'):
            idt = idt[1:-1].strip()
            changed = True
        if idt.startswith('[') and idt.endswith(']'):
            idt = idt[1:-1].strip()
            changed = True
    return idt.lower()


def _extract_stripped_id(name: str) -> Optional[str]:
    """对于 Compound 类前缀，去掉前缀后返回纯指代符部分。其他返回 None。"""
    if not name or not isinstance(name, str):
        return None
    name_lower = name.strip().lower()
    for prefix in _REMOVABLE_PREFIXES:
        pat = prefix + r'\s+'
        m = re.match(pat, name_lower)
        if m:
            remainder = name_lower[m.end():].strip()
            if remainder:
                return remainder
    return None


def _is_intermediate_identifier(chemical_name: str) -> bool:
    """判断 chemical_name 是否是 Intermediate 类指代符
    
    匹配规则：
    - "Intermediate J", "Intermediate 5a", "Intermediate I-1" → True
    - "intermediate phenol", "intermediate amine" → False（纯字母≥4字符视为化学名）
    """
    if not chemical_name or not isinstance(chemical_name, str):
        return False
    m = _INTERMEDIATE_PREFIX_RE.match(chemical_name.strip())
    if not m:
        return False
    suffix = m.group(1).strip()
    if not suffix:
        return False
    if _CHEM_WORD_PATTERN.match(suffix):
        return False
    return True


def _match_in_cache(content: str, chemical_name: str, cache: Dict[str, str]) -> Optional[str]:
    """在 cache 中尝试匹配。
    优先级：完整 chemical_name → chemical_name 去 Compound 前缀
          → 纯 content → content 去 Compound 前缀
    """
    norm_content = _normalize_idt(content) if content else ""
    norm_chem_name = _normalize_idt(chemical_name) if chemical_name else ""
    
    # 1. 完整 chemical_name
    if norm_chem_name and norm_chem_name in cache:
        return cache[norm_chem_name]
    
    # 2. chemical_name 去 Compound 前缀
    if norm_chem_name:
        stripped = _extract_stripped_id(norm_chem_name)
        if stripped and stripped in cache:
            return cache[stripped]
    
    # 3. 纯 content
    if norm_content and norm_content != norm_chem_name and norm_content in cache:
        return cache[norm_content]
    
    # 4. content 去 Compound 前缀
    if norm_content:
        stripped_content = _extract_stripped_id(norm_content)
        if stripped_content and stripped_content not in (norm_chem_name, norm_content) and stripped_content in cache:
            return cache[stripped_content]
    
    return None


def _fill_subs_with_cache(items: list, cache: Dict[str, str], src_label: str, logger=None) -> int:
    """用 cache 填充 substances 列表（支持 chemical_name 优先匹配）"""
    filled = 0
    if not isinstance(items, list):
        return 0
    
    for item in items:
        if not isinstance(item, dict):
            continue
        
        is_identifier = item.get('is_identifier', False)
        if not is_identifier:
            continue
        
        content = item.get('content', '').strip()
        chemical_name = item.get('chemical_name', '').strip()
        item_smiles_std = item.get('smiles_std', '').strip()
        
        if item_smiles_std:
            continue
        
        if not content and not chemical_name:
            continue
        
        matched = _match_in_cache(content, chemical_name, cache)
        if matched:
            smiles_std = standardize_smiles(matched)
            if smiles_std:
                set_smiles_fields(item, matched, smiles_std, src_label, is_main_molecule=False)
                filled += 1
                if logger:
                    logger.debug(f"{src_label}: substance '{chemical_name or content}' -> {smiles_std[:50]}")
    
    return filled


def _force_mark_intermediate_identifiers(data: List[Dict], logger=None) -> int:
    """对含 Intermediate 前缀的化合物强制设置 is_identifier=True"""
    marked = 0
    
    for entry in data:
        if not isinstance(entry, dict):
            continue
        proc = entry.get('procedure', {})
        if not isinstance(proc, dict):
            continue
        
        for field in ['substances', 'products']:
            items = proc.get(field, [])
            if not isinstance(items, list):
                continue
            for item in items:
                if not isinstance(item, dict):
                    continue
                chemical_name = item.get('chemical_name', '').strip()
                if _is_intermediate_identifier(chemical_name):
                    if not item.get('is_identifier', False):
                        item['is_identifier'] = True
                        marked += 1
        
        stages = proc.get('stages', [])
        if isinstance(stages, list):
            for stage in stages:
                if not isinstance(stage, dict):
                    continue
                items = stage.get('substances', [])
                if not isinstance(items, list):
                    continue
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    chemical_name = item.get('chemical_name', '').strip()
                    if _is_intermediate_identifier(chemical_name):
                        if not item.get('is_identifier', False):
                            item['is_identifier'] = True
                            marked += 1
    
    if logger and marked > 0:
        logger.info(f"  强制标记了 {marked} 个 Intermediate 指代符")
    
    return marked


def _build_idt_smiles_mapping_from_idt_data(idt_data: Dict[str, List[Dict]]) -> Dict[str, Dict[str, str]]:
    """从新格式 idt_data 构建 {image_name: {idt: smiles}} 映射
    
    新格式: {image_name: [{index, idt: [str, ...], smiles, ...}, ...]}
    输出: {image_name: {idt: smiles}}（只包含有 idt 的分子）
    
    Args:
        idt_data: IDT预匹配数据
        
    Returns:
        嵌套映射字典 {image_name: {idt: smiles}}
    """
    result = {}
    for image_name, mol_list in idt_data.items():
        if not isinstance(mol_list, list):
            continue
        idt_smiles_map = {}
        for mol in mol_list:
            if mol is None or not isinstance(mol, dict):
                continue
            smiles = mol.get('smiles') or ''  # smiles 可能为 None
            idt_list = mol.get('idt') or []   # idt 可能为 None
            if not smiles or not isinstance(idt_list, list):
                continue
            for idt in idt_list:
                if idt:  # 跳过空字符串
                    idt_smiles_map[idt] = smiles
        if idt_smiles_map:
            result[image_name] = idt_smiles_map
    return result


def fill_with_cumulative_scan(data: List[Dict], idt_data: Dict[str, List[Dict]], logger) -> tuple[int, int]:
    """使用累积映射进行最终扫描补全

    对于每个分子，使用其 mol_num 及之前的所有映射进行补全（"最近定义"优先）。
    匹配时同时尝试完整名称和去 Compound 前缀后的名称；substance 匹配时优先用 chemical_name，再用 content。

    Args:
        data: 要填充的数据列表
        idt_data: IDT预匹配数据 {image_name: [{index, idt, smiles, ...}, ...]}
        logger: 日志记录器

    Returns:
        tuple: (主分子填充数量, substance填充数量)
    """
    if not _cross_record.get():
        return (0, 0)
    main_filled = 0
    substance_filled = 0

    def normalize_idt(idt: str) -> str:
        """标准化IDT：循环去掉外层括号（含方括号），转换为小写"""
        if not idt:
            return ""
        idt = idt.strip()
        changed = True
        while changed:
            changed = False
            if idt.startswith('(') and idt.endswith(')'):
                idt = idt[1:-1].strip()
                changed = True
            if idt.startswith('[') and idt.endswith(']'):
                idt = idt[1:-1].strip()
                changed = True
        return idt.lower()

    def extract_mol_num(image_name: str) -> int:
        """从图片名称提取 mol_num 数字部分"""
        try:
            parts = image_name.split('-C')
            if len(parts) >= 2:
                num_str = parts[-1].lstrip('0') or '0'
                return int(num_str)
        except (ValueError, AttributeError):
            pass
        return 0

    # 从新格式构建 {image_name: {idt: smiles}} 映射
    nested_mapping = _build_idt_smiles_mapping_from_idt_data(idt_data)

    total_mappings = sum(len(d) for d in nested_mapping.values())
    logger.info(f"  构建IDT映射: {total_mappings} 个IDT-SMILES对（{len(nested_mapping)} 个图片）")

    sorted_image_names = sorted(
        nested_mapping.keys(),
        key=extract_mol_num
    )

    last_mol_num = None
    cumulative_cache = {}

    for entry in data:
        if not isinstance(entry, dict):
            continue

        mol_num = entry.get('mol_num', '').strip().lstrip('C')

        # 基于 mol_num 更新累积缓存（411 逻辑：不读 XML）
        if mol_num and mol_num != last_mol_num:
            mol_nums = [m.strip() for m in mol_num.split('/')]
            for single_mol_num in mol_nums:
                try:
                    current_num = int(single_mol_num.lstrip('0') or '0')
                except (ValueError, AttributeError):
                    continue

                for image_name in sorted_image_names:
                    image_num = extract_mol_num(image_name)
                    if image_num <= current_num:
                        for idt, smiles in nested_mapping[image_name].items():
                            norm = normalize_idt(idt)
                            if norm:
                                cumulative_cache[norm] = smiles
                            stripped = _extract_stripped_id(norm)
                            if stripped:
                                cumulative_cache[stripped] = smiles

            last_mol_num = mol_num

        # 使用 _match_in_cache 填充主分子（支持 chemical_name 优先匹配）
        entry_id = entry.get('id', '').strip()
        smiles_std = entry.get('smiles_from_txt_std', '').strip()

        if entry_id and not smiles_std:
            matched = _match_in_cache(entry_id, entry_id, cumulative_cache)
            if matched:
                smiles_std_result = standardize_smiles(matched)
                if smiles_std_result:
                    set_smiles_fields(entry, matched, smiles_std_result, "idt_cumulative", is_main_molecule=True)
                    main_filled += 1
                    logger.debug(f"累积扫描: 主分子 {entry_id} -> {matched[:50]}")

        # 使用 _fill_subs_with_cache 填充 substances（支持 chemical_name 匹配）
        procedure = entry.get('procedure', {})
        if not isinstance(procedure, dict):
            continue

        substance_filled += _fill_subs_with_cache(procedure.get('substances', []), cumulative_cache, "idt_cumulative", logger)

    return main_filled, substance_filled


def fill_with_identifier_accumulation(data: List[Dict], logger) -> tuple[int, int]:
    """阶段4：累积指代符映射补全
    
    单遍策略：从头遍历数据，边记录边查找。
    
    1. 如果主分子有 smiles_from_txt_std 且 id 非空，记录 (id → smiles)
    2. 如果 substance 有 smiles_std 且 is_identifier=True，记录 (content → smiles) 和 (chemical_name → smiles)
    3. 当遇到有指代符但 smiles 为空的情况，从当前已有的映射表中查找填充
    
    改进点（相对旧版）：
    - substance 填充时优先用 chemical_name 匹配，再用 content
    - 记录时同时记录 content 和 chemical_name
    
    Args:
        data: 要填充的数据列表
        logger: 日志记录器
        
    Returns:
        tuple: (主分子填充数量, substance填充数量)
    """
    if not _cross_record.get():
        return (0, 0)
    main_filled = 0
    substance_filled = 0
    
    # 累积映射表：{identifier: smiles_std}，边遍历边增长
    cumulative_mapping = {}
    
    def _process_substance_list(items, cumulative_mapping, substance_filled_count):
        """处理 substances 列表：尝试填充并记录（所有 key 统一用小写）"""
        if not isinstance(items, list):
            return substance_filled_count
        
        for item in items:
            if not isinstance(item, dict):
                continue
            
            content = item.get('content', '').strip()
            chemical_name = item.get('chemical_name', '').strip()
            is_identifier = item.get('is_identifier', False)
            item_smiles_std = item.get('smiles_std', '').strip()
            
            content_key = content.lower() if content else ""
            chem_name_key = chemical_name.lower() if chemical_name else ""
            
            # 尝试填充（如果是指代符且缺失 SMILES）
            if is_identifier and not item_smiles_std:
                matched = None
                # 🔥 优先用 chemical_name 匹配，再用 content
                if chem_name_key and chem_name_key in cumulative_mapping:
                    matched = cumulative_mapping[chem_name_key]
                elif content_key and content_key in cumulative_mapping:
                    matched = cumulative_mapping[content_key]
                
                if matched:
                    smiles_std_result = standardize_smiles(matched)
                    if smiles_std_result:
                        set_smiles_fields(item, matched, smiles_std_result, "idt_identifier_accum", is_main_molecule=False)
                        substance_filled_count += 1
            
            # 记录到映射表（如果是指代符且有 SMILES）
            # 重新读取（可能刚被填充了）
            item_smiles_std = item.get('smiles_std', '').strip()
            if is_identifier and item_smiles_std:
                if content_key:
                    cumulative_mapping[content_key] = item_smiles_std
                # 🔥 同时记录 chemical_name
                if chem_name_key and chem_name_key != content_key:
                    cumulative_mapping[chem_name_key] = item_smiles_std
        
        return substance_filled_count
    
    for entry in data:
        if not isinstance(entry, dict):
            continue
        
        entry_id = entry.get('id', '').strip()
        entry_id_key = entry_id.lower() if entry_id else ""
        
        # ========== 第1步：尝试填充主分子（如果缺失）==========
        main_smiles_std = entry.get('smiles_from_txt_std', '').strip()
        
        if entry_id_key and not main_smiles_std:
            if entry_id_key in cumulative_mapping:
                smiles = cumulative_mapping[entry_id_key]
                smiles_std_result = standardize_smiles(smiles)
                if smiles_std_result:
                    set_smiles_fields(entry, smiles, smiles_std_result, "idt_identifier_accum", is_main_molecule=True)
                    main_filled += 1
                    logger.debug(f"指代符累积: 主分子 {entry_id} -> {smiles[:50]}")
        
        # ========== 第2步：记录主分子到映射表（如果有 SMILES）==========
        # 重新读取（可能刚被填充了）
        main_smiles_std = entry.get('smiles_from_txt_std', '').strip()
        if entry_id_key and main_smiles_std:
            cumulative_mapping[entry_id_key] = main_smiles_std
        
        # ========== 第3步：处理 procedure 中的 substances ==========
        procedure = entry.get('procedure', {})
        if not isinstance(procedure, dict):
            continue
        
        substance_filled = _process_substance_list(
            procedure.get('substances', []), cumulative_mapping, substance_filled
        )
    
    logger.info(f"  累积映射表最终大小: {len(cumulative_mapping)} 个指代符")
    
    return main_filled, substance_filled


def fill_with_chemical_name_mapping(data: List[Dict], logger) -> int:
    """阶段5：通过主分子化学名称映射补全substances的SMILES
    
    策略：
    1. 第一遍遍历：收集所有主分子的 (iupac_name, smiles_from_txt, smiles_from_txt_std) 映射
    2. 第二遍遍历：对于缺失 SMILES 的 substances，用其 chemical_name 在映射表中查找并填充
    
    Args:
        data: 要填充的数据列表
        logger: 日志记录器
        
    Returns:
        int: substance填充数量
    """
    if not _cross_record.get():
        return 0
    substance_filled = 0
    
    # ========== 第一遍：收集主分子的化学名称映射 ==========
    # 映射表：{iupac_name_lower: (smiles_from_txt, smiles_from_txt_std)}
    chemical_name_mapping = {}
    
    for entry in data:
        if not isinstance(entry, dict):
            continue
        
        iupac_name = entry.get('iupac_name', '').strip()
        smiles_from_txt = entry.get('smiles_from_txt', '').strip()
        smiles_from_txt_std = entry.get('smiles_from_txt_std', '').strip()
        
        # 只记录有 IUPAC 名称且有 SMILES 的主分子
        if iupac_name and smiles_from_txt_std:
            # 使用小写的化学名称作为key（不区分大小写匹配）
            iupac_name_lower = iupac_name.lower()
            chemical_name_mapping[iupac_name_lower] = (smiles_from_txt, smiles_from_txt_std)
            logger.debug(f"收集主分子化学名称映射: {iupac_name} -> {smiles_from_txt_std}")
    
    logger.info(f"  收集到 {len(chemical_name_mapping)} 个主分子化学名称映射")
    
    # ========== 第二遍：使用映射表填充 substances ==========
    for entry in data:
        if not isinstance(entry, dict):
            continue
        
        procedure = entry.get('procedure', {})
        if not isinstance(procedure, dict):
            continue
        
        # 处理 procedure.substances
        if 'substances' in procedure and isinstance(procedure['substances'], list):
            for item in procedure['substances']:
                if not isinstance(item, dict):
                    continue
                
                chemical_name = item.get('chemical_name', '').strip()
                item_smiles_std = item.get('smiles_std', '').strip()
                
                # 如果 substance 缺失 SMILES 且有 chemical_name
                if chemical_name and not item_smiles_std:
                    chemical_name_lower = chemical_name.lower()
                    
                    # 在映射表中查找
                    if chemical_name_lower in chemical_name_mapping:
                        smiles, smiles_std = chemical_name_mapping[chemical_name_lower]
                        
                        # 填充 SMILES
                        set_smiles_fields(item, smiles, smiles_std, "chemical_name_mapping", is_main_molecule=False)
                        substance_filled += 1
                        logger.debug(f"化学名称映射: substance '{chemical_name}' -> {smiles_std}")
    
    return substance_filled


def _convert_names_native(input_file: Path, output_dir: Path,
                 opsin_jar: Optional[str] = None,
                 batch_size: int = 100,
                 api_client: openai.AsyncOpenAI = None,
                 model: str = "gpt-4o-mini",
                 idt_dir: Optional[str] = None,
                 patent_input_dir: Optional[str] = None) -> Path:
    """将化合物名称转换为SMILES
    
    Args:
        api_client: OpenAI 异步客户端（用于同义词投票）
        model: LLM 模型名称
        idt_dir: IDT-SMILES 预匹配结果目录（每个专利一个JSON文件）
        patent_input_dir: 原始专利输入目录（保留参数，当前未用于 XML 解析）
    """
    logger = setup_logger("IUPACConverter")
    logger.info(f"处理输入: {input_file}")
    
    # 🔥 如果没有传入 api_client，则创建独立的客户端
    if api_client is None:
        try:
            logger.info("未传入 API 客户端，正在创建独立的 DeepSeek 客户端...")
            api_client = create_deepseek_client_for_iupac(model)
            logger.info("独立 API 客户端创建成功")
        except Exception as e:
            logger.warning(f"无法创建 API 客户端: {e}，LLM 功能将不可用")
            api_client = None
    
    try:
        ensure_dir(output_dir)
        
        if opsin_jar is None:
            opsin_jar = config["paths.opsin_jar"]
        
        if not Path(opsin_jar).exists():
            raise FileNotFoundError(f"OPSIN JAR文件不存在: {opsin_jar}")

        input_path = Path(input_file)
        total_success = total_fail = total_files = 0
        total_opsin_success = total_txt_success = total_synonym_success = 0
        # 🔥 新增：全局统计主分子和procedure字段的SMILES缺失情况
        total_main_count = total_main_missing = 0
        total_proc_count = total_proc_missing = 0
        last_output_file = None
        
        # 处理目录或单个文件
        if input_path.is_dir():
            json_files = list(input_path.glob("**/*.json"))
            if not json_files:
                raise FileNotFoundError(f"目录中没有找到JSON文件: {input_path}")
        else:
            json_files = [input_path]
        
        for json_file in json_files:
            total_files += 1
            
            # 从文件名获取DOI
            paper_doi = json_file.name.replace(".json", "")
            logger.info(f"处理文献: {paper_doi}")
            
            if input_path.is_dir():
                relative_path = json_file.relative_to(input_path)
                output_subdir = output_dir / relative_path.parent
                ensure_dir(output_subdir)
                output_file = output_subdir / json_file.name
            else:
                output_file = output_dir / json_file.name
            
            data = load_json(json_file)
            if not isinstance(data, list):
                logger.warning(f"跳过非数组格式的JSON文件: {json_file}")
                continue
            
            total_entries = len(data)
            logger.info(f"处理文件 {json_file.name}，共有 {total_entries} 个条目")
            
            # 🔥 创建全局同义词结果缓存（跨batch共享）
            synonym_results_cache = {}
            
            # 批量处理
            processed_data = []
            batch_success = batch_fail = batch_valid = 0
            batch_opsin_success = batch_txt_success = batch_synonym_success = 0
            # 🔥 新增：batch级别的SMILES缺失统计
            batch_main_count = batch_main_missing = 0
            batch_proc_count = batch_proc_missing = 0
            batch_mapping_stats = None
            
            with tqdm(total=total_entries, desc=f"处理 {json_file.name}", ncols=80) as pbar:
                for i in range(0, total_entries, batch_size):
                    batch = data[i:i + batch_size]
                    # 为每个batch添加paper_doi
                    for entry in batch:
                        if isinstance(entry, dict):
                            entry['doi'] = paper_doi
                    # 🔥 传递全局缓存和 input_dir 给每个batch
                    result, s, f, v, opsin_s, txt_s, syn_s, mapping_stats, m_total, m_missing, p_total, p_missing = process_batch(batch, opsin_jar, json_file, api_client, model, synonym_results_cache)
                    processed_data.extend(result)
                    batch_success += s
                    batch_fail += f
                    batch_valid += v
                    batch_opsin_success += opsin_s
                    batch_txt_success += txt_s
                    batch_synonym_success += syn_s
                    # 🔥 累加SMILES缺失统计
                    batch_main_count += m_total
                    batch_main_missing += m_missing
                    batch_proc_count += p_total
                    batch_proc_missing += p_missing
                    # 保存第一个batch的映射统计信息
                    if batch_mapping_stats is None and mapping_stats:
                        batch_mapping_stats = mapping_stats
                    pbar.update(len(batch))
            
            save_json(processed_data, output_file)
            last_output_file = output_file
            
            total_success += batch_success
            total_fail += batch_fail
            total_opsin_success += batch_opsin_success
            total_txt_success += batch_txt_success
            total_synonym_success += batch_synonym_success
            # 🔥 累加全局SMILES缺失统计
            total_main_count += batch_main_count
            total_main_missing += batch_main_missing
            total_proc_count += batch_proc_count
            total_proc_missing += batch_proc_missing
            
            success_rate = (batch_success / batch_valid * 100) if batch_valid > 0 else 0
            
            # 构建详细的转换统计信息
            conversion_details = []
            if batch_txt_success > 0:
                conversion_details.append(f"TXT: {batch_txt_success}")
            if batch_opsin_success > 0:
                conversion_details.append(f"OPSIN: {batch_opsin_success}")
            if batch_synonym_success > 0:
                conversion_details.append(f"同义词投票: {batch_synonym_success}")
            
            conversion_info = ", ".join(conversion_details) if conversion_details else "无"
            
            # 构建映射统计信息（专利简化版：只显示stage2和stage3）
            mapping_info = ""
            if batch_mapping_stats and batch_mapping_stats.get('total_mappings', 0) > 0:
                stats = batch_mapping_stats
                mapping_parts = []
                if stats.get('stage2_count', 0) > 0:
                    mapping_parts.append(f"stage2: {stats['stage2_count']}")
                if stats.get('stage3_count', 0) > 0:
                    mapping_parts.append(f"stage3: {stats['stage3_count']}")
                if stats.get('conflicts_resolved_by_stage3', 0) > 0:
                    mapping_parts.append(f"stage3解决冲突: {stats['conflicts_resolved_by_stage3']}")
                if stats.get('conflicts_used_last_occurrence', 0) > 0:
                    mapping_parts.append(f"使用最后出现: {stats['conflicts_used_last_occurrence']}")
                if mapping_parts:
                    mapping_info = f"，映射增强 ({', '.join(mapping_parts)}，总计: {stats.get('total_mappings', 0)})"
            
            # 🔥 构建详细的缺失统计信息
            main_missing_info = f"主分子缺失: {batch_main_missing}/{batch_main_count}"
            proc_missing_info = f"Procedure缺失: {batch_proc_missing}/{batch_proc_count}"
            
            logger.info(f"✅ 处理完成：{json_file.name} - 有效输入（主分子）：{batch_valid}，成功：{batch_success} ({conversion_info})，失败：{batch_fail}，成功率：{success_rate:.2f}%{mapping_info}")
            logger.info(f"   SMILES缺失统计 - {main_missing_info}，{proc_missing_info}")
        
        # 保存统计信息
        stats_file = output_dir / "conversion_statistics.txt"
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        total_valid = total_success + total_fail
        overall_rate = (total_success / total_valid * 100) if total_valid > 0 else 0
        
        stats_content = [
            f"IUPAC to SMILES 转换统计报告",
            f"生成时间：{timestamp}",
            f"{'='*50}",
            f"处理文件数：{total_files}",
            f"有效输入：{total_valid} 条",
            f"总成功：{total_success}，总失败：{total_fail}",
            f"✔️ 总体成功率：{overall_rate:.2f}%",
            f"",
            f"转换来源统计：",
            f"  - TXT 文件：{total_txt_success} ({(total_txt_success/total_valid*100 if total_valid > 0 else 0):.2f}%)",
            f"  - OPSIN 成功：{total_opsin_success} ({(total_opsin_success/total_valid*100 if total_valid > 0 else 0):.2f}%)",
            f"  - 同义词投票：{total_synonym_success} ({(total_synonym_success/total_valid*100 if total_valid > 0 else 0):.2f}%)",
            f"",
            f"SMILES 缺失统计：",
            f"  - 主分子：{total_main_missing}/{total_main_count} ({(total_main_missing/total_main_count*100 if total_main_count > 0 else 0):.2f}%) 缺失 SMILES",
            f"  - Procedure 字段化合物：{total_proc_missing}/{total_proc_count} ({(total_proc_missing/total_proc_count*100 if total_proc_count > 0 else 0):.2f}%) 缺失 SMILES"
        ]
        
        with open(stats_file, 'w', encoding='utf-8') as f:
            f.write('\n'.join(stats_content))
        
        logger.info('\n'.join(stats_content))
        
        # 🔥 保存 token 统计信息（如果启用）
        if ENABLE_TOKEN_STATS:
            token_stats_file = output_dir / "token_statistics.json"
            save_token_stats(str(token_stats_file))
            logger.info(f"Token 统计已保存到: {token_stats_file.name}")
            # 打印 token 统计摘要
            print_token_summary()
        
        if last_output_file is None:
            raise RuntimeError("没有成功处理任何文件")
        
        # ========== 新增：IDT-SMILES 匹配补全流程 ==========
        logger.info("")
        logger.info("=" * 80)
        logger.info("开始 IDT-SMILES 匹配补全流程...")
        logger.info("=" * 80)
        
        try:
            # 为每个处理的JSON文件执行IDT匹配
            for json_file in json_files:
                paper_doi = json_file.name.replace(".json", "")
                logger.info(f"处理专利 {paper_doi} 的IDT匹配...")
                
                # 确定输出文件路径
                if input_path.is_dir():
                    relative_path = json_file.relative_to(input_path)
                    output_file = output_dir / relative_path.parent / json_file.name
                else:
                    output_file = output_dir / json_file.name
                
                # 加载已处理的数据
                if not output_file.exists():
                    logger.warning(f"输出文件不存在，跳过: {output_file}")
                    continue
                
                processed_data = load_json(output_file)
                if not isinstance(processed_data, list):
                    logger.warning(f"跳过非数组格式的JSON: {output_file}")
                    continue
                
                # 1. 收集缺失SMILES的标识符
                missing_identifiers = collect_missing_identifiers(processed_data, logger)
                
                has_missing_identifiers = bool(missing_identifiers)
                
                if has_missing_identifiers:
                    logger.info(f"  收集到 {len(missing_identifiers)} 个缺失SMILES的标识符")
                else:
                    logger.info(f"  ✓ 专利 {paper_doi} 没有缺失的标识符")
                
                # 2. 创建stage4目录
                stage4_dir = output_dir.parent / "stage4"
                ensure_dir(stage4_dir)
                
                # 3. 从 idt_dir 加载预匹配的 IDT-SMILES 数据
                logger.info(f"  正在加载 IDT-SMILES 预匹配数据...")
                
                idt_data = None
                write_json(output_dir / f"{paper_doi}_idt_audit.json", {
                    'external_idt_enabled': _idt_structures.get(), 'idt_data_available': False,
                    'external_structure_fills': {}, 'text_identifier_accumulation_preserved': True,
                    'text_chemical_name_mapping_preserved': True,
                })
                if idt_dir:
                    idt_dir_path = Path(idt_dir)
                    idt_file = idt_dir_path / f"{paper_doi}.json"
                    if idt_file.exists():
                        try:
                            idt_data = load_json(idt_file)
                            if isinstance(idt_data, dict):
                                logger.info(f"  ✓ 加载 IDT 数据: {len(idt_data)} 个图片")
                            else:
                                logger.warning(f"  IDT 数据格式异常（非dict）: {idt_file}")
                                idt_data = None
                        except Exception as e:
                            logger.warning(f"  加载 IDT 数据失败: {e}")
                            idt_data = None
                    else:
                        logger.warning(f"  IDT 文件不存在: {idt_file}")
                else:
                    logger.warning(f"  未配置 idt_dir，跳过IDT匹配")
                
                if idt_data is not None:
                    try:
                        total_main_filled = 0
                        total_substance_filled = 0
                        
                        # 🔥 新增：强制标记 Intermediate 指代符
                        _force_mark_intermediate_identifiers(processed_data, logger)
                        
                        # ========== 阶段1：单分子补全 ==========
                        logger.info(f"  [阶段1] 单分子补全...")
                        main_filled, substance_filled = fill_with_single_molecule_match(
                            processed_data, idt_data, logger
                        ) if _idt_structures.get() else (0, 0)
                        external_fills = {'single_molecule': main_filled + substance_filled}
                        total_main_filled += main_filled
                        total_substance_filled += substance_filled
                        logger.info(f"  [阶段1] 单分子补全: 主分子 {main_filled} 个, substance {substance_filled} 个")
                        
                        # ========== 阶段2、3、4：只在有缺失标识符时执行 ==========
                        if has_missing_identifiers:
                            # ========== 阶段2：累积缓存IDT补全 ==========
                            logger.info(f"  [阶段2] 累积缓存IDT补全...")
                            main_filled_2, substance_filled_2 = fill_with_cumulative_scan(
                                processed_data, idt_data, logger
                            ) if _idt_structures.get() else (0, 0)
                            external_fills['cumulative'] = main_filled_2 + substance_filled_2
                            total_main_filled += main_filled_2
                            total_substance_filled += substance_filled_2
                            logger.info(f"  [阶段2] 累积缓存IDT补全: 主分子 {main_filled_2} 个, substance {substance_filled_2} 个")
                            
                            # ========== 阶段3：全局映射补全（兜底策略）==========
                            logger.info(f"  [阶段3] 全局映射补全（兜底策略）...")
                            main_filled_3, substance_filled_3 = fill_with_global_mapping(
                                processed_data, idt_data, logger
                            ) if _idt_structures.get() else (0, 0)
                            external_fills['global'] = main_filled_3 + substance_filled_3
                            total_main_filled += main_filled_3
                            total_substance_filled += substance_filled_3
                            logger.info(f"  [阶段3] 全局映射补全: 主分子 {main_filled_3} 个, substance {substance_filled_3} 个")
                            
                            # ========== 阶段4：累积指代符映射补全 ==========
                            logger.info(f"  [阶段4] 累积指代符映射补全...")
                            main_filled_4, substance_filled_4 = fill_with_identifier_accumulation(
                                processed_data, logger
                            )
                            total_main_filled += main_filled_4
                            total_substance_filled += substance_filled_4
                            logger.info(f"  [阶段4] 累积指代符补全: 主分子 {main_filled_4} 个, substance {substance_filled_4} 个")
                        else:
                            logger.info(f"  ℹ️  跳过阶段2、3、4（没有缺失的标识符）")
                        
                        # ========== 阶段5：通过主分子化学名称映射补全 ==========
                        logger.info(f"  [阶段5] 通过主分子化学名称映射补全...")
                        substance_filled_5 = fill_with_chemical_name_mapping(
                            processed_data, logger
                        )
                        total_substance_filled += substance_filled_5
                        logger.info(f"  [阶段5] 化学名称映射补全: substance {substance_filled_5} 个")
                        write_json(output_dir / f"{paper_doi}_idt_audit.json", {
                            'external_idt_enabled': _idt_structures.get(), 'idt_data_available': True,
                            'external_structure_fills': external_fills,
                            'text_identifier_accumulation_preserved': True,
                            'text_chemical_name_mapping_preserved': True,
                            'chemical_name_fills': substance_filled_5,
                        })
                        
                        # 汇总所有阶段的补全结果
                        if total_main_filled > 0 or total_substance_filled > 0:
                            logger.info(f"  ✓ 所有阶段总补全: 主分子 {total_main_filled} 个, substance {total_substance_filled} 个")
                        else:
                            logger.info(f"  ℹ️  没有通过IDT匹配补全到新的SMILES")
                        
                        # 最后阶段：强制同步主分子 SMILES 到 products[0]
                        logger.info(f"  [最终同步] 将主分子 SMILES 同步到 products[0]...")
                        sync_count = 0
                        for entry in processed_data:
                            if not isinstance(entry, dict):
                                continue
                            
                            main_smiles = entry.get('smiles_from_txt', '').strip()
                            main_smiles_std = entry.get('smiles_from_txt_std', '').strip()
                            main_smiles_src = entry.get('smiles_src', '').strip()
                            
                            procedure = entry.get('procedure', {})
                            if not isinstance(procedure, dict):
                                continue
                            
                            # 只要主分子有 SMILES，就强制同步到第一个 product
                            if main_smiles and main_smiles_std and 'products' in procedure:
                                products = procedure['products']
                                if isinstance(products, list) and len(products) > 0:
                                    first_product = products[0]
                                    if isinstance(first_product, dict):
                                        # 强制覆盖 product 的 SMILES
                                        first_product['smiles'] = main_smiles
                                        first_product['smiles_std'] = main_smiles_std
                                        first_product['smiles_src'] = main_smiles_src
                                        sync_count += 1
                        
                        logger.info(f"  ✓ 同步完成: {sync_count} 个主分子的 SMILES 已同步到 products[0]")
                        
                        # 保存更新后的数据到stage4目录
                        stage4_output_file = stage4_dir / f"{paper_doi}.json"
                        save_json(processed_data, stage4_output_file)
                        logger.info(f"  ✓ 补全后的数据已保存到: {stage4_output_file}")
                        
                        # 同时也更新原输出文件
                        save_json(processed_data, output_file)
                        logger.info(f"  ✓ 原输出文件已更新: {output_file}")
                            
                    except Exception as e:
                        logger.warning(f"  IDT匹配执行失败: {e}", exc_info=True)
            
            logger.info("")
            logger.info("=" * 80)
            logger.info("IDT-SMILES 匹配补全流程完成")
            logger.info("=" * 80)
            
        except Exception as e:
            logger.error(f"IDT-SMILES 匹配补全流程出错: {e}", exc_info=True)
        
        # ========== 新增：计算并输出详细统计信息 ==========
        try:
            # 为每个处理的JSON文件计算详细统计
            for json_file in json_files:
                paper_doi = json_file.name.replace(".json", "")
                
                # 确定输出文件路径
                if input_path.is_dir():
                    relative_path = json_file.relative_to(input_path)
                    output_file = output_dir / relative_path.parent / json_file.name
                else:
                    output_file = output_dir / json_file.name
                
                # 加载已处理的数据
                if not output_file.exists():
                    logger.warning(f"输出文件不存在，跳过统计: {output_file}")
                    continue
                
                processed_data = load_json(output_file)
                if not isinstance(processed_data, list):
                    logger.warning(f"跳过非数组格式的JSON: {output_file}")
                    continue
                
                # 计算并输出详细统计（只在日志中显示）
                detailed_stats = calculate_detailed_statistics(processed_data, logger)
        
        except Exception as e:
            logger.error(f"计算详细统计信息出错: {e}", exc_info=True)
            
        return last_output_file
        
    except Exception as e:
        logger.error(f"✗ 处理过程出错: {str(e)}")
        raise


def _run_async(coroutine):
    runner = _async_runner.get()
    return runner.run(coroutine) if runner else asyncio.run(coroutine)


def convert_names(input_file, output_dir, opsin_jar=None, batch_size=100,
                  api_client=None, model="deepseek-v3-0324", idt_dir=None,
                  patent_input_dir=None, use_cross_record_mapping=True,
                  use_pubchem=True, use_idt_structures=True):
    # dev/check has no PubChem conversion path; A6 is disabled by the CLI.
    token = _cross_record.set(use_cross_record_mapping)
    idt_token = _idt_structures.set(use_idt_structures)
    runner = asyncio.Runner()
    runner_token = _async_runner.set(runner)
    owned_client = api_client is None
    if owned_client:
        try:
            api_client = create_deepseek_client_for_iupac(model)
        except Exception:
            api_client = None
    try:
        result = _convert_names_native(Path(input_file), Path(output_dir), opsin_jar,
                                       batch_size, api_client, model, idt_dir, patent_input_dir)
        context = current_runtime()
        if context:
            write_json(Path(output_dir) / (Path(input_file).stem + "_conversion_trace.json"), context.conversions)
        return result
    finally:
        try:
            if owned_client and api_client is not None:
                runner.run(api_client.close())
        finally:
            _async_runner.reset(runner_token)
            _cross_record.reset(token)
            _idt_structures.reset(idt_token)
            runner.close()

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="将化合物名称转换为SMILES")
    parser.add_argument('input_file', type=str, help='输入JSON文件路径或目录路径')
    parser.add_argument('output_dir', type=str, help='输出目录路径')
    parser.add_argument('--opsin_jar', type=str, help='OPSIN JAR文件路径')
    parser.add_argument('--batch_size', type=int, default=100, help='批处理大小')
    
    args = parser.parse_args()
    
    convert_names(
        Path(args.input_file),
        Path(args.output_dir),
        args.opsin_jar,
        args.batch_size
    )

if __name__ == "__main__":
    main()
