import os
import openai
import httpx
import urllib3
from typing import List, Dict, Optional, Union, Any, Tuple
import argparse
import json
import time
import asyncio
import threading
import re
from collections import defaultdict
from tqdm import tqdm
from tqdm.asyncio import tqdm as atqdm
import requests
# from joblib import Parallel, delayed  # 改用异步，不再需要
from pathlib import Path
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

from ...utils.common import (
    load_json_safe, save_json_safe, setup_logger, load_text,
    parse_json_safe
)
from ...core.config import config
from ...utils.artifact_cache import cached_chat, failure, current_runtime, parse_response
from .extraction_runner import cached_substep, gather_substeps, record_stage2_trace, trace_scope
from difflib import SequenceMatcher

# 根据配置决定是否启用token统计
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

# The historical function names are retained for existing callers.
def get_deepseek_config(model_name: str = None):
    """Resolve any OpenAI-compatible model without changing its identifier.

    Direct connection settings take precedence over optional per-model maps.
    Model names containing dots are looked up as literal dictionary keys.
    """
    selected_model = config.get("distill.model", "deepseek-v3-0324") if model_name is None else model_name
    if not isinstance(selected_model, str) or not selected_model.strip():
        raise ValueError("Set DIANSHI_LLM_MODEL or distill.model to a non-empty model identifier.")
    settings = config.config.get("distill", {})
    endpoints = settings.get("model_endpoints", {}).get(selected_model, [])
    if isinstance(endpoints, str):
        endpoints = [endpoints]
    base_url = settings.get("base_url") or (endpoints[0] if endpoints else None)
    api_key = settings.get("api_key") or settings.get("api_keys", {}).get(selected_model)
    if not base_url:
        raise ValueError(
            "LLM API base URL is not configured. Set DIANSHI_LLM_BASE_URL "
            "(or DEEPSEEK_BASE_URL), or distill.base_url in --config."
        )
    if not api_key:
        raise ValueError(
            "LLM API key is not configured. Set DIANSHI_LLM_API_KEY "
            "(or DEEPSEEK_API_KEY), or distill.api_key in --config."
        )
    return {
        "base_url": base_url,
        "api_key": api_key,
        "model": selected_model,
        "disable_proxy": bool(settings.get("disable_proxy", False)),
    }


def create_deepseek_client(model_name: str = None) -> openai.AsyncOpenAI:
    """Create a reusable OpenAI-compatible client with TLS verification."""
    connection = get_deepseek_config(model_name)
    llm_timeout = config.get("distill.llm_timeout", 120.0)
    async_http_client = httpx.AsyncClient(
        verify=True,
        timeout=httpx.Timeout(llm_timeout),
        limits=httpx.Limits(max_keepalive_connections=100, max_connections=200),
        trust_env=not connection["disable_proxy"],
    )
    return openai.AsyncOpenAI(
        base_url=connection["base_url"],
        api_key=connection["api_key"],
        timeout=llm_timeout,
        max_retries=0,
        http_client=async_http_client,
    )


def remove_xml_tags(text: str) -> str:
    """移除文本中的 XML/HTML/SGML 标签
    
    Args:
        text: 包含标签的文本
    
    Returns:
        去除标签后的纯文本
    """
    if not text:
        return ""
    
    # 移除所有 XML/HTML 标签（包括自闭合标签）
    # 匹配 <tag>, </tag>, <tag attr="value">, <tag/>
    cleaned = re.sub(r'<[^>]+>', '', text)
    
    # 移除 XML 声明和注释
    cleaned = re.sub(r'<\?xml[^>]*\?>', '', cleaned)
    cleaned = re.sub(r'<!--.*?-->', '', cleaned, flags=re.DOTALL)
    
    # 移除 CDATA 标记
    cleaned = re.sub(r'<!\[CDATA\[.*?\]\]>', '', cleaned, flags=re.DOTALL)
    
    return cleaned

def normalize_text_for_matching(text: str) -> str:
    """标准化文本用于匹配（去除标签、多余空格、换行等）
    
    Args:
        text: 待标准化的文本
    
    Returns:
        标准化后的文本
    """
    if not text:
        return ""
    
    # 🔥 先移除 XML/HTML 标签
    text = remove_xml_tags(text)
    
    # 将所有连续空白字符（包括换行、制表符）替换为单个空格
    normalized = re.sub(r'\s+', ' ', text)
    # 去除首尾空格
    normalized = normalized.strip()
    # 转换为小写（用于不区分大小写的匹配）
    normalized = normalized.lower()
    
    return normalized

def find_text_in_lines(
    target_text: str, 
    file_lines: List[str], 
    min_match_ratio: float = 0.7,
    window_expansion: int = 5
) -> Tuple[List[int], float]:
    """在文件行中查找目标文本的最佳匹配位置
    
    使用滑动窗口 + 序列匹配算法找到文本在原始文件中的行号
    
    Args:
        target_text: 要查找的目标文本
        file_lines: 文件的所有行（已编号，索引从0开始）
        min_match_ratio: 最小匹配比例（0-1），低于此比例的匹配将被忽略
        window_expansion: 窗口扩展行数，用于在找到初步匹配后扩展上下文
    
    Returns:
        Tuple[List[int], float]: (匹配的行号列表（从1开始）, 匹配度（0-1）)
        如果未找到匹配则返回 ([], 0.0)
    """
    if not target_text or not file_lines:
        return [], 0.0
    
    # 标准化目标文本
    target_normalized = normalize_text_for_matching(target_text)
    if not target_normalized:
        return [], 0.0
    
    # 估算目标文本可能跨越的行数（按平均每行80字符估算）
    estimated_lines = max(1, len(target_text) // 80 + 1)
    
    best_match_ratio = 0.0
    best_match_lines = []
    
    # 滑动窗口搜索
    # 窗口大小从 estimated_lines 的 0.5倍 到 2倍
    for window_size in range(max(1, estimated_lines // 2), min(len(file_lines), estimated_lines * 2) + 1):
        for start_idx in range(len(file_lines) - window_size + 1):
            end_idx = start_idx + window_size
            
            # 拼接当前窗口的文本
            window_text = ' '.join(file_lines[start_idx:end_idx])
            window_normalized = normalize_text_for_matching(window_text)
            
            # 计算相似度
            matcher = SequenceMatcher(None, target_normalized, window_normalized)
            match_ratio = matcher.ratio()
            
            # 如果找到更好的匹配
            if match_ratio > best_match_ratio and match_ratio >= min_match_ratio:
                best_match_ratio = match_ratio
                best_match_lines = list(range(start_idx + 1, end_idx + 1))  # 转换为从1开始的行号
    
    # 如果找到了匹配，尝试扩展上下文（向上下各扩展几行）
    if best_match_lines and window_expansion > 0:
        min_line = max(1, best_match_lines[0] - window_expansion)
        max_line = min(len(file_lines), best_match_lines[-1] + window_expansion)
        
        # 扩展后重新验证匹配度
        expanded_lines = list(range(min_line, max_line + 1))
        expanded_text = ' '.join(file_lines[min_line - 1:max_line])
        expanded_normalized = normalize_text_for_matching(expanded_text)
        
        matcher = SequenceMatcher(None, target_normalized, expanded_normalized)
        expanded_ratio = matcher.ratio()
        
        # 如果扩展后匹配度更好，使用扩展后的范围
        if expanded_ratio > best_match_ratio:
            best_match_lines = expanded_lines
            best_match_ratio = expanded_ratio
    
    return best_match_lines, best_match_ratio

def find_text_in_file_by_sentences(
    target_text: str,
    file_lines: List[str],
    min_sentence_match_ratio: float = 0.8,
    min_coverage: float = 0.5
) -> Tuple[List[int], float]:
    """基于句子级别的匹配查找文本位置（备用策略）
    
    将目标文本分割成句子，在文件中查找每个句子的匹配位置
    
    Args:
        target_text: 要查找的目标文本
        file_lines: 文件的所有行
        min_sentence_match_ratio: 单个句子的最小匹配比例
        min_coverage: 最小覆盖率（至少多少比例的句子找到匹配）
    
    Returns:
        Tuple[List[int], float]: (匹配的行号列表（从1开始）, 覆盖率（0-1）)
    """
    if not target_text or not file_lines:
        return [], 0.0
    
    # 分割成句子
    sentences = re.split(r'[.!?]\s+', target_text)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    if not sentences:
        return [], 0.0
    
    matched_lines = set()
    matched_sentences = 0
    
    for sentence in sentences:
        sentence_normalized = normalize_text_for_matching(sentence)
        if not sentence_normalized:
            continue
        
        # 在文件中查找该句子
        best_ratio = 0.0
        best_line_idx = -1
        
        for idx, line in enumerate(file_lines):
            line_normalized = normalize_text_for_matching(line)
            if not line_normalized:
                continue
            
            matcher = SequenceMatcher(None, sentence_normalized, line_normalized)
            ratio = matcher.ratio()
            
            if ratio > best_ratio and ratio >= min_sentence_match_ratio:
                best_ratio = ratio
                best_line_idx = idx
        
        if best_line_idx != -1:
            matched_lines.add(best_line_idx + 1)  # 转换为从1开始
            matched_sentences += 1
    
    # 检查覆盖率
    coverage = matched_sentences / len(sentences) if sentences else 0.0
    if coverage >= min_coverage and matched_lines:
        # 返回连续的行号范围
        sorted_lines = sorted(matched_lines)
        return list(range(min(sorted_lines), max(sorted_lines) + 1)), coverage
    
    return [], coverage

def match_text_to_source_lines(
    text: str,
    source_file_path: Path,
    use_fallback: bool = True
) -> Tuple[List[int], float]:
    """将文本匹配到源文件的行号
    
    Args:
        text: 要匹配的文本
        source_file_path: 源文件路径（XML/SGM/PATN）
        use_fallback: 是否使用备用策略（句子级匹配）
    
    Returns:
        Tuple[List[int], float]: (匹配的行号列表（从1开始）, 匹配度/覆盖率（0-1）)
    """
    logger = logging.getLogger('TextDistiller')
    
    if not text or not source_file_path or not source_file_path.exists():
        return [], 0.0
    
    try:
        # 读取源文件
        with open(source_file_path, 'r', encoding='utf-8', errors='ignore') as f:
            file_lines = f.readlines()
        
        # 去除每行的换行符
        file_lines = [line.rstrip('\n\r') for line in file_lines]
        
        if not file_lines:
            return [], 0.0
        
        # 策略1：滑动窗口匹配
        matched_lines, match_ratio = find_text_in_lines(text, file_lines, min_match_ratio=0.7)
        
        # 如果匹配度不够好，尝试降低阈值
        if not matched_lines or match_ratio < 0.7:
            matched_lines_low, match_ratio_low = find_text_in_lines(text, file_lines, min_match_ratio=0.5)
            if match_ratio_low > match_ratio:
                matched_lines = matched_lines_low
                match_ratio = match_ratio_low
        
        # 策略2：句子级匹配（备用）
        if not matched_lines and use_fallback:
            matched_lines, coverage = find_text_in_file_by_sentences(text, file_lines, min_sentence_match_ratio=0.8)
            # 句子级匹配返回的是覆盖率，我们用覆盖率作为匹配度
            match_ratio = coverage
        
        return matched_lines, match_ratio
    
    except Exception as e:
        logger.warning(f"匹配文本到源文件行号时出错: {e}")
        return [], 0.0

def extract_p_tag_lines_from_range(source_file_path: Path, line_range: List[int]) -> List[int]:
    """
    在给定的行号范围内，提取所有同时包含 <p 和 </p> 标签的行号
    
    Args:
        source_file_path: 源文件路径
        line_range: 行号列表（可以是单个数字或列表）
        
    Returns:
        List[int]: 同时包含 <p 和 </p> 标签的行号列表（排序去重）
    """
    if not source_file_path or not source_file_path.exists():
        return []
    
    # 确保 line_range 是列表
    if isinstance(line_range, int):
        line_range = [line_range]
    
    if not line_range:
        return []
    
    # 读取源文件
    try:
        with open(source_file_path, 'r', encoding='utf-8', errors='ignore') as f:
            source_lines = f.readlines()
    except Exception as e:
        print(f"    [提取P标签行] 读取源文件失败: {e}")
        return []
    
    # 找出范围的最小和最大行号
    min_line = min(line_range)
    max_line = max(line_range)
    
    # 在范围内查找同时包含 <p 和 </p> 的行
    p_tag_lines = []
    for line_num in range(min_line, max_line + 1):
        # 行号从1开始，数组索引从0开始
        if 0 < line_num <= len(source_lines):
            line_content = source_lines[line_num - 1]
            # 🔥 检查是否同时包含 <p 和 </p>（与的关系）
            if '<p' in line_content and '</p>' in line_content:
                p_tag_lines.append(line_num)
    
    return sorted(set(p_tag_lines))  # 去重并排序


def add_source_line_numbers_to_before_fuse(
    before_fuse_data: List[Dict],
    source_file_path: Path = None
) -> List[Dict]:
    """为 before_fuse 数据添加源文件行号信息
    
    注意：行号已经在 Stage 1 (xml_parser.py) 提取时记录，
    这里需要对 main_entry 进行精确匹配，找到最相关的单行。
    
    输入格式：
        before_fuse_data: [
            {
                "main_entry": str,
                "main_entry_source_lines": List[int],
                "ref_entry_list": List[str],
                "ref_entry_source_lines": List[List[int]] 或 List[int],
                "ref_entry_types": List[str],
                "ref_entry_keywords": List[str]
            },
            ...
        ]
    
    输出格式：
        [
            {
                "main_entry": [text, line_number, match_score],
                "ref_entry_list": [
                    [text, [start_line, start_line+1, ..., end_line], "example", keyword],  # 连续行用列表
                    [text, line_number, "method", keyword],              # 单行用整数
                    [text, line_number, "compound", keyword],
                    ...
                ],
                "source_lines": {
                    "main_entry": line_number,
                    "Example 1": [1168, 1169, 1170],  # 连续行用列表
                    "Method A": 1171,           # 单行用整数
                    ...
                }
            },
            ...
        ]
    
    Args:
        before_fuse_data: 待处理的数据
        source_file_path: 源文件路径（用于精确匹配 main_entry）
    
    Returns:
        添加了行号、类型、关键词的 before_fuse 数据
    """
    logger = logging.getLogger('TextDistiller')
    logger.info("开始为 before_fuse 数据添加源文件行号（直接使用 Stage 1 预收集的行号）...")
    
    def convert_lines_to_p_tag_lines(lines, source_file_path):
        """将行号列表转换为包含 <p 标签的具体行号列表"""
        if not lines or not source_file_path:
            return []
        if not isinstance(lines, list):
            lines = [lines]
        
        # 调用前面定义的函数提取 P 标签行
        p_tag_lines = extract_p_tag_lines_from_range(source_file_path, lines)
        
        # 如果只有一个行号，返回整数
        if len(p_tag_lines) == 1:
            return p_tag_lines[0]
        elif len(p_tag_lines) == 0:
            return []
        else:
            return p_tag_lines  # 多个行号返回列表
    
    enriched_data = []
    
    # 🔥 按块（_source_lines 相同）维护 min_line，同一块内行号单调递增
    last_block_key = None
    current_min_line = 0
    
    for idx, entry in enumerate(before_fuse_data):
        new_entry = entry.copy()
        
        # 用 main_entry_source_lines 作为块标识，块切换时重置 min_line
        block_key = tuple(entry.get('main_entry_source_lines', []))
        if block_key != last_block_key:
            current_min_line = 0
            last_block_key = block_key
        
        # 🔥 处理 main_entry: str -> [text, line_number, match_score]
        main_text = entry.get('main_entry', '')
        main_source_lines = entry.get('main_entry_source_lines', [])
        main_line = 0
        match_score = 0.0
        
        if main_text and main_source_lines and source_file_path:
            main_line, match_score = match_text_in_source_range(
                main_text,
                source_file_path,
                main_source_lines,
                min_coverage=0.9,
                min_line=current_min_line
            )
            new_entry['main_entry'] = [main_text, main_line, match_score]
            logger.debug(f"分子 {idx} main_entry 匹配到行号: {main_line} (min_line={current_min_line}), 匹配度: {match_score}")
            # 更新 min_line：下一个条目从当前匹配行号开始搜索
            if main_line > 0:
                current_min_line = main_line
        elif main_text:
            main_line = main_source_lines[0] if main_source_lines else 0
            new_entry['main_entry'] = [main_text, main_line, 0.0]
            logger.debug(f"分子 {idx} main_entry 使用第一行: {main_line}")
            if main_line > 0:
                current_min_line = main_line
        else:
            new_entry['main_entry'] = ['', 0, 0.0]
        
        # 🔥 初始化 source_lines 字典
        source_lines_dict = {}
        if main_line > 0:
            source_lines_dict['main_entry'] = main_line
        
        # 处理 ref_entry_list
        ref_entries = entry.get('ref_entry_list', [])
        ref_source_lines_list = entry.get('ref_entry_source_lines', [])
        ref_types = entry.get('ref_entry_types', [])
        ref_keywords = entry.get('ref_entry_keywords', [])
        new_ref_list = []
        
        for ref_idx, ref_text in enumerate(ref_entries):
            if ref_text:
                ref_source_lines = ref_source_lines_list[ref_idx] if ref_idx < len(ref_source_lines_list) else []
                ref_type = ref_types[ref_idx] if ref_idx < len(ref_types) else ''
                ref_keyword = ref_keywords[ref_idx] if ref_idx < len(ref_keywords) else ''
                
                # 🔥 根据类型决定行号格式
                if ref_type == 'example':
                    # Example 类型：提取 P 标签行号列表
                    line_info = convert_lines_to_p_tag_lines(ref_source_lines if isinstance(ref_source_lines, list) else [ref_source_lines] if ref_source_lines else [], source_file_path)
                    if ref_keyword and line_info:
                        source_lines_dict[ref_keyword] = line_info
                elif ref_type in ['method', 'compound']:
                    # Method 和 Compound 类型：使用单个整数
                    if isinstance(ref_source_lines, list):
                        line_info = ref_source_lines[0] if ref_source_lines else 0
                    elif isinstance(ref_source_lines, int):
                        line_info = ref_source_lines
                    else:
                        line_info = 0
                    if ref_keyword and line_info > 0:
                        source_lines_dict[ref_keyword] = line_info
                else:
                    # 未知类型，提取 P 标签行号列表
                    line_info = convert_lines_to_p_tag_lines(ref_source_lines if isinstance(ref_source_lines, list) else [ref_source_lines] if ref_source_lines else [], source_file_path)
                    if ref_keyword and line_info:
                        source_lines_dict[ref_keyword] = line_info
                
                new_ref_list.append([ref_text, line_info, ref_type, ref_keyword])
                logger.debug(f"分子 {idx} ref_entry[{ref_idx}] 使用行号: {line_info}, 类型: {ref_type}, 关键词: {ref_keyword}")
            else:
                new_ref_list.append(['', [], '', ''])
        
        new_entry['ref_entry_list'] = new_ref_list
        
        # 🔥 设置 source_lines 字典
        new_entry['source_lines'] = source_lines_dict
        logger.debug(f"分子 {idx} source_lines: {source_lines_dict}")
        
        # 移除临时字段
        new_entry.pop('main_entry_source_lines', None)
        new_entry.pop('ref_entry_source_lines', None)
        new_entry.pop('ref_entry_types', None)
        new_entry.pop('ref_entry_keywords', None)
        
        enriched_data.append(new_entry)
    
    logger.info(f"源文件行号信息添加完成，共处理 {len(enriched_data)} 个分子")
    return enriched_data

def normalize_quotes_and_chars(text: str) -> str:
    """将文本中的特殊字符转换为标准形式
    
    主要处理：
    - 将各种引号（""''）转换为标准引号（""''）
    - 将上标字符转换为普通字符
    - 将下标字符转换为普通字符
    - 其他特殊字符的标准化
    - 去除横杠周围的空格
    
    Args:
        text: 待处理的文本
    
    Returns:
        标准化后的文本
    """
    if not isinstance(text, str):
        return text
    
    # 替换各种引号为标准引号
    replacements = {
        # 引号类
        '"': '"',  # 左双引号
        '"': '"',  # 右双引号
        '\u2018': "'",  # 左单引号
        '\u2019': "'",  # 右单引号
        '‚': ',',  # 单底引号
        '„': '"',  # 双底引号
        '‹': '<',  # 单左尖引号
        '›': '>',  # 单右尖引号
        '«': '<<', # 双左尖引号
        '»': '>>', # 双右尖引号
        '′': "'",  # 撇号
        '\u2019': "'",  # 撇号（右单引号）
        '″': '"',  # 双撇号
        '‵': "'",  # 反撇号
        '‶': '"',  # 双反撇号
        
        # 上标数字和符号
        '⁰': '0', '¹': '1', '²': '2', '³': '3', '⁴': '4',
        '⁵': '5', '⁶': '6', '⁷': '7', '⁸': '8', '⁹': '9',
        '⁺': '+', '⁻': '-', '⁼': '=', '⁽': '(', '⁾': ')',
        'ⁿ': 'n', 'ⁱ': 'i',
        
        # 下标数字和符号
        '₀': '0', '₁': '1', '₂': '2', '₃': '3', '₄': '4',
        '₅': '5', '₆': '6', '₇': '7', '₈': '8', '₉': '9',
        '₊': '+', '₋': '-', '₌': '=', '₍': '(', '₎': ')',
        
        # 其他常见特殊字符
        '–': '-',  # en dash
        '—': '-',  # em dash
        '‐': '-',  # hyphen
        '‑': '-',  # non-breaking hyphen
        '−': '-',  # minus sign
        '×': 'x',  # multiplication sign
        '÷': '/',  # division sign
        '±': '+/-', # plus-minus
        '∓': '-/+', # minus-plus
        '∼': '~',  # tilde operator
        '≈': '~',  # approximately equal
        '≠': '!=', # not equal
        '≤': '<=', # less than or equal
        '≥': '>=', # greater than or equal
        '°': 'deg', # degree sign
        'µ': 'u',  # micro sign
        'Å': 'A',  # angstrom
        '…': '...', # ellipsis
        '•': '*',  # bullet
        '·': '.',  # middle dot
        '‧': '.',  # hyphenation point
        '　': ' ',  # full-width space
        '\u200b': '', # zero-width space
        '\u200c': '', # zero-width non-joiner
        '\u200d': '', # zero-width joiner
        '\ufeff': '', # zero-width no-break space
    }
    
    for old_char, new_char in replacements.items():
        text = text.replace(old_char, new_char)
    
    # 去除横杠周围的空格
    # 例如: "compound - 3a" → "compound-3a", "GP - 1" → "GP-1"
    text = re.sub(r'\s*-\s*', '-', text)
    
    return text

def normalize_all_strings(data: Any) -> Any:
    """递归地对所有字符串字段应用字符标准化
    
    遍历字典、列表等数据结构，对所有字符串值应用normalize_quotes_and_chars
    
    Args:
        data: 待处理的数据（可以是dict、list、str或其他类型）
    
    Returns:
        标准化后的数据
    """
    if isinstance(data, str):
        # 如果是字符串，直接标准化
        return normalize_quotes_and_chars(data)
    elif isinstance(data, dict):
        # 如果是字典，递归处理所有值
        return {key: normalize_all_strings(value) for key, value in data.items()}
    elif isinstance(data, list):
        # 如果是列表，递归处理所有元素
        return [normalize_all_strings(item) for item in data]
    else:
        # 其他类型（int, float, bool, None等）直接返回
        return data


def clean_compound_fields(compound: Dict) -> Dict:
    """清理compound中的特殊字符
    
    递归地对所有字符串字段进行字符标准化
    
    Args:
        compound: 化合物信息字典
    
    Returns:
        清理后的化合物信息字典
    """
    if not isinstance(compound, dict):
        return compound
    
    # 递归处理所有字段
    return normalize_all_strings(compound)

def remove_zero_numeric_fields(data: Any) -> Any:
    """递归移除值为0的数值字段（equivalence, mmol等）
    
    对化合物对象中的数值字段，如果值为0则移除该字段，保证信息紧密性
    
    Args:
        data: 待清理的数据（可以是dict、list或其他类型）
    
    Returns:
        清理后的数据
    """
    if isinstance(data, dict):
        cleaned = {}
        for key, value in data.items():
            # 递归清理值
            cleaned_value = remove_zero_numeric_fields(value)
            
            # 如果是数值字段且值为0，则跳过（不添加到结果中）
            if key in ['equivalence', 'mmol'] and isinstance(cleaned_value, (int, float)) and cleaned_value == 0:
                continue
            
            # 其他字段保留
            cleaned[key] = cleaned_value
        return cleaned
    
    elif isinstance(data, list):
        # 对列表中的每个元素递归清理
        return [remove_zero_numeric_fields(item) for item in data]
    
    else:
        # 其他类型直接返回
        return data

def clean_empty_fields(data: Any) -> Any:
    """递归清理数据中的空字段
    
    对于stages数组中的每个stage对象，移除空字符串、空数组、None值的字段
    但保留stage_id、smiles_std、iupac_name字段（即使为空也保留）
    确保这些关键字段为空的化合物不被删除
    
    Args:
        data: 待清理的数据（可以是dict、list或其他类型）
    
    Returns:
        清理后的数据
    """
    if isinstance(data, dict):
        cleaned = {}
        for key, value in data.items():
            # 递归清理值
            cleaned_value = clean_empty_fields(value)
            
            # 判断是否应该保留该字段
            # stage_id、smiles_std、iupac_name字段始终保留（即使为空）
            # 这确保了只有id而无iupac_name的化合物（如"compound b", "compound c"）不被删除
            if key in ('stage_id', 'smiles_std', 'iupac_name'):
                cleaned[key] = cleaned_value
            # 其他字段：如果不为空则保留
            elif cleaned_value is not None and cleaned_value != '' and cleaned_value != []:
                cleaned[key] = cleaned_value
        return cleaned
    
    elif isinstance(data, list):
        # 对列表中的每个元素递归清理
        return [clean_empty_fields(item) for item in data]
    
    else:
        # 其他类型直接返回
        return data

def standardize_procedure_fields(procedure: Dict) -> Dict:
    """标准化procedure字段的顺序和必要字段
    
    确保字段按照标准顺序排列，并且必要的字段（如reactants, reagents, catalyst, solvent）
    即使为空也保持为空列表
    
    Args:
        procedure: procedure字典
    
    Returns:
        标准化后的procedure字典
    """
    # 定义标准的字段顺序
    PROCEDURE_FIELD_ORDER = [
        'paragraph',
        'substances',
        'reactants',
        'reagents',
        'catalyst',
        'solvent',
        'products',
        'stages'
    ]
    
    # 定义stage的标准字段顺序
    STAGE_FIELD_ORDER = [
        'stage_id',
        'substances',
        'time',
        'temperature',
        'atmosphere',
        'pressure',
        'PH',
        'stirring_speed',
        'vacuum_condition',
        'light_condition',
        'cooling_heating_condition',
        'actions'
    ]
    
    # 创建标准化的procedure字典
    standardized = {}
    
    # 按照标准顺序添加字段
    for field in PROCEDURE_FIELD_ORDER:
        if field in ['reactants', 'reagents', 'catalyst', 'solvent']:
            # 这些字段如果不存在，设置为空列表
            standardized[field] = procedure.get(field, [])
        elif field == 'substances':
            # substances如果不存在，设置为空列表
            standardized[field] = procedure.get(field, [])
        elif field == 'products':
            # products如果不存在，设置为空列表
            standardized[field] = procedure.get(field, [])
        elif field == 'stages':
            # 处理stages，标准化每个stage的字段顺序
            stages = procedure.get(field, [])
            if isinstance(stages, list):
                standardized_stages = []
                for stage in stages:
                    if isinstance(stage, dict):
                        standardized_stage = {}
                        # 按照标准顺序添加stage字段
                        for stage_field in STAGE_FIELD_ORDER:
                            if stage_field in stage:
                                standardized_stage[stage_field] = stage[stage_field]
                        # 添加其他未在标准列表中的字段（保持在最后）
                        for key, value in stage.items():
                            if key not in STAGE_FIELD_ORDER:
                                standardized_stage[key] = value
                        standardized_stages.append(standardized_stage)
                    else:
                        standardized_stages.append(stage)
                standardized[field] = standardized_stages
            else:
                standardized[field] = stages
        elif field in procedure:
            # 其他字段，如果存在则添加
            standardized[field] = procedure[field]
    
    # 添加其他未在标准列表中的字段（保持在最后）
    for key, value in procedure.items():
        if key not in PROCEDURE_FIELD_ORDER:
            standardized[key] = value
    
    return standardized

def standardize_section_fields(section: Dict) -> Dict:
    """标准化整个section的字段顺序
    
    Args:
        section: section字典
    
    Returns:
        标准化后的section字典
    """
    if not isinstance(section, dict):
        return section
    
    # 如果有procedure字段，标准化它
    if 'procedure' in section and isinstance(section['procedure'], dict):
        section['procedure'] = standardize_procedure_fields(section['procedure'])
    
    return section

@cached_substep("keyword_units")
async def process_keyword_extraction(entry: Dict, model: str, keyword_prompt: str, client: openai.AsyncOpenAI = None, index: int = 0, async_logger: logging.Logger = None) -> Dict:
    """处理单个条目的 keyword extraction（异步）
    
    Args:
        entry: 待处理的条目（包含 needs_keyword_extraction=true）
        model: 模型名称
        keyword_prompt: keyword extraction 的提示词
        client: AsyncOpenAI客户端实例
        index: 当前条目的索引
        async_logger: 异步日志记录器
    
    Returns:
        处理后的条目（包含 keyword 字段，如果找到的话）
    """
    logger = logging.getLogger('TextDistiller')
    token_counter = get_token_counter_instance()
    
    # 检查是否需要 keyword extraction
    needs_keyword = entry.get('needs_keyword_extraction', False)
    if not needs_keyword:
        if async_logger:
            async_logger.info(f"keyword_entry_{index}: skipped (needs_keyword_extraction=false)")
        return entry
    
    # 构建输入文本（只包含必要信息）
    title = entry.get('title', '')
    procedure = entry.get('procedure', '')
    
    if not procedure.strip():
        if async_logger:
            async_logger.warning(f"keyword_entry_{index}: skipped (empty procedure)")
        return entry
    
    # 构建 JSON 格式的输入
    input_json = {
        "title": title,
        "id": entry.get('id', ''),
        "iupac_name": entry.get('iupac_name', ''),
        "mol_num": entry.get('mol_num', ''),
        "procedure": procedure
    }
    
    input_text = json.dumps([input_json], ensure_ascii=False, indent=2)
    
    # 计算 token 数
    system_message = (
        "You are an expert in the field of chemical literature. "
        "CRITICAL: Your response MUST contain ONLY valid JSON format. "
        "Do NOT include any explanatory text, comments, or markdown formatting. "
        "Return ONLY the raw JSON object as specified in the prompt."
    )
    system_tokens = token_counter.count_tokens(system_message)
    keyword_prompt_tokens = token_counter.count_tokens(keyword_prompt)
    separator_tokens = token_counter.count_tokens('\nText:\n')
    max_text_tokens = 16384 - system_tokens - keyword_prompt_tokens - separator_tokens - 100
    
    # 检查是否需要截断
    input_tokens = token_counter.count_tokens(input_text)
    if input_tokens > max_text_tokens:
        logger.warning(f"keyword_entry_{index}: 输入文本过长 ({input_tokens} tokens)，进行截断...")
        input_text = truncate_text_by_tokens(input_text, max_text_tokens, token_counter)
    
    # 构建完整的提示词
    prompt = keyword_prompt + '\nText:\n' + input_text
    
    # 调用 API
    max_retries = 3
    retry_delays = [1, 2, 4]
    
    for retry in range(max_retries):
        try:
            response, http_status = await distill_others(model, keyword_prompt, input_text, client, source_tag="keyword_extraction")
            
            if http_status == 200 and response:
                # 解析响应
                status, result = parse_response_to_dict(response)
                
                if status == 0:
                    # 如果返回的是数组，取第一个元素
                    if isinstance(result, list):
                        result = result[0] if result else {}
                    
                    # 合并 keyword 字段到原条目
                    if isinstance(result, dict):
                        if 'keyword' in result:
                            entry['keyword'] = result['keyword']
                            if async_logger:
                                async_logger.info(f"keyword_entry_{index}: success, extracted {len(result.get('keyword', []))} keywords")
                        else:
                            # 没有 keyword 字段，说明不需要提取
                            if 'keyword' in entry:
                                del entry['keyword']
                            if async_logger:
                                async_logger.info(f"keyword_entry_{index}: success, no keywords found")
                        
                        # 移除 needs_keyword_extraction 字段（处理完成后不再需要）
                        entry.pop('needs_keyword_extraction', None)
                        return entry
                    else:
                        logger.warning(f"keyword_entry_{index}: 解析结果不是字典格式: {type(result)}")
                elif status == 1:
                    # 需要重试
                    if retry < max_retries - 1:
                        await asyncio.sleep(retry_delays[retry])
                        continue
                    else:
                        logger.error(f"keyword_entry_{index}: 解析失败，已达到最大重试次数")
                        if async_logger:
                            async_logger.error(f"keyword_entry_{index}: parse_failed after {max_retries} retries")
                else:
                    # 无需重试的错误
                    logger.warning(f"keyword_entry_{index}: 解析失败，状态码: {status}")
                    if async_logger:
                        async_logger.warning(f"keyword_entry_{index}: parse_failed, status={status}")
                    break
            else:
                logger.warning(f"keyword_entry_{index}: API调用失败，HTTP状态码: {http_status}")
                if retry < max_retries - 1:
                    await asyncio.sleep(retry_delays[retry])
                    continue
                else:
                    if async_logger:
                        async_logger.error(f"keyword_entry_{index}: api_failed after {max_retries} retries, http_status={http_status}")
                    break
        except (openai.APIStatusError, openai.APIConnectionError):
            raise
        except Exception as e:
            logger.error(f"keyword_entry_{index}: 处理异常: {e}", exc_info=True)
            if retry < max_retries - 1:
                await asyncio.sleep(retry_delays[retry])
                continue
            else:
                if async_logger:
                    async_logger.error(f"keyword_entry_{index}: exception after {max_retries} retries: {str(e)}")
                break
    
    # 如果所有重试都失败，返回原条目（不包含 keyword）
    failure('stage2', 'Keyword extraction exhausted retries', entry.get('id'))
    logger.warning(f"keyword_entry_{index}: 所有重试均失败，返回原条目（不包含 keyword）")
    entry.pop('needs_keyword_extraction', None)
    if 'keyword' in entry:
        del entry['keyword']
    return entry


def lift_reaction_classification_fields_to_procedure_parent(entry: Dict) -> None:
    """将 `activation_mode` / `catalytic_system` 从 `procedure` 内提升到与 `procedure` 同级。

    模型或旧数据可能把二者写在 `procedure` 下；目标结构与 prompt 约定为 reaction 条目的顶层字段。
    """
    if not isinstance(entry, dict):
        return
    proc = entry.get("procedure")
    if not isinstance(proc, dict):
        return
    for key in ("activation_mode", "catalytic_system"):
        if key not in proc:
            continue
        val = proc.pop(key)
        if key not in entry:
            entry[key] = val


def parse_response_to_dict(response_text: str) -> Tuple[int, Any]:
    """Preserve JSON string escapes and the native field normalization."""
    result = parse_response(response_text)
    if not isinstance(result, (dict, list)):
        return 1, {}  # Malformed/truncated or empty responses may be retried.
    if isinstance(result, dict):
        result = standardize_section_fields(result)
        if 'stages' in result:
            result = clean_empty_fields(result)
    return 0, remove_zero_numeric_fields(result)


def has_section_body(section: Dict) -> bool:
    """A heading or paragraph number alone has no extraction input."""
    for item in section.get('content', []):
        value = item.get('content', '') if isinstance(item, dict) else item
        if isinstance(value, list):
            value = ' '.join(value)
        if isinstance(value, str) and value.strip():
            return True
    return False


def valid_stage2_response(text: str, source_tag: str) -> bool:
    value = parse_response(text)
    if source_tag.startswith('procedure_fusion'):
        return isinstance(value, dict) and isinstance(value.get('completed_reaction'), str) and bool(value['completed_reaction'].strip())
    if isinstance(value, dict):
        return True
    if not isinstance(value, list) or not all(isinstance(x, dict) for x in value):
        return False
    # Each reaction request represents one known record; an empty array is an
    # invalid schema, unlike a legitimate empty paragraph/method extraction.
    return bool(value) if source_tag.startswith('reaction_extraction_') else True


def truncate_text_by_tokens(text: str, max_tokens: int, token_counter) -> str:
    """根据token数量截断文本
    
    Args:
        text: 待截断的文本
        max_tokens: 最大token数量
        token_counter: token计数器实例
    
    Returns:
        截断后的文本
    """
    if not text or not text.strip():
        return text
    
    # 先检查是否需要截断
    current_tokens = token_counter.count_tokens(text)
    if current_tokens <= max_tokens:
        return text
    
    # 需要截断，使用二分查找找到合适的截断位置
    logger = logging.getLogger('TextDistiller')
    logger.warning(f"文本token数量 ({current_tokens}) 超过限制 ({max_tokens})，开始截断...")
    
    # 从文本末尾开始，逐步减少字符数，直到token数符合要求
    left = 0
    right = len(text)
    best_pos = right
    
    # 二分查找合适的截断位置
    while left < right:
        mid = (left + right) // 2
        truncated = text[:mid]
        tokens = token_counter.count_tokens(truncated)
        
        if tokens <= max_tokens:
            best_pos = mid
            left = mid + 1
        else:
            right = mid
    
    # 尝试在句子边界截断（优先在句号、换行符处截断）
    truncated_text = text[:best_pos]
    
    # 查找最后一个句号、问号、感叹号或换行符
    sentence_endings = ['.', '!', '?', '\n']
    last_sentence_end = -1
    for i in range(len(truncated_text) - 1, max(0, len(truncated_text) - 200), -1):
        if truncated_text[i] in sentence_endings:
            # 检查后面是否有空格或换行
            if i + 1 < len(truncated_text) and truncated_text[i + 1] in [' ', '\n', '\t']:
                last_sentence_end = i + 1
                break
    
    # 如果在合理范围内找到句子边界，使用它
    if last_sentence_end > 0 and last_sentence_end >= len(truncated_text) * 0.9:
        final_text = text[:last_sentence_end].rstrip()
    else:
        # 否则在单词边界截断（查找最后一个空格）
        last_space = truncated_text.rfind(' ', 0, len(truncated_text))
        if last_space > 0 and last_space >= len(truncated_text) * 0.95:
            final_text = text[:last_space].rstrip()
        else:
            final_text = truncated_text.rstrip()
    
    # 验证最终token数
    final_tokens = token_counter.count_tokens(final_text)
    logger.warning(f"截断完成: 原始 {current_tokens} tokens, 截断后 {final_tokens} tokens, 截断位置 {len(final_text)}/{len(text)} 字符")
    
    return final_text


def split_text_by_tokens(text: str, max_tokens: int, token_counter) -> List[str]:
    """将文本按 token 数量分割成多个部分
    
    Args:
        text: 待分割的文本
        max_tokens: 每个部分的最大 token 数量
        token_counter: token 计数器实例
    
    Returns:
        分割后的文本列表
    """
    logger = logging.getLogger('TextDistiller')
    
    if not text or not text.strip():
        return [text] if text else []
    
    total_tokens = token_counter.count_tokens(text)
    if total_tokens <= max_tokens:
        return [text]
    
    logger.info(f"开始分割超长文本: {total_tokens} tokens -> 目标每段 <= {max_tokens} tokens")
    
    parts = []
    remaining_text = text
    
    while remaining_text:
        remaining_tokens = token_counter.count_tokens(remaining_text)
        if remaining_tokens <= max_tokens:
            parts.append(remaining_text)
            break
        
        # 使用二分查找找到合适的分割位置
        left = 0
        right = len(remaining_text)
        best_pos = right // 2  # 默认取中间
        
        while left < right:
            mid = (left + right) // 2
            truncated = remaining_text[:mid]
            tokens = token_counter.count_tokens(truncated)
            
            if tokens <= max_tokens:
                best_pos = mid
                left = mid + 1
            else:
                right = mid
        
        # 尝试在段落边界分割（查找换行符）
        split_pos = best_pos
        
        # 优先在段落边界（双换行）分割
        double_newline_pos = remaining_text.rfind('\n\n', 0, best_pos)
        if double_newline_pos > best_pos * 0.7:  # 至少保留 70% 的内容
            split_pos = double_newline_pos + 2
        else:
            # 其次在句子边界分割
            for sep in ['. ', '.\n', '! ', '?\n', '? ']:
                sep_pos = remaining_text.rfind(sep, 0, best_pos)
                if sep_pos > best_pos * 0.8:  # 至少保留 80% 的内容
                    split_pos = sep_pos + len(sep)
                    break
            else:
                # 最后在空格处分割
                space_pos = remaining_text.rfind(' ', 0, best_pos)
                if space_pos > best_pos * 0.9:  # 至少保留 90% 的内容
                    split_pos = space_pos + 1
        
        # 提取当前部分
        current_part = remaining_text[:split_pos].strip()
        if current_part:
            parts.append(current_part)
        
        # 更新剩余文本
        remaining_text = remaining_text[split_pos:].strip()
    
    logger.info(f"文本分割完成: 共 {len(parts)} 个部分")
    return parts


@cached_substep("paragraph_chunks")
async def extract_paragraph_chunk(text, model, head_prompt, client=None, index=0,
                                  async_logger=None, source_tag="paragraph_extraction"):
    for retry in range(3):
        response, http_status = await distill_others(model, head_prompt, text, client, source_tag=source_tag)
        status, value = parse_response_to_dict(response)
        if http_status == 200 and status == 0 and valid_stage2_response(response, source_tag):
            if async_logger:
                async_logger.info(f"paragraph_block_{index}_retry_{retry}: status=0 (success), http_status=200")
            return value
        if async_logger:
            async_logger.warning(f"paragraph_block_{index}_retry_{retry}: parse_failed, http_status={http_status}, response_chars={len(response or '')}")
        if retry < 2:
            await asyncio.sleep(2 ** retry)
    failure('stage2', 'Paragraph extraction exhausted retries', index)
    return None


async def process_oversized_blocks(oversized_blocks, title, model, head_prompt, client,
                                   index, async_logger, max_text_tokens, main_title_tokens, token_counter):
    results = []
    available_tokens = max_text_tokens - main_title_tokens - 100
    for _, _, item, _ in oversized_blocks:
        value = item.get('content', '') if isinstance(item, dict) else item
        content = ' '.join(value) if isinstance(value, list) else str(value)
        if not content.strip():
            continue
        for text in split_text_by_tokens(content, available_tokens, token_counter):
            heading = f"<heading>{title}</heading>\n" if title.strip() else ""
            value = await extract_paragraph_chunk(heading + f"<p>{text}</p>", model, head_prompt,
                                                 client, index, async_logger, 'paragraph_oversized')
            entries = value if isinstance(value, list) else [value]
            for entry in entries:
                if isinstance(entry, dict) and entry:
                    if isinstance(item, dict):
                        entry['_source_lines'] = item.get('source_lines', [])
                    results.append(entry)
    return results


async def distill_others(model: str, head_prompt: str, text: str, client: openai.AsyncOpenAI = None, source_tag: str = "general") -> tuple[str, int]:
    """使用 DeepSeek 模型进行文本蒸馏（异步）
    
    Args:
        model: 模型名称
        head_prompt: 提示词前缀
        text: 待处理的文本
        client: AsyncOpenAI客户端实例，如果为None则创建新的客户端
        source_tag: API调用来源标识，用于分类统计token使用情况
    
    Returns:
        tuple: (API响应文本, HTTP状态码)
    """
    logger = logging.getLogger('TextDistiller')
    token_counter = get_token_counter_instance()
    
    # 构建system message
    system_message = (
        "You are an expert in the field of chemical literature. "
        "CRITICAL: Your response MUST contain ONLY valid JSON format. "
        "Do NOT include any explanatory text, comments, or markdown formatting. "
        "Return ONLY the raw JSON array or object as specified in the prompt."
    )
    
    # 计算system message和head_prompt的token数
    system_tokens = token_counter.count_tokens(system_message)
    head_prompt_tokens = token_counter.count_tokens(head_prompt)
    separator_tokens = token_counter.count_tokens('\nText:\n')
    
    # 计算可用于text的最大token数（16384是总限制，减去system和prompt的token）
    max_text_tokens = 16384 - system_tokens - head_prompt_tokens - separator_tokens
    
    # 如果计算出的max_text_tokens太小（小于1000），至少保留1000 tokens给text
    if max_text_tokens < 1000:
        logger.warning(f"System message和prompt占用token过多 ({system_tokens + head_prompt_tokens + separator_tokens}), "
                      f"为text保留最小1000 tokens")
        max_text_tokens = 1000
    
    # 检查并截断text部分
    original_text_tokens = token_counter.count_tokens(text)
    if original_text_tokens > max_text_tokens:
        text = truncate_text_by_tokens(text, max_text_tokens, token_counter)
        logger.warning(f"输入文本已截断: 原始 {original_text_tokens} tokens -> 截断后 {token_counter.count_tokens(text)} tokens")
    
    # 构建完整的提示词
    prompt = head_prompt + '\nText:\n' + text
    
    # 最终验证总输入token数（system_message + prompt），确保不超过16384
    system_tokens_final = token_counter.count_tokens(system_message)
    prompt_tokens_final = token_counter.count_tokens(prompt)
    total_input_tokens = system_tokens_final + prompt_tokens_final
    
    if total_input_tokens > 16384:
        # 如果仍然超过，需要进一步截断text
        excess_tokens = total_input_tokens - 16384
        current_text_tokens = token_counter.count_tokens(text)
        new_max_text_tokens = max(100, current_text_tokens - excess_tokens - 100)  # 多减100作为安全边界
        
        logger.warning(f"总输入token数 ({total_input_tokens}) 超过16384，需要进一步截断text")
        text = truncate_text_by_tokens(text, new_max_text_tokens, token_counter)
        prompt = head_prompt + '\nText:\n' + text
        
        # 重新计算验证
        prompt_tokens_final = token_counter.count_tokens(prompt)
        total_input_tokens = system_tokens_final + prompt_tokens_final
        logger.warning(f"二次截断完成: 最终输入token数 {total_input_tokens} (system: {system_tokens_final}, prompt: {prompt_tokens_final})")
    
    if total_input_tokens > 16384:
        logger.error(f"警告: 即使截断后，总输入token数 ({total_input_tokens}) 仍超过16384，可能导致API错误")

    try:
        # 如果没有传入客户端，创建新的客户端（兼容旧代码）
        if client is None:
            client = create_deepseek_client()
        
        # 获取配置（用于获取model名称）
        deepseek_config = get_deepseek_config(model)
        
        messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": prompt}
        ]

        # 打印完整的API输入 TODO（已注释）
        # print("=" * 80)
        # print("API INPUT - PARAGRAPH EXTRACTION")
        # print("=" * 80)
        # print(f"[SYSTEM MESSAGE]:\n{system_message}")
        # print("-" * 80)
        # print(f"[USER PROMPT]:\n{prompt}")
        # print("=" * 80)

        # 异步调用 API
        response_text = await cached_chat(client, {
            "model": deepseek_config["model"], "messages": messages,
            "max_tokens": 8192, "temperature": 0,
        }, validator=lambda value: valid_stage2_response(value, source_tag))
        
        # 记录token使用情况（使用source_tag区分不同的调用位置）
        record_api_call(prompt, response_text, source_tag)
        
        return response_text, 200

    except Exception as e:
        logger.error(f"API请求失败: {str(e)}")
        # 尝试从异常中提取HTTP状态码
        http_status = None
        
        # 方法1: 检查异常对象是否有status_code属性（OpenAI APIError）
        if hasattr(e, 'status_code') and e.status_code is not None:
            http_status = e.status_code
        # 方法2: 检查异常是否有response对象，且response有status_code
        elif hasattr(e, 'response'):
            response = e.response
            if hasattr(response, 'status_code') and response.status_code is not None:
                http_status = response.status_code
            # 方法3: 如果response是httpx.Response对象，尝试获取status_code
            elif hasattr(response, 'status') and response.status is not None:
                http_status = response.status
        # 方法4: 检查是否是httpx.HTTPStatusError
        elif isinstance(e, httpx.HTTPStatusError):
            if hasattr(e, 'response') and hasattr(e.response, 'status_code'):
                http_status = e.response.status_code
        
        # 如果仍然无法获取状态码，记录警告并使用999作为未知错误标记
        if http_status is None:
            logger.warning(f"无法从异常中提取HTTP状态码: {type(e).__name__}, 异常信息: {str(e)}")
            http_status = 999
        
        raise  # Shared provider backoff has already exhausted its bounded retries.


def setup_async_logger(log_file: Path, logger_name: str = 'AsyncProcessor') -> logging.Logger:
    """创建异步处理日志记录器
    
    支持通过环境变量 LOG_LEVEL 控制日志级别：
    - export LOG_LEVEL=DEBUG  # 最详细，包含所有日志
    - export LOG_LEVEL=INFO   # 一般信息（默认）
    - export LOG_LEVEL=WARNING # 只记录警告和错误
    - export LOG_LEVEL=ERROR  # 只记录错误
    
    Args:
        log_file: 日志文件路径
        logger_name: logger名称，用于区分不同的处理阶段
    
    Returns:
        配置好的Logger实例
    """
    # 从环境变量读取日志级别，默认为 INFO
    log_level_str = os.environ.get('LOG_LEVEL', 'INFO').upper()
    
    # 将字符串转换为日志级别
    level_map = {
        'DEBUG': logging.DEBUG,
        'INFO': logging.INFO,
        'WARNING': logging.WARNING,
        'ERROR': logging.ERROR,
        'CRITICAL': logging.CRITICAL
    }
    log_level = level_map.get(log_level_str, logging.INFO)
    
    # 使用日志文件路径作为 logger name 的一部分，确保每个任务有唯一的 logger
    unique_name = f"{logger_name}_{str(log_file)}"
    async_logger = logging.getLogger(unique_name)
    async_logger.setLevel(log_level)
    for handler in async_logger.handlers[:]:
        async_logger.removeHandler(handler)
        handler.close()
    
    # 防止日志传播到父 logger，避免重复输出
    async_logger.propagate = False
    
    # 创建文件处理器
    file_handler = logging.FileHandler(log_file, mode='w', encoding='utf-8')
    file_handler.setLevel(log_level)
    
    # 设置格式
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    
    async_logger.addHandler(file_handler)
    return async_logger


def should_skip_section(section: Dict) -> bool:
    """判断一个section是否完全空"""
    if not section:
        return True

    # 判断 paragraph（标题和内容）
    title = section.get('title', '')
    content_list = section.get('content', [])
    
    # 检查content是否为空（支持新格式：字典列表，content/title 字段为 List[str]）
    content_empty = True
    for item in content_list:
        if isinstance(item, dict):
            title_val = item.get('title', '')
            content_val = item.get('content', '')
            # 🔥 兼容 List[str] 和 str 格式
            title_str = ' '.join(title_val) if isinstance(title_val, list) else title_val
            content_str = ' '.join(content_val) if isinstance(content_val, list) else content_val
            if title_str.strip() or content_str.strip():
                content_empty = False
                break
        elif isinstance(item, str) and item.strip():
            content_empty = False
            break
    
    paragraph_empty = not title.strip() and content_empty

    # 判断 procedure
    procedure = section.get('procedure', '')
    if isinstance(procedure, str):
        procedure_empty = not procedure.strip()
    elif isinstance(procedure, list):
        procedure_empty = not procedure or all(not str(line).strip() for line in procedure)
    elif isinstance(procedure, dict):
        procedure_empty = False  # 如果是字典，说明已经处理过了，不为空
    else:
        procedure_empty = True

    # 如果段落和实验过程都空 → 跳过
    return paragraph_empty and procedure_empty

def should_extract_method(section: Dict) -> bool:
    """判断一个section是否应该提取为general method/procedure
    
    检查标题或内容中是否包含关键词（method、procedure、general、scheme、GP 等）
    
    Args:
        section: 待检测的section
    
    Returns:
        bool: True表示应该提取method，False表示不应该提取
    """
    if not section or should_skip_section(section):
        return False
    
    # 定义需要检查的关键词（不区分大小写）
    method_keywords = [
        'method', 'procedure', 'general', 'scheme', 'gp', 'protocol'
    ]
    
    # 检查标题
    title = section.get('title', '').lower()
    if any(keyword in title for keyword in method_keywords):
        return True
    
    # 检查内容
    content_list = section.get('content', [])
    for item in content_list:
        if isinstance(item, dict):
            # 检查 content 字段（🔥 兼容 List[str] 和 str）
            content_val = item.get('content', '')
            content_text = (' '.join(content_val) if isinstance(content_val, list) else content_val).lower()
            if content_text and any(keyword in content_text for keyword in method_keywords):
                return True
            # 检查 title 字段（content 中的子标题，🔥 兼容 List[str] 和 str）
            title_val = item.get('title', '')
            item_title = (' '.join(title_val) if isinstance(title_val, list) else title_val).lower()
            if item_title and any(keyword in item_title for keyword in method_keywords):
                return True
        elif isinstance(item, str):
            # 如果是字符串，检查前200个字符
            content_text = item.lower()
            if any(keyword in content_text for keyword in method_keywords):
                return True
    
    return False        

@cached_substep("method_units")
async def process_section_method(section: Dict, model: str, method_prompt: str, client: openai.AsyncOpenAI = None, index: int = 0, async_logger: logging.Logger = None, source_file_path: Path = None) -> Optional[List[Dict]]:
    """提取general method/procedure信息（异步）
    
    Args:
        section: 待处理的section
        model: 模型名称
        method_prompt: method 提取的 prompt（从文件加载）
        client: AsyncOpenAI客户端实例
        index: 当前块的索引（从0开始）
        async_logger: 异步日志记录器
        source_file_path: 源文件路径（用于精确匹配行号）
    
    Returns:
        提取的method信息列表，每个元素格式：{"title": "...", "content": "...", "source_lines": [...], "coverage": 0.xx}
        正常未找到method返回[]，真正失败返回None
        如果提取到一个或多个methods，返回列表
    """
    logger = logging.getLogger('TextDistiller')
    if not has_section_body(section):
        if async_logger:
            async_logger.info(f"method_block_{index}: status=0 (heading only, skipped)")
        return []
    
    # 🔥 提取原始 section 的 _source_lines（如果有）
    section_source_lines = section.get('_source_lines', [])
    
    title = section.get('title', '')
    content_list = section.get('content', [])
    
    # 构建输入文本
    main_title_text = f"<heading>{title}</heading>\n" if title.strip() else ""
    
    # 拼接 content（🔥 兼容 List[str] 和 str 格式）
    content_parts = []
    for item in content_list:
        if isinstance(item, dict):
            title_val = item.get('title', '')
            title_str = ' '.join(title_val) if isinstance(title_val, list) else title_val
            content_val = item.get('content', '')
            content_str = ' '.join(content_val) if isinstance(content_val, list) else content_val
            num_val = item.get('num', '')
            
            if title_str.strip():
                content_parts.append(f"<heading>{title_str}</heading>")
            if content_str.strip():
                if num_val and num_val.strip():
                    content_parts.append(f"<num>{num_val}</num>\n<p>{content_str}</p>")
                else:
                    content_parts.append(f"<p>{content_str}</p>")
            elif num_val and num_val.strip():
                content_parts.append(f"<num>{num_val}</num>")
        elif isinstance(item, str) and item.strip():
            content_parts.append(f"<p>{item}</p>")
    
    content_text = '\n'.join(content_parts)
    text = main_title_text + content_text
    
    if not text.strip():
        if async_logger:
            async_logger.info(f"method_block_{index}: status=0 (empty, skipped)")
        return []
    
    max_retries = 3
    retry_delays = [1, 2, 4]
    
    for retry in range(max_retries):
        response, http_status = await distill_others(model, method_prompt, text, client, source_tag="method_extraction")
        status, response_dict = parse_response_to_dict(response)
        
        if status == 0:
            # 现在期望返回的是数组格式
            if isinstance(response_dict, list):
                # 如果是空数组，说明没有提取到任何method
                if not response_dict:
                    if async_logger:
                        async_logger.info(f"method_block_{index}_retry_{retry}: status=0 (empty array, not a method)")
                    return []
                
                # 过滤有效的method（必须有title和content）
                # 🔥 全局已用行集合：确保前面的 method 优先占用行，后面的不能重复使用
                used_lines_global = set()
                
                valid_methods = []
                for method in response_dict:
                    if isinstance(method, dict) and method.get('title') and method.get('content'):
                        # 🔥 在 section_source_lines 范围内精确匹配 method content
                        # 但排除已被前面 methods 使用的行
                        if source_file_path and section_source_lines:
                            # 🔥 可用行范围 = section_source_lines - used_lines_global
                            available_lines = [ln for ln in section_source_lines if ln not in used_lines_global]
                            
                            if not available_lines:
                                logger.warning(f"⚠️ Method '{method.get('title')}' 没有可用行（所有行已被前面的 methods 使用）")
                                method['source_line'] = 0
                                method['match_score'] = 0.0
                            else:
                                best_line, match_score = match_text_in_source_range(
                                    method['content'],
                                    source_file_path,
                                    available_lines,  # 🔥 使用可用行，而不是全部行
                                    min_coverage=0.9  # 参数保留但不使用
                                )
                                method['source_line'] = best_line
                                method['match_score'] = match_score
                                
                                # 🔥 将这个 method 使用的行加入全局已用集合
                                if best_line > 0:
                                    used_lines_global.add(best_line)
                        else:
                            # 如果没有源文件路径或行号范围，设为0
                            method['source_line'] = 0
                            method['match_score'] = 0.0
                        valid_methods.append(method)
                
                if valid_methods:
                    if async_logger:
                        async_logger.info(f"method_block_{index}_retry_{retry}: status=0 (success, extracted {len(valid_methods)} method(s))")
                    return valid_methods
                else:
                    if async_logger:
                        async_logger.info(f"method_block_{index}_retry_{retry}: status=0 (no valid methods in array)")
                    return []
            
            # 兼容旧格式：如果返回的是单个字典（不是数组）
            elif isinstance(response_dict, dict):
                if response_dict.get('title') and response_dict.get('content'):
                    # 🔥 在 section_source_lines 范围内精确匹配 method content
                    if source_file_path and section_source_lines:
                        best_line, match_score = match_text_in_source_range(
                            response_dict['content'],
                            source_file_path,
                            section_source_lines,
                            min_coverage=0.9  # 参数保留但不使用
                        )
                        response_dict['source_line'] = best_line
                        response_dict['match_score'] = match_score
                    else:
                        response_dict['source_line'] = 0
                        response_dict['match_score'] = 0.0
                    if async_logger:
                        async_logger.info(f"method_block_{index}_retry_{retry}: status=0 (success, extracted 1 method, old format)")
                    return [response_dict]  # 包装成数组返回
                else:
                    # 空字典，不是method
                    if async_logger:
                        async_logger.info(f"method_block_{index}_retry_{retry}: status=0 (empty dict, not a method)")
                    return []
        elif status == 2:  # 无需重试的错误
            if async_logger:
                async_logger.warning(f"method_block_{index}_retry_{retry}: status=2 (failed, no retry)")
            break
        elif retry < max_retries - 1:
            await asyncio.sleep(retry_delays[retry])
            continue
    
    # 重试到达上限
    if async_logger:
        async_logger.warning(f"method_block_{index}: status=1 (retry limit reached)")
    failure("stage2", "Method extraction exhausted retries", index)
    return None

@cached_substep("paragraph_units")
async def process_section_paragraph(section: Dict, model: str, head_prompt: str, client: openai.AsyncOpenAI = None, index: int = 0, async_logger: logging.Logger = None) -> Optional[Union[Dict, List]]:
    """处理单个section，包含重试逻辑（异步）
    
    支持按子块级别截断：
    1. 如果整个section太长，按子块（content数组中的每个元素）截断
    2. 如果单个子块超过最大容量，跳过该子块
    3. 截断后剩余的部分+主title组成新的待处理块（递归处理）
    4. 最后保留的块最好是content块而不是title块
    
    Args:
        section: 待处理的section
        model: 模型名称
        head_prompt: 提示词前缀
        client: AsyncOpenAI客户端实例
        index: 当前块的索引（从0开始）
        async_logger: 异步日志记录器
    
    Returns:
        处理结果字典或字典列表（如果需要截断成多个块）
    """
    logger = logging.getLogger('TextDistiller')
    if not has_section_body(section):
        if async_logger:
            async_logger.info(f"paragraph_block_{index}: status=0 (heading only, skipped)")
        return []
    token_counter = get_token_counter_instance()
    
    title = section.get('title', '')
    content_list = section.get('content', [])

    if not title.strip() and not content_list:
        if async_logger:
            async_logger.info(f"paragraph_block_{index}: status=0 (empty, skipped)")
        return section

    # 计算可用的最大 token 数
    system_message = (
        "You are an expert in the field of chemical literature. "
        "CRITICAL: Your response MUST contain ONLY valid JSON format. "
        "Do NOT include any explanatory text, comments, or markdown formatting. "
        "Return ONLY the raw JSON array or object as specified in the prompt."
    )
    system_tokens = token_counter.count_tokens(system_message)
    head_prompt_tokens = token_counter.count_tokens(head_prompt)
    separator_tokens = token_counter.count_tokens('\nText:\n')
    
    # 计算可用于text的最大token数（留100作为安全边界）
    max_text_tokens = 16384 - system_tokens - head_prompt_tokens - separator_tokens - 100
    
    # 准备主标题
    main_title_text = f"<heading>{title}</heading>\n" if title.strip() else ""
    main_title_tokens = token_counter.count_tokens(main_title_text)
    
    # 将content_list转换为带格式的子块列表，并记录每个子块的类型
    # 格式: [(formatted_text, block_type, original_item), ...]
    # 🔥 兼容 List[str] 和 str 格式
    formatted_blocks = []
    for item in content_list:
        if isinstance(item, dict):
            title_val = item.get('title', '')
            title_str = ' '.join(title_val) if isinstance(title_val, list) else title_val
            content_val = item.get('content', '')
            content_str = ' '.join(content_val) if isinstance(content_val, list) else content_val
            num_val = item.get('num', '')
            
            if title_str.strip():
                formatted_text = f"<heading>{title_str}</heading>"
                formatted_blocks.append((formatted_text, 'title', item))
            if content_str.strip():
                # 如果有num字段，添加<num>标签
                if num_val and num_val.strip():
                    formatted_text = f"<num>{num_val}</num>\n<p>{content_str}</p>"
                else:
                    formatted_text = f"<p>{content_str}</p>"
                formatted_blocks.append((formatted_text, 'content', item))
            elif num_val and num_val.strip():
                # 只有num字段，没有content字段的情况
                formatted_text = f"<num>{num_val}</num>"
                formatted_blocks.append((formatted_text, 'content', item))
        elif isinstance(item, str) and item.strip():
            formatted_text = f"<p>{item}</p>"
            formatted_blocks.append((formatted_text, 'content', {'content': [item]}))
    
    if not formatted_blocks:
        if async_logger:
            async_logger.info(f"paragraph_block_{index}: status=0 (no valid content, skipped)")
        return section
    
    # 按子块级别截断
    current_tokens = main_title_tokens
    included_blocks = []
    remaining_blocks = []
    truncation_needed = False
    skipped_count = 0
    
    # 用于存储超长块的分割处理任务
    oversized_blocks_to_process = []
    
    for i, (formatted_text, block_type, original_item) in enumerate(formatted_blocks):
        block_tokens = token_counter.count_tokens(formatted_text + "\n")
        
        # 如果单个子块超过最大容量，不再简单跳过，而是标记为需要分割处理
        if block_tokens > max_text_tokens - main_title_tokens:
            logger.warning(f"paragraph_block_{index}: 子块 {i} 单独超过最大容量 ({block_tokens} > {max_text_tokens - main_title_tokens})，将进行分割处理")
            # 将超长块加入待分割处理列表（而不是跳过）
            oversized_blocks_to_process.append((formatted_text, block_type, original_item, i))
            skipped_count += 1
            continue
        
        # 检查是否可以加入当前块
        if current_tokens + block_tokens <= max_text_tokens:
            included_blocks.append((formatted_text, block_type, original_item))
            current_tokens += block_tokens
        else:
            # 需要截断，剩余的块放入remaining_blocks
            truncation_needed = True
            remaining_blocks = formatted_blocks[i:]
            logger.info(f"paragraph_block_{index}: 需要截断，已包含 {len(included_blocks)} 个子块，剩余 {len(remaining_blocks)} 个子块")
            break
    
    # 确保最后一个块不是title块（将末尾的title块移到remaining_blocks）
    while included_blocks and included_blocks[-1][1] == 'title':
        popped = included_blocks.pop()
        remaining_blocks.insert(0, popped)
        truncation_needed = True
        logger.info(f"paragraph_block_{index}: 将末尾的title块移到下一批处理")
    
    results = []
    if oversized_blocks_to_process:
        results.extend(await process_oversized_blocks(
            oversized_blocks_to_process, title, model, head_prompt, client,
            index, async_logger, max_text_tokens, main_title_tokens, token_counter))

    if included_blocks:
        text = main_title_text + '\n'.join(block[0] for block in included_blocks)
        value = await extract_paragraph_chunk(text, model, head_prompt, client, index, async_logger)
        entries = value if isinstance(value, list) else [value]
        source_lines = sorted({line for _, _, item in included_blocks if isinstance(item, dict)
                               for line in item.get('source_lines', [])}) or section.get('_source_lines', [])
        for entry in entries:
            if isinstance(entry, dict) and entry:
                entry['_source_lines'] = source_lines
                results.append(entry)
    elif remaining_blocks and any(block[1] == 'content' for block in remaining_blocks):
        # No progress on real body text must remain a failure, not an empty result.
        if not oversized_blocks_to_process:
            failure('stage2', 'Paragraph body does not fit token budget', index)
            return None

    if truncation_needed and remaining_blocks:
        remainder = {'title': title, 'content': [block[2] for block in remaining_blocks]}
        value = await process_section_paragraph(remainder, model, head_prompt, client, index, async_logger)
        results.extend(value if isinstance(value, list) else [value])
    return results[0] if len(results) == 1 else results


async def match_method_with_llm(
    procedure: str,
    methods_data: List[Dict],
    client: openai.AsyncOpenAI,
    judge_prompt: str,
    async_logger: logging.Logger = None,
    index: int = 0
) -> List[Dict]:
    """使用 LLM 智能匹配所有相关的 methods（支持返回多个匹配，只发送标题列表）
    
    Args:
        procedure: 当前的 procedure 文本
        methods_data: methods 数据列表（从 {filename}_methods.json 加载）
        client: AsyncOpenAI 客户端
        judge_prompt: judge 阶段的 prompt（match_general_procedures.txt，已更新支持多匹配）
        async_logger: 异步日志记录器
        index: 当前块的索引
    
    Returns:
        匹配到的 method 字典列表（可能为空列表）
    """
    logger = logging.getLogger('TextDistiller')
    
    if not methods_data or not procedure.strip():
        return []
    
    try:
        # 🔥 只发送标题列表（不发送完整 content），避免输入过长
        formatted_general_info = []
        for idx, method in enumerate(methods_data):
            title = method.get('title', '')
            formatted_general_info.append({
                "index": idx,
                "title": title
                # 不包含 content，只发送标题用于匹配
            })
        
        # 构建 judge 输入
        judge_input = json.dumps({
            "reaction": procedure,
            "general_info": formatted_general_info
        }, ensure_ascii=False)
        
        # 获取 DeepSeek 配置
        deepseek_config = get_deepseek_config(model)
        
        judge_messages = [
            {"role": "system", "content": "You are an expert in the field of chemical literature."},
            {"role": "user", "content": judge_prompt + "\n" + judge_input}
        ]
        
        # 调用 LLM
        judge_text = await cached_chat(client, {
            "model": deepseek_config["model"], "messages": judge_messages,
            "max_tokens": 8192, "temperature": 0,
        })
        
        # 记录 token 使用情况
        full_judge_prompt = judge_prompt + "\n" + judge_input
        record_api_call(full_judge_prompt, judge_text, "method_matching")
        
        if async_logger:
            async_logger.debug(f"method_match_{index}: {judge_text}")
        
        # 解析响应
        status, judge_dict = parse_response_to_dict(judge_text)
        if status != 0 or not judge_dict:
            logger.debug(f"Method匹配 judge 阶段解析失败: status={status}")
            return []
        
        # 🔥 新格式：返回多个匹配的索引
        matched_indices = judge_dict.get('matched_indices', [])
        confidence = judge_dict.get('confidence', 'low')
        reasoning = judge_dict.get('reasoning', '')
        
        # 🔴 只接受 high 或 medium confidence 的匹配，拒绝 low confidence
        if confidence in ['high', 'medium'] and matched_indices and isinstance(matched_indices, list):
            matched_methods = []
            for match_idx in matched_indices:
                if isinstance(match_idx, int) and 0 <= match_idx < len(methods_data):
                    matched_methods.append(methods_data[match_idx])
            
            if matched_methods:
                logger.debug(f"Method匹配成功: indices={matched_indices}, count={len(matched_methods)}, confidence={confidence}, reasoning={reasoning}")
                if async_logger:
                    async_logger.info(f"method_match_{index}: matched_indices={matched_indices}, count={len(matched_methods)}, confidence={confidence}")
                return matched_methods
            else:
                logger.debug(f"Method匹配返回的索引无效")
                return []
        else:
            # 拒绝 low confidence 匹配或空结果
            if confidence == 'low':
                logger.debug(f"Method匹配置信度过低，拒绝匹配: confidence={confidence}, reasoning={reasoning}")
            else:
                logger.debug(f"Method匹配未找到: reasoning={reasoning}")
                if async_logger:
                    async_logger.info(f"method_match_{index}: no match (confidence={confidence})")
            return []
    
    except Exception as e:
        logger.warning(f"Method匹配失败: {e}")
        if async_logger:
            async_logger.warning(f"method_match_{index}: error={e}")
        return []

def generate_keyword_variants(keyword: str) -> List[str]:
    """生成keyword的变体，用于提高匹配成功率
    
    变体规则：
    1. 去掉末尾的单个字母（如 "example 21a" -> "example 21"）
    2. 去掉横杠，替换为空格（如 "example-56" -> "example 56"）
    3. 同时应用两种规则（如 "example-21a" -> "example 21"）
    
    Args:
        keyword: 原始关键词
    
    Returns:
        变体列表（包括原始keyword）
    """
    variants = [keyword]  # 首先包含原始keyword
    
    # 变体1：去掉末尾的单个字母
    # 匹配模式：末尾是单个字母（a-z, A-Z），前面是一个或多个数字
    # 例如: "example 21a" -> "example 21", "Example 3b" -> "Example 3"
    variant1 = re.sub(r'([0-9]+)\s*([a-zA-Z])$', r'\1', keyword)
    if variant1 != keyword and variant1 not in variants:
        variants.append(variant1)
    
    # 变体2：去掉横杠，替换为空格
    # 例如: "example-56" -> "example 56"
    variant2 = keyword.replace('-', ' ')
    if variant2 != keyword and variant2 not in variants:
        variants.append(variant2)
    
    # 变体3：同时应用两种规则（先去掉横杠，再去掉末尾字母）
    # 例如: "example-21a" -> "example 21a" -> "example 21"
    variant3 = variant2
    variant3 = re.sub(r'([0-9]+)\s*([a-zA-Z])$', r'\1', variant3)
    if variant3 != keyword and variant3 not in variants:
        variants.append(variant3)
    
    return variants

def match_keyword_to_stage1(keyword: str, stage1_data: List[Dict]) -> List[Dict]:
    """根据keyword在stage1数据中查找所有匹配的section（包括子标题匹配）
    
    匹配规则（按优先级）：
    1. 精确匹配优先：完全匹配的标题（如 "EXAMPLE 78"）优先于包含该关键词的标题（如 "Reference EXAMPLE 78"）
    2. 优先匹配最外层title（section的title）
    3. 如果最外层title找不到，在所有section的子标题（content中type为title的元素）中查找
    4. 子串匹配（不区分大小写），匹配到的子串的下一个字符必须是符号（不是数字和字母）
    5. 如果原始keyword匹配失败，尝试变体匹配（去掉末尾字母、去掉横杠等）
    6. 返回所有匹配的section，而不只是第一个
    
    如果匹配到子标题：
    - 提取从该子标题到下一个子标题之前（或到section结束）的所有content文本
    - 返回一个构造的section，包含匹配的子标题作为title，以及对应的content范围
    
    Args:
        keyword: 要匹配的关键词（如 "Example 1"）
        stage1_data: stage1的数据列表
    
    Returns:
        所有匹配到的section列表，如果未找到则返回空列表
    """
    keyword_clean = keyword.strip()
    keyword_lower = keyword_clean.lower()
    
    def check_match(text: str, search_keyword: str) -> tuple[bool, bool]:
        """检查文本是否匹配keyword
        
        Returns:
            (is_match, is_exact): (是否匹配, 是否精确匹配)
        """
        if not text or not search_keyword:
            return False, False
        text_clean = text.strip()
        text_lower = text_clean.lower()
        search_lower = search_keyword.lower()
        
        # 检查是否精确匹配（忽略大小写和前后空格）
        if text_lower == search_lower:
            return True, True
        
        match_pos = text_lower.find(search_lower)
        if match_pos != -1:
            # 检查匹配位置的下一个字符是否是符号
            next_char_pos = match_pos + len(search_lower)
            if next_char_pos < len(text_clean):
                next_char = text_clean[next_char_pos]
                if not (next_char.isalnum() or next_char == '_'):
                    return True, False
            else:
                # 匹配到字符串末尾
                return True, False
        return False, False
    
    # 生成所有变体
    keyword_variants = generate_keyword_variants(keyword_clean)
    
    all_matches = []  # 存储所有匹配结果
    exact_matches = []  # 存储精确匹配结果
    
    # 对每个变体尝试匹配
    for variant in keyword_variants:
        variant_clean = variant.strip()
        
        # 第一步：尝试匹配最外层title
        for section in stage1_data:
            title = section.get('title', '')
            is_match, is_exact = check_match(title, variant_clean)
            if is_match:
                if is_exact:
                    exact_matches.append(section)
                else:
                    all_matches.append(section)
        
        # 第二步：如果最外层title没找到，在子标题中查找
        for section in stage1_data:
            content_list = section.get('content', [])
            if not isinstance(content_list, list):
                continue
            
            # 遍历content，查找匹配的子标题
            for i, item in enumerate(content_list):
                if not isinstance(item, dict):
                    continue
                
                # 检查是否是title类型的子标题（🔥 兼容 List[str] 和 str）
                item_title_val = item.get('title', '')
                item_title = ' '.join(item_title_val) if isinstance(item_title_val, list) else item_title_val
                if item_title:
                    is_match, is_exact = check_match(item_title, variant_clean)
                    if is_match:
                        # 找到匹配的子标题，提取从该位置到下一个title之前的所有content
                        extracted_content = []
                        
                        # 从当前位置开始，收集所有content，直到遇到下一个title或结束
                        for j in range(i, len(content_list)):
                            current_item = content_list[j]
                            if not isinstance(current_item, dict):
                                continue
                            
                            # 如果是第一个（当前匹配的title），跳过它本身（只取它后面的content）
                            if j == i:
                                continue
                            
                            # 如果遇到下一个title，停止收集（🔥 兼容 List[str]）
                            cur_title_val = current_item.get('title', '')
                            cur_title_str = ' '.join(cur_title_val) if isinstance(cur_title_val, list) else cur_title_val
                            if 'title' in current_item and cur_title_str.strip():
                                break
                            
                            # 收集content字段（🔥 兼容 List[str]）
                            cur_content_val = current_item.get('content', '')
                            cur_content_str = ' '.join(cur_content_val) if isinstance(cur_content_val, list) else cur_content_val
                            if 'content' in current_item and cur_content_str.strip():
                                extracted_content.append(current_item)
                        
                        # 构造一个新的section
                        matched_section = {
                            'title': item_title,  # 使用匹配到的子标题作为title（已转为str）
                            'content': extracted_content,  # 使用提取的content范围
                            '_matched_subtitle': True,  # 标记：这是从子标题匹配得到的
                            '_original_section_title': section.get('title', '')  # 记录原始section的title
                        }
                        
                        if is_exact:
                            exact_matches.append(matched_section)
                        else:
                            all_matches.append(matched_section)
        
        # 如果找到了精确匹配，优先返回精确匹配（不再尝试其他变体）
        if exact_matches:
            return exact_matches
        
        # 如果找到了非精确匹配，也返回（不再尝试其他变体）
        if all_matches:
            return all_matches
    
    return []

def concatenate_content(section: Dict) -> str:
    """将section中的content列表拼接成一个字符串
    
    Args:
        section: stage1中的section字典
    
    Returns:
        拼接后的content字符串
    """
    content_list = section.get('content', [])
    
    if not content_list:
        return ""
    
    parts = []
    for item in content_list:
        if isinstance(item, dict):
            # 🔥 兼容 List[str] 和 str 格式
            title_val = item.get('title', '')
            title_str = ' '.join(title_val) if isinstance(title_val, list) else title_val
            content_val = item.get('content', '')
            content_str = ' '.join(content_val) if isinstance(content_val, list) else content_val
            
            if title_str.strip():
                parts.append(title_str.strip())
            if content_str.strip():
                parts.append(content_str.strip())
        elif isinstance(item, str) and item.strip():
            # 旧格式：直接字符串
            parts.append(item.strip())
    
    return ' '.join(parts)

async def fuse_procedures_with_llm(reaction_procedure: str, referential_procedure: str, model: str) -> str:
    """使用大模型融合具体反应procedure和参考例子的procedure
    
    Args:
        reaction_procedure: 具体反应的procedure（目标分子的主要信息）
        referential_procedure: 参考信息（包含 Example 和相关 Compound 的 procedures）
        model: 使用的模型名称
    
    Returns:
        融合后的procedure
    """
    logger = logging.getLogger('TextDistiller')
    
    # 如果referential_procedure为空，直接返回原procedure
    if not referential_procedure or not referential_procedure.strip():
        return reaction_procedure
    
    # 加载融合提示词
    fuse_prompt = load_text('./prompts/fuse_referenced_procedures.txt')
    
    # 构建输入，添加明确的标注
    input_text = f"""=== TARGET MOLECULE (the main procedure to be completed) ===
reaction: {reaction_procedure}

{referential_procedure}"""
    
    full_prompt = fuse_prompt + '\n' + input_text
    
    max_retries = 3
    retry_delays = [1, 2, 4]
    
    for retry in range(max_retries):
        try:
            response, http_status = await distill_others(model, "", full_prompt, source_tag="procedure_fusion")
            
            # 尝试解析JSON响应
            status, response_dict = parse_response_to_dict(response)
            
            if status == 0 and isinstance(response_dict, dict):
                completed_reaction = response_dict.get('completed_reaction', '')
                if completed_reaction and completed_reaction.strip():
                    merge_summary = response_dict.get('merge_summary', '')
                    logger.debug(f"Procedure融合成功: {merge_summary}")
                    return completed_reaction
            
            # 如果标准解析失败，尝试更宽松的提取
            if response and response.strip():
                # 方法1: 使用正则提取 "completed_reaction" 字段（支持跨行）
                match = re.search(r'"completed_reaction"\s*:\s*"((?:[^"\\]|\\.)*)"', response, re.DOTALL)
                if match:
                    completed_reaction = match.group(1)
                    # 处理转义字符
                    completed_reaction = completed_reaction.replace('\\"', '"').replace('\\n', ' ')
                    if completed_reaction.strip():
                        logger.debug("通过正则表达式成功提取completed_reaction")
                        return completed_reaction
                
                # 方法2: 尝试查找JSON对象并提取
                try:
                    # 查找第一个 { 和最后一个 }
                    first_brace = response.find('{')
                    last_brace = response.rfind('}')
                    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
                        json_str = response[first_brace:last_brace+1]
                        parsed = json.loads(json_str)
                        if isinstance(parsed, dict) and 'completed_reaction' in parsed:
                            completed_reaction = parsed['completed_reaction']
                            if completed_reaction and completed_reaction.strip():
                                logger.debug("通过JSON解析成功提取completed_reaction")
                                return completed_reaction
                except:
                    pass
            
            if retry < max_retries - 1:
                logger.warning(f"Procedure融合第{retry+1}次尝试失败，重试中...")
                await asyncio.sleep(retry_delays[retry])
                continue
            else:
                logger.warning(f"Procedure融合失败，返回原procedure")
                return reaction_procedure
                
        except Exception as e:
            logger.error(f"Procedure融合出错: {e}")
            if retry < max_retries - 1:
                await asyncio.sleep(retry_delays[retry])
                continue
            else:
                return reaction_procedure
    
    return reaction_procedure

def replace_target_compound_in_products(section: Dict) -> Dict:
    """将 product 中 content 为 "target compound" 的条目替换成本分子的实际信息
    
    Args:
        section: 包含 procedure 和产物信息的字典
    
    Returns:
        处理后的 section
    """
    if not isinstance(section, dict):
        return section
    
    # 获取本分子的 id 和 iupac_name
    molecule_id = section.get('id', '').strip()
    molecule_iupac = section.get('iupac_name', '').strip()
    
    # 检查 procedure 是否存在且包含 products
    procedure = section.get('procedure', {})
    if not isinstance(procedure, dict):
        return section
    
    products = procedure.get('products', [])
    if not isinstance(products, list) or not products:
        return section
    
    # 遍历 products，替换 "target compound"
    for product in products:
        if not isinstance(product, dict):
            continue
        
        product_content = product.get('content', '').strip().lower()
        
        # 如果 content 是 "target compound"，则替换为本分子的信息
        if product_content == 'target compound':
            # 替换 content 为本分子的 id（如果有）
            if molecule_id:
                product['content'] = molecule_id
                product['is_identifier'] = True
            
            # 替换 chemical_name 为本分子的 iupac_name（如果有）
            if molecule_iupac:
                product['chemical_name'] = molecule_iupac
            elif molecule_id:
                # 如果没有 iupac_name，但有 id，则 chemical_name 也设为 id
                product['chemical_name'] = molecule_id
    
    return section

def clean_source_line_metadata(sections: List[Dict]) -> List[Dict]:
    """清理所有临时的源文件行号元数据字段，统一转换为 source_lines 字典格式
    
    将 _source_lines, _source_line, _match_score 等临时字段转换为标准的 source_lines 字典
    
    Args:
        sections: 待清理的 sections 列表
    
    Returns:
        清理后的 sections 列表
    """
    logger = logging.getLogger('TextDistiller')
    cleaned_sections = []
    
    for section in sections:
        if not isinstance(section, dict):
            cleaned_sections.append(section)
            continue
        
        cleaned_section = section.copy()
        
        # 如果已经有 source_lines 字典（来自融合流程），保留它
        if 'source_lines' in cleaned_section and isinstance(cleaned_section['source_lines'], dict):
            # 已有标准格式，只需清理临时字段
            cleaned_section.pop('_source_lines', None)
            cleaned_section.pop('_source_line', None)
            cleaned_section.pop('_match_score', None)
            cleaned_section.pop('_keywords_used', None)
        else:
            # 没有标准格式，需要从临时字段构建
            source_lines_dict = {}
            
            # 从 _source_line 和 _match_score 构建 main_entry
            source_line = cleaned_section.pop('_source_line', 0)
            match_score = cleaned_section.pop('_match_score', 0.0)
            
            if source_line > 0:
                source_lines_dict['main_entry'] = source_line
            
            # 如果有其他来源的行号信息，也保留（但这种情况应该很少）
            # 移除临时字段
            cleaned_section.pop('_source_lines', None)
            cleaned_section.pop('_keywords_used', None)
            
            # 只有在有有效信息时才添加 source_lines 字段
            if source_lines_dict:
                cleaned_section['source_lines'] = source_lines_dict
        
        cleaned_sections.append(cleaned_section)
    
    logger.debug(f"清理了 {len(cleaned_sections)} 个 section 的源文件行号元数据")
    return cleaned_sections

def resolve_example_references(sections: List[Dict]) -> List[Dict]:
    """指代消解：将 "Example xxx" 格式的 content 对应的 chemical_name 替换为实际的 IUPAC name
    
    当 input/reactants/catalyst/reagents 中某个条目的 content 是 "Example xxx" 格式时：
    1. 在 sections 中查找 title 匹配 "Example xxx" 的所有分子
    2. 如果找到多个分子，取最后一个分子的 iupac_name
    3. 将该 iupac_name 填入该条目的 chemical_name 字段
    
    同时也处理 stages 中每个 stage 的 input 字段
    
    Args:
        sections: 所有分子的列表
    
    Returns:
        处理后的 sections 列表
    """
    logger = logging.getLogger('TextDistiller')
    
    # 构建 Example -> iupac_name 的映射（取最后一个匹配的分子）
    example_to_iupac = {}
    for section in sections:
        title = section.get('title', '').strip()
        iupac_name = section.get('iupac_name', '').strip()
        
        if not title or not iupac_name:
            continue
        
        # 提取 title 中的 "Example xxx" 部分
        # 支持格式: "Example 1", "Example 1A", "Example 1: xxx", "EXAMPLE 32" 等
        match = re.match(r'^(Example\s+\S+)', title, re.IGNORECASE)
        if match:
            example_key = match.group(1).strip()
            # 标准化 key（统一为 "Example xxx" 格式）
            example_key_normalized = re.sub(r'^example\s+', 'Example ', example_key, flags=re.IGNORECASE)
            # 使用最后一个匹配的 iupac_name（列表是按顺序的，后面的会覆盖前面的）
            example_to_iupac[example_key_normalized.lower()] = iupac_name
    
    logger.info(f"构建 Example 映射: {len(example_to_iupac)} 个 Example 有对应的 IUPAC name")
    
    def resolve_item(item: Dict) -> bool:
        """处理单个 item 的指代消解，返回是否成功解析"""
        if not isinstance(item, dict):
            return False
        
        content = item.get('content', '').strip()
        chemical_name = item.get('chemical_name', '').strip()
        
        # 检查 content 是否是 "Example xxx" 格式
        if not content.lower().startswith('example'):
            return False
        
        # 标准化 content 为查找 key
        content_normalized = re.sub(r'^example\s+', 'Example ', content, flags=re.IGNORECASE)
        lookup_key = content_normalized.lower()
        
        # 查找对应的 iupac_name
        if lookup_key in example_to_iupac:
            resolved_iupac = example_to_iupac[lookup_key]
            # 只有当 chemical_name 等于 content（未解析）或为空时才替换
            if chemical_name == content or chemical_name.lower() == content.lower() or not chemical_name:
                item['chemical_name'] = resolved_iupac
                logger.debug(f"指代消解: {content} -> {resolved_iupac}")
                return True
        return False
    
    # 处理每个 section
    resolve_count = 0
    # 🔴 修改：input → substances，移除 ligand
    fields_to_check = ['substances', 'reactants', 'catalyst', 'reagents']
    
    for section in sections:
        procedure = section.get('procedure', {})
        if not isinstance(procedure, dict):
            continue
        
        # 处理 procedure 级别的 substances/reactants/catalyst/reagents
        for field_name in fields_to_check:
            items = procedure.get(field_name, [])
            if not isinstance(items, list):
                continue
            
            for item in items:
                if resolve_item(item):
                    resolve_count += 1
        
        # 处理 stages 中每个 stage 的 substances 字段
        stages = procedure.get('stages', [])
        if isinstance(stages, list):
            for stage in stages:
                if not isinstance(stage, dict):
                    continue
                
                # 处理 stage 中的 substances 字段
                stage_substances = stage.get('substances', [])
                if isinstance(stage_substances, list):
                    for item in stage_substances:
                        if resolve_item(item):
                            resolve_count += 1
    
    logger.info(f"指代消解完成: 共解析 {resolve_count} 个 Example 引用")
    
    return sections

def match_keyword_to_stage2(keyword: str, stage2_data: List[Dict]) -> Optional[Dict]:
    """根据 keyword 中的 compound xxx 格式在 stage2 数据中查找匹配的 section
    
    匹配规则：keyword 格式为 "compound xxx" 或 "Compound xxx"，提取 xxx 并与 stage2 中的 id 匹配
    
    Args:
        keyword: 要匹配的关键词（如 "compound 3a", "Compound 5"）
        stage2_data: stage2 的数据列表
    
    Returns:
        匹配到的 section 字典，如果未找到则返回 None
    """
    # 提取 compound 后面的 id
    # 支持 "compound xxx" 和 "Compound xxx" 格式
    match = re.match(r'^compound\s+(.+)$', keyword.strip(), re.IGNORECASE)
    if not match:
        return None
    
    target_id = match.group(1).strip()
    
    # 在 stage2_data 中查找匹配的 id
    for section in stage2_data:
        section_id = section.get('id', '').strip()
        if section_id and section_id == target_id:
            return section
    
    return None

def match_iupac_name_to_stage2(iupac_name: str, stage2_data: List[Dict]) -> Optional[Dict]:
    """根据 IUPAC 名称在 stage2 数据中查找匹配的 section
    
    匹配规则：大小写不敏感匹配 iupac_name 字段
    
    Args:
        iupac_name: 要匹配的 IUPAC 名称
        stage2_data: stage2 的数据列表
    
    Returns:
        匹配到的 section 字典，如果未找到则返回 None
    """
    iupac_name_clean = iupac_name.strip()
    
    # 在 stage2_data 中查找匹配的 iupac_name（大小写不敏感）
    for section in stage2_data:
        section_iupac = section.get('iupac_name', '').strip()
        if section_iupac and section_iupac.lower() == iupac_name_clean.lower():
            return section
    
    return None

def match_keyword_to_stage2_by_title(keyword: str, stage2_data: List[Dict]) -> List[Dict]:
    """根据 keyword（Example 类型）在 stage2 数据中查找所有 title 匹配的 section
    
    匹配规则：子串匹配（不区分大小写），匹配到的子串的下一个字符必须是符号（不是数字和字母）
    这样可以匹配 "EXAMPLE 1"、"Example 1: Synthesis of ..."、"Synthesis of ... (Example 1)"，
    但避免 "Example 1" 匹配 "Example 15"
    
    如果原始keyword匹配失败，尝试变体匹配（去掉末尾字母、去掉横杠等）
    
    Args:
        keyword: 要匹配的关键词（如 "Example 1"）
        stage2_data: stage2 的数据列表
    
    Returns:
        匹配到的所有 section 字典列表（可能有多个分子共享同一个 Example title）
    """
    keyword_clean = keyword.strip()
    
    # 生成所有变体
    keyword_variants = generate_keyword_variants(keyword_clean)
    
    matched_sections = []
    seen_sections = set()  # 用于去重，避免同一个section被多次添加
    
    # 对每个变体尝试匹配
    for variant in keyword_variants:
        variant_clean = variant.strip()
        variant_lower = variant_clean.lower()
        
        for section in stage2_data:
            # 使用id作为唯一标识符来去重
            section_id = id(section)
            if section_id in seen_sections:
                continue
            
            title = section.get('title', '')
            if not title:
                continue
            
            title_clean = title.strip()
            title_lower = title_clean.lower()
            
            # 子串匹配（不区分大小写）
            match_pos = title_lower.find(variant_lower)
            if match_pos != -1:
                # 检查匹配位置的下一个字符是否是符号（不是数字和字母）
                next_char_pos = match_pos + len(variant_lower)
                if next_char_pos < len(title_clean):
                    next_char = title_clean[next_char_pos]
                    # 如果下一个字符不是字母或数字（即符号、空格、标点等），则匹配成功
                    if not (next_char.isalnum() or next_char == '_'):
                        matched_sections.append(section)
                        seen_sections.add(section_id)
                else:
                    # 如果匹配到字符串末尾，也认为匹配成功
                    matched_sections.append(section)
                    seen_sections.add(section_id)
    
    return matched_sections

def iteratively_collect_compound_procedures(keyword: str, stage2_data: List[Dict], 
                                           stage1_data: List[Dict] = None, 
                                           visited: set = None, depth: int = 0) -> List[Dict]:
    """迭代收集 compound 和 example keyword 链上的所有 procedures
    
    改进的递归逻辑：
    1. 如果是 compound keyword：根据 id 在 Stage2 中继续递归
    2. 如果是 example keyword：在 Stage2 中找到所有 title 匹配的分子，然后继续递归它们的 keyword
    3. 内容提取：Example 从 Stage1 提取，Compound 从 Stage2 提取（在 collect_enrichment_info 中处理）
    
    示例场景：
        Compound 5 的 keyword = ["Example 1", "compound 3"]
        Example 1 (在 Stage2 中) 的 keyword = ["compound 1"]
        Compound 3 的 keyword = ["compound 1"]
        Compound 1 没有 keyword
        
        当查找 "compound 5" 时，会：
        1. 找到 Compound 5
        2. 发现它有 keyword "Example 1" → 在 Stage2 中找到所有 title="Example 1" 的分子
        3. 对每个找到的分子，继续递归它们的 keyword
        4. 同时递归 "compound 3"
        5. 最终收集到所有相关分子
    
    Args:
        keyword: 起始关键词（如 "compound 3a" 或 "Example 1"）
        stage2_data: stage2 的数据列表（递归查找都在这里进行）
        stage1_data: stage1 的原始数据（用于标记 Example 类型，实际内容提取在 collect_enrichment_info 中）
        visited: 已访问过的标识符集合（compound id 或 title，防止循环引用）
        depth: 当前递归深度（用于日志）
    
    Returns:
        包含所有匹配的 section 信息的列表，每个元素是字典：
        {
            'keyword': 原始keyword,
            'section': 匹配到的section,
            'procedure': procedure文本（临时，后续会根据类型重新提取）,
            'title': 用于显示的标题,
            'keyword_type': 'compound' 或 'example'（用于后续内容提取）
        }
    """
    logger = logging.getLogger('TextDistiller')
    
    if visited is None:
        visited = set()
    
    result = []
    keyword_lower = keyword.strip().lower()
    
    # 判断 keyword 类型
    is_compound = keyword_lower.startswith('compound')
    is_example = not is_compound  # 非 compound 的默认为 example 类型
    
    # 匹配当前 keyword
    if is_compound:
        # Compound 类型：根据 id 匹配（单个）
        matched_sections = [match_keyword_to_stage2(keyword, stage2_data)]
        matched_sections = [s for s in matched_sections if s is not None]
    else:
        # Example 类型：根据 title 匹配（可能有多个）
        matched_sections = match_keyword_to_stage2_by_title(keyword, stage2_data)
    
    if not matched_sections:
        if depth == 0:
            logger.debug(f"未找到匹配的compound/example: {keyword}")
        return result
    
    # 对每个匹配到的 section 进行处理
    for matched_section in matched_sections:
        # 获取标识符（防止循环引用）
        # Compound 使用 id，Example 使用 title
        if is_compound:
            identifier = matched_section.get('id', '').strip()
        else:
            identifier = matched_section.get('title', keyword).strip()
        
        # 构建唯一标识符（类型 + 标识符）
        unique_id = f"{'compound' if is_compound else 'example'}:{identifier}"
        
        if unique_id in visited:
            logger.debug(f"检测到循环引用，跳过: {keyword} (id: {identifier})")
            continue
        
        visited.add(unique_id)
        
        # 临时提取 procedure（后续会根据类型重新提取）
        procedure = extract_procedure_text(matched_section)
        
        # 构建显示标题
        if is_compound:
            compound_id = identifier
            iupac_name = matched_section.get('iupac_name', '').strip()
            if iupac_name and compound_id:
                title = f"Compound {compound_id} ({iupac_name})"
            elif compound_id:
                title = f"Compound {compound_id}"
            else:
                title = keyword
        else:
            # Example 类型，使用原始 keyword
            title = keyword
        
        # 添加当前 section 的信息
        if procedure or matched_section:  # 即使没有 procedure 也记录（用于后续从 Stage1 提取）
            result.append({
                'keyword': keyword,
                'section': matched_section,
                'procedure': procedure,  # 临时，后续会根据类型重新提取
                'title': title,
                'keyword_type': 'compound' if is_compound else 'example'  # 标记类型
            })
            if depth == 0:
                logger.debug(f"找到{'compound' if is_compound else 'example'}: {title}")
        
        # 检查当前 section 是否有 keyword 字段（关键：继续递归）
        section_keywords = matched_section.get('keyword', [])
        
        if section_keywords and isinstance(section_keywords, list):
            # 递归查找所有 keyword（包括 compound 和 example）
            for sub_keyword in section_keywords:
                if not sub_keyword or not isinstance(sub_keyword, str):
                    continue
                
                # 对所有类型的 keyword 都递归处理
                logger.debug(f"  {'  ' * depth}→ 继续查找子keyword: {sub_keyword}")
                sub_results = iteratively_collect_compound_procedures(
                    sub_keyword, 
                    stage2_data,
                    stage1_data,  # 传递 Stage1 数据
                    visited, 
                    depth + 1
                )
                if sub_results:
                    logger.debug(f"  {'  ' * depth}  找到 {len(sub_results)} 个相关compound/example")
                result.extend(sub_results)
    
    return result

def extract_source_lines_from_section(section: Dict) -> List[int]:
    """从 section 的 content 列表中提取所有 source_lines
    
    Args:
        section: section 字典，包含 content 列表
    
    Returns:
        List[int]: 所有 source_lines 的合并、去重、排序后的列表
    """
    all_source_lines = []
    
    # 检查顶层是否有 _source_lines
    if '_source_lines' in section and isinstance(section['_source_lines'], list):
        all_source_lines.extend(section['_source_lines'])
    
    # 从 content 列表中提取
    content_list = section.get('content', [])
    if isinstance(content_list, list):
        for item in content_list:
            if isinstance(item, dict) and 'source_lines' in item:
                item_lines = item.get('source_lines', [])
                if isinstance(item_lines, list):
                    all_source_lines.extend(item_lines)
    
    # 去重并排序
    if all_source_lines:
        return sorted(set(all_source_lines))
    else:
        return []


def match_text_in_source_range(
    text: str,
    source_file_path: Path,
    line_range: List[int],
    min_coverage: float = 0.9,
    min_line: int = 0
) -> Tuple[int, float]:
    """在给定的行号范围内匹配文本，返回最相关的单行和匹配度
    
    🔥 新策略：只返回最相关的那一行（不是列表）
    
    Args:
        text: 要匹配的文本
        source_file_path: 源文件路径
        line_range: 搜索的行号范围（1-based）
        min_coverage: 最小覆盖率阈值（此参数在单行模式下不使用）
        min_line: 最小行号限制，只搜索 >= min_line 的行（用于保证顺序递增）
    
    Returns:
        Tuple[int, float]: (最相关行的行号, 匹配度)
        如果没有找到，返回 (0, 0.0)
    """
    if not text or not line_range or not source_file_path.exists():
        return 0, 0.0
    
    # 读取指定行范围的源文件内容
    try:
        with open(source_file_path, 'r', encoding='utf-8') as f:
            all_lines = f.readlines()
        
        # 提取指定范围的行（line_range 是 1-based），并应用 min_line 限制
        range_lines = {}
        for line_num in line_range:
            if 1 <= line_num <= len(all_lines) and line_num >= min_line:
                range_lines[line_num] = all_lines[line_num - 1]
        
        if not range_lines:
            return 0, 0.0
        
        # 规范化文本用于匹配（去掉 XML/SGML 标签）
        def normalize_for_matching(s: str) -> str:
            """移除 XML/SGML 标签、多余空白，用于文本匹配"""
            import re
            # 移除 XML/SGML 标签
            s = re.sub(r'<[^>]+>', '', s)
            # 移除多余空白
            s = re.sub(r'\s+', ' ', s)
            return s.strip().lower()
        
        normalized_text = normalize_for_matching(text)
        if not normalized_text:
            return 0, 0.0
        
        # 分割成词用于相关度计算
        text_words = set(normalized_text.split())
        if not text_words:
            return 0, 0.0
        
        # 🔥 计算每行的相关度（词匹配数 / 目标词总数）
        # 分两轮：先在 > min_line 的行中找最佳，再考虑 == min_line 的行
        # 这样可以避免两个高度相似的段落匹配到同一行
        best_line_strict = 0  # > min_line 的最佳行
        best_score_strict = 0.0
        best_line_equal = 0   # == min_line 的行（允许重复）
        best_score_equal = 0.0
        
        for line_num in sorted(range_lines.keys()):
            line_text = range_lines[line_num]
            normalized_line = normalize_for_matching(line_text)
            
            if not normalized_line:
                continue
            
            line_words = set(normalized_line.split())
            if not line_words:
                continue
            
            # 计算相关度：匹配词数 / 目标词总数
            matched_words = text_words & line_words
            if matched_words:
                score = len(matched_words) / len(text_words)
                
                if line_num > min_line:
                    # 严格大于 min_line 的行
                    if score > best_score_strict:
                        best_score_strict = score
                        best_line_strict = line_num
                elif line_num == min_line and min_line > 0:
                    # 恰好等于 min_line 的行（可能重复）
                    if score > best_score_equal:
                        best_score_equal = score
                        best_line_equal = line_num
        
        # 🔥 决策：优先使用 > min_line 的行，只有当 == min_line 的得分
        # 显著高于 > min_line 的最佳得分时，才允许重复使用同一行
        REUSE_MARGIN = 0.15  # == min_line 的得分必须高出这么多才允许重复
        
        if best_line_strict > 0 and best_line_equal > 0:
            # 两者都有候选：只有 == min_line 的得分显著更高时才选它
            if best_score_equal > best_score_strict + REUSE_MARGIN:
                best_line = best_line_equal
                best_score = best_score_equal
            else:
                best_line = best_line_strict
                best_score = best_score_strict
        elif best_line_strict > 0:
            best_line = best_line_strict
            best_score = best_score_strict
        elif best_line_equal > 0:
            # 只有 == min_line 的行有匹配（没有其他候选）
            best_line = best_line_equal
            best_score = best_score_equal
        else:
            best_line = 0
            best_score = 0.0
        
        # 返回最相关的行号和匹配度
        if best_line > 0:
            return best_line, round(best_score, 4)
        else:
            return 0, 0.0
        
    except Exception as e:
        logging.getLogger('TextDistiller').warning(f"文本匹配失败: {e}")
        return 0, 0.0


def extract_procedure_text(section: Dict) -> str:
    """从 section 中提取 procedure 文本
    
    对于 stage2 数据，procedure 可能是：
    1. 字符串（stage1 格式）
    2. 字典（stage2 格式，包含 paragraph 等字段）
    
    Args:
        section: stage2 中的 section 字典
    
    Returns:
        拼接后的 procedure 字符串
    """
    procedure = section.get('procedure', '')
    
    if isinstance(procedure, str):
        return procedure
    elif isinstance(procedure, dict):
        # 提取 paragraph 字段
        paragraph = procedure.get('paragraph', '')
        if isinstance(paragraph, str):
            return paragraph
        elif isinstance(paragraph, list):
            # 如果是列表，拼接所有元素
            return ' '.join(str(item) for item in paragraph if item)
    
    return ''

def _extract_referenced_step(procedure_text: str) -> Optional[str]:
    """从 procedure 文本中提取引用的外部 Example 的 step 标识（如 'step h)'）
    
    只匹配 "Example X, step Y)" 或 "Example X step Y)" 模式中的 Y，
    忽略 "product of step Y)" 这种当前 Example 内部的引用。
    
    Returns:
        引用的 step 标识字符串（如 'h'），如果没有找到则返回 None
    """
    if not procedure_text:
        return None
    # 匹配 "example X, step Y)" 或 "example X step Y)" 模式
    match = re.search(r'example\s+\d+\s*,?\s*step\s+([a-zA-Z]|\d+)\s*\)', procedure_text, re.IGNORECASE)
    if match:
        return match.group(1).lower()
    return None

def _reorder_sections_by_step(sections: List[Dict], step_id: str) -> List[Dict]:
    """将包含指定 step 子标题的 section 排到前面
    
    Args:
        sections: stage1 匹配到的 section 列表
        step_id: 引用的 step 标识（如 'h'）
    
    Returns:
        重排序后的 section 列表
    """
    if not step_id or len(sections) <= 1:
        return sections
    
    # 构建 step 标识的匹配模式（如 "h)" 开头的子标题）
    step_pattern = re.compile(rf'^{re.escape(step_id)}\s*\)', re.IGNORECASE)
    
    priority = []
    rest = []
    for section in sections:
        found = False
        for item in section.get('content', []):
            if 'title' in item:
                title_text = ' '.join(item['title']) if isinstance(item['title'], list) else item['title']
                if step_pattern.match(title_text.strip()):
                    found = True
                    break
        if found:
            priority.append(section)
        else:
            rest.append(section)
    
    return priority + rest

def collect_enrichment_info_recursive(keyword_string: str, keyword_type: str, 
                                     stage1_data: List[Dict], stage2_data: List[Dict],
                                     result: Dict, seen_compound_ids: set, 
                                     seen_example_keywords: set, seen_iupac_names: set,
                                     depth: int = 0, max_depth: int = 10):
    """递归收集keyword的补全信息
    
    Args:
        keyword_string: 关键字字符串
        keyword_type: 关键字类型 ('title', 'id', 'iupac_name')
        stage1_data: stage1数据
        stage2_data: stage2数据
        result: 结果字典（会被修改）
        seen_compound_ids: 已处理的compound id集合
        seen_example_keywords: 已处理的example keyword集合
        seen_iupac_names: 已处理的iupac_name集合
        depth: 当前递归深度（用于防止栈溢出）
        max_depth: 最大递归深度（默认10，化学反应引用长度不会超过10）
    """
    logger = logging.getLogger('TextDistiller')
    
    # 检查递归深度，防止栈溢出
    # 注意：如果达到深度限制，直接返回，但已经收集到的内容会保留在result中
    if depth >= max_depth:
        logger.debug(f"递归深度达到上限 ({max_depth})，停止递归: {keyword_string} (type: {keyword_type})，已收集的内容将保留")
        return
    
    # 在处理之前，先检查是否已经处理过（防止重复添加和循环引用）
    if keyword_type == 'title':
        if keyword_string in seen_example_keywords:
            logger.debug(f"检测到循环引用（title类型），跳过当前分支: {keyword_string} (depth: {depth})")
            return  # 已经处理过，终止当前分支，继续处理其他分支
    elif keyword_type == 'id':
        target_id = keyword_string
        if keyword_string.lower().startswith('compound'):
            match = re.match(r'^compound\s+(.+)$', keyword_string.strip(), re.IGNORECASE)
            if match:
                target_id = match.group(1).strip()
        if target_id and target_id in seen_compound_ids:
            logger.debug(f"检测到循环引用（id类型），跳过当前分支: {keyword_string} -> {target_id} (depth: {depth})")
            return  # 已经处理过，终止当前分支，继续处理其他分支
    elif keyword_type == 'iupac_name':
        if keyword_string in seen_iupac_names:
            logger.debug(f"检测到循环引用（iupac_name类型），跳过当前分支: {keyword_string} (depth: {depth})")
            return  # 已经处理过，终止当前分支，继续处理其他分支
    
    if keyword_type == 'title':
        # title类型：先从stage1提取example（如果有），然后在stage2中找到所有title匹配的section，然后递归它们的keyword
        # 先检查stage1中是否有匹配的example（现在返回列表）
        matched_stage1_sections = match_keyword_to_stage1(keyword_string, stage1_data)
        
        # 🔥 如果 procedure 引用了特定 step，优先包含该 step 所在的 section
        if len(matched_stage1_sections) > 1:
            current_proc = result.get('current_procedure', '')
            ref_step = _extract_referenced_step(current_proc)
            if ref_step:
                matched_stage1_sections = _reorder_sections_by_step(matched_stage1_sections, ref_step)
        
        # 🔥 处理所有匹配的 stage1 sections，并限制总内容长度为 3000 tokens（title类型）
        if matched_stage1_sections and keyword_string not in seen_example_keywords:
            seen_example_keywords.add(keyword_string)
            result['example_keywords'].append(keyword_string)
            
            # 获取 token counter 实例
            token_counter = get_token_counter_instance()
            max_tokens = 3000  # title类型keyword限制3000 tokens
            accumulated_tokens = 0
            all_formatted_examples = []
            all_source_lines = []
            
            for matched_section in matched_stage1_sections:
                referential_content = concatenate_content(matched_section)
                if referential_content:
                    # 计算当前内容的 token 数
                    content_tokens = token_counter.count_tokens(referential_content)
                    
                    # 如果加上当前内容会超过限制，截断
                    if accumulated_tokens + content_tokens > max_tokens:
                        remaining_tokens = max_tokens - accumulated_tokens
                        if remaining_tokens > 100:  # 至少保留 100 tokens 才有意义
                            referential_content = truncate_text_by_tokens(referential_content, remaining_tokens, token_counter)
                            formatted_example = f"{keyword_string}:\n{referential_content}"
                            all_formatted_examples.append(formatted_example)
                            # 收集 source_lines
                            stage1_source_lines = extract_source_lines_from_section(matched_section)
                            all_source_lines.append(stage1_source_lines)
                        break  # 达到限制，停止收集
                    else:
                        formatted_example = f"{keyword_string}:\n{referential_content}"
                        all_formatted_examples.append(formatted_example)
                        accumulated_tokens += content_tokens
                        # 收集 source_lines
                        stage1_source_lines = extract_source_lines_from_section(matched_section)
                        all_source_lines.append(stage1_source_lines)
            
            # 合并所有收集的内容
            if all_formatted_examples:
                result['example_procedures'].append('\n\n'.join(all_formatted_examples))
                # 合并所有 source_lines（去重）
                merged_source_lines = []
                for lines in all_source_lines:
                    merged_source_lines.extend(lines)
                result['example_source_lines'].append(list(set(merged_source_lines)))
        
        # 然后在stage2中找到所有title匹配的section，然后递归它们的keyword
        matched_sections = match_keyword_to_stage2_by_title(keyword_string, stage2_data)
        
        # 🔥 检查是否找到匹配（stage1 和 stage2 都没找到）
        if not matched_stage1_sections and not matched_sections:
            # 从result中获取原始section信息（如果可用）
            original_section = result.get('section', {})
            section_title = original_section.get('title', 'Unknown')
            section_iupac = original_section.get('iupac_name', 'Unknown')
            logger.warning(f"⚠️ Keyword (title类型) 未找到匹配: '{keyword_string}' (section: {section_title} / {section_iupac})")
        
        for matched_section in matched_sections:
            # 关键修复：标记这个section的所有标识符，防止通过不同keyword类型重复访问
            section_id = matched_section.get('id', '').strip()
            section_title = matched_section.get('title', '').strip()
            section_iupac = matched_section.get('iupac_name', '').strip()
            
            # 同时标记所有标识符，防止循环引用
            if section_id:
                seen_compound_ids.add(section_id)
            if section_title:
                seen_example_keywords.add(section_title)
            if section_iupac:
                seen_iupac_names.add(section_iupac)
            
            # 递归查找这个section的keyword
            sub_keywords = matched_section.get('keyword', [])
            if sub_keywords and isinstance(sub_keywords, list):
                for sub_keyword_item in sub_keywords:
                    if isinstance(sub_keyword_item, list) and len(sub_keyword_item) >= 2:
                        sub_keyword_string = sub_keyword_item[0] if isinstance(sub_keyword_item[0], str) else str(sub_keyword_item[0])
                        sub_keyword_type = sub_keyword_item[1] if isinstance(sub_keyword_item[1], str) else str(sub_keyword_item[1])
                        collect_enrichment_info_recursive(
                            sub_keyword_string.strip(), sub_keyword_type.strip(),
                            stage1_data, stage2_data, result,
                            seen_compound_ids, seen_example_keywords, seen_iupac_names,
                            depth + 1, max_depth
                        )
    
    elif keyword_type == 'id':
        # id类型：在stage2中找到id匹配的section，然后递归它的keyword
        target_id = keyword_string
        if keyword_string.lower().startswith('compound'):
            match = re.match(r'^compound\s+(.+)$', keyword_string.strip(), re.IGNORECASE)
            if match:
                target_id = match.group(1).strip()
        
        # 去重
        if target_id and target_id in seen_compound_ids:
            return
        if target_id:
            seen_compound_ids.add(target_id)
        
        # 在stage2中查找匹配的id
        matched_section = None
        for s in stage2_data:
            section_id = s.get('id', '').strip()
            if section_id and section_id == target_id:
                matched_section = s
                break
        
        # 🔥 检查是否找到匹配
        if not matched_section:
            # 从result中获取原始section信息（如果可用）
            original_section = result.get('section', {})
            section_title = original_section.get('title', 'Unknown')
            section_iupac = original_section.get('iupac_name', 'Unknown')
            logger.warning(f"⚠️ Keyword (id类型) 未找到匹配: '{keyword_string}' (target_id: {target_id}) (section: {section_title} / {section_iupac})")
            return
        
        if matched_section:
            result['compound_keywords'].append(keyword_string)
            # 从 Stage2 只提取 paragraph 文本
            procedure_text = extract_procedure_text(matched_section)
            # 获取iupac_name
            iupac_name = matched_section.get('iupac_name', '').strip()
            
            # 🔥 对非title类型（id/iupac_name）限制为 1000 tokens
            token_counter = get_token_counter_instance()
            max_compound_tokens = 1000
            if procedure_text:
                procedure_tokens = token_counter.count_tokens(procedure_text)
                if procedure_tokens > max_compound_tokens:
                    procedure_text = truncate_text_by_tokens(procedure_text, max_compound_tokens, token_counter)
                    logger.debug(f"Compound procedure (id类型) 超过 {max_compound_tokens} tokens，已截断: {keyword_string}")
            
            # 🔥 提取 source_lines
            source_lines = matched_section.get('_source_lines', [])
            
            # 关键修复：标记这个section的所有标识符，防止通过不同keyword类型重复访问
            section_id = matched_section.get('id', '').strip()
            section_title = matched_section.get('title', '').strip()
            section_iupac = matched_section.get('iupac_name', '').strip()
            
            # 同时标记所有标识符，防止循环引用（注意：target_id已经在前面标记过了）
            if section_title:
                seen_example_keywords.add(section_title)
            if section_iupac:
                seen_iupac_names.add(section_iupac)
            
            # 格式: "关键字: iupac_name\nparagraph文本"（如果有iupac_name）
            # 或 "关键字\nparagraph文本"（如果没有iupac_name）
            if iupac_name:
                formatted_procedure = f"{keyword_string}: {iupac_name}\n{procedure_text}"
            else:
                formatted_procedure = f"{keyword_string}\n{procedure_text}"
            result['compound_procedures'].append(formatted_procedure)
            result['compound_source_lines'].append(source_lines)  # 🔥 同时添加 source_lines
            
            # 递归查找：如果matched_section还有keyword，继续递归
            sub_keywords = matched_section.get('keyword', [])
            if sub_keywords and isinstance(sub_keywords, list):
                for sub_keyword_item in sub_keywords:
                    if isinstance(sub_keyword_item, list) and len(sub_keyword_item) >= 2:
                        sub_keyword_string = sub_keyword_item[0] if isinstance(sub_keyword_item[0], str) else str(sub_keyword_item[0])
                        sub_keyword_type = sub_keyword_item[1] if isinstance(sub_keyword_item[1], str) else str(sub_keyword_item[1])
                        collect_enrichment_info_recursive(
                            sub_keyword_string.strip(), sub_keyword_type.strip(),
                            stage1_data, stage2_data, result,
                            seen_compound_ids, seen_example_keywords, seen_iupac_names,
                            depth + 1, max_depth
                        )
    
    elif keyword_type == 'iupac_name':
        # iupac_name类型：在stage2中找到iupac_name匹配的section，然后递归它的keyword
        # 注意：函数开头已经检查过seen_iupac_names，这里直接处理即可
        seen_iupac_names.add(keyword_string)
        
        matched_section = match_iupac_name_to_stage2(keyword_string, stage2_data)
        
        # 🔥 检查是否找到匹配
        if not matched_section:
            # 从result中获取原始section信息（如果可用）
            original_section = result.get('section', {})
            section_title = original_section.get('title', 'Unknown')
            section_iupac = original_section.get('iupac_name', 'Unknown')
            logger.warning(f"⚠️ Keyword (iupac_name类型) 未找到匹配: '{keyword_string}' (section: {section_title} / {section_iupac})")
            return
        
        if matched_section:
            result['compound_keywords'].append(keyword_string)
            # 从 Stage2 只提取 paragraph 文本
            procedure_text = extract_procedure_text(matched_section)
            
            # 🔥 对非title类型（id/iupac_name）限制为 1000 tokens
            token_counter = get_token_counter_instance()
            max_compound_tokens = 1000
            if procedure_text:
                procedure_tokens = token_counter.count_tokens(procedure_text)
                if procedure_tokens > max_compound_tokens:
                    procedure_text = truncate_text_by_tokens(procedure_text, max_compound_tokens, token_counter)
                    logger.debug(f"Compound procedure (iupac_name类型) 超过 {max_compound_tokens} tokens，已截断: {keyword_string[:50]}...")
            
            # 🔥 提取 source_lines
            source_lines = matched_section.get('_source_lines', [])
            
            # 关键修复：标记这个section的所有标识符，防止通过不同keyword类型重复访问
            section_id = matched_section.get('id', '').strip()
            section_title = matched_section.get('title', '').strip()
            section_iupac = matched_section.get('iupac_name', '').strip()
            
            # 同时标记所有标识符，防止循环引用（注意：keyword_string已经在前面标记过了）
            if section_id:
                seen_compound_ids.add(section_id)
            if section_title:
                seen_example_keywords.add(section_title)
            
            # 格式: "关键字\nparagraph文本"
            formatted_procedure = f"{keyword_string}\n{procedure_text}"
            result['compound_procedures'].append(formatted_procedure)
            result['compound_source_lines'].append(source_lines)  # 🔥 同时添加 source_lines
            
            # 递归查找：如果matched_section还有keyword，继续递归
            sub_keywords = matched_section.get('keyword', [])
            if sub_keywords and isinstance(sub_keywords, list):
                for sub_keyword_item in sub_keywords:
                    if isinstance(sub_keyword_item, list) and len(sub_keyword_item) >= 2:
                        sub_keyword_string = sub_keyword_item[0] if isinstance(sub_keyword_item[0], str) else str(sub_keyword_item[0])
                        sub_keyword_type = sub_keyword_item[1] if isinstance(sub_keyword_item[1], str) else str(sub_keyword_item[1])
                        collect_enrichment_info_recursive(
                            sub_keyword_string.strip(), sub_keyword_type.strip(),
                            stage1_data, stage2_data, result,
                            seen_compound_ids, seen_example_keywords, seen_iupac_names,
                            depth + 1, max_depth
                        )

def collect_enrichment_info(section: Dict, stage1_data: List[Dict], stage2_data: List[Dict], methods_data: List[Dict] = None) -> Dict:
    """收集单个section的补全信息（包括example、compound和method keyword）
    
    使用迭代式查找，递归收集 compound keyword 链上的所有 procedures
    支持元组格式的keyword: [keyword_string, keyword_type]
    
    Args:
        section: 待处理的section
        stage1_data: stage1的原始数据
        stage2_data: stage2的数据
        methods_data: methods数据列表（从 {filename}_methods.json 加载）
    
    Returns:
        包含补全信息的字典，格式：
        {
            'section': section,
            'example_procedures': [list of procedures],
            'example_keywords': [list of keywords],
            'compound_procedures': [list of formatted procedures with titles],
            'compound_keywords': [list of keywords],
            'method_procedures': [list of method procedures],  # 新增
            'method_keywords': [list of method keywords],      # 新增
            'current_procedure': str,
            'current_source_lines': [list of line numbers]  # 🔥 新增：当前文本的源文件行号
        }
    """
    logger = logging.getLogger('TextDistiller')
    keywords = section.get('keyword', [])
    
    result = {
        'section': section,
        'example_procedures': [],
        'example_keywords': [],
        'example_source_lines': [],  # 🔥 新增：example procedures 的源文件行号列表
        'compound_procedures': [],
        'compound_keywords': [],
        'compound_source_lines': [],  # 🔥 新增：compound procedures 的源文件行号列表
        'method_procedures': [],  # 新增：method procedures
        'method_keywords': [],    # 新增：method keywords
        'method_source_lines': [],  # 🔥 新增：method procedures 的源文件行号列表
        'current_procedure': '',
        'current_source_lines': [],  # 🔥 新增：当前文本的源文件行号
        'self_ref_keywords': set()  # 🔥 新增：标记哪些 keyword 是自引用（用于 fuse 输入标记）
    }
    
    # 🔥 始终提取 current_procedure 和 source_lines（即使没有 keyword）
    current_procedure = section.get('procedure', '')
    # 🔥 优先使用 section 顶层的 _source_lines（从 Stage 1 提取时记录）
    current_source_lines = section.get('_source_lines', [])
    
    if isinstance(current_procedure, dict):
        # 如果是字典，提取paragraph字段
        paragraph = current_procedure.get('paragraph', '')
        if isinstance(paragraph, str):
            result['current_procedure'] = paragraph
        elif isinstance(paragraph, list):
            # 如果是列表，同时收集文本和 source_lines
            text_parts = []
            paragraph_source_lines = []
            for item in paragraph:
                if isinstance(item, str):
                    text_parts.append(item)
                elif isinstance(item, dict):
                    if 'content' in item:
                        text_parts.append(item['content'])
                    # 🔥 收集 paragraph 级别的 source_lines（如果有）
                    if 'source_lines' in item and isinstance(item['source_lines'], list):
                        paragraph_source_lines.extend(item['source_lines'])
            result['current_procedure'] = ' '.join(str(item) for item in text_parts if item)
            # 如果 paragraph 有 source_lines，使用它；否则使用顶层的
            if paragraph_source_lines:
                result['current_source_lines'] = sorted(set(paragraph_source_lines))
            else:
                result['current_source_lines'] = current_source_lines
    elif isinstance(current_procedure, str):
        result['current_procedure'] = current_procedure
        result['current_source_lines'] = current_source_lines
    else:
        result['current_source_lines'] = current_source_lines
    
    # 如果没有 keyword，直接返回（但 current_procedure 和 source_lines 已经提取）
    if not keywords or not isinstance(keywords, list):
        return result
    
    # 遍历所有keyword，区分example和compound
    seen_compound_ids = set()  # 记录已处理的 compound id（去重）
    seen_example_keywords = set()  # 记录已处理的 example keyword（去重）
    seen_iupac_names = set()  # 记录已处理的 iupac_name（去重）
    
    for keyword_item in keywords:
        if not keyword_item:
            continue
        
        # 处理元组格式：[keyword_string, keyword_type]
        if isinstance(keyword_item, list) and len(keyword_item) >= 2:
            keyword_string = keyword_item[0] if isinstance(keyword_item[0], str) else str(keyword_item[0])
            keyword_type = keyword_item[1] if isinstance(keyword_item[1], str) else str(keyword_item[1])
        else:
            # 兼容旧格式：如果是字符串，当作title类型处理
            if isinstance(keyword_item, str):
                keyword_string = keyword_item
                keyword_type = 'title'
            else:
                continue
        
        keyword_string = keyword_string.strip()
        keyword_type = keyword_type.strip()
        
        if not keyword_string:
            continue
        
        # 🔥 检测自引用：keyword 匹配当前 section 的 title 前缀
        section_title = section.get('title', '')
        is_self_ref = False
        if keyword_type == 'title' and section_title:
            # 从 section_title 中提取 base title（如 "Example 8: ..." → "Example 8"）
            section_base_title = section_title.split(':')[0].strip() if ':' in section_title else section_title.strip()
            keyword_normalized = keyword_string.strip().lower()
            base_normalized = section_base_title.lower()
            if keyword_normalized == base_normalized:
                is_self_ref = True
                result['self_ref_keywords'].add(keyword_string)
                logger.debug(f"🔴 检测到自引用: keyword='{keyword_string}', section_title='{section_title}'")
        
        # 根据keyword_type进行查找
        if keyword_type == 'title':
            # title类型：先从stage1提取example（如果有），然后递归查找stage2中所有title匹配的section的keyword
            # 先检查stage1中是否有匹配的example（现在返回列表）
            matched_stage1_sections = match_keyword_to_stage1(keyword_string, stage1_data)
            
            # 🔥 如果 procedure 引用了特定 step，优先包含该 step 所在的 section
            if len(matched_stage1_sections) > 1:
                current_proc = result.get('current_procedure', '')
                ref_step = _extract_referenced_step(current_proc)
                if ref_step:
                    matched_stage1_sections = _reorder_sections_by_step(matched_stage1_sections, ref_step)
            
            # 🔥 处理所有匹配的 stage1 sections，并限制总内容长度为 3000 tokens（title类型）
            if matched_stage1_sections and keyword_string not in seen_example_keywords:
                seen_example_keywords.add(keyword_string)
                result['example_keywords'].append(keyword_string)
                
                # 获取 token counter 实例
                token_counter = get_token_counter_instance()
                max_tokens = 3000  # title类型keyword限制3000 tokens
                accumulated_tokens = 0
                all_formatted_examples = []
                all_source_lines = []
                
                # 🔥 自引用标记前缀（只在第一个 section 前添加一次）
                self_ref_prefix = ""
                if is_self_ref:
                    self_ref_prefix = "[🔴 SELF-REFERENCE — This is the CURRENT Example's own full content. Use it to resolve internal step references like \"product of step a)\", \"the piperidine b)\", etc. Find each sub-step's heading IUPAC name and replace the reference.]\n"
                
                for sec_idx, matched_section in enumerate(matched_stage1_sections):
                    referential_content = concatenate_content(matched_section)
                    if referential_content:
                        # 计算当前内容的 token 数
                        content_tokens = token_counter.count_tokens(referential_content)
                        
                        # 只在第一个 section 前添加自引用标记
                        prefix = self_ref_prefix if sec_idx == 0 else ""
                        
                        # 如果加上当前内容会超过限制，截断
                        if accumulated_tokens + content_tokens > max_tokens:
                            remaining_tokens = max_tokens - accumulated_tokens
                            if remaining_tokens > 100:  # 至少保留 100 tokens 才有意义
                                referential_content = truncate_text_by_tokens(referential_content, remaining_tokens, token_counter)
                                formatted_example = f"{prefix}{keyword_string}:\n{referential_content}"
                                all_formatted_examples.append(formatted_example)
                                # 收集 source_lines
                                stage1_source_lines = extract_source_lines_from_section(matched_section)
                                all_source_lines.append(stage1_source_lines)
                            break  # 达到限制，停止收集
                        else:
                            formatted_example = f"{prefix}{keyword_string}:\n{referential_content}"
                            all_formatted_examples.append(formatted_example)
                            accumulated_tokens += content_tokens
                            # 收集 source_lines
                            stage1_source_lines = extract_source_lines_from_section(matched_section)
                            all_source_lines.append(stage1_source_lines)
                
                # 合并所有收集的内容
                if all_formatted_examples:
                    result['example_procedures'].append('\n\n'.join(all_formatted_examples))
                    # 合并所有 source_lines（去重）
                    merged_source_lines = []
                    for lines in all_source_lines:
                        merged_source_lines.extend(lines)
                    result['example_source_lines'].append(list(set(merged_source_lines)))
            
            # 然后递归查找stage2中所有title匹配的section的keyword
            matched_sections = match_keyword_to_stage2_by_title(keyword_string, stage2_data)
            
            # 🔥 检查是否找到匹配（stage1 和 stage2 都没找到）
            if not matched_stage1_sections and not matched_sections:
                logger.warning(f"⚠️ Keyword (title类型) 未找到匹配: '{keyword_string}' (section: {section.get('title', 'Unknown')} / {section.get('iupac_name', 'Unknown')})")
            
            for matched_section in matched_sections:
                sub_keywords = matched_section.get('keyword', [])
                if sub_keywords and isinstance(sub_keywords, list):
                    for sub_keyword_item in sub_keywords:
                        if isinstance(sub_keyword_item, list) and len(sub_keyword_item) >= 2:
                            sub_keyword_string = sub_keyword_item[0] if isinstance(sub_keyword_item[0], str) else str(sub_keyword_item[0])
                            sub_keyword_type = sub_keyword_item[1] if isinstance(sub_keyword_item[1], str) else str(sub_keyword_item[1])
                            collect_enrichment_info_recursive(
                                sub_keyword_string.strip(), sub_keyword_type.strip(),
                                stage1_data, stage2_data, result,
                                seen_compound_ids, seen_example_keywords, seen_iupac_names,
                                1, 10  # 从深度1开始（因为这是第一次递归调用），最大深度10
                            )
        
        elif keyword_type == 'id':
            # id类型：直接调用递归函数
            collect_enrichment_info_recursive(
                keyword_string, keyword_type,
                stage1_data, stage2_data, result,
                seen_compound_ids, seen_example_keywords, seen_iupac_names,
                0, 10  # 初始深度为0，最大深度10（化学反应引用长度不会超过10）
            )
        
        elif keyword_type == 'iupac_name':
            # iupac_name类型：直接调用递归函数
            collect_enrichment_info_recursive(
                keyword_string, keyword_type,
                stage1_data, stage2_data, result,
                seen_compound_ids, seen_example_keywords, seen_iupac_names,
                0, 10  # 初始深度为0，最大深度10（化学反应引用长度不会超过10）
            )
        
        elif keyword_type == 'method':
            # method类型：只收集 keyword，稍后使用 LLM 智能匹配
            result['method_keywords'].append(keyword_string)
        
        elif keyword_type == 'last_compound':
            # last_compound类型：标记需要查找上一个反应的 procedure
            # 实际查找逻辑在 enrich_procedure_with_keywords_async 中处理（因为需要 sections 列表上下文）
            result['has_last_compound'] = True
    
    return result

# 全局日志文件锁，用于线程安全的文件写入
_log_file_lock = threading.Lock()

def fuse_single_section(enrichment_info: Dict, model: str, log_file_path: Path = None) -> Tuple[Dict, bool]:
    """对单个section进行procedure融合（用于并行处理）
    
    Args:
        enrichment_info: 包含补全信息的字典
        model: 使用的模型名称
        log_file_path: 日志文件路径，用于记录拼接内容
    
    Returns:
        tuple: (更新后的section, 是否成功融合的标志)
    """
    section = enrichment_info['section']
    example_procedures = enrichment_info['example_procedures']
    example_keywords = enrichment_info['example_keywords']
    compound_procedures = enrichment_info['compound_procedures']
    compound_keywords = enrichment_info['compound_keywords']
    method_procedures = enrichment_info.get('method_procedures', [])  # 新增
    method_keywords = enrichment_info.get('method_keywords', [])      # 新增
    current_procedure = enrichment_info['current_procedure']
    
    # 如果没有任何补全信息，直接返回原section
    if not example_procedures and not compound_procedures and not method_procedures:
        return section, False
    
    # 如果没有当前procedure，也无法融合
    if not current_procedure:
        return section, False
    
    # 构建参考信息，添加明确的提示文本
    referential_parts = []
    
    # 添加总标题，说明这些是参考信息
    referential_parts.append("=== REFERENTIAL INFORMATION (for reference only, not the target molecule) ===")
    
    # 添加 Example 参考信息
    if example_procedures:
        referential_parts.append("\n--- General Procedure References ---")
        for proc in example_procedures:
            # proc已经包含了关键字格式（keyword:\ncontent），直接使用
            referential_parts.append(proc)
    
    # 添加 Compound 参考信息
    if compound_procedures:
        referential_parts.append("\n--- Related Compound Procedures (referenced by keyword) ---")
        # compound_procedures 已经包含了标题和换行格式
        referential_parts.extend(compound_procedures)
    
    # 添加 Method 参考信息
    if method_procedures:
        referential_parts.append("\n--- General Methods/Procedures (referenced by keyword) ---")
        # method_procedures 已经包含了标题和换行格式
        referential_parts.extend(method_procedures)
    
    # 合并所有参考信息
    combined_referential = '\n\n'.join(referential_parts)
    
    # 写入日志文件（如果有keyword需要引用程序）
    if log_file_path:
        try:
            section_title = section.get('title', 'Unknown')
            section_id = section.get('id', '')
            section_iupac = section.get('iupac_name', '')
            
            # 构建日志内容
            log_content = []
            log_content.append("=" * 80)
            log_content.append(f"TARGET SECTION: {section_title}")
            if section_id:
                log_content.append(f"ID: {section_id}")
            if section_iupac:
                log_content.append(f"IUPAC Name: {section_iupac}")
            log_content.append("")
            log_content.append("CURRENT PROCEDURE:")
            log_content.append("-" * 80)
            log_content.append(current_procedure)
            log_content.append("")
            log_content.append("REFERENTIAL INFORMATION:")
            log_content.append("-" * 80)
            log_content.append(combined_referential)
            log_content.append("")
            log_content.append("=" * 80)
            log_content.append("")
            
            # 线程安全地写入日志文件
            with _log_file_lock:
                with open(log_file_path, 'a', encoding='utf-8') as f:
                    f.write('\n'.join(log_content))
        except Exception as e:
            logger = logging.getLogger('TextDistiller')
            logger.warning(f"写入keyword拼接日志失败: {e}")

    # 调试信息（已注释）
    # print(f"combined_referential: {combined_referential}")
    # print(f"current_procedure: {current_procedure}")
    # 使用大模型融合
    fused_procedure = asyncio.run(fuse_procedures_with_llm(
        current_procedure, 
        combined_referential, 
        model
    ))
    
    # 更新section
    if fused_procedure != current_procedure:
        # 记录target_keyword
        all_keywords = example_keywords + compound_keywords + method_keywords
        if all_keywords:
            if 'target_keyword' not in section:
                section['target_keyword'] = []
            # 去重：保持顺序的同时移除重复项
            existing_keywords = set(section['target_keyword'])
            for keyword in all_keywords:
                if keyword not in existing_keywords:
                    section['target_keyword'].append(keyword)
                    existing_keywords.add(keyword)
        
        # 更新procedure
        if isinstance(section.get('procedure'), dict):
            # 如果是字典，更新paragraph字段
            if 'paragraph' in section['procedure']:
                section['procedure']['paragraph'] = fused_procedure
        else:
            # 如果是字符串，直接更新
            section['procedure'] = fused_procedure
        
        return section, True  # 融合成功
    
    return section, False  # 融合未改变内容

async def enrich_procedure_with_keywords_async(
    sections: List[Dict], 
    stage1_data: List[Dict], 
    stage2_data: List[Dict], 
    methods_data: List[Dict],  # 新增：methods 数据
    model: str, 
    client: openai.AsyncOpenAI,
    max_concurrent: int = 30,
    log_file_path: Path = None,
    async_logger: logging.Logger = None,
    source_file_path: Path = None  # 新增：源文件路径（用于行号匹配）
) -> List[Dict]:
    """异步处理keyword匹配和procedure补全（包括example、compound和method）
    
    Args:
        sections: 待处理的section列表
        stage1_data: stage1的原始数据
        stage2_data: stage2的数据
        methods_data: methods数据列表（从 {filename}_methods.json 加载）
        model: 使用的模型名称
        client: AsyncOpenAI客户端实例
        max_concurrent: 最大并发数
        log_file_path: 日志文件路径，用于记录拼接内容
        async_logger: 异步日志记录器
        source_file_path: 源文件路径（XML/SGM/PATN），用于行号匹配
    
    Returns:
        处理后的section列表
    """
    logger = logging.getLogger('TextDistiller')
    
    # 加载 judge prompt（用于 method 匹配）
    try:
        judge_prompt = load_text('./prompts/match_general_procedures.txt')
    except Exception as e:
        logger.warning(f"无法读取 match_general_procedures.txt: {e}, method 匹配将被跳过")
        judge_prompt = None
    logger.info("开始收集keyword匹配信息...")
    
    # 如果提供了日志文件路径，初始化日志文件（清空旧内容）
    if log_file_path:
        try:
            log_file_path.parent.mkdir(parents=True, exist_ok=True)
            with open(log_file_path, 'w', encoding='utf-8') as f:
                f.write("KEYWORD REFERENCE INPUT LOG\n")
                f.write("=" * 80 + "\n")
                f.write("This log contains the concatenated content sent to LLM for molecules with keywords.\n")
                f.write("Each entry shows the target section title and the full input content.\n")
                f.write("=" * 80 + "\n\n")
        except Exception as e:
            logger.warning(f"初始化keyword拼接日志文件失败: {e}")
    
    # 第一步：收集所有需要融合的信息（包括methods）
    enrichment_infos = []
    for section in tqdm(sections, desc="收集补全信息", ncols=100):
        info = collect_enrichment_info(section, stage1_data, stage2_data, methods_data)
        enrichment_infos.append(info)
    
    # 🔥 处理 last_compound 类型：向前查找上一个不含 last_compound 的反应 procedure
    last_compound_count = 0
    for i, info in enumerate(enrichment_infos):
        if not info.get('has_last_compound'):
            continue
        
        # 向前查找上一个有 procedure 且不含 last_compound keyword 的 section
        prev_procedure = None
        prev_source_lines = []
        prev_title = ''
        prev_iupac = ''
        for j in range(i - 1, -1, -1):
            prev_info = enrichment_infos[j]
            prev_section = prev_info['section']
            prev_proc = prev_info.get('current_procedure', '')
            # 跳过同样含有 last_compound 的 section（它们也是 "Similarly prepared" 类型）
            if prev_info.get('has_last_compound'):
                continue
            if prev_proc and prev_proc.strip():
                prev_procedure = prev_proc
                prev_source_lines = prev_info.get('current_source_lines', [])
                prev_title = prev_section.get('title', '')
                prev_iupac = prev_section.get('iupac_name', '')
                break
        
        if prev_procedure:
            # 将找到的上一个反应 procedure 添加为 example_procedure 参考
            formatted_proc = f"[Previous Reaction] {prev_title}:\n{prev_procedure}"
            info['example_procedures'].append(formatted_proc)
            info['example_keywords'].append(f"__last_compound__ → {prev_title}")
            if 'example_source_lines' not in info:
                info['example_source_lines'] = []
            info['example_source_lines'].append(prev_source_lines)
            last_compound_count += 1
            logger.info(f"last_compound: Section {i} ({info['section'].get('title', '')}) → 引用上一个反应 Section ({prev_title} / {prev_iupac})")
        else:
            logger.warning(f"last_compound: Section {i} ({info['section'].get('title', '')}) → 未找到可引用的上一个反应")
    
    # 统计信息（method 将在融合时使用 LLM 智能匹配）
    example_match_count = sum(len(info['example_keywords']) for info in enrichment_infos)
    compound_match_count = sum(len(info['compound_keywords']) for info in enrichment_infos)
    compound_procedure_count = sum(len(info['compound_procedures']) for info in enrichment_infos)
    method_keyword_count = sum(len(info.get('method_keywords', [])) for info in enrichment_infos)
    total_to_fuse = sum(1 for info in enrichment_infos 
                        if (info['example_procedures'] or info['compound_procedures'] or info.get('method_keywords', [])) 
                        and info['current_procedure'])
    
    logger.info(f"收集完成: Example匹配 {example_match_count} 个 (含 last_compound {last_compound_count} 个), Compound关键词 {compound_match_count} 个 (迭代找到 {compound_procedure_count} 个相关compound), Method关键词 {method_keyword_count} 个 (将使用LLM智能匹配), 共需融合 {total_to_fuse} 个section")
    
    # 🔥 始终构建 before_fuse 数据（无论是否需要融合）
    logger.info("开始构建融合前数据（before_fuse）...")
    before_fuse_data = []
    
    for info in enrichment_infos:
        section = info['section']
        section_id = section.get('id', '')
        section_title = section.get('title', '')
        section_iupac = section.get('iupac_name', '')
        
        # 构建单个分子的 before_fuse 条目
        before_fuse_entry = {
            'id': section_id,
            'title': section_title,
            'iupac_name': section_iupac,
            'main_entry': info['current_procedure'],  # 主条目：当前分子的 procedure
            'main_entry_source_lines': info.get('current_source_lines', []),  # 🔥 主条目的源文件行号
            'ref_entry_list': [],  # 参考条目列表（不带标题）
            'ref_entry_source_lines': [],  # 🔥 参考条目的源文件行号列表
            'ref_entry_types': [],  # 🔥 参考条目的类型列表（example/compound/method）
            'ref_entry_keywords': []  # 🔥 参考条目的关键词列表
        }
        
        # 提取参考信息（去掉标题，只保留纯文本）
        # 1. Example procedures
        example_source_lines_list = info.get('example_source_lines', [])
        example_keywords = info.get('example_keywords', [])
        for idx, example_proc in enumerate(info.get('example_procedures', [])):
            # example_proc 格式: "Example 1:\ncontent"
            # 提取冒号后的内容
            if ':' in example_proc:
                content = example_proc.split(':', 1)[1].strip()
            else:
                content = example_proc.strip()
            if content:
                before_fuse_entry['ref_entry_list'].append(content)
                # 🔥 同时添加对应的 source_lines、type、keyword
                if idx < len(example_source_lines_list):
                    before_fuse_entry['ref_entry_source_lines'].append(example_source_lines_list[idx])
                else:
                    before_fuse_entry['ref_entry_source_lines'].append([])
                before_fuse_entry['ref_entry_types'].append('example')
                if idx < len(example_keywords):
                    before_fuse_entry['ref_entry_keywords'].append(example_keywords[idx])
                else:
                    before_fuse_entry['ref_entry_keywords'].append('')
        
        # 2. Compound procedures
        compound_source_lines_list = info.get('compound_source_lines', [])
        compound_keywords = info.get('compound_keywords', [])
        for idx, compound_proc in enumerate(info.get('compound_procedures', [])):
            # compound_proc 格式: "keyword: iupac_name\nparagraph" 或 "keyword\nparagraph"
            # 提取换行后的内容
            if '\n' in compound_proc:
                content = compound_proc.split('\n', 1)[1].strip()
            else:
                content = compound_proc.strip()
            if content:
                before_fuse_entry['ref_entry_list'].append(content)
                # 🔥 同时添加对应的 source_lines、type、keyword
                if idx < len(compound_source_lines_list):
                    before_fuse_entry['ref_entry_source_lines'].append(compound_source_lines_list[idx])
                else:
                    before_fuse_entry['ref_entry_source_lines'].append([])
                before_fuse_entry['ref_entry_types'].append('compound')
                if idx < len(compound_keywords):
                    before_fuse_entry['ref_entry_keywords'].append(compound_keywords[idx])
                else:
                    before_fuse_entry['ref_entry_keywords'].append('')
        
        # 3. Method procedures (将在融合时匹配，这里预留为空，稍后填充)
        # 注意：method_procedures 在融合时才匹配，所以这里先标记
        before_fuse_entry['_has_method_keywords'] = len(info.get('method_keywords', [])) > 0
        before_fuse_entry['_method_keywords'] = info.get('method_keywords', [])
        
        before_fuse_data.append(before_fuse_entry)
    
    logger.info(f"融合前数据构建完成: {len(before_fuse_data)} 个分子")
    
    # 🔥 如果不需要融合，提前保存 before_fuse 并返回
    if total_to_fuse == 0:
        logger.info("没有需要融合的section，仅保存 before_fuse 数据后返回")
        
        # 清理临时字段
        for entry in before_fuse_data:
            entry.pop('_has_method_keywords', None)
            entry.pop('_method_keywords', None)
        
        # 🔥 添加源文件行号信息（直接使用 Stage 1 预收集的行号）
        logger.info("开始为 before_fuse 数据添加源文件行号...")
        before_fuse_data = add_source_line_numbers_to_before_fuse(before_fuse_data, source_file_path)
        
        # 🔥 为所有返回的 sections 生成 source_lines 字典（从 before_fuse_data 传递）
        logger.info("为所有分子传递 source_lines 到返回结果...")
        for idx, section in enumerate(sections):
            if idx < len(before_fuse_data):
                source_lines_full = before_fuse_data[idx].get('source_lines', {})
                if source_lines_full:
                    section['source_lines'] = source_lines_full
                    logger.debug(f"Section {idx} 传递 source_lines: {source_lines_full}")
            
            # 清理临时字段
            section.pop('_source_lines', None)
            section.pop('_source_line', None)
            section.pop('_match_score', None)
        
        # 保存 before_fuse 数据到文件
        if log_file_path:
            before_fuse_file = log_file_path.parent / f"{log_file_path.stem.replace('_keyword_inputs', '_before_fuse')}.json"
        else:
            before_fuse_file = Path('./stage2_before_fuse.json')
        
        if save_json_safe(before_fuse_data, before_fuse_file):
            logger.info(f"融合前数据（含行号）已保存到: {before_fuse_file}")
        else:
            logger.warning(f"保存融合前数据失败: {before_fuse_file}")
        
        return sections  # 返回原始sections
    
    # 第二步：异步并发调用API进行融合
    logger.info("开始异步融合procedure...")
    
    # 创建异步融合函数
    @cached_substep("fusion_units")
    async def fuse_single_section_async(info, index, model=model, methods_data=methods_data,
                                        source_file_path=source_file_path):
        """异步融合单个section（包括 method 的 LLM 智能匹配）"""
        idx = index
        try:
            # 🔥 新逻辑：如果有 method_keywords，逐个匹配每个 keyword（支持多匹配）
            method_procedures_matched = []
            method_titles_matched = []  # 用于记录匹配到的 method titles
            method_iupacs_matched = []  # 🔥 用于记录匹配到的 method iupac_names
            seen_method_titles = set()  # 🔥 去重：记录已匹配的 method title，避免重复
            if info.get('method_keywords') and methods_data and judge_prompt:
                logger.debug(f"Section {idx} 有 {len(info['method_keywords'])} 个 method keywords，开始智能匹配...")
                
                # 🔥 对每个 method keyword 进行匹配（现在支持返回多个匹配）
                for method_keyword in info['method_keywords']:
                    if not method_keyword or not isinstance(method_keyword, str):
                        continue
                    
                    # 使用 LLM 根据当前 keyword 和 procedure 匹配所有相关的 methods
                    # 构建包含 keyword 提示的 procedure 文本
                    procedure_with_hint = f"[Keyword reference: {method_keyword}]\n{info['current_procedure']}"
                    
                    matched_methods = await match_method_with_llm(
                        procedure_with_hint,
                        methods_data,
                        client,
                        judge_prompt,
                        async_logger,
                        idx
                    )
                    
                    # 处理返回的多个匹配结果
                    if matched_methods:
                        # 🔥 获取 token counter，对 method 内容限制为 1000 tokens
                        method_token_counter = get_token_counter_instance()
                        max_method_tokens = 1000
                        for matched_method in matched_methods:
                            method_title = matched_method.get('title', '')
                            method_iupac = matched_method.get('iupac_name', '')
                            method_content = matched_method.get('content', '')
                            # 🔥 去重：跳过已匹配过的 method title
                            if method_title in seen_method_titles:
                                logger.debug(f"Section {idx} 跳过重复的 method: {method_title}")
                                continue
                            if method_content and method_title:
                                # 🔥 对 method 内容限制为 1000 tokens
                                method_content_tokens = method_token_counter.count_tokens(method_content)
                                if method_content_tokens > max_method_tokens:
                                    method_content = truncate_text_by_tokens(method_content, max_method_tokens, method_token_counter)
                                    logger.debug(f"Method procedure 超过 {max_method_tokens} tokens，已截断: {method_title}")
                                # 🔴 如果有 iupac_name，添加到格式化输出中
                                if method_iupac:
                                    formatted_method = f"{method_title}: {method_iupac}\n{method_content}"
                                else:
                                    formatted_method = f"{method_title}:\n{method_content}"
                                method_procedures_matched.append(formatted_method)
                                method_titles_matched.append(method_title)  # 记录匹配到的 title
                                method_iupacs_matched.append(method_iupac)  # 🔥 记录匹配到的 iupac_name
                                seen_method_titles.add(method_title)  # 🔥 标记为已匹配
                        logger.debug(f"Section {idx} keyword '{method_keyword}' 成功匹配到 {len(matched_methods)} 个 methods: {[m.get('title', '') for m in matched_methods]}")
                    else:
                        logger.debug(f"Section {idx} keyword '{method_keyword}' 未找到匹配的 method")
            
            # 🔥 更新 before_fuse_data 中的 method procedures（保留 iupac_name 用于引用替换）
            method_source_lines_list = []  # 用于存储 method 的 source_lines
            method_keywords_list = []      # 用于存储 method 的 keywords
            
            if method_procedures_matched and idx < len(before_fuse_data):
                # 先收集所有 method 的信息
                for proc_idx, method_proc in enumerate(method_procedures_matched):
                    # method_proc 格式: "Method E: 4-Chloro-6-phenyl-...\ncontent" 或 "Method E:\ncontent"
                    # 提取换行后的 content
                    if '\n' in method_proc:
                        content = method_proc.split('\n', 1)[1].strip()
                    else:
                        content = method_proc.strip()
                    if content:
                        # 🔥 如果有 iupac_name，在 content 前面加上 "[产物: iupac_name]" 标记
                        # 这样后续融合时 LLM 能知道 "The product from Method X" 应替换为什么
                        method_iupac = method_iupacs_matched[proc_idx] if proc_idx < len(method_iupacs_matched) else ''
                        if method_iupac:
                            content_with_iupac = f"[Product: {method_iupac}] {content}"
                        else:
                            content_with_iupac = content
                        before_fuse_data[idx]['ref_entry_list'].append(content_with_iupac)
                        before_fuse_data[idx]['ref_entry_types'].append('method')
                        
                        # 获取对应的 method title 作为 keyword
                        if proc_idx < len(method_titles_matched):
                            before_fuse_data[idx]['ref_entry_keywords'].append(method_titles_matched[proc_idx])
                        else:
                            before_fuse_data[idx]['ref_entry_keywords'].append('')
                        
                        # 🔥 尝试从 methods_data 中获取对应的 source_line（单个整数）
                        method_title = method_titles_matched[proc_idx] if proc_idx < len(method_titles_matched) else ''
                        method_source_line = 0  # 默认为 0
                        if method_title and methods_data:
                            for method_item in methods_data:
                                if method_item.get('title', '') == method_title:
                                    # 🔥 使用新的单行格式 source_line（整数）
                                    method_source_line = method_item.get('source_line', 0)
                                    break
                        before_fuse_data[idx]['ref_entry_source_lines'].append(method_source_line)
            
            # 对于没有需要融合的section，直接返回
            if not (info['example_procedures'] or info['compound_procedures'] or method_procedures_matched) or not info['current_procedure']:
                return info['section'], False
            
            # 构建referential_procedure（按照同步版本的格式，包括methods）
            referential_parts = []
            referential_parts.append("=== REFERENTIAL INFORMATION (for reference only, not the target molecule) ===")
            
            # 添加 Example 参考信息
            if info['example_procedures']:
                referential_parts.append("\n--- General Procedure References ---")
                for proc in info['example_procedures']:
                    referential_parts.append(proc)
            
            # 添加 Compound 参考信息
            if info['compound_procedures']:
                referential_parts.append("\n--- Related Compound Procedures (referenced by keyword) ---")
                referential_parts.extend(info['compound_procedures'])
            
            # 添加 Method 参考信息（使用 LLM 匹配的结果）
            if method_procedures_matched:
                referential_parts.append("\n--- General Methods/Procedures (referenced by keyword) ---")
                referential_parts.extend(method_procedures_matched)
            
            combined_referential = '\n\n'.join(referential_parts)
            
            # 构建完整输入（与同步版本一致）
            input_text = f"""=== TARGET MOLECULE (the main procedure to be completed) ===
reaction: {info['current_procedure']}

{combined_referential}"""
            
            # 记录拼接内容到日志文件
            if log_file_path:
                try:
                    section_title = info['section'].get('title', 'Unknown')
                    section_id = info['section'].get('id', '')
                    section_iupac = info['section'].get('iupac_name', '')
                    
                    log_content = []
                    log_content.append("=" * 80)
                    log_content.append(f"TARGET SECTION: {section_title}")
                    if section_id:
                        log_content.append(f"ID: {section_id}")
                    if section_iupac:
                        log_content.append(f"IUPAC Name: {section_iupac}")
                    log_content.append("")
                    log_content.append("CURRENT PROCEDURE:")
                    log_content.append("-" * 80)
                    log_content.append(info['current_procedure'])
                    log_content.append("")
                    log_content.append("REFERENTIAL INFORMATION:")
                    log_content.append("-" * 80)
                    log_content.append(combined_referential)
                    log_content.append("")
                    log_content.append("=" * 80)
                    log_content.append("")
                    
                    with open(log_file_path, 'a', encoding='utf-8') as f:
                        f.write('\n'.join(log_content))
                except Exception as e:
                    logger.warning(f"写入keyword拼接日志失败: {e}")
            
            # 加载fuse_referenced_procedures.txt提示词（与同步版本一致）
            fuse_prompt = load_text('./prompts/fuse_referenced_procedures.txt')
            full_prompt = fuse_prompt + '\n' + input_text
            
            # 调用API（使用完整的fuse prompt）
            response, http_status = await distill_others(model, "", full_prompt, client, source_tag="procedure_fusion_async")
            if async_logger:
                async_logger.debug(f"fusion_{idx}: {response}, http_status={http_status}")
            
            # 解析响应
            status, result_dict = parse_response_to_dict(response)
            if status == 0 and isinstance(result_dict, dict):
                completed_reaction = result_dict.get('completed_reaction', '')
                if completed_reaction and completed_reaction.strip():
                    merge_summary = result_dict.get('merge_summary', '')
                    keywords_used = result_dict.get('keywords_used', [])  # 🔥 获取实际使用的 keywords
                    logger.debug(f"Procedure融合成功: {merge_summary}")
                    logger.debug(f"实际使用的 keywords: {keywords_used}")
                    
                    # 更新section的procedure
                    new_section = info['section'].copy()
                    
                    # 🔥 记录实际使用的 keywords（而不是所有提供的 keywords）
                    if keywords_used:
                        if 'target_keyword' not in new_section:
                            new_section['target_keyword'] = []
                        # 只记录实际使用的 keywords
                        existing_keywords = set(new_section['target_keyword'])
                        for keyword in keywords_used:
                            if keyword not in existing_keywords:
                                new_section['target_keyword'].append(keyword)
                                existing_keywords.add(keyword)
                    
                    # 🔥 存储实际使用的 keywords 用于后续过滤 source_lines
                    new_section['_keywords_used'] = keywords_used
                    
                    if isinstance(new_section.get('procedure'), dict):
                        # 如果是字典，更新paragraph字段
                        if 'paragraph' in new_section['procedure']:
                            new_section['procedure']['paragraph'] = completed_reaction
                    else:
                        # 如果是字符串，直接更新
                        new_section['procedure'] = completed_reaction
                    
                    return new_section, True
            
            # 融合失败或结果为空
            logger.warning(f"异步融合未返回有效结果: section={info['section'].get('title', 'Unknown')}")
            failure('stage2', 'Procedure fusion returned an invalid response', idx)
            return info['section'], False
            
        except Exception as e:
            logger.warning(f"异步融合失败: {e}")
            failure('stage2', 'Procedure fusion failed: ' + str(e), idx)
            return info['section'], False
    
    # 创建并发控制信号量
    semaphore = asyncio.Semaphore(max_concurrent)
    
    async def fuse_with_semaphore(info: Dict, idx: int) -> Tuple[Dict, bool]:
        """带并发控制的融合函数"""
        async with semaphore:
            return await fuse_single_section_async(info, idx)
    
    tasks = [fuse_with_semaphore(info, idx) for idx, info in enumerate(enrichment_infos)]
    results_with_flags = await gather_substeps(tasks, "异步融合进度")

    # 分离结果和融合标志
    results = [item[0] for item in results_with_flags]
    fuse_flags = [item[1] for item in results_with_flags]
    
    # 统计融合成功的数量
    fuse_count = sum(1 for flag in fuse_flags if flag)
    
    logger.info(f"异步融合完成: 成功融合 {fuse_count} 个procedure")
    
    # 🔥 清理 before_fuse_data 中的临时字段并保存
    logger.info("保存融合前数据（before_fuse）...")
    for entry in before_fuse_data:
        # 移除临时标记字段
        entry.pop('_has_method_keywords', None)
        entry.pop('_method_keywords', None)
    
    # 🔥 为 before_fuse 数据添加源文件行号信息（直接使用 Stage 1 预收集的行号）
    logger.info("开始为 before_fuse 数据添加源文件行号...")
    before_fuse_data = add_source_line_numbers_to_before_fuse(before_fuse_data, source_file_path)
    
    # 🔥 将 source_lines 从 before_fuse_data 传递到融合后的 results，并清理临时字段
    logger.info("将 source_lines 传递到融合后的结果并清理临时字段...")
    for idx, result_section in enumerate(results):
        if idx < len(before_fuse_data):
            source_lines_full = before_fuse_data[idx].get('source_lines', {})
            
            # 🔥 根据实际使用的 keywords 过滤 source_lines
            keywords_used = result_section.get('_keywords_used', [])
            if keywords_used:
                # 只保留 main_entry 和实际使用的 keywords 的行号
                filtered_source_lines = {}
                if 'main_entry' in source_lines_full:
                    filtered_source_lines['main_entry'] = source_lines_full['main_entry']
                
                for keyword in keywords_used:
                    if keyword in source_lines_full:
                        filtered_source_lines[keyword] = source_lines_full[keyword]
                
                result_section['source_lines'] = filtered_source_lines
                logger.debug(f"Section {idx} 过滤后的 source_lines: {filtered_source_lines} (used keywords: {keywords_used})")
            else:
                # 如果没有使用任何 keyword（未融合），保留完整的 source_lines
                result_section['source_lines'] = source_lines_full
                logger.debug(f"Section {idx} 未融合，使用完整 source_lines: {source_lines_full}")
        
        # 🔥 清理临时字段
        result_section.pop('_source_lines', None)
        result_section.pop('_source_line', None)
        result_section.pop('_match_score', None)
        result_section.pop('_keywords_used', None)  # 🔥 清理临时字段
    
    # 保存 before_fuse 数据到文件
    if log_file_path:
        before_fuse_file = log_file_path.parent / f"{log_file_path.stem.replace('_keyword_inputs', '_before_fuse')}.json"
    else:
        before_fuse_file = Path('./stage2_before_fuse.json')
    
    if save_json_safe(before_fuse_data, before_fuse_file):
        logger.info(f"融合前数据（含行号）已保存到: {before_fuse_file}")
    else:
        logger.warning(f"保存融合前数据失败: {before_fuse_file}")
    
    return results

@cached_substep("reaction_sections")
async def process_section_reaction(section: Dict, model: str, head_prompt: str, check_prompt: str, client: openai.AsyncOpenAI = None, index: int = 0, async_logger: logging.Logger = None) -> Tuple[Optional[Dict], Optional[Dict]]:
    """处理单个section，包含重试逻辑（异步）- 两步处理：提取 + 检查
    
    Args:
        section: 待处理的section
        model: 模型名称
        head_prompt: 第一步提示词（提取）
        check_prompt: 第二步提示词（检查和修正）
        client: AsyncOpenAI客户端实例
        index: 当前块的索引（从0开始）
        async_logger: 异步日志记录器
    
    Returns:
        Tuple[Optional[Dict], Optional[Dict]]: (最终结果, 第一步结果) - 用于保存反思前后的结果
    """
    logger = logging.getLogger('TextDistiller')
    id_name = section.get('id', '')
    iupac_name = section.get('iupac_name', '')
    procedure = section.get('procedure', '')

    if not procedure or all(not line.strip() for line in procedure):
        if async_logger:
            async_logger.info(f"reaction_block_{index}: status=0 (empty, skipped)")
        return section, None  # 🔥 返回元组：(最终结果, 第一步结果)

    # 拼接内容
    text = procedure
    max_retries = 3
    retry_delays = [1, 2, 4]

    new_section = section.copy()
    new_section['procedure'] = {'paragraph': section.get('procedure', [])}
    
    # 直接添加title字段（用于后续判断单步和多步反应）
    new_section['title'] = section.get('title', '')
    
    # 保留target_keyword字段（如果存在）
    if 'target_keyword' in section:
        new_section['target_keyword'] = section['target_keyword']

    # ========== 第一步：提取反应信息 ==========
    first_step_result = None
    for retry in range(max_retries):
        response, http_status = await distill_others(model, head_prompt, text, client, source_tag="reaction_extraction_step1")
        if async_logger:
            async_logger.debug(f"reaction_block_{index}_step1_retry_{retry}: {response}, http_status={http_status}")
        status, response_dict = parse_response_to_dict(response)
        
        if status == 0:
            # 检查response_dict类型：如果是列表，取第一个元素（reaction阶段每个section对应一个分子）
            if isinstance(response_dict, list):
                if len(response_dict) > 0 and isinstance(response_dict[0], dict):
                    response_dict = response_dict[0]
                else:
                    # 列表为空或第一个元素不是字典，继续重试
                    logger.warning(f"response_dict 格式错误: {response_dict}")
                    if retry < max_retries - 1:
                        await asyncio.sleep(retry_delays[retry])
                        continue
                    else:
                        failure("stage2", "Reaction extraction returned an invalid list", section.get("id"))
                        return new_section, None
            
            # 确保response_dict是字典后保存结果
            if isinstance(response_dict, dict):
                first_step_result = response_dict
                if async_logger:
                    async_logger.info(f"reaction_block_{index}_step1_retry_{retry}: status=0 (success)")
                break
        elif status == 2:  # 无需重试的错误
            if async_logger:
                async_logger.warning(f"reaction_block_{index}_step1_retry_{retry}: status=2 (failed, no retry)")
            break
        elif retry < max_retries - 1:
            await asyncio.sleep(retry_delays[retry])
            continue
    
    # 如果第一步失败，返回原始section
    if first_step_result is None:
        if async_logger:
            async_logger.info(f"reaction_block_{index}_step1: retry limit reached, skipping step 2")
        failure("stage2", "Reaction extraction exhausted retries", section.get("id"))
        return new_section, None  # 🔥 返回元组：(最终结果, 第一步结果)
    
    # 🔥 保存第一步结果的深拷贝（用于最终保存到单独文件）
    first_step_result_copy = json.loads(json.dumps(first_step_result))
    
    # 🔥 新增：检查第一步结果是否为空，如果为空则跳过第二步
    def is_extraction_empty(result: Dict) -> bool:
        """检查提取结果是否为空（几乎没有有效信息）"""
        if not isinstance(result, dict):
            return True
        
        # 检查关键字段是否为空
        key_fields = ['input', 'reactants', 'products', 'reagents', 'catalyst']
        all_empty = True
        
        for field in key_fields:
            value = result.get(field, [])
            if isinstance(value, list) and len(value) > 0:
                all_empty = False
                break
            elif value:  # 非列表但有值
                all_empty = False
                break
        
        return all_empty
    
    if is_extraction_empty(first_step_result):
        if async_logger:
            async_logger.info(f"reaction_block_{index}_step1: extraction is empty, skipping step 2 (no need for quality check)")
        logger.info(f"分子 '{iupac_name}' (index={index}) 的反应提取结果为空，跳过第二步质量检查")
        # 直接使用第一步的空结果
        new_section['procedure'].update(first_step_result)
        return new_section, first_step_result_copy  # 🔥 返回元组：(最终结果, 第一步结果)
    
    # ========== 第二步：检查和修正 ==========
    if async_logger:
        async_logger.info(f"reaction_block_{index}_step2: starting quality check")
    
    # 构建第二步的输入：原始文本 + 第一步结果
    try:
        first_step_json = json.dumps(first_step_result, ensure_ascii=False, indent=2)
    except Exception as e:
        logger.warning(f"序列化第一步结果失败: {e}")
        # 如果序列化失败，直接使用第一步结果
        new_section['procedure'].update(first_step_result)
        return new_section, first_step_result_copy  # 🔥 返回元组：(最终结果, 第一步结果)
    
    check_input = f"""# Original Procedure Text:
{text}

# Extracted JSON (First Step):
{first_step_json}
"""
    
    # 第二步：调用检查prompt
    for retry in range(max_retries):
        check_response, http_status = await distill_others(model, check_prompt, check_input, client, source_tag="reaction_extraction_step2")
        if async_logger:
            async_logger.debug(f"reaction_block_{index}_step2_retry_{retry}: {check_response}, http_status={http_status}")
        status, checked_dict = parse_response_to_dict(check_response)
        
        if status == 0:
            # 检查response_dict类型
            if isinstance(checked_dict, list):
                if len(checked_dict) > 0 and isinstance(checked_dict[0], dict):
                    checked_dict = checked_dict[0]
                else:
                    logger.warning(f"第二步返回格式错误: {checked_dict}")
                    if retry < max_retries - 1:
                        await asyncio.sleep(retry_delays[retry])
                        continue
                    else:
                        # 第二步失败，使用第一步结果
                        logger.warning(f"reaction_block_{index}_step2: all retries failed, using step 1 result")
                        failure('stage2', 'Reaction quality check returned an invalid list', section.get('id'))
                        new_section['procedure'].update(first_step_result)
                        return new_section, first_step_result_copy  # 🔥 返回元组：(最终结果, 第一步结果)
            
            # 使用第二步的修正结果
            if isinstance(checked_dict, dict):
                for _key in ("activation_mode", "catalytic_system"):
                    if _key in checked_dict:
                        new_section[_key] = checked_dict.pop(_key)
                new_section['procedure'].update(checked_dict)
                if async_logger:
                    async_logger.info(f"reaction_block_{index}_step2_retry_{retry}: status=0 (success, corrections applied)")
                
                # 验证 stages 是否有效
                stages = new_section['procedure'].get('stages', [])
                if stages:
                    # 检查是否所有 stage 都只有 stage_id（即为空 stage）
                    empty_stages = [s for s in stages if len(s) <= 1 and 'stage_id' in s]
                    if len(empty_stages) == len(stages):
                        # 所有 stages 都是空的
                        logger.warning(f"⚠️ 分子 '{iupac_name}' 的 stages 提取不完整（所有 stage 都只有 stage_id）")
                        logger.warning(f"   Procedure 长度: {len(text)} 字符")
                    elif empty_stages:
                        # 部分 stages 是空的
                        logger.warning(f"⚠️ 分子 '{iupac_name}' 有 {len(empty_stages)}/{len(stages)} 个空 stage")
                else:
                    # stages 数组为空
                    logger.warning(f"⚠️ 分子 '{iupac_name}' 没有提取到任何 stages")
                
                return new_section, first_step_result_copy  # 🔥 返回元组：(最终结果, 第一步结果)
        elif status == 2:  # 无需重试的错误
            if async_logger:
                async_logger.warning(f"reaction_block_{index}_step2_retry_{retry}: status=2 (failed, no retry)")
            break
        elif retry < max_retries - 1:
            await asyncio.sleep(retry_delays[retry])
            continue
    
    # 第二步失败，使用第一步结果
    logger.warning(f"reaction_block_{index}_step2: all retries failed, using step 1 result")
    failure('stage2', 'Reaction quality check exhausted retries', section.get('id'))
    new_section['procedure'].update(first_step_result)
    return new_section, first_step_result_copy  # 🔥 返回元组：(最终结果, 第一步结果)

async def process_json(input_file: Path, output_dir: Path, model: str = 'deepseek-v3-0324', max_concurrent: int = 30, input_dir: Path = None, enable_fusion=True, baseline_dir=None) -> Path:
    with trace_scope():
        client = create_deepseek_client(model)
        try:
            return await _process_json_with_client(input_file, output_dir, model, max_concurrent,
                                                   input_dir, enable_fusion, baseline_dir, client)
        finally:
            await client.close()


async def _process_json_with_client(input_file: Path, output_dir: Path, model: str = 'deepseek-v3-0324', max_concurrent: int = 30, input_dir: Path = None, enable_fusion=True, baseline_dir=None, api_client=None) -> Path:
    """处理单个JSON文件（异步版本）
    
    使用场景：
    - 直接调用：使用 asyncio.run(process_json(...))
    - 已有 event loop：直接 await process_json(...)
    
    Args:
        input_file: 输入JSON文件路径
        output_dir: 输出目录路径
        model: 使用的模型名称
        max_concurrent: 最大并发数（控制同时进行的API请求数量）
        input_dir: 输入目录路径（XML文件所在目录），如果不提供则从output_dir推断
    Returns:
        输出文件路径
    """
    from .extraction_runner import start_trace
    start_trace(input_file, output_dir, model, baseline_dir)
    logger = setup_logger("TextDistiller")
    logger.info(f'开始处理文件: {input_file.name}')

    # 读取提示词
    head_prompt_paragraph = load_text('./prompts/extract_experimental_records.txt')
    head_prompt_reaction = load_text('./prompts/extract_reaction_fields.txt')
    head_prompt_reaction_check = load_text('./prompts/review_reaction_fields.txt')  # 第二步：检查和修正
    head_prompt_method = load_text('./prompts/extract_general_procedures.txt')
    keyword_prompt = load_text('./prompts/extract_procedure_references.txt')  # Keyword extraction prompt

    # 创建异步OpenAI客户端（复用整个处理流程）
    logger.info("创建异步API客户端...")
    # The public wrapper owns and closes api_client.
    logger.info("异步API客户端创建完成")
    
    # 创建并发控制信号量
    semaphore = asyncio.Semaphore(max_concurrent)

    # 读取JSON文件
    total_info = load_json_safe(input_file)
    if total_info is None:
        raise ValueError(f"无法读取或解析输入文件: {input_file}")
    
    # 🔥 查找源文件（XML/SGM/PATN）
    source_file_path = None
    possible_extensions = ['.XML', '.xml', '.SGM', '.sgm', '.txt', '.PATN', '.patn']
    
    # 如果没有传入 input_dir，从 output_dir 推断（向上两级）
    if input_dir is None:
        input_dir = output_dir.parent.parent
        logger.debug(f"input_dir 未提供，从 output_dir 推断: {input_dir}")
    
    # 在 input_dir 中查找 XML 文件
    if input_dir and input_dir.exists():
        for ext in possible_extensions:
            candidate_path = input_dir / f"{input_file.stem}{ext}"
            if candidate_path.exists():
                source_file_path = candidate_path
                logger.info(f"✓ 找到源文件: {source_file_path.name} (input_dir: {input_dir.name}/)")
                break
    
    if source_file_path is None:
        logger.warning(f"⚠️ 未找到源文件: {input_file.stem}")
        logger.warning(f"⚠️ 查找路径: {input_dir / input_file.stem}{{.XML,.xml,.SGM,.sgm,.txt,.PATN,.patn}}")
        logger.warning(f"⚠️ 由于缺少源文件，所有行号和相似度将为 0")
        logger.warning(f"⚠️ 请确保源文件存在于 input_dir: {input_dir}")

    # Model identifiers are validated by the shared client configuration.
    # 创建 stage2 目录和异步日志记录器
    stage2_dir = output_dir.parent / 'stage2'
    stage2_dir.mkdir(parents=True, exist_ok=True)
    
    # 创建两个不同阶段的日志记录器
    paragraph_log_file = stage2_dir / 'async_paragraph.log'
    reaction_log_file = stage2_dir / 'async_reaction.log'
    
    paragraph_logger = setup_async_logger(paragraph_log_file, 'AsyncParagraphProcessor')
    reaction_logger = setup_async_logger(reaction_log_file, 'AsyncReactionProcessor')
    
    logger.info(f"Paragraph 异步日志将写入: {paragraph_log_file}")
    logger.info(f"Reaction 异步日志将写入: {reaction_log_file}")
    
    # 🔥 步骤0：为每个 section 提取并保存 source_lines（从 content 列表中）
    logger.info("步骤0: 为每个 section 提取源文件行号...")
    for section in total_info:
        if not isinstance(section, dict):
            continue
        
        # 从 content 列表中提取所有 source_lines
        content_list = section.get('content', [])
        if isinstance(content_list, list):
            all_source_lines = []
            for item in content_list:
                if isinstance(item, dict) and 'source_lines' in item:
                    item_lines = item.get('source_lines', [])
                    if isinstance(item_lines, list):
                        all_source_lines.extend(item_lines)
            
            # 去重并排序
            if all_source_lines:
                section['_source_lines'] = sorted(set(all_source_lines))
                logger.debug(f"Section '{section.get('title', 'Unknown')}': 提取行号 {section['_source_lines']}")
            else:
                section['_source_lines'] = []
        else:
            section['_source_lines'] = []
    
    logger.info(f"源文件行号提取完成，共处理 {len(total_info)} 个 section")
    
    # paragraph处理
    logger.info(f"使用模型 {model} 进行内容提取处理")

    # 使用异步并发处理
    async def process_with_semaphore(section, idx):
        """带并发控制的处理函数"""
        async with semaphore:
            return await process_section_paragraph(section, model, head_prompt_paragraph, api_client, idx, paragraph_logger)
    
    tasks = [process_with_semaphore(section, idx) for idx, section in enumerate(total_info)]
    results = await gather_substeps(tasks, "Paragraph处理进度")

    # 递归函数：提取所有最小字典单元
    def extract_dicts_recursive(item):
        """递归提取字典，并且过滤掉完全空的section"""
        dicts = []
        if isinstance(item, dict):
            if not should_skip_section(item):
                dicts.append(item)
        elif isinstance(item, list):
            for sub_item in item:
                dicts.extend(extract_dicts_recursive(sub_item))
        elif item == [] or item is None:
            # 跳过空列表或None
            pass
        else:
            # 其他类型，记录日志
            logger.debug(f"跳过非字典/数组元素: {type(item)}")
        return dicts

    # 最后处理global_content，确保所有元素都是字典
    global_content = []
    for item in results:
        global_content.extend(extract_dicts_recursive(item))

    global_content = [s for s in global_content if not should_skip_section(s)]

    # 清理所有字符串字段中的特殊字符
    logger.info("开始清理所有文本字段中的特殊字符（引号标准化）...")
    global_content = [normalize_all_strings(item) for item in global_content]
    logger.info("特殊字符清理完成")

    # 创建 stage2 目录
    stage2_dir = output_dir.parent / 'stage2'
    stage2_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"处理结果: {len(global_content)} 个分子")
    
    # 🔥 只过滤 id 和 iupac_name 都为空的分子
    # 保留只有 id 或只有 iupac_name 的分子（包括 "compound b", "compound c", "product 3" 等中间产物）
    original_count = len(global_content)
    global_content = [
        section for section in global_content 
        if section.get('id', '').strip() or section.get('iupac_name', '').strip()
    ]
    filtered_count = len(global_content)
    dropped_count = original_count - filtered_count
    
    if dropped_count > 0:
        logger.info(f"已过滤掉 {dropped_count} 个 id 和 iupac_name 都为空的分子，剩余 {filtered_count} 个分子")
    else:
        logger.info(f"所有 {filtered_count} 个分子至少有 id 或 iupac_name")
    
    # ============ Keyword Extraction Stage ============
    logger.info("开始 Keyword Extraction 阶段...")
    
    # 🔥 安全措施：扫描 procedure 中包含未替换 step 引用的条目，强制设置 needs_keyword_extraction=True
    _step_ref_pattern = re.compile(r'products?\s+(?:of|from)\s+steps?\s+\w+\)', re.IGNORECASE)
    forced_count = 0
    for entry in global_content:
        proc = entry.get('procedure', '')
        if isinstance(proc, dict):
            proc = proc.get('paragraph', '')
        if isinstance(proc, str) and _step_ref_pattern.search(proc):
            if not entry.get('needs_keyword_extraction', False):
                entry['needs_keyword_extraction'] = True
                forced_count += 1
    if forced_count > 0:
        logger.info(f"🔴 强制设置 {forced_count} 个包含未替换 step 引用的条目为 needs_keyword_extraction=True")
    
    # 筛选需要 keyword extraction 的条目
    keyword_entries = []
    keyword_indices = []
    for idx, entry in enumerate(global_content):
        if enable_fusion and entry.get('needs_keyword_extraction', False):
            keyword_entries.append(entry)
            keyword_indices.append(idx)
    
    record_stage2_trace(keyword_total=len(keyword_entries))
    if keyword_entries:
        logger.info(f"找到 {len(keyword_entries)} 个需要 keyword extraction 的条目")
        
        # 创建 keyword extraction 异步日志记录器
        keyword_log_file = stage2_dir / 'async_keyword.log'
        keyword_logger = setup_async_logger(keyword_log_file, 'AsyncKeywordProcessor')
        logger.info(f"Keyword Extraction 异步日志将写入: {keyword_log_file}")
        
        # 异步处理 keyword extraction
        async def process_keyword_with_semaphore(entry, idx):
            """带并发控制的 keyword extraction 处理函数"""
            async with semaphore:
                return await process_keyword_extraction(entry, model, keyword_prompt, api_client, idx, keyword_logger)
        
        keyword_tasks = [process_keyword_with_semaphore(entry, idx) for idx, entry in enumerate(keyword_entries)]
        keyword_results = await gather_substeps(keyword_tasks, "Keyword Extraction 进度", unit="条")
        for result_idx, original_idx in enumerate(keyword_indices):
            global_content[original_idx] = keyword_results[result_idx]
        logger.info(f"Keyword Extraction 完成: 处理了 {len(keyword_results)} 个条目")
    else:
        logger.info("未找到需要 keyword extraction 的条目，跳过此阶段")
    
    # ============ 检查是否有 method 类型的 keyword ============
    # 🔥 新增：在提取 method 之前，先检查是否有任何分子包含 method 类型的 keyword
    has_method_keywords = False
    for section in global_content if enable_fusion else []:
        keywords = section.get('keyword', [])
        if keywords and isinstance(keywords, list):
            for keyword_item in keywords:
                # 检查元组格式：[keyword_string, keyword_type]
                if isinstance(keyword_item, list) and len(keyword_item) >= 2:
                    keyword_type = keyword_item[1] if isinstance(keyword_item[1], str) else str(keyword_item[1])
                    if keyword_type.strip().lower() == 'method':
                        has_method_keywords = True
                        break
        if has_method_keywords:
            break
    
    if not has_method_keywords:
        logger.info("⚠️ 未发现任何 method 类型的 keyword，跳过 General Method/Procedure 提取")
        methods_data = []
    else:
        # ============ 并行提取 Method/General Procedure 信息 ============
        logger.info("开始并行提取 General Method/Procedure 信息（发现有 method 类型的 keyword）...")
        
        # 筛选需要提取 method 的 sections
        method_sections = []
        method_indices = []
        for idx, section in enumerate(total_info):
            if should_extract_method(section):
                method_sections.append(section)
                method_indices.append(idx)
        
        record_stage2_trace(method_total=len(method_sections))
        logger.info(f"找到 {len(method_sections)} 个可能的 method/procedure 块")
        
        if method_sections:
            # 🔥 获取源文件路径（XML/SGM/PATN文件）
            # 使用传入的 input_dir 或从 output_dir 推断
            source_file_path = None
            method_input_dir = input_dir if input_dir else output_dir.parent.parent
            
            if method_input_dir and method_input_dir.exists():
                # 查找同名的 XML、SGM、PATN 或 TXT 文件
                for ext in ['.XML', '.SGM', '.PATN', '.xml', '.sgm', '.patn', '.txt', '.TXT']:
                    candidate_file = method_input_dir / f"{input_file.stem}{ext}"
                    if candidate_file.exists():
                        source_file_path = candidate_file
                        logger.info(f"✓ 找到源文件（method提取）: {source_file_path.name}")
                        break
            
            if not source_file_path:
                logger.warning(f"⚠️ 未找到源文件用于 method 提取")
                if method_input_dir:
                    logger.warning(f"⚠️ 查找路径: {method_input_dir / input_file.stem}{{.XML,.SGM,.PATN,.xml,.sgm,.patn,.txt,.TXT}}")
                logger.warning(f"⚠️ method 行号匹配将使用原始范围（可能不准确）")
            
            # 创建 method 异步日志记录器
            method_log_file = stage2_dir / 'async_method.log'
            method_logger = setup_async_logger(method_log_file, 'AsyncMethodProcessor')
            logger.info(f"Method 异步日志将写入: {method_log_file}")
            
            # 异步并发提取 method
            async def process_method_with_semaphore(section, idx):
                """带并发控制的 method 处理函数"""
                async with semaphore:
                    return await process_section_method(section, model, head_prompt_method, api_client, idx, method_logger, source_file_path)
            
            method_tasks = [process_method_with_semaphore(section, idx)
                            for idx, section in zip(method_indices, method_sections)]
            method_results = await gather_substeps(method_tasks, "Method提取进度")

            # 过滤并展平有效的 method 结果
            # method_results 中每个元素是一个列表（包含多个methods）或 None
            valid_methods = []
            for result in method_results:
                if result is not None and isinstance(result, list):
                    valid_methods.extend(result)  # 展平嵌套列表
            logger.info(f"成功提取 {len(valid_methods)} 个 general method/procedure")
            
            # 保存 method 提取结果到单独的 JSON 文件
            if valid_methods:
                methods_output_file = stage2_dir / f"{input_file.stem}_methods.json"
                if save_json_safe(valid_methods, methods_output_file):
                    logger.info(f"General methods 已保存到: {methods_output_file.name}")
                else:
                    logger.warning(f"保存 methods 文件失败: {methods_output_file}")
            
            # 将 valid_methods 保存到变量，供后续融合使用
            methods_data = valid_methods
        else:
            logger.info("未找到需要提取 method 的块，跳过 method 提取")
            methods_data = []
    
    # ============ 保存常规处理结果 ============
    # 🔥 在保存原始版本之前，对每个分子的 procedure 进行精确行号匹配
    logger.info("开始为 original.json 中的分子进行精确行号匹配...")
    
    # 获取源文件路径
    # 使用传入的 input_dir 或从 output_dir 推断
    source_file_path = None
    original_input_dir = input_dir if input_dir else output_dir.parent.parent
    if original_input_dir and original_input_dir.exists():
        for ext in ['.XML', '.SGM', '.PATN', '.xml', '.sgm', '.patn', '.txt', '.TXT']:
            candidate_file = original_input_dir / f"{input_file.stem}{ext}"
            if candidate_file.exists():
                source_file_path = candidate_file
                logger.info(f"✓ 找到源文件用于行号匹配: {source_file_path.name}")
                break
    
    if source_file_path:
        matched_count = 0
        # 🔥 按块（_source_lines 相同）维护 min_line，同一块内行号单调递增
        last_block_key = None
        current_min_line = 0
        
        for section in global_content:
            procedure = section.get('procedure', '')
            original_source_lines = section.get('_source_lines', [])
            
            # 用 _source_lines 作为块标识，块切换时重置 min_line
            block_key = tuple(original_source_lines) if original_source_lines else None
            if block_key != last_block_key:
                current_min_line = 0
                last_block_key = block_key
            
            if procedure and original_source_lines:
                # 进行精确匹配（返回单行），使用 min_line 保证行号递增
                best_line, match_score = match_text_in_source_range(
                    procedure,
                    source_file_path,
                    original_source_lines,
                    min_coverage=0.9,
                    min_line=current_min_line
                )
                
                # 更新 source_line 和 match_score
                section['_source_line'] = best_line
                section['_match_score'] = match_score
                
                if best_line > 0:
                    matched_count += 1
                    current_min_line = best_line
            else:
                # 如果没有 procedure 或 source_lines，设置为 0
                section['_source_line'] = 0
                section['_match_score'] = 0.0
        
        logger.info(f"✓ 完成行号精确匹配，共缩小了 {matched_count} 个分子的行号范围")
    else:
        logger.warning("⚠️ 未找到源文件用于 original.json 行号匹配")
        if original_input_dir:
            logger.warning(f"⚠️ 查找路径: {original_input_dir / input_file.stem}{{.XML,.SGM,.PATN,.xml,.sgm,.patn,.txt,.TXT}}")
        logger.warning("⚠️ 跳过行号精确匹配，使用原始 Stage 1 的行号范围")
        logger.warning("⚠️ 所有行号和相似度将为 0")
        # 为每个 section 设置默认值
        for section in global_content:
            section['_source_line'] = 0
            section['_match_score'] = 0.0
    
    # 🔥 为所有分子生成标准的 source_lines 字典（只为没有的分子生成，避免覆盖融合流程的结果）
    logger.info("为没有 source_lines 的分子生成默认字典...")
    for section in global_content:
        if not isinstance(section, dict):
            continue
        
        # ✅ 关键：只为没有 source_lines 的分子生成默认值，不覆盖已有的
        if 'source_lines' not in section or not isinstance(section.get('source_lines'), dict):
            # 从 _source_line 构建 source_lines 字典
            source_line = section.get('_source_line', 0)
            if source_line > 0:
                section['source_lines'] = {'main_entry': source_line}
                logger.debug(f"为分子 '{section.get('title', 'Unknown')}' 生成默认 source_lines: {section['source_lines']}")
        else:
            logger.debug(f"分子 '{section.get('title', 'Unknown')}' 已有 source_lines，保留: {section['source_lines']}")
    
    # 🔥 清理原始数据中的临时元数据字段，并保存
    logger.info("清理原始数据中的临时元数据字段...")
    global_content_cleaned = clean_source_line_metadata(global_content)
    
    original_output_file = stage2_dir / f"{input_file.stem}_original.json"
    if not save_json_safe(global_content_cleaned, original_output_file):
        logger.warning(f"保存原始版本失败: {original_output_file}")
    else:
        logger.info(f"已保存未补全信息的原始版本: {original_output_file.name}")
    
    # 加载stage1数据（用于后续融合）
    stage1_dir = output_dir.parent / 'stage1'
    stage1_files = list(stage1_dir.glob('*.json'))
    stage1_data = []
    
    if stage1_files:
        logger.info(f"找到stage1文件: {stage1_files[0].name}")
        loaded_data = load_json_safe(stage1_files[0])
        if loaded_data and isinstance(loaded_data, list):
            stage1_data = loaded_data
        else:
            logger.warning("Stage1数据加载失败或格式不正确")
    else:
        logger.warning("未找到stage1文件")
    
    # 步骤1: 先进行 keyword 匹配和 procedure 补全（在反应信息提取之前）
    # 按照其他分子的信息补全（而非general procedure）
    logger.info("步骤1: 开始异步处理 keyword 匹配和 procedure 补全...")
    
    # 创建keyword拼接日志文件路径
    keyword_log_file = stage2_dir / f"{input_file.stem}_keyword_inputs.log"
    
    record_stage2_trace(initial=global_content_cleaned)
    if enable_fusion:
        enriched_content = await enrich_procedure_with_keywords_async(
            global_content, stage1_data, global_content, methods_data, model, api_client,
            max_concurrent, keyword_log_file, paragraph_logger, source_file_path)
    else:
        import copy
        enriched_content = copy.deepcopy(global_content)
    record_stage2_trace(enriched=enriched_content)
    logger.info("Keyword 匹配和 procedure 补全完成（包括 method 融合）")
    
    if keyword_log_file.exists():
        logger.info(f"Keyword拼接内容日志已保存到: {keyword_log_file}")
    
    # 🔥 清理融合后数据中的临时元数据字段，并保存
    logger.info("清理融合后数据中的临时元数据字段...")
    enriched_content_cleaned = clean_source_line_metadata(enriched_content)
    
    enriched_output_file = stage2_dir / f"{input_file.stem}_enriched.json"
    if not save_json_safe(enriched_content_cleaned, enriched_output_file):
        logger.warning(f"保存融合后中间文件失败: {enriched_output_file}")
    else:
        logger.info(f"已保存融合后的中间文件（反应提取前）: {enriched_output_file.name}")
    
    # 步骤2: 在补全后的完整 procedure 上进行反应信息提取（异步）
    logger.info("步骤2: 开始异步反应信息提取（基于补全后的完整 procedure）")

    # 使用异步并发处理reaction
    async def process_reaction_with_semaphore(section, idx):
        """带并发控制的reaction处理函数"""
        async with semaphore:
            return await process_section_reaction(section, model, head_prompt_reaction, head_prompt_reaction_check, api_client, idx, reaction_logger)
    
    tasks = [process_reaction_with_semaphore(section, idx) for idx, section in enumerate(enriched_content)]
    task_results = await gather_substeps(tasks, "Reaction处理进度")
    results = []
    first_step_results = []
    for final_result, first_step_result in task_results:
        results.append(final_result)
        if first_step_result is not None:
            first_step_entry = final_result.copy()
            original_paragraph = final_result.get('procedure', {}).get('paragraph', '')
            first_step_result_with_paragraph = first_step_result.copy()
            first_step_result_with_paragraph['paragraph'] = original_paragraph
            first_step_entry['procedure'] = first_step_result_with_paragraph
            first_step_results.append(first_step_entry)

    # 清理最终结果中的特殊字符
    logger.info("清理最终结果中的特殊字符...")
    results = [normalize_all_strings(result) for result in results]
    logger.info("最终结果特殊字符清理完成")
    
    # 统计 stages 提取情况
    total_molecules = len(results)
    molecules_with_empty_stages = 0
    molecules_without_stages = 0
    
    for section in results:
        procedure = section.get('procedure', {})
        if isinstance(procedure, dict):
            stages = procedure.get('stages', [])
            if not stages:
                molecules_without_stages += 1
            elif all(len(s) <= 1 and 'stage_id' in s for s in stages):
                molecules_with_empty_stages += 1
    
    logger.info(f"Stages 提取统计: 总分子数 {total_molecules}, 完全提取 {total_molecules - molecules_with_empty_stages - molecules_without_stages}, 部分提取 {molecules_with_empty_stages}, 未提取 {molecules_without_stages}")
    
    # 🔥 清理并保存第一步提取结果（反思前）
    if first_step_results:
        logger.info("清理第一步提取结果中的临时元数据字段...")
        first_step_results_cleaned = clean_source_line_metadata(first_step_results)
        for _entry in first_step_results_cleaned:
            if isinstance(_entry, dict):
                lift_reaction_classification_fields_to_procedure_parent(_entry)
        
        first_step_output_file = stage2_dir / f"{input_file.stem}_before_check.json"
        if not save_json_safe(first_step_results_cleaned, first_step_output_file):
            logger.warning(f"保存第一步提取结果失败: {first_step_output_file}")
        else:
            logger.info(f"已保存第一步提取结果（反思前）: {first_step_output_file.name}")
            logger.info(f"  包含 {len(first_step_results_cleaned)} 个分子的反思前结果")
    
    # 步骤3: 替换 products 中的 "target compound" 为本分子的实际信息
    logger.info("步骤3: 开始替换 products 中的 'target compound'...")
    results = [replace_target_compound_in_products(section) for section in results]
    logger.info("Products 中的 'target compound' 替换完成")
    
    # 步骤4: 指代消解 - 将 "Example xxx" 格式的引用替换为对应的 IUPAC name
    logger.info("步骤4: 开始指代消解 (Example xxx -> IUPAC name)...")
    results = resolve_example_references(results)
    logger.info("指代消解完成")
    
    # 🔥 步骤5: 最终清理所有临时元数据字段
    logger.info("步骤5: 清理最终结果中的临时元数据字段...")
    results = clean_source_line_metadata(results)
    logger.info("最终清理完成")
    
    # 🔥 步骤6: 标准化所有section的字段顺序和必要字段
    logger.info("步骤6: 标准化字段顺序和必要字段...")
    results = [standardize_section_fields(section) for section in results]
    logger.info("字段标准化完成")

    for _section in results:
        if isinstance(_section, dict):
            lift_reaction_classification_fields_to_procedure_parent(_section)

    # 保存最终处理结果
    record_stage2_trace(final=results)
    if current_runtime() and current_runtime().failures:
        raise RuntimeError("Stage 2 has failed substeps; no complete checkpoint saved")
    final_output_file = stage2_dir / f"{input_file.stem}.json"
    if not save_json_safe(results, final_output_file):
        raise IOError(f"保存最终结果失败: {final_output_file}")
    
    logger.info("=" * 60)
    logger.info("✓ 所有处理完成！")
    logger.info("=" * 60)
    logger.info("Stage2 处理结果：")
    logger.info(f"  最终输出文件: {final_output_file.name}")
    logger.info(f"  包含 {len(results)} 个分子（已完成反应信息提取）")
    logger.info("=" * 60)

    # 输出并保存token使用统计
    logger.info("\n正在生成Token使用统计...")
    print_token_summary()
    
    # 保存token统计到文件
    token_stats_file = stage2_dir / f"{input_file.stem}_token_stats.json"
    save_token_stats(str(token_stats_file))
    logger.info(f"Token统计已保存到: {token_stats_file}")

    return final_output_file

def process_json_sync(input_file: Path, output_dir: Path, model: str = 'deepseek-v3-0324', max_concurrent: int = 30, input_dir: Path = None, enable_fusion=True, baseline_dir=None) -> Path:
    """同步包装函数，供Pipeline或其他同步环境调用
    
    注意：此函数每次调用都会创建新的 event loop 和 API 客户端
    - 适用于：Pipeline 同步调用
    - 特点：每次调用都是干净的环境，但有创建开销
    
    Args:
        input_file: 输入JSON文件路径
        output_dir: 输出目录路径
        model: 使用的模型名称
        max_concurrent: 最大并发数
        input_dir: 输入目录路径（XML文件所在目录），如果不提供则从output_dir推断
    
    Returns:
        输出文件路径
    """
    return asyncio.run(process_json(input_file, output_dir, model, max_concurrent, input_dir, enable_fusion, baseline_dir))

def main():
    """主函数入口"""
    parser = argparse.ArgumentParser(description="处理单个JSON文件（异步版本）")
    parser.add_argument('input_file', type=str, help='输入JSON文件路径')
    parser.add_argument('output_dir', type=str, help='输出目录路径')
    parser.add_argument('--model', type=str, default='deepseek-v3-0324', help='使用的模型名称')
    parser.add_argument('--max_concurrent', type=int, default=30, help='最大并发数')

    args = parser.parse_args()
    
    # 运行异步函数
    asyncio.run(process_json(Path(args.input_file), Path(args.output_dir), args.model, args.max_concurrent))

if __name__ == '__main__':
    main()
