#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
专利XML/SGM文件提取单元提取脚本

功能：从专利XML或SGM文件中提取所有包含指定关键词的提取单元内容
支持的关键词：Example, Preparation, Intermediate, Scheme, Experimental Procedures
支持的文件格式：XML (.xml, .XML) 和 SGM (.sgm, .SGM)
输入：XML/SGM文件路径
输出：包含所有提取单元的列表，格式为[{"title":"","content":""}]

SGM格式特点：
- 使用 <H LVL="..."> 作为标题标签（XML使用 <heading>）
- 使用 <PARA> 作为段落标签（XML使用 <p>）
- 文本内容包裹在 <PDAT> 和 <STEXT> 中
"""

import xml.etree.ElementTree as ET
import re
import json
import os
from pathlib import Path
from typing import List, Dict, Tuple

# 🔥 优先使用 lxml 来获取行号信息
try:
    from lxml import etree as lxml_ET
    _USE_LXML = True
    print("使用 lxml 解析器（支持行号信息）")
except ImportError:
    _USE_LXML = False
    print("警告：lxml 未安装，无法获取精确的源文件行号。请运行: pip install lxml")

# 尝试导入 token_counter（如果失败则使用估算方法）
try:
    from token_stats.token_counter import init_token_counter, get_token_counter
    _USE_TIKTOKEN = True
    # 初始化 token 计数器
    init_token_counter(verbose=False)
except ImportError:
    _USE_TIKTOKEN = False
    print("警告：无法导入 token_counter，将使用估算方法计算 token")

# Token 分割相关常量
MAX_TOTAL_TOKENS = 16384  # DeepSeek 模型的最大输入 token 数
SYSTEM_MESSAGE_TOKENS = 150  # system message 的估计 token 数
SEPARATOR_TOKENS = 10  # '\nText:\n' 的估计 token 数
SAFETY_MARGIN = 500  # 安全边界（增大以补偿可能的估算误差）
MAX_TITLE_TOKENS = 200  # 标题的合理最大 token 数（超过说明数据不合理，需要截断）
EXTRA_OVERHEAD = 200  # text_distiller.py 中的额外开销（如格式化标签、子标题等）

# 🔥 特殊标记：用于标识不同段落之间的边界（不会在正常文本中出现）
P_TAG = "<P_TAG>"


def smart_replace_ptag(text, ptag_marker=P_TAG):
    """
    智能替换 P_TAG 标记，确保替换后前后正好是 ". "（一个点一个空格）
    
    处理逻辑：
    1. 查找所有 P_TAG 标记（前后可能有空格）
    2. 检查标记前的文本是否以句点结尾
    3. 如果有句点（可能多个），保留一个句点+一个空格
    4. 如果没有句点，添加一个句点+一个空格
    
    Args:
        text: 要处理的文本
        ptag_marker: P_TAG 标记字符串
        
    Returns:
        str: 处理后的文本
    """
    if ptag_marker not in text:
        return text
    
    # 🔥 使用正则表达式查找所有的 P_TAG（前后可能有空格）
    pattern = r'\s*' + re.escape(ptag_marker) + r'\s*'
    
    parts = re.split(pattern, text)
    if len(parts) == 1:
        return text
    
    result = parts[0]
    for i in range(1, len(parts)):
        if not parts[i]:  # 跳过空字符串
            continue
            
        # 处理前一部分的结尾
        prev_end = result.rstrip()
        curr_start = parts[i].lstrip()
        
        # 检查前一部分是否以句点结尾
        if prev_end.endswith('.'):
            # 已经有句点，可能有多个（如 ".."），只保留一个
            prev_end = prev_end.rstrip('.') + '.'
            result = prev_end + ' ' + curr_start
        else:
            # 没有句点，添加句点和空格
            result = prev_end + '. ' + curr_start
    
    return result


def parse_unicode_reference(ref):
    """解析 Unicode 引用，支持多个引用连接"""
    if ref.startswith('%'):
        return None
    
    refs = []
    # 匹配所有十六进制格式 &#xXXXX;
    for hex_match in re.finditer(r'&#x([0-9A-Fa-f]+);', ref):
        try:
            code_point = int(hex_match.group(1), 16)
            chr(code_point)  # 验证有效性
            refs.append(f"&#x{hex_match.group(1).upper()};")
        except (ValueError, OverflowError):
            continue
    
    # 匹配所有十进制格式 &#XXXX;
    for dec_match in re.finditer(r'&#(\d+);', ref):
        try:
            code_point = int(dec_match.group(1))
            chr(code_point)  # 验证有效性
            hex_code = hex(code_point)[2:].upper()
            refs.append(f"&#x{hex_code};")
        except (ValueError, OverflowError):
            continue
    
    # 如果没有找到引用，检查是否是单个字符
    if not refs and len(ref) == 1 and not ref.startswith('&'):
        try:
            code_point = ord(ref)
            hex_code = hex(code_point)[2:].upper()
            refs.append(f"&#x{hex_code};")
        except:
            pass
    
    return ''.join(refs) if refs else None


def load_entities_from_files(entities_dir='entities'):
    """直接从 .ent 文件读取并构建实体映射"""
    all_entities = {}
    entities_path = Path(entities_dir)
    
    if not entities_path.exists():
        return all_entities
    
    for ent_file in sorted(entities_path.glob('*.ent')):
        try:
            with open(ent_file, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
            
            # 匹配 <!ENTITY entityname "value" > 格式
            pattern = r'<!ENTITY\s+(\w+)\s+["\']([^"\']+)["\']\s*>'
            
            for match in re.finditer(pattern, content):
                entity_name = match.group(1)
                entity_value = match.group(2)
                
                # 解析 Unicode 引用（支持多个引用）
                unicode_ref = parse_unicode_reference(entity_value)
                
                if unicode_ref:
                    all_entities[f'&{entity_name};'] = unicode_ref
        except:
            pass
    
    return all_entities


ENTITIES_MAP = load_entities_from_files('entities')


def detect_file_format(file_path):
    """
    检测文件格式（XML或SGM）
    
    Args:
        file_path: 文件路径
        
    Returns:
        str: 'xml' 或 'sgm'
    """
    file_ext = Path(file_path).suffix.lower()
    if file_ext in ['.sgm', '.sgml']:
        return 'sgm'
    return 'xml'

def replace_missing_ents(doc):
    """
    Substitute out some undefined entities that appear in the XML
    """

    doc = doc.replace("&IndentingNewLine;", "&#xF3A3;")
    doc = doc.replace("&LeftBracketingBar;", "&#xF603;")
    doc = doc.replace("&RightBracketingBar;", "&#xF604;")
    doc = doc.replace("&LeftDoubleBracketingBar;", "&#xF605;")
    doc = doc.replace("&RightDoubleBracketingBar;", "&#xF606;")

    doc = doc.replace("&LeftSkeleton;", "&#xF761;")
    doc = doc.replace("&RightSkeleton;", "&#xF762;")

    doc = doc.replace("&hearts;", "&#x2665;")
    return doc

def preprocess_sgm_content(content):
    """
    预处理SGM文件内容，使其符合XML格式
    
    SGM文件（SGML格式）与XML有一些差异：
    1. DOCTYPE声明和ENTITY定义需要移除
    2. 空标签（如 <CITED-BY-EXAMINER>）需要转换为自闭合形式
    3. HTML实体需要转换为 &#xXXXX; 格式的 Unicode 引用
    
    Args:
        content: 原始文件内容
        
    Returns:
        str: 处理后的内容
    """
    # 移除DOCTYPE声明（从 <!DOCTYPE 到对应的 ]>）
    # 处理多行DOCTYPE
    content = re.sub(r'<!DOCTYPE[^>]*\[[\s\S]*?\]>', '', content, flags=re.DOTALL)
    # 处理单行DOCTYPE（没有内部实体定义的情况）
    content = re.sub(r'<!DOCTYPE[^>]*>', '', content)
    
    # 移除任何剩余的独立ENTITY声明
    content = re.sub(r'<!ENTITY[^>]*>', '', content)
    
    # 移除或修复跨标签的插入/删除标记（INS-S, INS-E, DEL-S, DEL-E）
    # 这些标记在 SGM 中可以跨越多个标签，但在 XML 中不合法
    # 策略：移除开始和结束标签，保留内容
    content = re.sub(r'<INS-S[^>]*>', '', content)  # 移除插入开始标签
    content = re.sub(r'<INS-E[^>]*>', '', content)  # 移除插入结束标签
    content = re.sub(r'<DEL-S[^>]*>', '', content)  # 移除删除开始标签
    content = re.sub(r'<DEL-E[^>]*>', '', content)  # 移除删除结束标签
    
    content = replace_missing_ents(content)
    # 使用从 entities 目录直接读取的实体映射表
    # ENTITIES_MAP 包含所有 .ent 文件中定义的实体
    # 实体映射格式为 {"&entityname;": "&#xXXXX;"}，替换为 Unicode 引用格式
    for entity, unicode_ref in ENTITIES_MAP.items():
        content = content.replace(entity, unicode_ref)
    
    # 处理未知的实体：将 &xxx; 转换为空字符串（或保留原样让解析器报错）
    # 这里选择移除未知实体
    content = re.sub(r'&[a-zA-Z][a-zA-Z0-9]*;', '', content)
    
    # 已知的空标签列表（SGML允许不闭合，但XML要求自闭合）
    # 这些标签在SGM中通常是空标签，没有内容，且后面紧跟换行和闭合标签
    empty_tags = [
        # 引用相关
        'CITED-BY-EXAMINER', 'CITED-BY-OTHER', 'CITED-BY-APPLICANT',
        # 专利元数据相关
        'B473US',
        # 化学结构/图像相关（这些标签引用外部文件）
        'CHEMCDX', 'CHEMMOL', 'CDX', 'EMI', 'IMG',
        # 表格相关（CALS表格格式中的空标签）
        'COLSPEC',
    ]
    
    # 将已知的空标签转换为自闭合形式
    # 处理带属性和不带属性的两种情况
    for tag in empty_tags:
        # 处理带属性的标签：<TAGNAME attr="value">
        # 注意：排除已经是自闭合的标签（以/>结尾）
        # 匹配 <TAGNAME 空格 属性内容 > 换行
        pattern = f'<{tag}\\s+([^>]+[^/])>\\s*\\n'
        content = re.sub(pattern, f'<{tag} \\1/>\\n', content)
        
        # 处理不带属性的标签：<TAGNAME>\n
        pattern = f'<{tag}>\\s*\\n'
        content = re.sub(pattern, f'<{tag}/>\\n', content)
        
        # 处理行内的情况（紧跟闭合标签）
        pattern = f'<{tag}\\s+([^>]+[^/])>(?=</)'
        content = re.sub(pattern, f'<{tag} \\1/>', content)
        pattern = f'<{tag}>(?=</)'
        content = re.sub(pattern, f'<{tag}/>', content)
    
    # 通用处理：检测并修复所有空标签
    # 匹配 <TAGNAME>\n</OTHERTAG> 模式，其中 TAGNAME != OTHERTAG
    # 这表明 TAGNAME 是空标签
    def fix_empty_tags_in_content(content):
        """迭代修复空标签直到没有更多需要修复的"""
        max_iterations = 100  # 增加迭代次数
        for _ in range(max_iterations):
            # 匹配 <TAGNAME>\n</OTHERTAG> 模式
            # 其中后面紧跟的是 </OTHERTAG>（不是 </TAGNAME>）
            # 使用负向前瞻确保 TAGNAME != OTHERTAG
            pattern = r'<([A-Z][A-Z0-9-]*)>\s*\n\s*</(?!\1>)([A-Z][A-Z0-9-]*)>'
            
            match = re.search(pattern, content)
            if not match:
                break
            
            tag = match.group(1)
            # 只替换这一个匹配的空标签
            # 使用更精确的模式，只替换紧跟闭合标签的情况
            specific_pattern = f'<{tag}>(\\s*\\n\\s*</)'
            content = re.sub(specific_pattern, f'<{tag}/>\\1', content, count=1)
        
        return content
    
    content = fix_empty_tags_in_content(content)
    
    return content.strip()

def merge_adjacent_content(content_list):
    """
    合并相邻的content元素，减少列表中的元素数量
    同时合并 source_lines 列表
    
    🔥 新格式：content 字段为 List[str]，source_lines 为平行的 List[int]
    合并时直接 extend 列表，不再使用 P_TAG 分隔符
    
    Args:
        content_list: 原始内容列表，每个元素是{"title": [...]} 或 {"content": [...]} 或 {"num": "..."}
                     可能包含 "source_lines": [...]
        
    Returns:
        list: 合并后的内容列表
    """
    if not content_list:
        return content_list
    
    merged_list = []
    current_content_lines = []   # 🔥 累积的文本行列表
    current_source_lines = []    # 🔥 累积的源文件行号列表
    
    def _flush_content():
        """将累积的 content 保存到 merged_list"""
        nonlocal current_content_lines, current_source_lines
        if current_content_lines:
            merged_item = {"content": current_content_lines}
            if current_source_lines:
                merged_item["source_lines"] = current_source_lines
            merged_list.append(merged_item)
            current_content_lines = []
            current_source_lines = []
    
    for item in content_list:
        if 'title' in item:
            # 如果遇到title，先保存之前累积的content（如果有的话）
            _flush_content()
            # 添加title
            merged_list.append(item)
        elif 'content' in item:
            # 如果是content，累积到列表中
            val = item['content']
            if isinstance(val, list):
                current_content_lines.extend(val)
            elif isinstance(val, str):
                # 兼容旧格式
                current_content_lines.append(val)
            # 🔥 累积 source_lines
            if 'source_lines' in item:
                current_source_lines.extend(item['source_lines'])
        else:
            # 如果item既没有title也没有content（比如只有num字段的chemistry标签）
            # 先保存之前累积的content（如果有的话），然后直接添加这个item
            _flush_content()
            merged_list.append(item)
    
    # 处理最后剩余的content
    _flush_content()
    
    return merged_list


def count_tokens(text: str) -> int:
    """
    计算文本的 token 数量
    优先使用 tiktoken（精确），否则使用估算方法
    
    Args:
        text: 待计算的文本
        
    Returns:
        int: token 数量
    """
    if not text:
        return 0
    
    # 优先使用 tiktoken 精确计算
    if _USE_TIKTOKEN:
        try:
            token_counter = get_token_counter()
            return token_counter.count_tokens(text)
        except Exception:
            pass
    
    # 回退到估算方法（针对化学文本优化，更保守）
    chinese_chars = len(re.findall(r'[\u4e00-\u9fff]', text))
    english_words = len(re.findall(r'[a-zA-Z]+', text))
    numbers = len(re.findall(r'\d+', text))
    special_chars = len(re.findall(r'[^\w\s\u4e00-\u9fff]', text))
    total_chars = len(text)
    
    estimated = int(chinese_chars * 1.5 + english_words * 2.5 + numbers * 1 + special_chars * 1)
    char_based_estimate = total_chars // 3
    final_estimate = max(estimated, char_based_estimate)
    
    return max(1, final_estimate)


def estimate_tokens(text: str) -> int:
    """估算文本的 token 数量（count_tokens 的别名，保持兼容性）"""
    return count_tokens(text)


def truncate_long_title(title: str, max_tokens: int = MAX_TITLE_TOKENS) -> str:
    """
    截断过长的标题，确保不超过指定的 token 数
    
    Args:
        title: 原始标题
        max_tokens: 最大允许的 token 数
        
    Returns:
        str: 截断后的标题
    """
    if not title:
        return title
    
    title_tokens = count_tokens(title)
    
    if title_tokens <= max_tokens:
        return title
    
    print(f"  [Truncate Title] 标题过长 ({title_tokens} tokens > {max_tokens})，开始截断...")
    print(f"    原标题: {title[:80]}...")
    
    ellipsis = "..."
    ellipsis_tokens = count_tokens(ellipsis)
    target_tokens = max_tokens - ellipsis_tokens
    
    if target_tokens <= 0:
        print(f"  [Truncate Title] 警告: max_tokens 过小，无法容纳标题")
        return ellipsis
    
    # 使用二分查找找到合适的截断点
    left, right = 0, len(title)
    best_length = 0
    
    while left <= right:
        mid = (left + right) // 2
        truncated = title[:mid]
        truncated_tokens = count_tokens(truncated)
        
        if truncated_tokens <= target_tokens:
            best_length = mid
            left = mid + 1
        else:
            right = mid - 1
    
    truncated_title = title[:best_length]
    
    # 尝试在单词边界处截断
    for i in range(len(truncated_title) - 1, max(0, len(truncated_title) - 20), -1):
        if truncated_title[i] in ' \t\n-,;:':
            truncated_title = truncated_title[:i]
            break
    
    truncated_title = truncated_title.rstrip() + ellipsis
    final_tokens = count_tokens(truncated_title)
    print(f"    截断后: {truncated_title[:80]}... ({final_tokens} tokens)")
    
    return truncated_title


def count_words(text: str) -> int:
    """计算文本中的单词数量（按空格分隔）"""
    if not text or not text.strip():
        return 0
    return len(text.strip().split())


def has_required_keywords(text: str) -> bool:
    """检查文本是否包含必需的关键词（example、preparation 或 intermediate）"""
    if not text:
        return False
    text_lower = text.lower()
    keywords = ['example', 'preparation', 'intermediate']
    return any(keyword in text_lower for keyword in keywords)


def has_general_or_method(text: str) -> bool:
    """检查文本是否包含 General 或 Method（区分大小写）"""
    if not text:
        return False
    return bool(re.search(r'\b(General|Method)\b', text))


def has_synthesis_of(text: str) -> bool:
    """检查文本是否包含 'Synthesis of'（不区分大小写）"""
    if not text:
        return False
    return bool(re.search(r'\bSynthesis\s+of\b', text, re.IGNORECASE))


def is_keyword_at_start(text: str) -> bool:
    """
    检查关键词（example、preparation、intermediate、synthesis）是否是标题的第1个或第2个词
    
    Args:
        text: 标题文本
        
    Returns:
        bool: 如果关键词是第1个或第2个词，返回True
    """
    if not text:
        return False
    
    words = text.strip().split()
    if len(words) == 0:
        return False
    
    # 检查前两个词（不区分大小写）
    keywords = ['example', 'preparation', 'intermediate', 'synthesis']
    for i in range(min(2, len(words))):
        word_lower = words[i].lower().rstrip(':')  # 移除可能的冒号
        if word_lower in keywords:
            return True
    
    return False


def is_iupac_name(text: str) -> bool:
    """判断文本是否可能是 IUPAC 化学名称"""
    if not text or not text.strip():
        return False
    
    chemical_prefixes = [
        r'\bmethyl\b', r'\bethyl\b', r'\bpropyl\b', r'\bbutyl\b', r'\bpentyl\b', r'\bhexyl\b',
        r'\bphenyl\b', r'\bbenzyl\b', r'\bhydroxy\b', r'\bamino\b', r'\bnitro\b', 
        r'\bchloro\b', r'\bfluoro\b', r'\bbromo\b', r'\biodo\b', r'\bcyano\b',
        r'\bcarboxy\b', r'\bsulfonyl\b', r'\bpyridyl\b', r'\bpyrimidinyl\b',
        r'\btert-\b', r'\bsec-\b', r'\bcis-\b', r'\btrans-\b', r'\biso-\b'
    ]
    
    chemical_suffixes = [
        r'ane\b', r'ene\b', r'yne\b', r'oate\b', r'amide\b', r'amine\b',
        r'benzene\b', r'pyridine\b', r'pyrimidine\b', r'oxazole\b', r'thiazole\b',
        r'one\b', r'ol\b', r'al\b', r'oic\b', r'yl\b'
    ]
    
    prefix_count = sum(1 for pattern in chemical_prefixes if re.search(pattern, text, re.IGNORECASE))
    suffix_count = sum(1 for pattern in chemical_suffixes if re.search(pattern, text, re.IGNORECASE))
    has_position_numbers = bool(re.search(r'\d+[-,\[\(]', text))
    has_brackets = '[' in text or '(' in text
    
    chemical_feature_count = prefix_count + suffix_count
    conditions_met = 0
    
    if chemical_feature_count >= 2:
        conditions_met += 1
    if has_position_numbers:
        conditions_met += 1
    if has_brackets:
        conditions_met += 1
    
    return conditions_met >= 2


def filter_sections_by_title(sections: List[Dict]) -> List[Dict]:
    """
    过滤最外层的 sections：
    1. title 必须包含 example、preparation 或 intermediate（基础规则）
    2. 或者包含 General 或 Method（区分大小写），长度 <= 20 词
    3. 或者包含 'Synthesis of'（不区分大小写），长度 <= 10 词
    4. 或者是 IUPAC 名称，长度 <= 5 词
    5. 基础规则的标题长度 <= 10 词
    """
    filtered_sections = []
    removed_count = 0
    
    for section in sections:
        title = section.get('title', '')
        word_count = count_words(title)
        
        # 规则1：包含基础关键词（example、preparation、intermediate）或synthesis
        has_keywords = has_required_keywords(title) or has_synthesis_of(title)
        if has_keywords:
            # 🔥 如果关键词是第1个或第2个词，放宽词数限制到30（因为可能包含长化学名称）
            # 否则，使用10个词的限制
            if is_keyword_at_start(title):
                max_words = 30
            else:
                max_words = 10
            
            if word_count <= max_words:
                filtered_sections.append(section)
            else:
                print(f"  [Filter] 删除 section（包含关键词但标题过长 {word_count} 词 > {max_words}）: {title[:60]}...")
                removed_count += 1
            continue
        
        # 规则2：包含 General 或 Method
        if has_general_or_method(title):
            if word_count <= 20:
                filtered_sections.append(section)
                print(f"  [Filter] 保留 section（包含 General/Method，{word_count} 词）: {title[:60]}...")
            else:
                print(f"  [Filter] 删除 section（包含 General/Method 但过长 {word_count} 词 > 20）: {title[:60]}...")
                removed_count += 1
            continue
        
        # 规则3：包含 'Synthesis of'
        if has_synthesis_of(title):
            if word_count <= 10:
                filtered_sections.append(section)
                print(f"  [Filter] 保留 section（包含 Synthesis of，{word_count} 词）: {title[:60]}...")
            else:
                print(f"  [Filter] 删除 section（包含 Synthesis of 但过长 {word_count} 词 > 10）: {title[:60]}...")
                removed_count += 1
            continue
        
        # 规则4：IUPAC 名称
        if is_iupac_name(title):
            if word_count <= 5:
                filtered_sections.append(section)
                print(f"  [Filter] 保留 section（IUPAC 名称，{word_count} 词）: {title[:60]}...")
            else:
                print(f"  [Filter] 删除 section（IUPAC 名称但过长 {word_count} 词 > 5）: {title[:60]}...")
                removed_count += 1
            continue
        
        # 不符合任何规则，删除
        print(f"  [Filter] 删除 section（不符合任何规则）: {title[:60]}...")
        removed_count += 1
    
    if removed_count > 0:
        print(f"[Filter] 共删除 {removed_count} 个不符合条件的 section")
    
    return filtered_sections


def filter_content_by_subtitle(section: Dict) -> Dict:
    """
    过滤 content 列表中的子标题：
    如果子标题超过 20 个单词，删除该 title 及其后面的 content（直到出现下一个 title）
    """
    content_list = section.get('content', [])
    if not content_list:
        return section
    
    filtered_content = []
    skip_until_next_title = False
    removed_count = 0
    
    for i, item in enumerate(content_list):
        if 'title' in item and 'content' not in item:
            title_text = item['title']
            word_count = count_words(title_text)
            
            if word_count > 20:
                print(f"    [Filter] 删除子标题（{word_count} 词 > 20）: {title_text[:60]}...")
                skip_until_next_title = True
                removed_count += 1
                continue
            else:
                skip_until_next_title = False
                filtered_content.append(item)
        else:
            if not skip_until_next_title:
                filtered_content.append(item)
    
    if removed_count > 0:
        print(f"  [Filter] Section '{section.get('title', '')[:40]}...' 删除了 {removed_count} 个过长子标题及其内容")
    
    section['content'] = filtered_content
    return section


def filter_sections_by_content_length(sections: List[Dict]) -> List[Dict]:
    """
    过滤没有实际内容或内容过短的 sections：
    1. 如果 content_list 中没有任何 'content' 字段，删除该 section
    2. 如果所有 content 内容的总字符串长度 < 50，删除该 section
    """
    filtered_sections = []
    removed_count = 0
    
    for section in sections:
        title = section.get('title', '')
        content_list = section.get('content', [])
        
        if not content_list:
            print(f"  [Filter] 删除 section（content_list 为空）: {title[:60]}...")
            removed_count += 1
            continue
        
        all_content_texts = []
        for item in content_list:
            if isinstance(item, dict) and 'content' in item:
                content_text = item['content']
                if isinstance(content_text, str):
                    all_content_texts.append(content_text)
        
        if not all_content_texts:
            print(f"  [Filter] 删除 section（无 content 数据）: {title[:60]}...")
            removed_count += 1
            continue
        
        total_length = sum(len(text) for text in all_content_texts)
        
        if total_length < 50:
            print(f"  [Filter] 删除 section（content 总长度 {total_length} < 50）: {title[:60]}...")
            removed_count += 1
            continue
        
        filtered_sections.append(section)
    
    if removed_count > 0:
        print(f"[Filter] 共删除 {removed_count} 个内容为空或过短的 section")
    
    return filtered_sections


def extract_text_from_element(element, skip_tags=None, file_format='xml'):
    """
    提取XML/SGM元素中的文本内容，跳过指定的子标签
    
    Args:
        element: XML元素
        skip_tags: 需要跳过的标签列表（这些标签的内容不会被提取）
        file_format: 文件格式 ('xml' 或 'sgm')
        
    Returns:
        str: 提取的文本内容
    """
    if skip_tags is None:
        # XML格式的跳过标签
        skip_tags = {'chemistry', 'table', 'tables', 'ul', 'ol', 'img'}
        # SGM格式额外的跳过标签
        if file_format == 'sgm':
            skip_tags.update({'CWU', 'CHEMCDX', 'CDX', 'TBL', 'TABLE', 'DNUM', 'EMI', 'F'})
    
    text_parts = []
    
    # 获取元素自身的文本
    if element.text:
        text_parts.append(element.text)
    
    # 递归获取子元素的文本，但跳过特定标签
    for child in element:
        # 如果子元素是需要跳过的标签，则不提取其内容
        if child.tag in skip_tags:
            # 但仍然要获取这个元素后面的tail文本
            if child.tail:
                text_parts.append(child.tail)
            continue
        
        # 递归提取子元素的文本
        child_text = extract_text_from_element(child, skip_tags, file_format)
        if child_text:
            text_parts.append(child_text)
        
        # 获取子元素的尾部文本
        if child.tail:
            text_parts.append(child.tail)
    
    # 直接拼接所有文本，不添加空格
    # 然后清理多余的空白字符
    full_text = ''.join(text_parts)
    # 将连续的空白字符（包括换行、制表符等）替换为单个空格
    full_text = re.sub(r'\s+', ' ', full_text)
    return full_text.strip()


def _collect_text_fragments_with_lines_sgm(element, skip_tags, fragments):
    """
    递归收集元素中的 (text_fragment, start_line) 对（SGM 版本）。
    """
    start_line = getattr(element, 'sourceline', None)
    
    if element.text:
        fragments.append((element.text, start_line))
    
    for child in element:
        if child.tag in skip_tags:
            if child.tail:
                tail_line = getattr(child, 'sourceline', None)
                fragments.append((child.tail, tail_line))
            continue
        
        _collect_text_fragments_with_lines_sgm(child, skip_tags, fragments)
        
        if child.tail:
            tail_line = getattr(child, 'sourceline', None)
            fragments.append((child.tail, tail_line))


def extract_text_lines_from_element(element, skip_tags=None, file_format='xml'):
    """
    按 XML/SGM 文件的物理行提取元素中的文本内容。
    
    Args:
        element: XML/SGM 元素
        skip_tags: 需要跳过的标签集合
        file_format: 文件格式 ('xml' 或 'sgm')
        
    Returns:
        Tuple[List[str], List[int]]: (文本行列表, 对应的源文件行号列表)
    """
    if skip_tags is None:
        skip_tags = {'chemistry', 'table', 'tables', 'ul', 'ol', 'img'}
        if file_format == 'sgm':
            skip_tags.update({'CWU', 'CHEMCDX', 'CDX', 'TBL', 'TABLE', 'DNUM', 'EMI', 'F'})
    
    fragments = []
    _collect_text_fragments_with_lines_sgm(element, skip_tags, fragments)
    
    from collections import defaultdict
    line_texts = defaultdict(list)
    
    for text, start_line in fragments:
        if not text or start_line is None:
            if text and text.strip():
                line_texts[-1].append(text.strip())
            continue
        
        parts = text.split('\n')
        for i, part in enumerate(parts):
            current_line = start_line + i
            cleaned = part.strip()
            if cleaned:
                line_texts[current_line].append(cleaned)
    
    result_texts = []
    result_lines = []
    for line_no in sorted(line_texts.keys()):
        if line_no == -1:
            continue
        combined = ' '.join(line_texts[line_no])
        combined = re.sub(r'\s+', ' ', combined).strip()
        if combined:
            result_texts.append(combined)
            result_lines.append(line_no)
    
    return result_texts, result_lines


def is_extraction_heading(heading_text):
    """
    判断heading文本是否包含提取单元的关键词
    
    关键词列表（OR关系，满足任意一个即可）：
    - example（单数，显式排除examples复数）
    - intermediate
    - preparation
    
    约束条件：
    1. 必须是完整单词（word boundary）
    2. 不区分大小写
    3. 无单词数量限制
    
    匹配：Example 1, Preparation of XXX, Intermediate 5, etc.
    不匹配：Examples（复数）
    
    Args:
        heading_text: heading的文本内容
        
    Returns:
        bool: 是否是提取单元heading
    """
    if not heading_text:
        return False
    
    # 检查example（显式排除examples复数）
    if re.search(r'\bexample\b', heading_text, re.IGNORECASE):
        # 确保不是examples
        if not re.search(r'\bexamples\b', heading_text, re.IGNORECASE):
            return True
    
    # 检查其他关键词
    other_keywords = [
        r'\bintermediate\b',    # Intermediate 5
        r'\bpreparation\b',     # Preparation of XXX
    ]
    
    for keyword_pattern in other_keywords:
        if re.search(keyword_pattern, heading_text, re.IGNORECASE):
            return True
    
    return False


def build_parent_map(root):
    """
    建立元素到父节点的映射
    
    Args:
        root: XML根节点
        
    Returns:
        dict: 元素到父节点的映射
    """
    parent_map = {}
    for parent in root.iter():
        for child in parent:
            parent_map[child] = parent
    return parent_map


def is_p_in_skip_parent(element, parent_map, file_format='xml'):
    """
    检查<p>或<PARA>标签是否嵌套在需要跳过的父标签中
    
    Args:
        element: 当前<p>或<PARA>元素
        parent_map: 元素到父节点的映射
        file_format: 文件格式 ('xml' 或 'sgm')
        
    Returns:
        bool: 如果<p>/<PARA>嵌套在ul, ol, table等标签中，返回True
    """
    # XML格式的跳过父标签
    skip_parent_tags = {'ul', 'ol', 'table', 'tables', 'tbody', 'tr', 'td', 'th', 'thead', 'tfoot'}
    
    # SGM格式额外的跳过父标签
    if file_format == 'sgm':
        skip_parent_tags.update({'TBL', 'TABLE', 'CWU', 'CLMS', 'CL'})
    
    current = element
    # 向上查找所有祖先节点
    while current in parent_map:
        parent = parent_map[current]
        if parent.tag in skip_parent_tags:
            return True
        current = parent
    
    return False


def has_forbidden_child_elements(element, file_format='xml'):
    """
    检查<p>或<PARA>元素是否包含禁止的复杂子元素
    
    允许的内联标签（会被忽略但提取文本）：sub, sup, i, b, u, em, strong, span
    允许但跳过内容的标签：chemistry, img（这些标签可以存在，但不提取其内容）
    禁止的复杂标签（整个<p>会被跳过）：table, ul, ol, figure等
    
    Args:
        element: XML/SGM元素
        file_format: 文件格式 ('xml' 或 'sgm')
        
    Returns:
        bool: 如果包含禁止的子元素返回True
    """
    # 允许的内联标签（可以忽略但提取文本）- XML格式
    allowed_inline_tags = {'sub', 'sup', 'i', 'b', 'u', 'em', 'strong', 'span', 'br', 'figref', 'smallcaps'}
    
    # 允许存在但跳过内容的标签（不会导致整个<p>被跳过）- XML格式
    allowed_skip_tags = {'chemistry', 'img'}
    
    # SGM格式额外允许的标签
    if file_format == 'sgm':
        # SGM格式的内联/文本标签
        allowed_inline_tags.update({
            'PDAT',     # 纯文本数据
            'STEXT',    # 结构化文本
            'PTEXT',    # 段落文本
            'HIL',      # 高亮
            'SP',       # 上标
            'SB',       # 下标
            'SCP',      # 小型大写
            'IT',       # 斜体
            'BD',       # 粗体
            'UL',       # 下划线（SGM中）
            'F',        # 公式（简单）
        })
        # SGM格式允许跳过的标签
        allowed_skip_tags.update({
            'CWU',      # 化学结构单元
            'CHEMCDX',  # 化学CDX
            'CDX',      # CDX数据
            'EMI',      # 嵌入图像
        })
    
    # 检查所有直接子元素和嵌套子元素
    for child in element.iter():
        if child == element:  # 跳过元素本身
            continue
        # 如果子元素既不在允许的内联标签中，也不在允许跳过的标签中，说明包含禁止的元素
        if child.tag not in allowed_inline_tags and child.tag not in allowed_skip_tags:
            return True
    
    return False


def is_heading_element(element, file_format='xml'):
    """
    判断元素是否是标题元素
    
    Args:
        element: XML/SGM元素
        file_format: 文件格式 ('xml' 或 'sgm')
        
    Returns:
        bool: 是否是标题元素
    """
    if file_format == 'sgm':
        # SGM格式：<H LVL="...">
        return element.tag == 'H'
    else:
        # XML格式：<heading>
        return element.tag == 'heading'


def is_paragraph_element(element, file_format='xml'):
    """
    判断元素是否是段落元素
    
    Args:
        element: XML/SGM元素
        file_format: 文件格式 ('xml' 或 'sgm')
        
    Returns:
        bool: 是否是段落元素
    """
    if file_format == 'sgm':
        # SGM格式：<PARA>
        return element.tag == 'PARA'
    else:
        # XML格式：<p>
        return element.tag == 'p'


def find_extraction_units(root, all_elements, parent_map, file_format='xml', include_other_headings=True):
    """
    分层提取单元识别策略（按优先级顺序处理，避免关键词相互影响）：
    第1层：处理所有 Example 关键词的 heading
    第2层：处理剩余部分的 Intermediate 关键词
    第3层：处理剩余部分的 Preparation 关键词
    第4层：剩余部分的所有 heading 各自成为提取单元
    
    Args:
        root: XML/SGM根节点
        all_elements: 所有元素的列表（按文档顺序）
        parent_map: 元素到父节点的映射
        file_format: 文件格式 ('xml' 或 'sgm')
        
    Returns:
        list: 提取单元列表，每个单元格式为：
              {
                  "title": "Example 1",
                  "start_index": 100,  # 内容起始位置（heading之后）
                  "end_index": 200     # 内容结束位置
              }
    """
    
    # 辅助函数：检查heading文本是否包含某个关键词
    def contains_keyword(heading_text, keyword):
        if not heading_text:
            return False
        
        # 对于example，显式排除复数形式examples
        if keyword == 'example':
            # 检查是否包含example但不是examples
            pattern = r'\bexample\b'
            if re.search(pattern, heading_text, re.IGNORECASE):
                # 确保不是examples
                plural_pattern = r'\bexamples\b'
                if not re.search(plural_pattern, heading_text, re.IGNORECASE):
                    return True
            return False
        else:
            # 其他关键词正常匹配
            pattern = r'\b' + keyword + r'\b'
            return re.search(pattern, heading_text, re.IGNORECASE) is not None
    
    # 辅助函数：检查某个索引是否被已有范围覆盖
    # covered_ranges中的范围是左闭右开的：[start, end)
    def is_covered(index, covered_ranges):
        for start, end in covered_ranges:
            if start <= index < end:  # 左闭右开
                return True
        return False
    
    # 辅助函数：计算最后一个关键词heading的结束位置
    def calculate_last_end(heading_idx, all_headings, covered_ranges, next_keywords=None):
        """
        计算最后一个关键词heading的结束位置
        - next_keywords: 要查找的下一层关键词列表（如果有）
        - 返回 end_index
        
        逻辑：
        1. 如果有next_keywords，查找第一个匹配的未覆盖heading，到那之前结束
        2. 否则，往后数连续的3个未覆盖heading（不包含第3个），遇到已覆盖的heading就停止
        """
        # 如果指定了next_keywords，先查找是否有这些关键词的heading
        if next_keywords:
            for next_i, next_text in all_headings:
                if next_i > heading_idx:
                    # 如果遇到已覆盖的heading，说明后面已经被处理了，直接到这里结束
                    if is_covered(next_i, covered_ranges):
                        return next_i
                    # 检查是否匹配next_keywords
                    for keyword in next_keywords:
                        if contains_keyword(next_text, keyword):
                            return next_i
        
        # 没有找到next_keywords，或者没有指定next_keywords
        # 往后数连续的3个未覆盖heading（不包含第3个），遇到已覆盖的就停止
        uncovered_count = 0
        for next_i, next_text in all_headings:
            if next_i > heading_idx:
                if is_covered(next_i, covered_ranges):
                    # 遇到已覆盖的heading，到这里结束
                    return next_i
                uncovered_count += 1
                if uncovered_count == 2:
                    # 到第3个未覆盖heading之前结束（不包含第3个）
                    return next_i
        
        # 到文档末尾
        return len(all_elements)
    
    # 获取所有heading及其索引（支持XML和SGM格式）
    all_headings = []
    for i, element in enumerate(all_elements):
        if is_heading_element(element, file_format):
            heading_text = extract_text_from_element(element, file_format=file_format).strip()
            if heading_text:
                all_headings.append((i, heading_text))
    
    if not all_headings:
        return []
    
    extraction_units = []
    covered_ranges = []  # 记录已被覆盖的范围 [(start_index, end_index), ...]
    
    print("\n========== 第1层：处理 Example ==========")
    # ========== 第1层：处理 Example ==========
    example_indices = [(i, text) for i, text in all_headings 
                      if contains_keyword(text, 'example')]
    
    for idx, (heading_idx, heading_text) in enumerate(example_indices):
        start_index = heading_idx
        
        if idx < len(example_indices) - 1:
            # 不是最后一个example，结束于下一个example之前
            end_index = example_indices[idx + 1][0]
        else:
            # 最后一个example，直接往后3个heading（不包含第3个），或到末尾
            # 不再查找Intermediate或Preparation
            end_index = calculate_last_end(heading_idx, all_headings, covered_ranges, 
                                          next_keywords=None)
        
        extraction_units.append({
            "title": heading_text,
            "start_index": start_index + 1,
            "end_index": end_index
        })
        covered_ranges.append((start_index, end_index))
        print(f"  找到 Example: {heading_text}")
    
    print(f"第1层共找到 {len(example_indices)} 个 Example 单元")
    
    print("\n========== 第2层：处理剩余部分的 Intermediate ==========")
    # ========== 第2层：处理剩余部分的 Intermediate ==========
    intermediate_indices = [(i, text) for i, text in all_headings 
                           if contains_keyword(text, 'intermediate') and not is_covered(i, covered_ranges)]
    
    for idx, (heading_idx, heading_text) in enumerate(intermediate_indices):
        start_index = heading_idx
        
        if idx < len(intermediate_indices) - 1:
            end_index = intermediate_indices[idx + 1][0]
        else:
            # 最后一个intermediate，查找Preparation，或往后3个heading
            end_index = calculate_last_end(heading_idx, all_headings, covered_ranges, 
                                          next_keywords=['preparation'])
        
        extraction_units.append({
            "title": heading_text,
            "start_index": start_index + 1,
            "end_index": end_index
        })
        covered_ranges.append((start_index, end_index))
        print(f"  找到 Intermediate: {heading_text}")
    
    print(f"第2层共找到 {len(intermediate_indices)} 个 Intermediate 单元")
    
    print("\n========== 第3层：处理剩余部分的 Preparation ==========")
    # ========== 第3层：处理剩余部分的 Preparation ==========
    preparation_indices = [(i, text) for i, text in all_headings 
                          if contains_keyword(text, 'preparation') and not is_covered(i, covered_ranges)]
    
    for idx, (heading_idx, heading_text) in enumerate(preparation_indices):
        start_index = heading_idx
        
        if idx < len(preparation_indices) - 1:
            end_index = preparation_indices[idx + 1][0]
        else:
            # 最后一个preparation，没有下一层关键词，往后3个heading
            end_index = calculate_last_end(heading_idx, all_headings, covered_ranges, 
                                          next_keywords=None)
        
        extraction_units.append({
            "title": heading_text,
            "start_index": start_index + 1,
            "end_index": end_index
        })
        covered_ranges.append((start_index, end_index))
        print(f"  找到 Preparation: {heading_text}")
    
    print(f"第3层共找到 {len(preparation_indices)} 个 Preparation 单元")
    
    print("\n========== 第4层：处理剩余部分的所有heading ==========")
    # ========== 第4层：处理剩余部分的所有heading ==========
    # 提取所有未被前3层覆盖的heading
    remaining_headings = [(i, text) for i, text in all_headings 
                         if not is_covered(i, covered_ranges)]
    if not include_other_headings:
        remaining_headings = []
    
    for idx, (heading_idx, heading_text) in enumerate(remaining_headings):
        start_index = heading_idx
        
        # 结束于下一个heading之前（无论是否已被覆盖），或文档末尾
        # 在all_headings中找到下一个heading
        next_heading_idx = None
        for next_i, next_text in all_headings:
            if next_i > heading_idx:
                next_heading_idx = next_i
                break
        
        if next_heading_idx is not None:
            end_index = next_heading_idx
        else:
            end_index = len(all_elements)
        
        extraction_units.append({
            "title": heading_text,
            "start_index": start_index + 1,
            "end_index": end_index
        })
        covered_ranges.append((start_index, end_index))
        print(f"  找到其他 heading: {heading_text}")
    
    print(f"第4层共找到 {len(remaining_headings)} 个其他 heading 单元")
    
    # 按 start_index 排序
    extraction_units.sort(key=lambda x: x['start_index'])
    
    print(f"\n总计: {len(extraction_units)} 个提取单元\n")
    
    return extraction_units


def extract_examples_from_file(file_path, include_other_headings=True):
    """
    从XML或SGM文件中提取所有提取单元内容
    支持的关键词：Example, Preparation, Intermediate, Scheme, Experimental Procedures
    支持的格式：XML (.xml, .XML) 和 SGM (.sgm, .SGM)
    
    Args:
        file_path: XML或SGM文件路径
        
    Returns:
        list: 提取单元列表，格式为[{"title":"","content":""}]
    """
    print(f"正在处理文件: {file_path}")
    
    # 检测文件格式
    file_format = detect_file_format(file_path)
    print(f"检测到文件格式: {file_format.upper()}")
    
    try:
        # 读取文件内容
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
        
        # 如果是SGM格式，需要预处理
        if file_format == 'sgm':
            content = preprocess_sgm_content(content)
        
        # 🔥 解析XML/SGM内容（使用 lxml 以获取行号）
        if _USE_LXML:
            # 使用 lxml 解析以获取行号
            from io import BytesIO
            parser = lxml_ET.XMLParser(huge_tree=True, recover=True)
            root = lxml_ET.fromstring(content.encode('utf-8'), parser)
        else:
            # 标准库解析（无行号）
            root = ET.fromstring(content)
        
        # 获取所有元素（按文档顺序）
        all_elements = list(root.iter())
        
        # 🔥 创建元素到行号的映射（用于记录源文件位置）
        element_to_line = {}
        line_count = 0
        for elem in all_elements:
            # lxml 支持 sourceline 属性
            if _USE_LXML and hasattr(elem, 'sourceline'):
                line_num = elem.sourceline
                if line_num is not None:
                    element_to_line[id(elem)] = line_num
                    line_count += 1
        
        # 🔥 创建元素 id -> all_elements 索引的映射（用于高效标记后代元素为已处理）
        element_id_to_index = {id(elem): i for i, elem in enumerate(all_elements)}
        
        if line_count > 0:
            print(f"  成功记录 {line_count} 个元素的源文件行号")
        else:
            print(f"  警告：未能获取源文件行号（需要安装 lxml）")
        
        # 建立父节点映射
        parent_map = build_parent_map(root)
        
        # ========== 第一步：查找所有提取单元（独立函数） ==========
        extraction_units = find_extraction_units(root, all_elements, parent_map, file_format, include_other_headings=include_other_headings)
        
        if not extraction_units:
            return []
        
        examples = []
        processed_elements = set()  # 记录已经被处理过的元素索引，避免重复提取
        
        # 先标记所有提取单元的heading索引为已处理，避免它们被当作子标题提取
        for unit in extraction_units:
            unit_heading_index = unit["start_index"] - 1
            processed_elements.add(unit_heading_index)
        
        # ========== 第二步：对每个提取单元进行内容提取 ==========
        for unit in extraction_units:
            title = unit["title"]
            start_index = unit["start_index"]
            end_index = unit["end_index"]
            
            # 当前提取单元的起始heading索引
            unit_heading_index = start_index - 1
            
            # content是一个列表，包含按顺序排列的heading和p标签
            # 连续的content会被合并
            content_list = []
            
            # 收集这个范围内的所有heading和段落标签（按文档顺序）
            for j in range(start_index, end_index):
                # 跳过已经被处理过的元素
                if j in processed_elements:
                    continue
                
                element = all_elements[j]
                elem_id = id(element)  # 🔥 获取元素ID用于查找行号
                elem_line = element_to_line.get(elem_id, None)  # 🔥 获取元素的源文件行号
                
                # 收集heading标签（作为子标题）
                # 只要不是当前提取单元的起始heading，都作为子标题
                if is_heading_element(element, file_format):
                    heading_text = extract_text_from_element(element, file_format=file_format)
                    if heading_text and j != unit_heading_index:
                        # 截断过长的子标题
                        heading_text = truncate_long_title(heading_text, MAX_TITLE_TOKENS)
                        # title总是作为新元素添加，🔥 同时记录源文件行号（List[str] 格式）
                        title_item = {"title": [heading_text]}
                        if elem_line is not None:
                            title_item["source_lines"] = [elem_line]
                        content_list.append(title_item)
                        print(f"  找到子标题: {heading_text}")
                        processed_elements.add(j)  # 标记为已处理
                
                # 收集段落标签，且不能嵌套在ul、table等标签中
                elif is_paragraph_element(element, file_format):
                    # 检查1：是否嵌套在需要跳过的父标签中
                    if is_p_in_skip_parent(element, parent_map, file_format):
                        continue
                    
                    # 检查2：段落标签内是否包含禁止的复杂子元素
                    # 允许sub、sup等简单内联标签，但禁止chemistry、table等复杂标签
                    if has_forbidden_child_elements(element, file_format):
                        continue
                    
                    # 🔥 按物理行提取段落标签的文本，每行一个 list 元素
                    p_lines, p_line_nums = extract_text_lines_from_element(element, file_format=file_format)
                    if p_lines:
                        content_item = {"content": p_lines, "source_lines": p_line_nums}
                        content_list.append(content_item)
                        processed_elements.add(j)  # 标记当前元素
                        # 🔥 同时标记所有后代元素为已处理，避免嵌套元素被重复提取
                        for desc in element.iter():
                            desc_id = id(desc)
                            if desc_id in element_id_to_index:
                                processed_elements.add(element_id_to_index[desc_id])
            
            # 创建提取单元字典；过滤空列表和过长列表
            if len(content_list) == 0:
                print(f"  跳过空内容单元: {title}")
            else:
                # 检查title是否包含关键词
                title_lower = title.lower()
                has_keywords = any(keyword in title_lower for keyword in ['example', 'intermediate', 'preparation'])
                
                # 如果title不包含关键词，则检查content长度限制（在合并前检查）
                if not has_keywords and len(content_list) > 5:
                    print(f"  跳过内容项超过5的单元: {title}（{len(content_list)} 项）")
                else:
                    # 合并相邻的content元素
                    content_list = merge_adjacent_content(content_list)
                    
                    # 🔴 截断过长的主标题（防止后续处理中出现 token 溢出）
                    title = truncate_long_title(title, MAX_TITLE_TOKENS)
                    
                    example = {
                        "title": title,
                        "content": content_list
                    }
                    examples.append(example)
                    print(f"  提取到 {len(content_list)} 个内容项（heading + 段落标签，合并后）")
        
        print(f"总共提取到 {len(examples)} 个提取单元\n")
        
        # 🔥 新格式下不再需要 P_TAG 清理（content 已经是 List[str]）
        # 但为了兼容性，仍然检查并清理可能残留的 P_TAG
        cleaned_count = 0
        for section in examples:
            for item in section.get('content', []):
                if 'content' in item and isinstance(item['content'], list):
                    new_lines = []
                    for line in item['content']:
                        if isinstance(line, str) and P_TAG in line:
                            line = smart_replace_ptag(line)
                            cleaned_count += 1
                        new_lines.append(line)
                    item['content'] = new_lines
                elif 'content' in item and isinstance(item['content'], str):
                    if P_TAG in item['content']:
                        item['content'] = smart_replace_ptag(item['content'])
                        cleaned_count += 1
        
        if cleaned_count > 0:
            print(f"[Clean P_TAG] 共清理 {cleaned_count} 个content块中的 {P_TAG} 标记\n")
        
        return examples
        
    except ET.ParseError as e:
        print(f"XML/SGM解析错误: {e}")
        return []
    except Exception as e:
        print(f"处理文件时出错: {e}")
        import traceback
        traceback.print_exc()
        return []


# 保留旧函数名以保持向后兼容
def extract_examples_from_xml(xml_file_path):
    """
    从XML文件中提取所有提取单元内容（向后兼容的别名）
    
    此函数现在支持XML和SGM格式，会自动检测文件类型。
    
    Args:
        xml_file_path: XML或SGM文件路径
        
    Returns:
        list: 提取单元列表，格式为[{"title":"","content":""}]
    """
    return extract_examples_from_file(xml_file_path)


def process_directory(directory_path, output_file=None):
    """
    处理目录中的所有XML和SGM文件
    
    Args:
        directory_path: 目录路径
        output_file: 输出JSON文件路径（可选）
    """
    directory = Path(directory_path)
    
    if not directory.exists():
        print(f"错误：目录不存在 - {directory_path}")
        return
    
    # 查找所有XML和SGM文件
    files = (
        list(directory.glob("*.XML")) + 
        list(directory.glob("*.xml")) +
        list(directory.glob("*.SGM")) +
        list(directory.glob("*.sgm"))
    )
    
    if not files:
        print(f"错误：目录中没有找到XML或SGM文件 - {directory_path}")
        return
    
    print(f"找到 {len(files)} 个XML/SGM文件\n")
    print("=" * 80)
    
    # 存储所有文件的结果
    all_results = {}
    
    # 处理每个文件
    for file_path in files:
        examples = extract_examples_from_file(str(file_path))
        if examples:
            all_results[file_path.name] = examples
        print("=" * 80)
    
    # 输出结果
    if output_file:
        output_path = Path(output_file)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2)
        print(f"\n结果已保存到: {output_file}")
        print(f"总共处理了 {len(files)} 个文件，提取了 {sum(len(v) for v in all_results.values())} 个提取单元")
    
    return all_results


def process_single_file(file_path, output_file=None):
    """
    处理单个XML或SGM文件
    
    Args:
        file_path: XML或SGM文件路径
        output_file: 输出JSON文件路径（可选）
    """
    examples = extract_examples_from_file(file_path)
    
    if not examples:
        print("警告：没有提取到任何提取单元内容")
        return None
    
    # 如果指定了输出文件，保存结果（纯数组格式）
    if output_file:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(examples, f, ensure_ascii=False, indent=2)
        print(f"结果已保存到: {output_file}")
    
    # 打印示例内容
    print("\n" + "=" * 80)
    print("提取结果预览：")
    print("=" * 80)
    for i, example in enumerate(examples, 1):
        print(f"\n提取单元 {i}:")
        print(f"Title: {example['title']}")
        print(f"Content项数: {len(example['content'])}")
        # 显示前3个content项
        for j, item in enumerate(example['content'][:3], 1):
            if 'title' in item:
                print(f"  [{j}] Heading: {item['title']}")
            elif 'content' in item:
                content_preview = item['content'][:100] if len(item['content']) > 100 else item['content']
                print(f"  [{j}] Content: {content_preview}...")
        if len(example['content']) > 3:
            print(f"  ... 还有 {len(example['content']) - 3} 个content项")
    
    return examples


def process_xml_file(input_file: Path, output_dir: Path, enable_token_split: bool = True, include_other_headings=True) -> Path:
    """
    处理XML或SGM文件，将其转换为结构化的JSON格式（适配pipeline接口）
    
    支持的文件格式：XML (.xml, .XML) 和 SGM (.sgm, .SGM)
    
    Args:
        input_file: 输入的XML或SGM文件路径
        output_dir: 输出目录路径
        enable_token_split: 是否启用 token 分割（默认启用）
        
    Returns:
        输出文件路径
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        # 调用处理函数（自动检测文件格式）
        examples = extract_examples_from_file(str(input_file), include_other_headings=include_other_headings)
        
        if not examples:
            print("警告：没有提取到任何提取单元内容")
            from ...utils.artifact_cache import write_json
            empty_output = output_dir / f"{input_file.stem}.json"
            write_json(empty_output, [])
            return empty_output
        
        # 🔥 第零步：过滤谱图内容（NMR等）
        print("\n" + "=" * 80)
        print("第零步：过滤谱图相关内容（NMR等长段落）")
        print("=" * 80)
        # 使用从 XML 处理器导入的谱图过滤函数
        from .markdown_processor_xml import filter_spectroscopy_in_sections
        examples = filter_spectroscopy_in_sections(examples)
        print("=" * 80 + "\n")
        
        if not examples:
            print("警告：过滤后没有剩余任何 section")
            from ...utils.artifact_cache import write_json
            empty_output = output_dir / f"{input_file.stem}.json"
            write_json(empty_output, [])
            return empty_output
        
        # 🔥 第零点五步：合并连续的 num 块
        print("\n" + "=" * 80)
        print("第零点五步：合并连续的 num 块（用斜杠分隔）")
        print("=" * 80)
        # 使用从 XML 处理器导入的 num 合并函数
        from .markdown_processor_xml import merge_consecutive_nums
        examples = merge_consecutive_nums(examples)
        print("=" * 80 + "\n")
        
        # 🔥 第一步过滤：只保留包含关键词的 sections（Example、Preparation、Intermediate等）
        print("\n" + "=" * 80)
        print("第一步：过滤最外层 sections（必须包含关键词且标题 <= 10 词）")
        print("=" * 80)
        examples = filter_sections_by_title(examples)
        print(f"过滤后剩余 {len(examples)} 个 sections")
        print("=" * 80 + "\n")
        
        if not examples:
            print("警告：过滤后没有剩余任何 section")
            from ...utils.artifact_cache import write_json
            empty_output = output_dir / f"{input_file.stem}.json"
            write_json(empty_output, [])
            return empty_output
        
        # 如果启用 token 分割，对所有 section 进行分割
        if enable_token_split:
            print("\n" + "=" * 80)
            print("开始进行 Token 分割优化（Stage1 预处理）...")
            print("=" * 80)
            # 使用从 XML 处理器导入的 token 分割函数
            from .markdown_processor_xml import split_all_sections_by_tokens
            examples = split_all_sections_by_tokens(examples)
            print("=" * 80 + "\n")
        else:
            # 即使不启用 token 分割，也要确保所有 section 都以 content 结尾
            print("\n[Ensure Content End] 检查所有 section 是否以 content 结尾...")
            from .markdown_processor_xml import ensure_content_ending
            cleaned_sections = []
            removed_count = 0
            for section in examples:
                cleaned_section = ensure_content_ending(section)
                if cleaned_section is not None:
                    cleaned_sections.append(cleaned_section)
                else:
                    removed_count += 1
                    print(f"  [Ensure Content End] 移除空 section: {section.get('title', '')}")
            
            if removed_count > 0:
                print(f"[Ensure Content End] 共移除 {removed_count} 个空 section")
            
            examples = cleaned_sections
        
        # 创建输出文件路径
        output_file = output_dir / f"{input_file.stem}.json"
        
        # 保存结果
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(examples, f, ensure_ascii=False, indent=2)
        
        print(f"文件处理完成，结果保存到: {output_file}")
        print(f"总计 {len(examples)} 个 section（已优化分割）")
        return output_file
        
    except Exception as e:
        print(f"处理文件时发生错误: {e}")
        raise


if __name__ == "__main__":
    import sys
    
    print("=" * 80)
    print("专利XML/SGM文件提取单元提取工具")
    print("支持格式：XML (.xml, .XML) 和 SGM (.sgm, .SGM)")
    print("支持关键词：Example, Preparation, Intermediate, Scheme, Experimental Procedures")
    print("=" * 80)
    print()
    
    # 使用示例
    if len(sys.argv) < 2:
        print("使用方法:")
        print("  处理单个文件: python markdown_processor.py <file_path> [output_json_file]")
        print("  处理目录: python markdown_processor.py <directory_path> [output_json_file]")
        print()
        print("示例:")
        print("  python markdown_processor.py /path/to/patent.XML")
        print("  python markdown_processor.py /path/to/patent.SGM")
        print("  python markdown_processor.py /path/to/patent.XML output.json")
        print("  python markdown_processor.py /path/to/directory/ output.json")
        sys.exit(1)
    
    input_path = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else None
    
    # 判断输入是文件还是目录
    input_path_obj = Path(input_path)
    
    if input_path_obj.is_file():
        # 处理单个文件
        process_single_file(input_path, output_file)
    elif input_path_obj.is_dir():
        # 处理目录
        process_directory(input_path, output_file)
    else:
        print(f"错误：路径不存在 - {input_path}")
        sys.exit(1)

