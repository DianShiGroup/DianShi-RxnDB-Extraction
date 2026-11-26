#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
专利XML文件提取单元提取脚本

功能：从专利XML文件中提取所有包含指定关键词的提取单元内容
支持的关键词：Example, Preparation, Intermediate, Scheme, Experimental Procedures
输入：XML文件路径
输出：包含所有提取单元的列表，格式为[{"title":"","content":""}]

🔥 content/title 字段格式说明：
   content 列表中的每个 item 的 "content" 和 "title" 字段均为 List[str]，
   其中每个元素对应 XML 源文件中的一个物理行（按 \n 分割），
   "source_lines" 是与之平行的行号列表（1-based，与 XML 文件行号一致）。
   
   示例（跨行的 <p> 标签）：
   {
     "content": ["Text on line 610", "a) Step a on line 612", "b) Step b on line 613"],
     "source_lines": [610, 612, 613]
   }
   
   下游消费时使用 get_content_str(item) 或 " ".join(item['content']) 还原为字符串。
"""

# 使用 lxml 解析器（支持 DTD 和行号信息）
from lxml import etree as ET

import re
import json
import os
from pathlib import Path
from dianshi_rxndb.paths import REPO_ROOT
from typing import List, Dict, Tuple, Union
from io import BytesIO

# 尝试导入 token_counter（如果失败则使用估算方法）
try:
    from dianshi_rxndb.tokenization.counter import init_token_counter, get_token_counter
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
EXTRA_OVERHEAD = 200  # reaction_extractor.py 中的额外开销（如格式化标签、子标题等）

# 🔥 特殊标记：用于标识不同p tag之间的边界（不会在正常文本中出现）
P_TAG = "<P_TAG>"


def get_content_str(item: Dict) -> str:
    """
    从 content item 中获取拼接后的字符串（兼容新旧格式）
    
    新格式：item['content'] 是 List[str]，拼接为一个字符串
    旧格式：item['content'] 是 str，直接返回
    
    同样适用于 item['title']
    """
    for key in ('content', 'title'):
        if key in item:
            val = item[key]
            if isinstance(val, list):
                return ' '.join(val)
            elif isinstance(val, str):
                return val
    return ''


def get_title_str(item: Dict) -> str:
    """
    从 item 中获取 title 字符串（兼容新旧格式）
    """
    val = item.get('title', '')
    if isinstance(val, list):
        return ' '.join(val)
    return val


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
    
    import re
    
    # 🔥 使用正则表达式查找所有的 P_TAG（前后可能有空格）
    # 模式：可选空格 + P_TAG + 可选空格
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
    # 化学名称中的特殊字符和长单词会被 BPE 分成很多 token
    
    # 统计中文字符数
    chinese_chars = len(re.findall(r'[\u4e00-\u9fff]', text))
    # 统计英文单词数（化学名称中的单词通常很长）
    english_words = len(re.findall(r'[a-zA-Z]+', text))
    # 统计数字组
    numbers = len(re.findall(r'\d+', text))
    # 统计特殊字符（化学式中常见，如 -, (, ), [, ] 等）
    special_chars = len(re.findall(r'[^\w\s\u4e00-\u9fff]', text))
    # 统计字符总数（作为额外参考）
    total_chars = len(text)
    
    # 更保守的估算（针对化学文本）
    # - 英文单词平均 2.5 tokens（化学名称通常很长，会被分成多个 token）
    # - 中文字符约 1.5 tokens
    # - 数字组约 1 token
    # - 特殊字符约 1 token
    estimated = int(chinese_chars * 1.5 + english_words * 2.5 + numbers * 1 + special_chars * 1)
    
    # 额外添加一个基于字符数的保守估计（每 3 个字符 1 个 token）
    char_based_estimate = total_chars // 3
    
    # 取两者的最大值，确保不低估
    final_estimate = max(estimated, char_based_estimate)
    
    # 至少返回 1
    return max(1, final_estimate)


def estimate_tokens(text: str) -> int:
    """
    估算文本的 token 数量（count_tokens 的别名，保持兼容性）
    """
    return count_tokens(text)


def format_content_block(item: Dict) -> str:
    """
    将 content 块格式化为 Stage2 处理的格式
    
    🔥 兼容新格式（List[str]）和旧格式（str）
    
    Args:
        item: content 块，格式为 {"title": [...]} 或 {"content": [...]}
        
    Returns:
        str: 格式化后的文本
    """
    if 'title' in item:
        title_val = item['title']
        title_str = ' '.join(title_val) if isinstance(title_val, list) else title_val
        return f"<heading>{title_str}</heading>\n"
    elif 'content' in item:
        content_val = item['content']
        content_str = ' '.join(content_val) if isinstance(content_val, list) else content_val
        return f"{content_str}\n"
    return ""


def truncate_long_title(title: str, max_tokens: int = MAX_TITLE_TOKENS) -> str:
    """
    截断过长的标题，确保不超过指定的 token 数
    
    策略：
    1. 如果标题 token 数 <= max_tokens，直接返回原标题
    2. 否则，使用二分查找找到合适的截断点
    3. 尽量在单词边界处截断
    4. 添加省略号标记
    
    Args:
        title: 原始标题
        max_tokens: 最大允许的 token 数
        
    Returns:
        str: 截断后的标题
    """
    if not title:
        return title
    
    # 计算原始标题的 token 数
    title_tokens = count_tokens(title)
    
    if title_tokens <= max_tokens:
        return title
    
    # 标题过长，需要截断
    print(f"  [Truncate Title] 标题过长 ({title_tokens} tokens > {max_tokens})，开始截断...")
    print(f"    原标题: {title[:80]}...")
    
    # 预留省略号的 token 数（"..." 大约 1 token）
    ellipsis = "..."
    ellipsis_tokens = count_tokens(ellipsis)
    target_tokens = max_tokens - ellipsis_tokens
    
    if target_tokens <= 0:
        # 如果连省略号都放不下，直接返回空字符串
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
    
    # 截断到最佳长度
    truncated_title = title[:best_length]
    
    # 尝试在单词边界处截断（避免截断单词中间）
    # 查找最后一个空格或标点符号
    for i in range(len(truncated_title) - 1, max(0, len(truncated_title) - 20), -1):
        if truncated_title[i] in ' \t\n-,;:':
            truncated_title = truncated_title[:i]
            break
    
    # 添加省略号
    truncated_title = truncated_title.rstrip() + ellipsis
    
    # 验证截断后的 token 数
    final_tokens = count_tokens(truncated_title)
    print(f"    截断后: {truncated_title[:80]}... ({final_tokens} tokens)")
    
    return truncated_title


def get_prompt_tokens(prompt_path: str = None) -> int:
    """
    读取 prompt 文件并计算其 token 数
    
    Args:
        prompt_path: prompt 文件路径（如果为 None，自动查找）
        
    Returns:
        int: prompt 的 token 数
    """
    # 如果没有指定路径，尝试多个可能的位置
    if prompt_path is None:
        # 获取当前文件所在目录
        current_dir = Path(__file__).resolve().parent
        # 项目根目录（由公共资源路径定义）
        project_root = REPO_ROOT
        
        possible_paths = [
            project_root / 'prompts' / 'extract_experimental_records.txt',
            Path('./prompts/extract_experimental_records.txt'),
            Path('prompts/extract_experimental_records.txt'),
        ]
    else:
        possible_paths = [Path(prompt_path)]
    
    for path in possible_paths:
        try:
            if path.exists():
                with open(path, 'r', encoding='utf-8') as f:
                    prompt_text = f.read()
                # 使用 count_tokens 精确计算
                tokens = count_tokens(prompt_text)
                print(f"[Token Split] 读取 prompt 文件: {path}, token 数: {tokens}")
                return tokens
        except Exception as e:
            continue
    
    # 如果都失败了，返回一个保守的估计值
    print(f"警告：无法读取 prompt 文件，使用保守估计值 5000 tokens")
    return 5000  # 增大默认值以更保守


def calculate_max_text_tokens(prompt_tokens: int) -> int:
    """
    计算可用于文本内容的最大 token 数
    
    公式：
    max_text_tokens = MAX_TOTAL_TOKENS 
                     - SYSTEM_MESSAGE_TOKENS      # system message 开销
                     - prompt_tokens              # prompt 开销
                     - SEPARATOR_TOKENS           # 分隔符开销
                     - SAFETY_MARGIN              # 安全边界
                     - MAX_TITLE_TOKENS           # 主标题的最大 token 数
                     - EXTRA_OVERHEAD             # reaction_extractor.py 中的额外开销
    
    Args:
        prompt_tokens: prompt 的 token 数
        
    Returns:
        int: 可用于文本的最大 token 数
    """
    available = MAX_TOTAL_TOKENS - SYSTEM_MESSAGE_TOKENS - prompt_tokens - SEPARATOR_TOKENS - SAFETY_MARGIN - MAX_TITLE_TOKENS - EXTRA_OVERHEAD
    
    if available < 1000:
        print(f"警告：计算出的 max_text_tokens ({available}) 过小！")
        print(f"  MAX_TOTAL_TOKENS: {MAX_TOTAL_TOKENS}")
        print(f"  - SYSTEM_MESSAGE_TOKENS: {SYSTEM_MESSAGE_TOKENS}")
        print(f"  - prompt_tokens: {prompt_tokens}")
        print(f"  - SEPARATOR_TOKENS: {SEPARATOR_TOKENS}")
        print(f"  - SAFETY_MARGIN: {SAFETY_MARGIN}")
        print(f"  - MAX_TITLE_TOKENS: {MAX_TITLE_TOKENS}")
        print(f"  - EXTRA_OVERHEAD: {EXTRA_OVERHEAD}")
        print(f"  = available: {available}")
        return 1000
    
    return available


def is_title_block(item: Dict) -> bool:
    """判断一个块是否是 title 块"""
    return 'title' in item and 'content' not in item


def has_content_field(item: Dict) -> bool:
    """判断一个块是否包含 content 字段"""
    return 'content' in item


def split_oversized_content_block(item: Dict, max_tokens: int) -> List[Dict]:
    """
    将超长的 content 块分割成多个较小的 content 块
    
    Args:
        item: 超长的 content 块，格式为 {"content": "..."} 或 {"title": "..."}
        max_tokens: 每个块的最大 token 数
        
    Returns:
        List[Dict]: 分割后的 content 块列表
    """
    # 如果是 title 块，不分割（title 通常不会太长）
    if is_title_block(item):
        return [item]
    
    content_text = item.get('content', '')
    if not content_text:
        return [item]
    
    # 计算当前 token 数
    current_tokens = count_tokens(content_text)
    if current_tokens <= max_tokens:
        return [item]
    
    print(f"      [Split Content] 分割超长 content 块: {current_tokens} tokens -> 目标每段 <= {max_tokens} tokens")
    
    # 按段落分割
    paragraphs = content_text.split('\n\n')
    if len(paragraphs) == 1:
        # 如果没有段落分隔，按句子分割
        # 查找句子边界：. ! ? 后面跟着空格或换行
        sentences = re.split(r'(?<=[.!?])\s+', content_text)
        if len(sentences) == 1:
            # 如果也没有句子分隔，按空格分割（最后手段）
            words = content_text.split(' ')
            chunks = []
            current_chunk = []
            current_chunk_tokens = 0
            
            for word in words:
                word_tokens = count_tokens(word + ' ')
                if current_chunk_tokens + word_tokens > max_tokens and current_chunk:
                    chunks.append(' '.join(current_chunk))
                    current_chunk = [word]
                    current_chunk_tokens = word_tokens
                else:
                    current_chunk.append(word)
                    current_chunk_tokens += word_tokens
            
            if current_chunk:
                chunks.append(' '.join(current_chunk))
            
            result = [{"content": chunk} for chunk in chunks if chunk.strip()]
            print(f"      [Split Content] 按单词分割: {len(result)} 个部分")
            return result
        else:
            # 按句子分组
            chunks = []
            current_chunk = []
            current_chunk_tokens = 0
            
            for sentence in sentences:
                sentence_tokens = count_tokens(sentence + ' ')
                if current_chunk_tokens + sentence_tokens > max_tokens and current_chunk:
                    chunks.append(' '.join(current_chunk))
                    current_chunk = [sentence]
                    current_chunk_tokens = sentence_tokens
                else:
                    current_chunk.append(sentence)
                    current_chunk_tokens += sentence_tokens
            
            if current_chunk:
                chunks.append(' '.join(current_chunk))
            
            result = [{"content": chunk} for chunk in chunks if chunk.strip()]
            print(f"      [Split Content] 按句子分割: {len(result)} 个部分")
            return result
    else:
        # 按段落分组
        chunks = []
        current_chunk = []
        current_chunk_tokens = 0
        
        for para in paragraphs:
            para_tokens = count_tokens(para + '\n\n')
            if para_tokens > max_tokens:
                # 单个段落也太长，递归分割
                if current_chunk:
                    chunks.append('\n\n'.join(current_chunk))
                    current_chunk = []
                    current_chunk_tokens = 0
                
                # 递归分割超长段落
                sub_items = split_oversized_content_block({"content": para}, max_tokens)
                for sub_item in sub_items:
                    chunks.append(sub_item.get('content', ''))
            elif current_chunk_tokens + para_tokens > max_tokens and current_chunk:
                chunks.append('\n\n'.join(current_chunk))
                current_chunk = [para]
                current_chunk_tokens = para_tokens
            else:
                current_chunk.append(para)
                current_chunk_tokens += para_tokens
        
        if current_chunk:
            chunks.append('\n\n'.join(current_chunk))
        
        result = [{"content": chunk} for chunk in chunks if chunk.strip()]
        print(f"      [Split Content] 按段落分割: {len(result)} 个部分")
        return result


def filter_spectroscopy_content(text: str) -> str:
    """
    过滤掉谱图相关的内容（NMR等）
    
    规则：
    1. 按句点+空格分割文本
    2. 检查每个子串是否为谱图段落：
       - 包含 "nmr"（不区分大小写）
       - 数字比例超过 20%
       - 字符串长度超过 100
    3. 删除谱图段落，保留其他内容
    
    Args:
        text: 原始文本
        
    Returns:
        过滤后的文本
    """
    if not text or not text.strip():
        return text
    
    # 按句点+空格分割
    sentences = text.split('. ')
    
    filtered_sentences = []
    removed_count = 0
    
    for sentence in sentences:
        # 检查是否为谱图段落
        is_spectroscopy = False
        
        # 条件1：包含 "nmr"（不区分大小写）
        if 'nmr' in sentence.lower():
            # 条件2：字符串长度超过 100
            if len(sentence) > 100:
                # 条件3：数字比例超过 20%
                digit_count = sum(1 for c in sentence if c.isdigit())
                total_chars = len(sentence)
                digit_ratio = digit_count / total_chars if total_chars > 0 else 0
                
                if digit_ratio > 0.2:
                    is_spectroscopy = True
                    removed_count += 1
        
        if not is_spectroscopy:
            filtered_sentences.append(sentence)
    
    # 用句点+空格拼接回来
    result = '. '.join(filtered_sentences)
    
    # 如果原文本以句点结尾，确保结果也是
    if text.rstrip().endswith('.') and result and not result.rstrip().endswith('.'):
        result += '.'
    
    return result


def merge_consecutive_nums(sections: List[Dict]) -> List[Dict]:
    """
    合并连续的 num 块，用斜杠分隔
    
    例如：
    {"num": "00039"}, {"num": "00040"} -> {"num": "00039/00040"}
    
    Args:
        sections: section 列表
        
    Returns:
        合并后的 section 列表
    """
    merged_sections = []
    total_merged = 0
    
    for section in sections:
        merged_content = []
        i = 0
        content_list = section.get('content', [])
        
        while i < len(content_list):
            item = content_list[i]
            
            # 检查是否是 num 块
            if 'num' in item and 'title' not in item and 'content' not in item:
                # 收集连续的 num 块
                num_values = [item['num']]
                j = i + 1
                
                while j < len(content_list):
                    next_item = content_list[j]
                    if 'num' in next_item and 'title' not in next_item and 'content' not in next_item:
                        num_values.append(next_item['num'])
                        j += 1
                    else:
                        break
                
                # 如果有多个连续的 num，合并它们
                if len(num_values) > 1:
                    merged_num = '/'.join(num_values)
                    merged_content.append({'num': merged_num})
                    total_merged += len(num_values) - 1
                    i = j
                else:
                    # 只有一个 num，直接添加
                    merged_content.append(item)
                    i += 1
            else:
                # 不是 num 块，直接添加
                merged_content.append(item)
                i += 1
        
        # 更新 section 的 content
        merged_section = section.copy()
        merged_section['content'] = merged_content
        merged_sections.append(merged_section)
    
    if total_merged > 0:
        print(f"  合并了 {total_merged} 个连续的 num 块")
    
    return merged_sections


def filter_spectroscopy_in_sections(sections: List[Dict]) -> List[Dict]:
    """
    对所有 sections 中的 content 字段应用谱图过滤
    
    Args:
        sections: section 列表
        
    Returns:
        过滤后的 section 列表
    """
    filtered_sections = []
    total_removed = 0
    
    for section in sections:
        filtered_content = []
        
        for item in section.get('content', []):
            if 'content' in item:
                content_val = item['content']
                if isinstance(content_val, list):
                    # 🔥 新格式：对每个文本行应用谱图过滤
                    filtered_lines = []
                    filtered_source_lines = []
                    source_lines = item.get('source_lines', [])
                    changed = False
                    for idx, line in enumerate(content_val):
                        filtered_line = filter_spectroscopy_content(line)
                        if filtered_line.strip():
                            filtered_lines.append(filtered_line)
                            if idx < len(source_lines):
                                filtered_source_lines.append(source_lines[idx])
                            if len(filtered_line) < len(line):
                                changed = True
                        else:
                            changed = True
                    
                    if filtered_lines:
                        filtered_item = item.copy()
                        filtered_item['content'] = filtered_lines
                        if filtered_source_lines:
                            filtered_item['source_lines'] = filtered_source_lines
                        filtered_content.append(filtered_item)
                        if changed:
                            total_removed += 1
                elif isinstance(content_val, str):
                    # 旧格式兼容
                    filtered_text = filter_spectroscopy_content(content_val)
                    if filtered_text.strip():
                        filtered_item = item.copy()
                        filtered_item['content'] = filtered_text
                        filtered_content.append(filtered_item)
                        if len(filtered_text) < len(content_val):
                            total_removed += 1
            else:
                # 保留非 content 的 item（如 title、num）
                filtered_content.append(item)
        
        # 只保留有内容的 section
        if filtered_content:
            filtered_section = section.copy()
            filtered_section['content'] = filtered_content
            filtered_sections.append(filtered_section)
    
    if total_removed > 0:
        print(f"  过滤了 {total_removed} 个包含谱图信息的 content 块")
    
    return filtered_sections


def split_section_by_tokens(section: Dict, max_text_tokens: int) -> List[Dict]:
    """
    对超长 section 进行 token 分割
    
    新的设计思路：
    1. 维护一个"以content结尾"的队列
    2. 尽量填满每个 section（不留太多余量）
    3. 使用 count_tokens 进行精确计算
    4. 队列满了就保存，开始新队列
    
    🔥 新格式：content item 的 "content" 字段为 List[str]
    分割时以 list 元素为单位，不再使用 P_TAG
    
    Args:
        section: 原始 section，格式为 {"title": "...", "content": [...]}
        max_text_tokens: 可用于文本的最大 token 数
        
    Returns:
        List[Dict]: 分割后的 section 列表
    """
    title = section.get('title', '')
    content_list = section.get('content', [])
    
    if not content_list:
        return [section]
    
    # 计算标题的 token 数（精确计算）
    title_text = f"<heading>{title}</heading>\n" if title.strip() else ""
    title_tokens = count_tokens(title_text)
    
    # 计算总 token 数（精确计算）
    total_tokens = title_tokens
    for item in content_list:
        formatted = format_content_block(item)
        total_tokens += count_tokens(formatted)
    
    # 如果不需要分割，直接返回
    if total_tokens <= max_text_tokens:
        return [section]
    
    print(f"  [Token Split] 标题: {title[:50]}... 总 token: {total_tokens} > {max_text_tokens}，需要分割")
    
    # 🔥 新的分割逻辑：维护一个以content结尾的队列
    result_sections = []
    current_queue = []  # 当前队列
    current_tokens = title_tokens  # 当前队列的 token 数（包含标题）
    part_index = 1
    
    for item in content_list:
        formatted = format_content_block(item)
        item_tokens = count_tokens(formatted)
        is_content = ('content' in item and 'title' not in item and 'num' not in item)
        
        # 尝试将 item 加入当前队列
        if current_tokens + item_tokens <= max_text_tokens:
            # 可以加入
            current_queue.append(item)
            current_tokens += item_tokens
        else:
            # 放不下了，需要保存当前队列
            
            # 确保当前队列以 content 结尾（移除末尾的 title/num）
            trailing_non_content = []
            while current_queue and not ('content' in current_queue[-1] and 
                                        'title' not in current_queue[-1] and 
                                        'num' not in current_queue[-1]):
                popped = current_queue.pop()
                trailing_non_content.insert(0, popped)
                formatted_popped = format_content_block(popped)
                current_tokens -= count_tokens(formatted_popped)
            
            # 保存当前队列（如果不为空）
            if current_queue:
                new_section = {
                    "title": title,
                    "content": current_queue.copy()
                }
                result_sections.append(new_section)
                print(f"    [Token Split] Part {part_index}: {len(current_queue)} 块, {current_tokens} tokens")
                part_index += 1
            
            # 开始新队列，先放入 trailing_non_content
            current_queue = trailing_non_content.copy()
            current_tokens = title_tokens
            for t_item in trailing_non_content:
                formatted_t = format_content_block(t_item)
                current_tokens += count_tokens(formatted_t)
            
            # 尝试加入当前 item
            if current_tokens + item_tokens <= max_text_tokens:
                # 能放下
                current_queue.append(item)
                current_tokens += item_tokens
            else:
                # 还是放不下，说明单个 item 太大
                if is_content:
                    # 是 content 块，需要分割
                    print(f"    [Token Split] 单个 content 块过大 ({item_tokens} tokens)，进行文本分割")
                    
                    # 🔥 新格式：content 是 List[str]，直接以列表元素为单位分组
                    content_lines = item['content']
                    content_source_lines = item.get('source_lines', [])
                    
                    if isinstance(content_lines, list) and len(content_lines) > 1:
                        # 多个元素，以元素为单位分组
                        print(f"      [Token Split] 检测到 {len(content_lines)} 个文本行，以行为单位分组")
                        
                        # 🔥 对于每个元素，检查其token数，如果超限则强制按句子拆分
                        final_segments = []
                        final_segment_lines = []  # 对应的行号
                        for seg_idx, seg in enumerate(content_lines):
                            seg_line = content_source_lines[seg_idx] if seg_idx < len(content_source_lines) else None
                            seg_tokens = count_tokens(seg)
                            if seg_tokens > max_text_tokens - title_tokens:
                                # 单个元素超限，强制按句子拆分
                                print(f"      [Token Split] 警告: 单个文本行超限 ({seg_tokens} tokens)，强制按句子拆分")
                                sentences = re.split(r'(?<=[.!?])\s+', seg)
                                for sent in sentences:
                                    final_segments.append(sent)
                                    final_segment_lines.append(seg_line)
                            else:
                                final_segments.append(seg)
                                final_segment_lines.append(seg_line)
                    else:
                        # 单个元素（或旧格式字符串），强制按句子拆分
                        text = content_lines[0] if isinstance(content_lines, list) else content_lines
                        line_num = content_source_lines[0] if content_source_lines else None
                        print(f"      [Token Split] 单个文本行，尝试按句子拆分")
                        sentences = re.split(r'(?<=[.!?])\s+', text)
                        final_segments = sentences
                        final_segment_lines = [line_num] * len(sentences)
                    
                    print(f"      [Token Split] 最终得到 {len(final_segments)} 个片段")
                    
                    sub_content_lines = []
                    sub_source_lines = []
                    sub_tokens = 0
                    available = max_text_tokens - current_tokens
                    
                    for seg_idx, segment in enumerate(final_segments):
                        seg_line = final_segment_lines[seg_idx]
                        seg_tokens_count = count_tokens(segment + " ")
                        
                        if sub_tokens + seg_tokens_count <= available:
                            # 可以加入当前部分
                            sub_content_lines.append(segment)
                            if seg_line is not None:
                                sub_source_lines.append(seg_line)
                            sub_tokens += seg_tokens_count
                        else:
                            # 放不下了，保存当前部分
                            if sub_content_lines:
                                split_item = {"content": sub_content_lines}
                                if sub_source_lines:
                                    split_item["source_lines"] = sub_source_lines
                                current_queue.append(split_item)
                                new_section = {
                                    "title": title,
                                    "content": current_queue.copy()
                                }
                                result_sections.append(new_section)
                                print(f"    [Token Split] Part {part_index}: {len(current_queue)} 块, {current_tokens + sub_tokens} tokens (分割的content)")
                                part_index += 1
                                
                                # 重置队列
                                current_queue = []
                                current_tokens = title_tokens
                                available = max_text_tokens - title_tokens
                            
                            # 开始新部分
                            sub_content_lines = [segment]
                            sub_source_lines = [seg_line] if seg_line is not None else []
                            sub_tokens = seg_tokens_count
                    
                    # 处理最后一部分
                    if sub_content_lines:
                        split_item = {"content": sub_content_lines}
                        if sub_source_lines:
                            split_item["source_lines"] = sub_source_lines
                        current_queue.append(split_item)
                        current_tokens += sub_tokens
                else:
                    # 不是 content 块（title/num），但还是太大
                    # 这种情况很罕见，直接跳过或添加
                    print(f"    [Token Split] 警告: 非content块过大 ({item_tokens} tokens)，跳过")
    
    # 保存最后一个队列
    # 确保以 content 结尾
    while current_queue and not ('content' in current_queue[-1] and 
                                'title' not in current_queue[-1] and 
                                'num' not in current_queue[-1]):
        current_queue.pop()
    
    if current_queue:
        new_section = {
            "title": title,
            "content": current_queue.copy()
        }
        result_sections.append(new_section)
        print(f"    [Token Split] Part {part_index}: {len(current_queue)} 块, {current_tokens} tokens (最后部分)")
    
    if not result_sections:
        # 极端情况：分割后没有任何有效section，返回原始section
        print(f"    [Token Split] 警告: 分割后无有效section，返回原始section")
        return [section]
    
    print(f"  [Token Split] 分割完成: {title[:50]}... -> {len(result_sections)} 个部分")
    return result_sections



def ensure_content_ending(section: Dict) -> Dict:
    """
    智能确保 section 的 content 列表以 content 字段结尾
    
    策略：
    1. 如果 section 只包含 title/num（没有任何 content 字段），保留原样（不删除）
    2. 如果 section 包含至少一个 content 字段：
       a. 如果开头有连续的 title/num 后面跟着 content，保留所有（被分割的子section）
       b. 否则，移除末尾所有没有 content 字段的项
    
    Args:
        section: section 字典
        
    Returns:
        Dict: 处理后的 section（如果移除后为空则返回 None）
    """
    if not section:
        return section
    
    content_list = section.get('content', [])
    if not content_list:
        return section
    
    # 检查是否至少有一个 content 字段
    has_any_content = any('content' in item for item in content_list)
    
    # 如果整个 section 都没有 content 字段（只有 title 和 num），保留原样
    if not has_any_content:
        print(f"  [Ensure Content End] 保留无文本content的 section: '{section.get('title', '')[:50]}...' ({len(content_list)} 项)")
        return section
    
    # 🔴 检查是否是被分割的子section（开头有title/num，中间/末尾有content）
    # 这种情况应该保留所有 title/num，因为它们是重要的结构信息
    first_content_idx = None
    for i, item in enumerate(content_list):
        if 'content' in item:
            first_content_idx = i
            break
    
    # 如果开头全是 title/num（至少有1个），然后才有 content，这是被分割的子section
    if first_content_idx is not None and first_content_idx > 0:
        # 检查开头是否全是只有 title 或 num（没有 content 字段）
        all_title_num_at_start = all('content' not in item and ('title' in item or 'num' in item) 
                                      for item in content_list[:first_content_idx])
        
        if all_title_num_at_start:
            print(f"  [Ensure Content End] 保留被分割的子section（开头有{first_content_idx}个title/num）: '{section.get('title', '')[:50]}...'")
            return section
    
    # 如果有 content 字段，移除末尾所有没有 content 字段的项
    dropped_items = []
    while content_list:
        last_item = content_list[-1]
        # 只要最后一项没有 content 字段，就移除
        if 'content' not in last_item:
            dropped_item = content_list.pop()
            dropped_items.append(dropped_item)
        else:
            # 最后一项包含 content 字段，停止移除
            break
    
    if dropped_items:
        print(f"  [Ensure Content End] 从 section '{section.get('title', '')[:50]}...' 末尾移除了 {len(dropped_items)} 个非content项:")
        for item in reversed(dropped_items):  # 按移除顺序显示
            if 'title' in item:
                print(f"    - title: {item['title'][:50]}...")
            elif 'num' in item:
                print(f"    - num: {item['num']}")
            else:
                print(f"    - unknown: {item}")
    
    # 如果移除后列表为空，返回 None 标记需要删除
    if not content_list:
        print(f"  [Ensure Content End] 警告: section '{section.get('title', '')}' 移除后无内容")
        return None
    
    section['content'] = content_list
    return section


def merge_num_only_sections(sections: List[Dict]) -> List[Dict]:
    """
    合并只包含num字段的section到下一个同标题的section
    
    Args:
        sections: section 列表
        
    Returns:
        List[Dict]: 合并后的 section 列表
    """
    if not sections:
        return sections
    
    result = []
    i = 0
    merge_count = 0
    
    while i < len(sections):
        current_section = sections[i]
        current_content = current_section.get('content', [])
        
        # 检查当前section是否只包含num字段
        is_num_only = all('num' in item and 'content' not in item and 'title' not in item 
                         for item in current_content) if current_content else False
        
        if is_num_only and i + 1 < len(sections):
            # 检查下一个section是否有相同的title
            next_section = sections[i + 1]
            if current_section.get('title') == next_section.get('title'):
                # 将num字段移到下一个section的开头
                merged_content = current_content + next_section.get('content', [])
                merged_section = {
                    'title': current_section.get('title'),
                    'content': merged_content
                }
                result.append(merged_section)
                merge_count += 1
                print(f"  [Merge] 合并只含num的section到下一个同标题section: {current_section.get('title', '')[:50]}...")
                i += 2  # 跳过下一个section，因为已经合并了
                continue
        
        # 没有合并，直接添加当前section
        result.append(current_section)
        i += 1
    
    if merge_count > 0:
        print(f"[Token Split] 合并了 {merge_count} 个只含num的section")
    
    return result


def split_all_sections_by_tokens(sections: List[Dict], prompt_path: str = str(REPO_ROOT / 'prompts/extract_experimental_records.txt')) -> List[Dict]:
    """
    对所有 section 进行 token 分割
    
    Args:
        sections: 原始 section 列表
        prompt_path: prompt 文件路径
        
    Returns:
        List[Dict]: 分割后的 section 列表
    """
    # 计算可用的 max_text_tokens
    prompt_tokens = get_prompt_tokens(prompt_path)
    max_text_tokens = calculate_max_text_tokens(prompt_tokens)
    
    print(f"\n[Token Split] Token 预算分配:")
    print(f"  总限制 (MAX_TOTAL_TOKENS): {MAX_TOTAL_TOKENS}")
    print(f"  - 系统消息 (SYSTEM_MESSAGE_TOKENS): {SYSTEM_MESSAGE_TOKENS}")
    print(f"  - Prompt (prompt_tokens): {prompt_tokens}")
    print(f"  - 分隔符 (SEPARATOR_TOKENS): {SEPARATOR_TOKENS}")
    print(f"  - 安全边界 (SAFETY_MARGIN): {SAFETY_MARGIN}")
    print(f"  - 主标题最大值 (MAX_TITLE_TOKENS): {MAX_TITLE_TOKENS}")
    print(f"  - 额外开销 (EXTRA_OVERHEAD): {EXTRA_OVERHEAD}")
    print(f"  = 可用于文本内容: {max_text_tokens} tokens")
    print(f"  （预留足够空间避免 reaction_extractor.py 中的 available_tokens 为负数）")
    
    result_sections = []
    split_count = 0
    
    # 先对所有 section 的主标题进行截断检查（双重保险）
    for section in sections:
        original_title = section.get('title', '')
        title = truncate_long_title(original_title, MAX_TITLE_TOKENS)
        if title != original_title:
            # 如果标题被截断，创建新的 section 字典（避免修改原始数据）
            section = section.copy()
            section['title'] = title
        
        split_sections = split_section_by_tokens(section, max_text_tokens)
        if len(split_sections) > 1:
            split_count += 1
        result_sections.extend(split_sections)
    
    if split_count > 0:
        print(f"[Token Split] 总计: {len(sections)} 个原始 section -> {len(result_sections)} 个 section ({split_count} 个被分割)")
    else:
        print(f"[Token Split] 所有 {len(sections)} 个 section 都在 token 限制内，无需分割")
    
    # 后处理：合并只包含num的section到下一个同标题的section
    result_sections = merge_num_only_sections(result_sections)
    
    # 🔴 强制确保所有 section 都以 content 结尾（移除末尾的 title/num）
    print(f"\n[Ensure Content End] 检查所有 section 是否以 content 结尾...")
    cleaned_sections = []
    removed_count = 0
    for section in result_sections:
        cleaned_section = ensure_content_ending(section)
        if cleaned_section is not None:
            cleaned_sections.append(cleaned_section)
        else:
            removed_count += 1
            print(f"  [Ensure Content End] 移除空 section: {section.get('title', '')}")
    
    if removed_count > 0:
        print(f"[Ensure Content End] 共移除 {removed_count} 个空 section")
    
    # 🔥 最后清理：智能替换所有残留的 <P_TAG> 标记（对于未被分割的section）
    print(f"\n[Clean P_TAG] 清理所有残留的 <P_TAG> 标记...")
    cleaned_count = 0
    for section in cleaned_sections:
        for item in section.get('content', []):
            if 'content' in item and isinstance(item['content'], str):
                if P_TAG in item['content']:
                    original = item['content']
                    # 🔥 使用智能替换函数，确保前后正好是 ". "（一个点一个空格）
                    item['content'] = smart_replace_ptag(item['content'])
                    if item['content'] != original:
                        cleaned_count += 1
    
    if cleaned_count > 0:
        print(f"[Clean P_TAG] 共清理 {cleaned_count} 个content块中的 <P_TAG> 标记")
    
    return cleaned_sections


def extract_chemistry_nums(element):
    """
    提取元素中所有 chemistry 标签的 num 或 ID 属性
    
    支持两种XML格式：
    1. 新格式：<chemistry> 标签，使用 num 属性
    2. 旧格式：<CHEM-US> 标签，使用 ID 属性（格式为 CHEM-US-00001）
    
    Args:
        element: XML元素
        
    Returns:
        list: chemistry标签的标识符列表，如果没有则返回空列表
    """
    nums = []
    # 查找所有直接子元素中的 chemistry 标签
    for child in element:
        # 新格式：<chemistry> 标签
        if child.tag == 'chemistry':
            num = child.get('num')
            if num:
                nums.append(num)
        # 旧格式：<CHEM-US> 标签
        elif child.tag == 'CHEM-US':
            chem_id = child.get('ID')
            if chem_id:
                # 提取ID中的数字部分（如 CHEM-US-00001 -> 00001）
                # 或者直接使用ID
                nums.append(chem_id)
    return nums


def extract_text_from_element(element, skip_tags=None):
    """
    提取XML元素中的文本内容，跳过指定的子标签
    
    Args:
        element: XML元素
        skip_tags: 需要跳过的标签列表（这些标签的内容不会被提取）
        
    Returns:
        str: 提取的文本内容
    """
    if skip_tags is None:
        # 注意：ul, ol已从skip_tags中移除，因为列表中通常包含重要的实验步骤信息
        # 授权格式：table-cwu也应该被跳过
        skip_tags = {'chemistry', 'table', 'tables', 'img', 'table-cwu'}
    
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
        child_text = extract_text_from_element(child, skip_tags)
        if child_text:
            text_parts.append(child_text)
        
        # 获取子元素的尾部文本
        if child.tail:
            text_parts.append(child.tail)
    
    # 直接拼接所有文本，不添加空格
    # 然后清理多余的空白字符
    full_text = ''.join(text_parts)
    # 将连续的空白字符（包括换行、制表符等）替换为单个空格
    import re
    full_text = re.sub(r'\s+', ' ', full_text)
    return full_text.strip()


def _collect_text_fragments_with_lines(element, skip_tags, fragments):
    """
    递归收集元素中的 (text_fragment, start_line) 对。
    
    每个文本片段可能包含 \\n（跨行），后续会按 \\n 拆分并分配行号。
    
    Args:
        element: XML 元素
        skip_tags: 需要跳过的标签集合
        fragments: 输出列表，收集 (text, start_line) 对
    """
    start_line = getattr(element, 'sourceline', None)
    
    # 元素自身的 text（开始标签和第一个子元素之间的文本）
    if element.text:
        fragments.append((element.text, start_line))
    
    for child in element:
        if child.tag in skip_tags:
            # 跳过的标签，但仍收集其 tail（闭合标签之后的文本）
            if child.tail:
                # tail 的行号近似为 child 的 sourceline（对于单行跳过标签是准确的）
                tail_line = getattr(child, 'sourceline', None)
                fragments.append((child.tail, tail_line))
            continue
        
        # 递归处理子元素（如 <sub>, <sup>, <b>, <i>, <ul>, <li> 等）
        _collect_text_fragments_with_lines(child, skip_tags, fragments)
        
        # 子元素的 tail（子元素闭合标签之后的文本）
        if child.tail:
            tail_line = getattr(child, 'sourceline', None)
            fragments.append((child.tail, tail_line))


def extract_text_lines_from_element(element, skip_tags=None):
    """
    按 XML 文件的物理行提取元素中的文本内容。
    
    与 extract_text_from_element 不同，此函数不会将所有文本合并成一个字符串，
    而是按 XML 源文件的物理行（\\n 分割）拆分，每行一个 list 元素。
    
    Args:
        element: XML 元素
        skip_tags: 需要跳过的标签集合
        
    Returns:
        Tuple[List[str], List[int]]: (文本行列表, 对应的源文件行号列表)
        两个列表长度相同，一一对应。
        
    示例:
        对于跨行的 <p> 标签：
        <p id="p-0032">Text on line 610
        <ul>
            <li>a) Step a on line 612</li>
            <li>b) Step b on line 613</li>
        </ul>
        </p>
        
        返回:
        (["Text on line 610", "a) Step a on line 612", "b) Step b on line 613"],
         [610, 612, 613])
    """
    if skip_tags is None:
        skip_tags = {'chemistry', 'table', 'tables', 'img', 'table-cwu'}
    
    # 第一步：递归收集所有 (text_fragment, start_line) 对
    fragments = []
    _collect_text_fragments_with_lines(element, skip_tags, fragments)
    
    # 第二步：按 \n 拆分每个片段，分配到对应行号
    from collections import defaultdict
    line_texts = defaultdict(list)  # {line_no: [text_parts]}
    
    for text, start_line in fragments:
        if not text or start_line is None:
            # 有文本但没行号的情况（极少见），放到特殊 key -1
            if text and text.strip():
                line_texts[-1].append(text.strip())
            continue
        
        # 按 \n 拆分，每个 \n 行号 +1
        parts = text.split('\n')
        for i, part in enumerate(parts):
            current_line = start_line + i
            cleaned = part.strip()
            if cleaned:
                line_texts[current_line].append(cleaned)
    
    # 第三步：按行号排序，每行的文本片段拼接成一个字符串
    result_texts = []
    result_lines = []
    for line_no in sorted(line_texts.keys()):
        if line_no == -1:
            continue  # 跳过无行号的片段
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
    - embodiment（单数，显式排除embodiments复数）
    - synthesis
    - description（后面跟数字，如 Description 1）
    
    约束条件：
    1. 必须是完整单词（word boundary）
    2. 不区分大小写
    3. 🔥 heading文本不能超过30个词（超过30个词的通常是段落/摘要，不是真正的标题）
    
    匹配：Example 1, Preparation of XXX, Intermediate 5, Embodiment 1, 
           Synthesis of XXX, Description 1 etc.
    不匹配：Examples（复数）, Embodiments（复数）, 超过30词的长段落
    
    Args:
        heading_text: heading的文本内容
        
    Returns:
        bool: 是否是提取单元heading
    """
    if not heading_text:
        return False
    
    # 🔥 新增：如果heading文本超过30个词，认为它是一个段落而非标题，直接返回False
    # 真正的提取标题如 "Example 1", "Intermediate 5", "Synthesis of Compound X" 都很短（通常<15词）
    # 而像 "Disclosed are a condensed ring derivative, and a preparation method, an intermediate..." 这种是摘要/段落
    word_count = len(heading_text.split())
    if word_count > 30:
        return False
    
    # 检查example（显式排除examples复数）
    if re.search(r'\bexample\b', heading_text, re.IGNORECASE):
        # 确保不是examples
        if not re.search(r'\bexamples\b', heading_text, re.IGNORECASE):
            return True
    
    # 🔥 检查 "Ex." 缩写格式（如 "Ex.1:", "Ex.12:", "Ex. 1"）
    # 这是很多专利中 Example 的缩写形式
    if re.match(r'^Ex\.?\s*\d+', heading_text, re.IGNORECASE):
        return True
    
    # 检查embodiment（显式排除embodiments复数）
    if re.search(r'\bembodiment\b', heading_text, re.IGNORECASE):
        if not re.search(r'\bembodiments\b', heading_text, re.IGNORECASE):
            return True
    
    # 🔥 如果标题以 Step 开头（如 "Step-1: Preparation of ..."），
    #    不视为独立提取单元标题，Step 只能作为 Preparation 的子标题
    if re.match(r'^Step[\s\-]+\d+', heading_text, re.IGNORECASE):
        return False
    
    # 🔥 检查 "Scheme N" 格式（如 "Scheme 1", "Scheme A"）
    # 排除泛指的 "Schemes"、"General Synthetic Schemes" 等
    if re.match(r'^Scheme\s+[\dA-Z]', heading_text, re.IGNORECASE):
        if not re.search(r'\bschemes\b', heading_text, re.IGNORECASE):
            return True
    
    # 检查其他关键词
    # 🔥 注意：step 不在此列表中，因为 Step 不应该作为最外层提取单元标题
    #    Step 应该作为 IUPAC 名称等父标题下的子标题
    other_keywords = [
        r'\bintermediate\b',    # Intermediate 5
        r'\bpreparation\b',     # Preparation of XXX
    ]
    
    for keyword_pattern in other_keywords:
        if re.search(keyword_pattern, heading_text, re.IGNORECASE):
            return True
    
    # 🔥 Compound 和 Synthesis：必须是标题的第1个词才算有效
    # 保留：Compounds of Formula III, Synthesis of X, Compound 2
    # 排除：(i) Inhibition of PMSG-induced Oestrogen Synthesis, Further Preferred Compounds
    first_word = heading_text.split()[0].lower().rstrip(':.') if heading_text.split() else ''
    if first_word in ('compound', 'compounds', 'synthesis', 'syntheses'):
        return True
    
    # 检查 "Description" 后面跟数字（如 Description 1, Description 12）
    # 排除 "Description of the Related Art" 等非提取单元标题
    if re.search(r'\bDescription\s+\d+\b', heading_text, re.IGNORECASE):
        return True
    
    return False


def is_pseudo_heading(element, under_real_heading=False):
    """
    判断一个<p>标签是否实际上是heading
    
    判断标准（满足任一即可）：
    1. id属性以'h-'开头（如h-0010, h-0011等）
    2. num属性为'0000'（通常表示标题）
    3. 文本内容以特定关键词模式开头（如 "1. Synthesis of", "A. XXX Synthesis"）
    4. 文本以 "Step N" 或 "Compound N" 开头（不受词数限制，标题会被截断）
       🔥 但如果 under_real_heading=True（即前面有具体的 <heading> 标签作为父标题，
       且该标题不是泛指性标题如 EXAMPLES），则 "Compound N" 不视为伪标题
       （它只是普通段落以 Compound 开头），"Step N" 仍然视为伪标题。
       🔥🔥 注意：泛指性标题（EXAMPLES 等）下的 Compound N 仍然视为伪标题！
    
    Args:
        element: XML元素
        under_real_heading: 是否处于一个具体的（非泛指的）真正 <heading> 标签下方
        
    Returns:
        bool: 是否是伪装的heading
    """
    if element.tag != 'p':
        return False
    
    elem_id = element.get('id', '')
    elem_num = element.get('num', '')
    
    # 规则1&2: id以h-开头，或者num为0000
    if elem_id.startswith('h-') or elem_num == '0000':
        return True
    
    # 规则3&4: 文本内容以特定关键词模式开头
    # 获取元素的文本内容
    text = extract_text_from_element(element).strip()
    if not text:
        return False
    
    # 只检查文本的前100个字符用于模式匹配
    text_start = text[:100]
    
    # 🔥 规则4a: "Ex.N" 缩写格式（如 "Ex.1:", "Ex.12:"）
    if re.match(r'^Ex\.?\s*\d+', text_start, re.IGNORECASE):
        return True
    
    # 🔥 规则4b: "Scheme N" 格式（如 "Scheme 1", "Scheme A"）
    if re.match(r'^Scheme\s+[\dA-Z]', text_start, re.IGNORECASE):
        if not re.search(r'\bschemes\b', text_start, re.IGNORECASE):
            return True
    
    # 🔥 规则4: "Step N" 或 "Compound N" 开头的<p>标签（不受词数限制）
    # 匹配 "Step 1", "Step 2:", "Compound 2:", "Compound 80b:" 等
    # 即使后面跟着完整的反应描述，也将其识别为伪标题（标题会被截断为 "Step N" 或 "Compound N"）
    if re.match(r'^(?:Step|Compound)\s+\d+\w*\b', text_start, re.IGNORECASE):
        # 🔥 如果前面有真正的 <heading> 标签，"Compound N" 不视为伪标题
        # 因为在真正的 heading（如 IUPAC 名称）下面，"Compound 6 (826 mg...) was dissolved..."
        # 只是普通的反应描述段落，不应该被拆分成子标题
        # 但 "Step N" 仍然视为伪标题，因为 Step 通常是真正的子步骤
        if under_real_heading and re.match(r'^Compound\s+\d+\w*\b', text_start, re.IGNORECASE):
            pass  # 不视为伪标题，继续检查后续规则
        else:
            return True
    
    # 以下模式需要文本不超过20个词
    word_count = len(text.split())
    if word_count > 20:
        return False
    
    # 模式1: "N. Synthesis of ..." 或 "[Synthesis of ...]"
    if re.match(r'^(\d+\.\s+|\[\s*)?Synthesis\s+of\b', text_start, re.IGNORECASE):
        return True
    
    # 模式2: "A. XXX Synthesis" 或 "A. XXX Synthesis."（字母编号开头）
    if re.match(r'^[A-Z]\.\s+\S+.*\bSynthesis\b', text_start, re.IGNORECASE):
        return True
    
    # 模式3: "[Synthesis of Organic Compounds]" 等方括号标题
    if re.match(r'^\[.{3,60}\]$', text_start):
        return True
    
    return False


def get_pseudo_heading_title(text):
    """
    对于以 "Step N" 或 "Compound N" 开头的长文本，截断标题部分。
    
    例如：
    - "Compound 2: Ethyl vinyl ketone (8.0 g, 95 mmol) was..." -> "Compound 2"
    - "Compound 80b: Compound 79b (140 mg, ..." -> "Compound 80b"
    - "Step 2" -> "Step 2"（不变）
    - "Step 1: To a solution of..." -> "Step 1"
    - "Ex.1: Synthesis of ..." -> "Ex.1"
    - "Scheme 1, Step 1" -> "Scheme 1, Step 1"（保留完整）
    
    如果文本不匹配 Step/Compound 模式，则原样返回。
    
    Args:
        text: heading的完整文本
        
    Returns:
        str: 截断后的标题文本
    """
    if not text:
        return text
    
    # 匹配 "Step N" 或 "Compound N" + 可选的字母后缀
    m = re.match(r'^((?:Step|Compound)\s+\d+\w*)\b', text, re.IGNORECASE)
    if m:
        return m.group(1)
    
    # 🔥 匹配 "Ex.N" 缩写格式
    m = re.match(r'^(Ex\.?\s*\d+)', text, re.IGNORECASE)
    if m:
        return m.group(1)
    
    # 🔥 匹配 "Scheme N, Step N" 格式
    m = re.match(r'^(Scheme\s+\d+\s*,\s*Step[\s\-]+\d+)', text, re.IGNORECASE)
    if m:
        return m.group(1)
    
    return text


def is_heading_element(element, under_real_heading=False):
    """
    判断一个元素是否应该被视为heading
    
    支持两种XML格式：
    1. 新格式：
       - 真正的<heading>标签
       - 伪装成<p>的heading（id以h-开头或num为0000）
    2. 旧格式：
       - <H>标签本身就是heading
    
    Args:
        element: XML元素
        under_real_heading: 是否处于一个真正的 <heading> 标签下方
        
    Returns:
        bool: 是否是heading元素
    """
    # 新格式：真正的heading标签
    if element.tag == 'heading' or element.tag == 'H':
        return True
    
    # 旧格式或新格式的伪装heading
    return is_pseudo_heading(element, under_real_heading=under_real_heading)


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


def is_p_in_skip_parent(element, parent_map): # TODO: 需要优化
    """
    检查元素是否嵌套在需要跳过的父标签中
    
    支持两种XML格式：
    1. 新格式：<p>标签
    2. 旧格式：<PARA>标签
    3. 列表格式：<li>标签（不需要检查，因为li本身就在ul/ol中）
    
    Args:
        element: 当前元素（<p>、<PARA>或<li>）
        parent_map: 元素到父节点的映射
        
    Returns:
        bool: 如果元素嵌套在ul, ol, table等标签中，返回True
    """
    # 🔥 如果元素本身是 <li> 标签，不需要检查父标签（li 天然在 ul/ol 中）
    if element.tag == 'li':
        return False
    
    skip_parent_tags = {'ul', 'ol', 'table', 'tables', 'tbody', 'tr', 'td', 'th', 'thead', 'tfoot'}
    
    current = element
    # 向上查找所有祖先节点
    while current in parent_map:
        parent = parent_map[current]
        if parent.tag in skip_parent_tags:
            return True
        current = parent
    
    return False


def has_forbidden_child_elements(element): # TODO: 需要优化
    """
    检查元素是否包含禁止的复杂子元素
    
    支持两种XML格式：
    1. 新格式：<p>标签
    2. 旧格式：<PARA>标签
    
    允许的内联标签（会被忽略但提取文本）：
    - 新格式：sub, sup, i, b, u, em, strong, span, br, figref, smallcaps
    - 旧格式：HIL, SB, SP, ITALIC, STEXT, PTEXT, PDAT等
    
    允许的列表标签（会提取文本）：ul, ol, li
    允许但跳过内容的标签：chemistry, CHEM-US, img（这些标签可以存在，但不提取其内容）
    禁止的复杂标签（整个元素会被跳过）：table, figure等
    
    Args:
        element: XML元素
        
    Returns:
        bool: 如果包含禁止的子元素返回True
    """
    # 允许的内联标签（可以忽略但提取文本）
    # 新格式标签（专利申请格式）
    allowed_inline_tags = {'sub', 'sup', 'i', 'b', 'u', 'em', 'strong', 'span', 'br', 'figref', 'smallcaps'}
    # 旧格式标签（旧专利申请格式）
    old_format_inline_tags = {'HIL', 'SB', 'SP', 'ITALIC', 'STEXT', 'PTEXT', 'PDAT', 'CWU'}
    # 授权格式标签（授权专利格式）
    grant_format_inline_tags = {'highlight', 'subscript', 'superscript', 'bold', 'italic', 'underline', 
                                 'cross-reference', 'number', 'in-line-formula'}
    allowed_inline_tags.update(old_format_inline_tags)
    allowed_inline_tags.update(grant_format_inline_tags)
    
    # 允许的列表标签（会提取其中的文本内容）
    allowed_list_tags = {'ul', 'ol', 'li'}
    
    # 允许存在但跳过内容的标签（不会导致整个元素被跳过）
    # 新格式：chemistry, img
    # 旧格式：CHEM-US, CHEMCDX, CHEMMOL, EMI等
    # 授权格式：table-cwu（表格），但允许提取其中的文本
    # 表格相关标签（授权格式中paragraph可能包含table-cwu，这是允许的）
    # 🔥 添加 tables（EPO格式中的表格容器标签）
    allowed_skip_tags = {'chemistry', 'img', 'CHEM-US', 'CHEMCDX', 'CHEMMOL', 'EMI', 'table-cwu', 
                         'tables', 'table', 'tgroup', 'tbody', 'thead', 'tfoot', 'tr', 'td', 'th', 'row', 'entry', 
                         'colspec', 'col'}
    
    # 检查所有直接子元素和嵌套子元素
    for child in element.iter():
        if child == element:  # 跳过元素本身
            continue
        
        # 🔥 跳过注释节点（Comment）和处理指令节点（ProcessingInstruction）
        # 这些节点的 tag 不是字符串类型，会导致类型错误
        if not isinstance(child.tag, str):
            continue
        
        # 如果子元素既不在允许的内联标签中，也不在允许跳过的标签中，也不在列表标签中，说明包含禁止的元素
        if (child.tag not in allowed_inline_tags and 
            child.tag not in allowed_skip_tags and 
            child.tag not in allowed_list_tags):
            # 🔥 特殊处理：如果子元素是section，允许（授权格式中paragraph可能在section内）
            if child.tag == 'section':
                continue
            return True
    
    return False


def is_generic_examples_heading(heading_text):
    """
    判断标题是否是泛指的"Examples"（没有数字或字母的复数形式）
    
    规则：
    1. 标题包含"Examples"（复数）
    2. 标题中不包含数字（0-9）
    3. 标题中不包含字母编号（如Example A, Example B）
    
    Args:
        heading_text: 标题文本
        
    Returns:
        bool: 如果是泛指的Examples返回True，否则返回False
    """
    if not heading_text:
        return False
    
    import re
    
    # 检查是否包含"Examples"（不区分大小写）
    if not re.search(r'\bexamples\b', heading_text, re.IGNORECASE):
        return False
    
    # 检查是否包含数字
    if re.search(r'\d', heading_text):
        return False
    
    # 检查是否包含字母编号模式（如"Example A", "Examples A-C"）
    # 匹配模式：Examples 后面跟着单个大写字母或字母范围
    if re.search(r'\bexamples?\s+[A-Z](\s|$|-)', heading_text, re.IGNORECASE):
        return False
    
    # 通过所有检查，是泛指的Examples
    return True


def is_generic_section_heading(heading_text):
    """
    判断标题是否是泛指性/章节性标题（如 EXAMPLES, DETAILED DESCRIPTION 等）。
    
    这类标题下的 Compound N 仍然应该被视为伪标题，因为它们是独立的化合物条目。
    只有具体的化学名称/IUPAC 名称标题下的 Compound N 才不应被视为伪标题。
    
    泛指性标题特征：
    1. 全部由常见英文词组成，不含化学特征（如连字符连接的长化学名、括号中的化学编号等）
    2. 词数很少（通常 ≤ 6 个词）
    3. 包含特定的章节关键词
    
    Args:
        heading_text: 标题文本
        
    Returns:
        bool: 如果是泛指性标题返回True，否则返回False
    """
    if not heading_text:
        return False
    
    text = heading_text.strip()
    text_lower = text.lower()
    
    # 泛指性章节标题的关键词模式（不区分大小写）
    generic_patterns = [
        r'^\s*examples?\s*$',                          # "Examples", "Example"
        r'^\s*detailed\s+description\b',               # "Detailed Description of ..."
        r'^\s*description\s+of\s+(?:the\s+)?(?:preferred|specific)\b',  # "Description of Preferred Embodiments"
        r'^\s*(?:preferred|specific|illustrative)\s+embodiments?\b',     # "Preferred Embodiments"
        r'^\s*(?:working\s+)?examples?\s+(?:of\s+the\s+invention|section)\b',  # "Examples of the Invention"
        r'^\s*experimental\s*(?:section|part|examples?)?\s*$',           # "Experimental", "Experimental Section"
        r'^\s*experimentals?\s*$',                      # "EXPERIMENTALS"
        r'^\s*(?:general\s+)?(?:synthetic\s+)?(?:procedures?|methods?)\s*$',    # "General Procedures"
        r'^\s*(?:best\s+)?mode(?:s)?\s+(?:of|for)\b',                   # "Best Mode for Carrying Out"
        r'^\s*embodiments?\s*$',                        # "Embodiments"
        r'^\s*(?:preparative\s+)?(?:procedures?\s*/\s*)?examples?\s*$',  # "Procedures/Examples", "Preparative Examples"
        r'^\s*(?:general\s+)?(?:synthetic\s+)?schemes?\s*$',            # "General Synthetic Schemes", "Schemes"
    ]
    
    for pattern in generic_patterns:
        if re.match(pattern, text, re.IGNORECASE):
            return True
    
    # 额外检查：如果标题很短（≤ 4 个词）且全是普通英文词（无化学特征），也视为泛指
    words = text.split()
    if len(words) <= 4:
        # 化学名称特征：包含连字符（如 2,3-dihydro）、括号中的数字、很长的单词等
        has_chemical_features = any(
            '-' in w and len(w) > 3  # 连字符连接的化学名（排除 "e.g." 等短词）
            or re.search(r'\(\d+\)', w)  # 括号中的数字如 (5)
            or len(w) > 20  # 超长单词通常是化学名
            for w in words
        )
        if not has_chemical_features and is_generic_examples_heading(text):
            return True
    
    return False


def find_extraction_units(root, all_elements, parent_map, include_other_headings=True):
    """
    分层提取单元识别策略（按优先级顺序处理，避免关键词相互影响）：
    第1层：处理所有 Example 关键词的 heading（排除泛指的"Examples"）
    第2层：处理剩余部分的 Intermediate 关键词
    第3层：处理剩余部分的 Preparation 关键词
    第4层：剩余部分的所有 heading 各自成为提取单元
    
    注意：
    1. 泛指的"Examples"（没有数字）不作为主标题，让其中的Preparation等成为主标题
    2. "Example 1"这样带数字的保留为主标题
    3. General Method不再作为独立的主标题层级，会自然地成为其他section的子标题
    
    Args:
        root: XML根节点
        all_elements: 所有XML元素的列表（按文档顺序）
        parent_map: 元素到父节点的映射
        
    Returns:
        list: 提取单元列表，每个单元格式为：
              {
                  "title": "Example 1",
                  "start_index": 100,  # 内容起始位置（heading之后）
                  "end_index": 200     # 内容结束位置
              }
    """
    
    # 辅助函数：检查heading文本是否包含某个关键词（支持多语言）
    def contains_keyword(heading_text, keyword):
        if not heading_text:
            return False
        
        # 🔥 新增：如果heading文本超过20个词，认为它是段落/摘要而非标题，不匹配任何关键词
        # 真正的提取标题都很短（通常<15词），而长段落可能偶然包含关键词（如 "...a preparation method, an intermediate..."）
        word_count = len(heading_text.split())
        if word_count > 20:
            return False
        
        # 🔥 多语言关键词映射
        multilingual_keywords = {
            'example': {
                'en': [r'\bexample\b', r'\bexamples\b'],
                'de': [r'\bbeispiel\b', r'\bbeispiele\b'],  # 德语
                'fr': [r'\bexemple\b', r'\bexemples\b'],    # 法语
            },
            'intermediate': {
                'en': [r'\bintermediate\b'],
                'de': [r'\bzwischenprodukt\b', r'\bzwischenprodukte\b'],  # 德语
                'fr': [r'\bintermédiaire\b'],  # 法语
            },
            'preparation': {
                'en': [r'\bpreparation\b'],
                'de': [r'\bherstellung\b', r'\bdarstellung\b'],  # 德语
                'fr': [r'\bpréparation\b'],  # 法语
            },
            'embodiment': {
                'en': [r'\bembodiment\b'],
            },
            'synthesis': {
                'en': [r'\bsynthesis\b', r'\bsyntheses\b'],
            },
            'description_num': {
                'en': [r'\bDescription\s+\d+\b'],  # Description 后面跟数字
            },
            'scheme': {
                'en': [r'^Scheme\s+[\dA-Z]'],  # Scheme 1, Scheme A（必须在开头）
            },
        }
        
        # 🔥 对 example 关键词增加位置限制：必须出现在前3个词中
        # 排除 "wherein Z is O, NH, ... For example, the" 这类描述性段落
        # 保留 "Example 1", "Example 334", "Biological Example 1" 等真正的标题
        if keyword == 'example':
            # 🔥 先检查 "Ex." 缩写格式（如 "Ex.1:", "Ex.12:", "Ex. 1"）
            if re.match(r'^Ex\.?\s*\d+', heading_text, re.IGNORECASE):
                return True
            
            words = heading_text.split()
            first_three = ' '.join(words[:3]).lower()
            # 检查所有语言版本的 example 关键词是否出现在前3个词中
            example_patterns_for_position = []
            for lang, patterns in multilingual_keywords['example'].items():
                for pattern in patterns:
                    example_patterns_for_position.append(pattern)
            
            found_in_first_three = False
            for pattern in example_patterns_for_position:
                if re.search(pattern, first_three, re.IGNORECASE):
                    found_in_first_three = True
                    break
            
            if not found_in_first_three:
                return False
            # 通过位置检查后，继续使用标准的多语言匹配逻辑（已经确认在前3词中）
            return True
        
        # 如果关键词在多语言映射中，检查所有语言版本
        if keyword in multilingual_keywords:
            for lang, patterns in multilingual_keywords[keyword].items():
                for pattern in patterns:
                    if re.search(pattern, heading_text, re.IGNORECASE):
                        return True
            return False
        else:
            # 其他关键词正常匹配（英文）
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
    
    # 获取所有heading及其索引（包括真正的heading和伪装成p的heading）
    # 🔥 跟踪最近的真正 <heading> 标签，用于判断 Compound N 伪标题是否应该被抑制
    all_headings = []
    for i, element in enumerate(all_elements):
        # 🔥 判断当前元素是否处于真正 heading 之下：
        # 检查前一个已识别的 heading 是否是真正的 <heading>/<H> 标签
        # 🔥🔥 额外排除泛指性标题（如 EXAMPLES），泛指标题下 Compound N 仍应视为伪标题
        under_real = False
        if all_headings:
            prev_heading_element = all_elements[all_headings[-1][0]]
            if prev_heading_element.tag in ('heading', 'H'):
                prev_heading_text = all_headings[-1][1]  # 已截断/处理过的标题文本
                under_real = not is_generic_section_heading(prev_heading_text)
        
        if is_heading_element(element, under_real_heading=under_real):
            heading_text = extract_text_from_element(element).strip()
            if heading_text:
                # 对于以 "Step N" 或 "Compound N" 开头的伪标题，截断为标题部分
                heading_text = get_pseudo_heading_title(heading_text)
                all_headings.append((i, heading_text))
    
    if not all_headings:
        return []
    
    extraction_units = []
    covered_ranges = []  # 记录已被覆盖的范围 [(start_index, end_index), ...]
    
    print("\n========== 第1层：处理 Example（排除泛指的Examples） ==========")
    # ========== 第1层：处理 Example ==========
    # 🔥 排除泛指的"Examples"（没有数字的复数形式）
    example_indices = [(i, text) for i, text in all_headings 
                      if contains_keyword(text, 'example') and not is_generic_examples_heading(text)]
    
    # 记录被跳过的泛指Examples
    skipped_generic_examples = [(i, text) for i, text in all_headings 
                               if contains_keyword(text, 'example') and is_generic_examples_heading(text)]
    
    if skipped_generic_examples:
        print(f"  跳过 {len(skipped_generic_examples)} 个泛指的'Examples'标题（让其中的Preparation等成为主标题）:")
        for _, text in skipped_generic_examples:
            print(f"    - {text}")
    
    for idx, (heading_idx, heading_text) in enumerate(example_indices):
        start_index = heading_idx
        
        if idx < len(example_indices) - 1:
            # 不是最后一个example，结束于下一个example之前
            end_index = example_indices[idx + 1][0]
        else:
            # 🔥 最后一个example，需要判断后续是否有足够多的 Method/IUPAC 名称
            # 统计后续符合条件的 heading 数量
            qualifying_headings = []
            for next_i, next_text in all_headings:
                if next_i > heading_idx:
                    # 条件：包含 "Method"（区分大小写）或是 IUPAC 名称
                    if has_general_or_method(next_text) or is_iupac_name(next_text):
                        qualifying_headings.append((next_i, next_text))
            
            if len(qualifying_headings) > 3:
                # 后续有超过 3 个符合条件的 heading，扩展到文档末尾
                end_index = len(all_elements)
                print(f"  最后一个 Example，检测到 {len(qualifying_headings)} 个 Method/IUPAC heading，扩展到文档末尾")
            else:
                # 后续符合条件的 heading <= 3，使用标准规则（往后3个heading）
                end_index = calculate_last_end(heading_idx, all_headings, covered_ranges, 
                                              next_keywords=None)
                print(f"  最后一个 Example，检测到 {len(qualifying_headings)} 个 Method/IUPAC heading，使用标准规则")
        
        extraction_units.append({
            "title": heading_text,
            "start_index": start_index + 1,
            "end_index": end_index,
            "layer": 1  # 第1层：Example
        })
        covered_ranges.append((start_index, end_index))
        print(f"  找到 Example: {heading_text}")
    
    print(f"第1层共找到 {len(example_indices)} 个 Example 单元")
    
    # 注意：不再单独识别General Method为主标题
    # General Method会自然地成为其他section（如Preparation）的子标题
    
    print("\n========== 第2层：处理剩余部分的 Intermediate ==========")
    # ========== 第2层：处理剩余部分的 Intermediate ==========
    # 改进：Intermediate的优先级低于Example，需要检查是否紧跟在Example后面
    intermediate_indices_raw = [(i, text) for i, text in all_headings 
                                if contains_keyword(text, 'intermediate') and not is_covered(i, covered_ranges)]
    
    # 过滤掉紧跟在Example heading之后的Intermediate（这些应该作为Example的子标题）
    intermediate_indices = []
    for inter_idx, inter_text in intermediate_indices_raw:
        # 查找前一个heading
        prev_heading_idx = None
        prev_heading_text = None
        for h_idx, h_text in all_headings:
            if h_idx < inter_idx:
                prev_heading_idx = h_idx
                prev_heading_text = h_text
            else:
                break
        
        # 如果前一个heading是Example，且中间没有其他heading，则跳过这个Intermediate
        if prev_heading_text and contains_keyword(prev_heading_text, 'example'):
            has_heading_between = False
            for h_idx, h_text in all_headings:
                if prev_heading_idx < h_idx < inter_idx:
                    has_heading_between = True
                    break
            
            if not has_heading_between:
                print(f"  跳过 Intermediate（作为Example的子标题）: {inter_text[:60]}...")
                continue
        
        intermediate_indices.append((inter_idx, inter_text))
    
    for idx, (heading_idx, heading_text) in enumerate(intermediate_indices):
        start_index = heading_idx
        
        # Intermediate的优先级低于Example，所以要检查下一个Example的位置
        # 不检查is_covered，因为Example已经在covered_ranges中了
        next_example_idx = None
        for e_idx, e_text in all_headings:
            if e_idx > heading_idx and contains_keyword(e_text, 'example'):
                next_example_idx = e_idx
                break
        
        if idx < len(intermediate_indices) - 1:
            # 不是最后一个intermediate
            next_inter_idx = intermediate_indices[idx + 1][0]
            # 选择更近的那个作为end_index
            if next_example_idx is not None:
                end_index = min(next_inter_idx, next_example_idx)
            else:
                end_index = next_inter_idx
        else:
            # 最后一个intermediate
            if next_example_idx is not None:
                # 如果后面有Example，到Example之前结束
                end_index = next_example_idx
            else:
                # 否则查找Preparation，或往后3个heading
                end_index = calculate_last_end(heading_idx, all_headings, covered_ranges, 
                                              next_keywords=['preparation'])
        
        extraction_units.append({
            "title": heading_text,
            "start_index": start_index + 1,
            "end_index": end_index,
            "layer": 2  # 第2层：Intermediate
        })
        covered_ranges.append((start_index, end_index))
        print(f"  找到 Intermediate: {heading_text}")
    
    print(f"第2层共找到 {len(intermediate_indices)} 个 Intermediate 单元")
    
    print("\n========== 第3层：处理剩余部分的 Preparation ==========")
    # ========== 第3层：处理剩余部分的 Preparation ==========
    # 改进：Preparation的优先级低于Example，需要检查是否紧跟在Example后面
    # 🔥 排除以 Step 开头的标题（如 "Step-1: Preparation of ..."）
    # Step 开头的标题只能作为 Preparation 的子标题，不能作为独立提取单元
    def _is_step_title(text):
        """判断标题是否以 Step 开头（如 Step-1, Step 2, Step-3: ...）"""
        return bool(re.match(r'^Step[\s\-]+\d+', text, re.IGNORECASE))
    
    preparation_indices_raw = [(i, text) for i, text in all_headings 
                               if contains_keyword(text, 'preparation') and not is_covered(i, covered_ranges)
                               and not _is_step_title(text)]
    
    # 记录被跳过的 Step 开头的 Preparation
    skipped_step_preparations = [(i, text) for i, text in all_headings 
                                  if contains_keyword(text, 'preparation') and not is_covered(i, covered_ranges)
                                  and _is_step_title(text)]
    if skipped_step_preparations:
        print(f"  跳过 {len(skipped_step_preparations)} 个以Step开头的Preparation（将作为Preparation的子标题）:")
        for _, text in skipped_step_preparations[:5]:
            print(f"    - {text[:80]}...")
        if len(skipped_step_preparations) > 5:
            print(f"    ... 还有 {len(skipped_step_preparations) - 5} 个")
    
    # 过滤掉紧跟在Example heading之后的Preparation（这些应该作为Example的子标题）
    preparation_indices = []
    for prep_idx, prep_text in preparation_indices_raw:
        # 查找前一个heading
        prev_heading_idx = None
        prev_heading_text = None
        for h_idx, h_text in all_headings:
            if h_idx < prep_idx:
                prev_heading_idx = h_idx
                prev_heading_text = h_text
            else:
                break
        
        # 如果前一个heading是Example，且中间没有其他heading，则跳过这个Preparation
        # （它应该作为Example的子标题）
        if prev_heading_text and contains_keyword(prev_heading_text, 'example'):
            # 检查prep_idx和prev_heading_idx之间是否有其他heading
            has_heading_between = False
            for h_idx, h_text in all_headings:
                if prev_heading_idx < h_idx < prep_idx:
                    has_heading_between = True
                    break
            
            if not has_heading_between:
                print(f"  跳过 Preparation（作为Example的子标题）: {prep_text[:60]}...")
                continue
        
        preparation_indices.append((prep_idx, prep_text))
    
    for idx, (heading_idx, heading_text) in enumerate(preparation_indices):
        start_index = heading_idx
        
        # Preparation的优先级低于Example，所以要检查下一个Example的位置
        # 不检查is_covered，因为Example已经在covered_ranges中了
        next_example_idx = None
        for e_idx, e_text in all_headings:
            if e_idx > heading_idx and contains_keyword(e_text, 'example'):
                next_example_idx = e_idx
                break
        
        if idx < len(preparation_indices) - 1:
            # 不是最后一个preparation
            next_prep_idx = preparation_indices[idx + 1][0]
            # 选择更近的那个作为end_index
            if next_example_idx is not None:
                end_index = min(next_prep_idx, next_example_idx)
            else:
                end_index = next_prep_idx
        else:
            # 最后一个preparation
            if next_example_idx is not None:
                # 如果后面有Example，到Example之前结束
                end_index = next_example_idx
            else:
                # 否则往后3个heading
                end_index = calculate_last_end(heading_idx, all_headings, covered_ranges, 
                                              next_keywords=None)
        
        extraction_units.append({
            "title": heading_text,
            "start_index": start_index + 1,
            "end_index": end_index,
            "layer": 3  # 第3层：Preparation
        })
        covered_ranges.append((start_index, end_index))
        print(f"  找到 Preparation: {heading_text}")
    
    print(f"第3层共找到 {len(preparation_indices)} 个 Preparation 单元")
    
    print("\n========== 第3.1层：处理剩余部分的 Embodiment ==========")
    # ========== 第3.1层：处理剩余部分的 Embodiment ==========
    embodiment_indices = [(i, text) for i, text in all_headings 
                          if contains_keyword(text, 'embodiment') and not is_covered(i, covered_ranges)
                          and not re.search(r'\bembodiments\b', text, re.IGNORECASE)]
    
    for idx, (heading_idx, heading_text) in enumerate(embodiment_indices):
        start_index = heading_idx
        
        if idx < len(embodiment_indices) - 1:
            end_index = embodiment_indices[idx + 1][0]
        else:
            end_index = calculate_last_end(heading_idx, all_headings, covered_ranges, next_keywords=None)
        
        extraction_units.append({
            "title": heading_text,
            "start_index": start_index + 1,
            "end_index": end_index,
            "layer": 3.1
        })
        covered_ranges.append((start_index, end_index))
        print(f"  找到 Embodiment: {heading_text}")
    
    print(f"第3.1层共找到 {len(embodiment_indices)} 个 Embodiment 单元")
    
    print("\n========== 第3.2层：处理剩余部分的 Synthesis ==========")
    # ========== 第3.2层：处理剩余部分的 Synthesis ==========
    synthesis_indices = [(i, text) for i, text in all_headings 
                         if contains_keyword(text, 'synthesis') and not is_covered(i, covered_ranges)]
    
    for idx, (heading_idx, heading_text) in enumerate(synthesis_indices):
        start_index = heading_idx
        
        if idx < len(synthesis_indices) - 1:
            end_index = synthesis_indices[idx + 1][0]
        else:
            end_index = calculate_last_end(heading_idx, all_headings, covered_ranges, next_keywords=None)
        
        extraction_units.append({
            "title": heading_text,
            "start_index": start_index + 1,
            "end_index": end_index,
            "layer": 3.2
        })
        covered_ranges.append((start_index, end_index))
        print(f"  找到 Synthesis: {heading_text}")
    
    print(f"第3.2层共找到 {len(synthesis_indices)} 个 Synthesis 单元")
    
    print("\n========== 第3.3层：处理剩余部分的 Description (带数字) ==========")
    # ========== 第3.3层：处理剩余部分的 Description (带数字) ==========
    description_indices = [(i, text) for i, text in all_headings 
                           if contains_keyword(text, 'description_num') and not is_covered(i, covered_ranges)]
    
    for idx, (heading_idx, heading_text) in enumerate(description_indices):
        start_index = heading_idx
        
        if idx < len(description_indices) - 1:
            end_index = description_indices[idx + 1][0]
        else:
            end_index = calculate_last_end(heading_idx, all_headings, covered_ranges, next_keywords=None)
        
        extraction_units.append({
            "title": heading_text,
            "start_index": start_index + 1,
            "end_index": end_index,
            "layer": 3.3
        })
        covered_ranges.append((start_index, end_index))
        print(f"  找到 Description: {heading_text}")
    
    print(f"第3.3层共找到 {len(description_indices)} 个 Description 单元")
    
    print("\n========== 第3.4层：处理剩余部分的 Scheme（带编号） ==========")
    # ========== 第3.4层：处理 Scheme ==========
    # 🔥 匹配 "Scheme 1", "Scheme A" 等带编号的Scheme标题
    # 排除泛指的 "General Synthetic Schemes" 等
    scheme_indices = [(i, text) for i, text in all_headings 
                       if contains_keyword(text, 'scheme') and not is_covered(i, covered_ranges)]
    
    for idx, (heading_idx, heading_text) in enumerate(scheme_indices):
        start_index = heading_idx
        
        if idx < len(scheme_indices) - 1:
            end_index = scheme_indices[idx + 1][0]
        else:
            end_index = calculate_last_end(heading_idx, all_headings, covered_ranges, next_keywords=None)
        
        extraction_units.append({
            "title": heading_text,
            "start_index": start_index + 1,
            "end_index": end_index,
            "layer": 3.4
        })
        covered_ranges.append((start_index, end_index))
        print(f"  找到 Scheme: {heading_text}")
    
    print(f"第3.4层共找到 {len(scheme_indices)} 个 Scheme 单元")
    
    print("\n========== 第3.5层：处理剩余部分的孤立 Step（无父级 Example 的合成步骤） ==========")
    # ========== 第3.5层：处理孤立的 Step ==========
    # 🔥 关键修复：当 Step N headings 出现在 EXPERIMENTALS/Procedures 等泛指章节下，
    #    且没有被任何 Example/Preparation/Intermediate 覆盖时，
    #    将连续的 Step 1..N 组合为一个提取单元
    #    组合规则：Step 1 开始到下一个 Step 1（或非Step heading）之前结束
    def _is_step_heading(text):
        """判断是否是 Step N 类型的 heading"""
        return bool(re.match(r'^(?:Scheme\s+\d+\s*,\s*)?Step[\s\-]+\d+', text, re.IGNORECASE))
    
    def _is_step_1(text):
        """判断是否是 Step 1（一个新的合成序列的开始）"""
        return bool(re.match(r'^(?:Scheme\s+\d+\s*,\s*)?Step[\s\-]+1\b', text, re.IGNORECASE))
    
    uncovered_steps = [(i, text) for i, text in all_headings 
                        if _is_step_heading(text) and not is_covered(i, covered_ranges)]
    
    if uncovered_steps:
        # 按组分割：每当遇到 Step 1 时开始一个新组
        # 或者当两个 Step 之间有非 Step heading 时分组
        step_groups = []  # [(start_step_idx, end_step_idx)]
        current_group_start = 0
        
        for idx in range(1, len(uncovered_steps)):
            curr_i, curr_text = uncovered_steps[idx]
            prev_i, prev_text = uncovered_steps[idx - 1]
            
            # 检查两个step之间是否有非step的heading（被覆盖或未覆盖）
            has_non_step_between = False
            for h_i, h_text in all_headings:
                if prev_i < h_i < curr_i and not _is_step_heading(h_text):
                    has_non_step_between = True
                    break
            
            # 如果是 Step 1 或者中间有非Step heading，开始新组
            if _is_step_1(curr_text) or has_non_step_between:
                step_groups.append((current_group_start, idx - 1))
                current_group_start = idx
        
        # 最后一组
        step_groups.append((current_group_start, len(uncovered_steps) - 1))
        
        # 为每组创建一个提取单元
        for group_start, group_end in step_groups:
            first_step_i = uncovered_steps[group_start][0]
            last_step_i = uncovered_steps[group_end][0]
            
            # 尝试找到组前面最近的非step标题作为组标题
            group_title = None
            for h_i, h_text in reversed(all_headings):
                if h_i < first_step_i and not _is_step_heading(h_text):
                    # 检查这个标题和第一个step之间没有其他非step heading
                    no_other_heading = True
                    for h2_i, h2_text in all_headings:
                        if h_i < h2_i < first_step_i and not _is_step_heading(h2_text):
                            no_other_heading = False
                            break
                    if no_other_heading:
                        group_title = h_text
                    break
            
            if group_title is None:
                group_title = uncovered_steps[group_start][1]
            
            start_index = first_step_i
            
            # 结束位置：下一个不在该组的heading（非step或已覆盖的step）
            end_index = len(all_elements)
            for next_i, next_text in all_headings:
                if next_i > last_step_i:
                    if not _is_step_heading(next_text) or is_covered(next_i, covered_ranges):
                        end_index = next_i
                        break
            
            extraction_units.append({
                "title": group_title,
                "start_index": start_index,  # 包含Step 1本身
                "end_index": end_index,
                "layer": 3.5
            })
            covered_ranges.append((start_index, end_index))
        
        print(f"  合并 {len(uncovered_steps)} 个孤立Step为 {len(step_groups)} 个提取单元")
    
    print(f"第3.5层共处理 {len(uncovered_steps) if uncovered_steps else 0} 个孤立 Step")
    
    print("\n========== 第4层：处理剩余部分的所有heading ==========")
    # ========== 第4层：处理剩余部分的所有heading ==========
    # 🔥 排除 Step 类型的 heading：Step 不应该作为最外层提取单元，
    #    而应该作为 IUPAC 名称等父标题下的子标题
    def _is_step_heading_v2(text):
        """判断是否是 Step N 类型的 heading（支持 Step 1, Step-1, Step-1: 等格式）"""
        return bool(re.match(r'^(?:Scheme\s+\d+\s*,\s*)?Step[\s\-]+\d+', text, re.IGNORECASE))
    
    # 提取所有未被前3层覆盖的heading（排除 Step 类型）
    remaining_headings = [(i, text) for i, text in all_headings 
                         if not is_covered(i, covered_ranges) and not _is_step_heading_v2(text)]
    if not include_other_headings:
        remaining_headings = []
    
    # 记录被跳过的 Step heading
    skipped_step_headings = [(i, text) for i, text in all_headings 
                             if not is_covered(i, covered_ranges) and _is_step_heading_v2(text)]
    if skipped_step_headings:
        print(f"  跳过 {len(skipped_step_headings)} 个 Step heading（将作为子标题处理）:")
        for _, text in skipped_step_headings[:5]:  # 最多显示5个
            print(f"    - {text}")
        if len(skipped_step_headings) > 5:
            print(f"    ... 还有 {len(skipped_step_headings) - 5} 个")
    
    for idx, (heading_idx, heading_text) in enumerate(remaining_headings):
        start_index = heading_idx
        
        # 结束于下一个非Step heading之前（无论是否已被覆盖），或文档末尾
        # 🔥 注意：Step heading 不应该截断当前 heading 的范围
        # 在 all_headings 中找到下一个非 Step 的 heading
        next_heading_idx = None
        for next_i, next_text in all_headings:
            if next_i > heading_idx:
                # 🔥 跳过 Step heading，它们不应该截断当前提取单元的范围
                if _is_step_heading_v2(next_text) and not is_covered(next_i, covered_ranges):
                    continue
                next_heading_idx = next_i
                break
        
        if next_heading_idx is not None:
            end_index = next_heading_idx
        else:
            end_index = len(all_elements)
        
        extraction_units.append({
            "title": heading_text,
            "start_index": start_index + 1,
            "end_index": end_index,
            "layer": 4  # 第4层：其他heading
        })
        covered_ranges.append((start_index, end_index))
        print(f"  找到其他 heading: {heading_text}")
    
    print(f"第4层共找到 {len(remaining_headings)} 个其他 heading 单元")
    
    # 按层级优先排序（layer从小到大），同层级内按start_index排序
    # 这样确保高优先级的单元先处理，避免内容被低优先级单元先占用
    extraction_units.sort(key=lambda x: (x.get('layer', 99), x['start_index']))
    
    print(f"\n总计: {len(extraction_units)} 个提取单元\n")
    
    return extraction_units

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

class DTDResolver(ET.Resolver):
    """精简版 DTD 解析器 - 支持扁平化的 DTD 目录结构"""
    
    def __init__(self, dtd_path, entities_path=None, project_root=None):
        """
        初始化 DTD 解析器
        
        Args:
            dtd_path: DTD 文件目录（dtds/）
            entities_path: 实体文件目录（entities/）
            project_root: 项目根目录
        """
        self.dtd_path = Path(dtd_path).resolve()
        self.shared_path = self.dtd_path / "shared"  # 共享 DTD 目录
        
        # 设置实体文件路径
        if entities_path:
            self.entities_path = Path(entities_path).resolve()
        elif project_root:
            self.entities_path = Path(project_root).resolve() / "entities"
        else:
            self.entities_path = None
        
        # 常见实体文件名列表
        self.common_entity_files = {
            'isonum.ent', 'isoamsa.ent', 'isoamsb.ent', 'isoamsc.ent', 'isoamsn.ent',
            'isoamso.ent', 'isoamsr.ent', 'isogrk1.ent', 'isogrk2.ent', 'isogrk3.ent',
            'isogrk4.ent', 'isomfrk.ent', 'isomopf.ent', 'isomscr.ent', 'isotech.ent',
            'isobox.ent', 'isocyr1.ent', 'isocyr2.ent', 'isodia.ent', 'isolat1.ent',
            'isolat2.ent', 'isopub.ent', 'uspto.ent', 'mmlalias.ent', 'mmlextra.ent'
        }

    def resolve(self, system_url, _public_id, context):
        """
        精简版解析逻辑：
        1. 提取文件名
        2. .ent 文件 -> 先查 entities/，再查 dtds/
        3. .dtd 文件 -> 先查 dtds/shared/，再查 dtds/
        """
        # 标准化路径并提取文件名
        filename = Path(system_url.replace('\\', '/')).name
        
        # 处理 .ent 实体文件
        if filename.endswith('.ent'):
            # 1. 优先查找 entities/ 目录（通用实体）
            if filename in self.common_entity_files and self.entities_path:
                ent_path = self.entities_path / filename
                if ent_path.exists():
                    return self.resolve_filename(str(ent_path), context)
            
            # 2. 查找 dtds/ 目录（DTD 专属实体，如 pap-v16-2002-01-01.ent）
            ent_path = self.dtd_path / filename
            if ent_path.exists():
                return self.resolve_filename(str(ent_path), context)
        
        # 处理 .dtd 文件
        elif filename.endswith('.dtd'):
            # 1. 优先查找 dtds/shared/ 目录（共享 DTD）
            if self.shared_path.exists():
                shared_dtd = self.shared_path / filename
                if shared_dtd.exists():
                    return self.resolve_filename(str(shared_dtd), context)
            
            # 2. 查找 dtds/ 根目录（主 DTD 文件）
            dtd_file = self.dtd_path / filename
            if dtd_file.exists():
                return self.resolve_filename(str(dtd_file), context)
        
        return None


def extract_examples_from_xml(xml_file_path, include_other_headings=True):
    """
    从XML文件中提取所有提取单元内容
    支持的关键词：Example, Preparation, Intermediate, Scheme, Experimental Procedures
    
    Args:
        xml_file_path: XML文件路径
        
    Returns:
        list: 提取单元列表，格式为[{"title":"","content":""}]
    """
    print(f"正在处理文件: {xml_file_path}")
    
    try:
        # 🔥 获取项目根目录（基于当前脚本文件位置）
        # 当前文件: src/dianshi_rxndb/processors/text/xml_parser.py
        # 项目根目录由公共资源路径定义
        current_file = Path(__file__).resolve()
        project_root = REPO_ROOT
        
        # 解析XML文件
        with open(xml_file_path, 'r') as f:
            doc = f.read()
        doc = replace_missing_ents(doc)
        
        parser_args = {
            "load_dtd": True,
            "resolve_entities": True,
            "ns_clean": True,
            "huge_tree": True,
            "collect_ids": False,
        }
        
        # 🔥 统一使用 dtds/ 目录（支持专利申请和授权专利两种DTD格式）
        dtd_path = project_root / "dtds"
        entities_path = project_root / "entities"
        
        # 检查路径是否存在
        if not dtd_path.exists():
            print(f"  错误: dtds目录不存在: {dtd_path}")
            return []
        if not entities_path.exists():
            print(f"  警告: entities目录不存在: {entities_path}")
        else:
            print(f"  [DTD] 使用DTD目录: {dtd_path}")
            print(f"  [DTD] 使用实体目录: {entities_path}")
        
        # 使用 lxml 解析器（支持完整的 DTD 和实体解析）
        parser = ET.XMLParser(**parser_args)
        parser.resolvers.add(DTDResolver(dtd_path, entities_path, project_root))
        
        try:
            tree = ET.parse(BytesIO(doc.encode("utf8")), parser)
        except (ET.XMLSyntaxError, OSError) as error:
            # Keep the local branch's support for historical documents whose
            # external DTD is missing, without recovering malformed XML.
            if not any('failed to load' in str(entry).lower() for entry in parser.error_log):
                raise
            import html
            without_dtd = re.sub(r'<!DOCTYPE[^>]*(?:\[[\s\S]*?\]\s*)?>', '', doc, count=1)
            without_dtd = re.sub(r'&[A-Za-z][A-Za-z0-9]+;', lambda m: html.unescape(m.group()), without_dtd)
            tree = ET.parse(BytesIO(without_dtd.encode('utf8')),
                            ET.XMLParser(load_dtd=False, resolve_entities=False, huge_tree=True))
        root = tree.getroot()
        # Legacy application XML uses aliases of the same heading/paragraph tags.
        if root.tag.lower() in ('patdoc', 'patent-application-publication'):
            descriptions = [elem for elem in root.iter() if isinstance(elem.tag, str)
                            and elem.tag.lower() in ('detdesc', 'subdoc-description')]
            if descriptions:
                root = descriptions[0]
            for elem in root.iter():
                if isinstance(elem.tag, str):
                    elem.tag = {'h': 'heading', 'para': 'p', 'paragraph': 'p'}.get(elem.tag.lower(), elem.tag)

        
        # 获取所有元素（按文档顺序）
        all_elements = list(root.iter())
        
        # 创建元素到行号的映射（lxml 支持 sourceline 属性）
        element_to_line = {}
        for elem in all_elements:
            if hasattr(elem, 'sourceline') and elem.sourceline is not None:
                element_to_line[id(elem)] = elem.sourceline
        
        # 🔥 创建元素 id -> all_elements 索引的映射（用于高效标记后代元素为已处理）
        element_id_to_index = {id(elem): i for i, elem in enumerate(all_elements)}
        
        if element_to_line:
            print(f"  成功记录 {len(element_to_line)} 个元素的源文件行号")
        else:
            print(f"  警告：未能获取源文件行号")
        
        # 建立父节点映射
        parent_map = build_parent_map(root)
        
        # ========== 第一步：查找所有提取单元（独立函数） ==========
        extraction_units = find_extraction_units(root, all_elements, parent_map, include_other_headings=include_other_headings)
        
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
            
            # 🔥 检查起始heading是否是被截断的伪标题（如 "Compound 2: Ethyl vinyl ketone..."）
            # 如果是，将剩余内容作为第一个content项
            unit_heading_element = all_elements[unit_heading_index]
            full_heading_text = extract_text_from_element(unit_heading_element).strip()
            if full_heading_text and title != full_heading_text:
                # 标题被截断了，将剩余部分作为内容
                # 🔥 使用按物理行拆分的方式提取，保留行号信息
                heading_lines, heading_line_nums = extract_text_lines_from_element(unit_heading_element)
                if heading_lines:
                    # 第一行可能包含标题部分，需要去掉标题前缀
                    first_line = heading_lines[0]
                    remaining_start = len(title)
                    if remaining_start < len(first_line):
                        first_remaining = first_line[remaining_start:].lstrip(':').strip()
                        if first_remaining:
                            heading_lines[0] = first_remaining
                        else:
                            heading_lines = heading_lines[1:]
                            heading_line_nums = heading_line_nums[1:]
                    else:
                        # 标题占满了第一行，从第二行开始
                        heading_lines = heading_lines[1:]
                        heading_line_nums = heading_line_nums[1:]
                    
                    if heading_lines:
                        content_item = {"content": heading_lines, "source_lines": heading_line_nums}
                        content_list.append(content_item)
            
            # 🔥 判断当前提取单元的标题是否来自真正的 <heading> 标签
            # 如果是，则 Compound N 开头的 <p> 不应被视为伪标题/子标题
            # 🔥🔥 但泛指性标题（如 EXAMPLES）除外，其下的 Compound N 仍应视为伪标题
            unit_under_real_heading = (
                unit_heading_element.tag in ('heading', 'H')
                and not is_generic_section_heading(title)
            )
            
            # 收集这个范围内的所有heading和<p>标签（按文档顺序）
            for j in range(start_index, end_index):
                # 跳过已经被处理过的元素
                if j in processed_elements:
                    continue
                
                element = all_elements[j]
                elem_id = id(element)  # 🔥 获取元素ID用于查找行号
                elem_line = element_to_line.get(elem_id, None)  # 🔥 获取元素的源文件行号
                
                # 收集heading元素（包括真正的heading和伪装成p的heading）
                # 只要不是当前提取单元的起始heading，都作为子标题
                # 🔥 传递 under_real_heading 参数：如果当前提取单元标题来自真正的 heading，
                #    则 Compound N 开头的 <p> 不被视为伪标题
                if is_heading_element(element, under_real_heading=unit_under_real_heading):
                    full_text = extract_text_from_element(element)
                    # 对于以 "Step N" 或 "Compound N" 开头的伪标题，截断为标题部分
                    heading_text = get_pseudo_heading_title(full_text) if full_text else full_text
                    if heading_text and j != unit_heading_index:
                        # 截断过长的子标题
                        heading_text = truncate_long_title(heading_text, MAX_TITLE_TOKENS)
                        # title总是作为新元素添加，🔥 同时记录源文件行号
                        title_item = {"title": [heading_text]}
                        if elem_line is not None:
                            title_item["source_lines"] = [elem_line]
                        content_list.append(title_item)
                        print(f"  找到子标题: {heading_text}")
                        
                        # 🔥 如果标题被截断了（如 "Compound 2: xxx..." -> "Compound 2"），
                        # 将剩余的文本作为内容添加，避免丢失反应描述
                        # 使用按物理行拆分的方式提取，保留行号信息
                        if full_text and heading_text != full_text.strip():
                            sub_lines, sub_line_nums = extract_text_lines_from_element(element)
                            if sub_lines:
                                # 第一行可能包含标题部分，需要去掉标题前缀
                                first_line = sub_lines[0]
                                remaining_start = len(heading_text)
                                if remaining_start < len(first_line):
                                    first_remaining = first_line[remaining_start:].lstrip(':').strip()
                                    if first_remaining:
                                        sub_lines[0] = first_remaining
                                    else:
                                        sub_lines = sub_lines[1:]
                                        sub_line_nums = sub_line_nums[1:]
                                else:
                                    sub_lines = sub_lines[1:]
                                    sub_line_nums = sub_line_nums[1:]
                                
                                if sub_lines:
                                    content_item = {"content": sub_lines, "source_lines": sub_line_nums}
                                    content_list.append(content_item)
                        
                        processed_elements.add(j)  # 标记为已处理
                        continue  # 🔥 跳过后续的<p>标签检查，避免重复处理
                
                # 收集<p>、<PARA>、<paragraph>或<li>标签（排除那些伪装成heading的标签）
                # 支持四种格式：
                # 1. 新格式：<p>标签（专利申请格式）
                # 2. 旧格式：<PARA>标签（旧专利申请格式）
                # 3. 授权格式：<paragraph>标签（授权专利格式）
                # 4. 列表格式：<li>标签（列表项内容）
                elif (element.tag == 'p' or element.tag == 'PARA' or element.tag == 'paragraph' or element.tag == 'li') and not is_pseudo_heading(element, under_real_heading=unit_under_real_heading):
                    # 检查1：是否嵌套在需要跳过的父标签中
                    if is_p_in_skip_parent(element, parent_map):
                        continue
                    
                    # 检查2：标签内是否包含禁止的复杂子元素
                    # 允许sub、sup等简单内联标签，但禁止chemistry、table等复杂标签
                    if has_forbidden_child_elements(element):
                        continue
                    
                    # 🔥 按物理行提取标签的文本，每行一个 list 元素
                    p_lines, p_line_nums = extract_text_lines_from_element(element)
                    
                    # 提取所有chemistry标签的num属性（如果存在）
                    chemistry_nums = extract_chemistry_nums(element)
                    
                    # 如果有文本内容，先添加文本，🔥 同时记录源文件行号（按物理行）
                    if p_lines:
                        content_item = {"content": p_lines, "source_lines": p_line_nums}
                        content_list.append(content_item)
                    
                    # 为每个chemistry num创建一个单独的项，🔥 同时记录源文件行号
                    for num in chemistry_nums:
                        num_item = {"num": num}
                        if elem_line is not None:
                            num_item["source_lines"] = [elem_line]
                        content_list.append(num_item)
                    
                    # 只要处理了这个<p>标签（无论是文本还是num），就标记为已处理
                    # 🔥 同时标记所有后代元素为已处理，避免嵌套的 <li> 等被重复提取
                    if p_lines or chemistry_nums:
                        processed_elements.add(j)  # 标记当前元素
                        for desc in element.iter():
                            desc_id = id(desc)
                            if desc_id in element_id_to_index:
                                processed_elements.add(element_id_to_index[desc_id])
            
            # 创建提取单元字典；过滤空列表和过长列表
            if len(content_list) == 0:
                print(f"  跳过空内容单元: {title}")
            else:
                # 🔥 检查title是否包含关键词（支持多语言）
                title_lower = title.lower()
                # 英文关键词（compound/synthesis 需要位置检查，但这里用于判断是否跳过长列表，
                # 所以直接包含即可——如果标题含有这些词，即使位置靠后也不要跳过）
                # 🔥 注意：step 不在此列表中，因为 Step 不应该作为最外层标题
                en_keywords = ['example', 'intermediate', 'preparation', 'embodiment', 'synthesis', 'syntheses', 'compound', 'compounds', 'description']
                # 德语关键词
                de_keywords = ['beispiel', 'beispiele', 'zwischenprodukt', 'zwischenprodukte', 'herstellung', 'darstellung']
                # 法语关键词
                fr_keywords = ['exemple', 'exemples', 'intermédiaire', 'préparation']
                # 合并所有语言的关键词
                all_keywords = en_keywords + de_keywords + fr_keywords
                has_keywords = any(keyword in title_lower for keyword in all_keywords)
                
                # 检查是否有包含 num 字段的内容（chemistry 标签）
                has_chemistry_num = any(isinstance(item, dict) and 'num' in item for item in content_list)
                
                # 如果title不包含关键词且没有chemistry num，则检查content长度限制（在合并前检查）
                if not has_keywords and not has_chemistry_num and len(content_list) > 5:
                    print(f"  跳过内容项超过5的单元: {title}（{len(content_list)} 项）")
                else:
                    # 合并相邻的content元素
                    content_list = merge_adjacent_content(content_list)
                    
                    # 🔴 截断过长的主标题（防止后续处理中出现 token 溢出）
                    title = truncate_long_title(title, MAX_TITLE_TOKENS)
                    
                    # 🔴 不在提取阶段移除末尾的 title/num，保留所有内容
                    # 移除操作推迟到后续的 ensure_content_ending 函数中统一处理
                    example = {
                        "title": title,
                        "content": content_list
                    }
                    examples.append(example)
                    print(f"  提取到 {len(content_list)} 个内容项（heading + p标签，合并后）")
        
        print(f"总共提取到 {len(examples)} 个提取单元\n")
        
        # 🔥 新格式下不再需要 P_TAG 清理（content 已经是 List[str]，不使用 P_TAG 分隔）
        # 但为了兼容性，仍然检查并清理可能残留的 P_TAG（来自旧格式数据）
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
        
    except Exception as e:
        # 兼容 lxml 和标准库的异常
        error_name = type(e).__name__
        if "Parse" in error_name or "XML" in error_name:
            print(f"XML解析错误: {str(e)}")
            raise
        else:
            print(f"处理文件时出错: {str(e)}")
            import traceback
            traceback.print_exc()
            raise


def process_directory(directory_path, output_file=None):
    """
    处理目录中的所有XML文件
    
    Args:
        directory_path: 目录路径
        output_file: 输出JSON文件路径（可选）
    """
    directory = Path(directory_path)
    
    if not directory.exists():
        print(f"错误：目录不存在 - {directory_path}")
        return
    
    # 查找所有XML文件
    xml_files = list(directory.glob("*.XML")) + list(directory.glob("*.xml"))
    
    if not xml_files:
        print(f"错误：目录中没有找到XML文件 - {directory_path}")
        return
    
    print(f"找到 {len(xml_files)} 个XML文件\n")
    print("=" * 80)
    
    # 存储所有文件的结果
    all_results = {}
    
    # 处理每个XML文件
    for xml_file in xml_files:
        examples = extract_examples_from_xml(str(xml_file))
        if examples:
            all_results[xml_file.name] = examples
        print("=" * 80)
    
    # 输出结果
    if output_file:
        output_path = Path(output_file)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2)
        print(f"\n结果已保存到: {output_file}")
        print(f"总共处理了 {len(xml_files)} 个文件，提取了 {sum(len(v) for v in all_results.values())} 个提取单元")
    
    return all_results


def process_single_file(xml_file_path, output_file=None):
    """
    处理单个XML文件
    
    Args:
        xml_file_path: XML文件路径
        output_file: 输出JSON文件路径（可选）
    """
    examples = extract_examples_from_xml(xml_file_path)
    
    if not examples:
        print("警告：没有提取到任何提取单元内容")
        return None
    
    # 🔥 应用过滤规则（与process_xml_file保持一致）
    print("\n" + "=" * 80)
    print("应用过滤规则...")
    print("=" * 80)
    examples = filter_sections_by_title(examples)
    print(f"过滤后剩余 {len(examples)} 个 sections")
    print("=" * 80 + "\n")
    
    if not examples:
        print("警告：过滤后没有剩余任何 section")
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


def count_words(text: str) -> int:
    """计算文本中的单词数量（按空格分隔）"""
    if not text or not text.strip():
        return 0
    return len(text.strip().split())


def has_required_keywords(text: str) -> bool:
    """检查文本是否包含必需的关键词
    
    - compound/synthesis：必须是标题的第1个词
    - 其他关键词：只要出现即可
    """
    if not text:
        return False
    text_lower = text.lower()
    # 基础关键词（直接匹配即可）
    # 🔥 注意：step 不在此列表中，因为 Step 不应该作为最外层标题
    keywords = ['example', 'preparation', 'intermediate', 'embodiment']
    if any(keyword in text_lower for keyword in keywords):
        return True
    # 🔥 Compound/Synthesis：必须是第1个词
    first_word = text.split()[0].lower().rstrip(':.') if text.split() else ''
    if first_word in ('compound', 'compounds', 'synthesis', 'syntheses'):
        return True
    # 检查 "Description" 后跟数字
    if re.search(r'\bDescription\s+\d+\b', text, re.IGNORECASE):
        return True
    return False


def has_general_or_method(text: str) -> bool:
    """检查文本是否包含 General 或 Method（区分大小写）"""
    if not text:
        return False
    # 区分大小写，使用单词边界匹配
    import re
    return bool(re.search(r'\b(General|Method)\b', text))


def has_synthesis_of(text: str) -> bool:
    """检查文本是否包含 'Synthesis of'（不区分大小写）"""
    if not text:
        return False
    import re
    return bool(re.search(r'\bSynthesis\s+of\b', text, re.IGNORECASE))


def is_keyword_at_start(text: str) -> bool:
    """
    检查关键词是否是标题的第1个或第2个词（compound/synthesis 也包含在内）
    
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
    # 🔥 注意：step 不在此列表中，因为 Step 不应该作为最外层标题
    keywords = ['example', 'preparation', 'intermediate', 'synthesis', 'syntheses', 
                'embodiment', 'compound', 'compounds', 'description']
    for i in range(min(2, len(words))):
        word_lower = words[i].lower().rstrip(':')  # 移除可能的冒号
        if word_lower in keywords:
            return True
    
    return False


def is_iupac_name(text: str) -> bool:
    """
    判断文本是否可能是 IUPAC 化学名称
    
    IUPAC 名称的特征：
    1. 包含化学基团前缀：methyl, ethyl, propyl, butyl, phenyl, hydroxy, amino, chloro, fluoro, bromo, iodo, nitro, cyano 等
    2. 包含位置数字和连字符：如 2-, 3-, 4-, 1,2-, 1,3- 等
    3. 包含化学键描述：yl, ane, ene, yne, oate, amide, benzene 等后缀
    4. 通常包含方括号或圆括号来表示取代基
    5. 包含 tert-, cis-, trans-, sec- 等立体化学描述
    
    Args:
        text: 待判断的文本
        
    Returns:
        bool: 是否可能是 IUPAC 名称
    """
    if not text or not text.strip():
        return False
    
    import re
    
    # 化学基团和前缀（常见的有机化学命名组分）
    chemical_prefixes = [
        r'\bmethyl\b', r'\bethyl\b', r'\bpropyl\b', r'\bbutyl\b', r'\bpentyl\b', r'\bhexyl\b',
        r'\bphenyl\b', r'\bbenzyl\b', r'\bhydroxy\b', r'\bamino\b', r'\bnitro\b', 
        r'\bchloro\b', r'\bfluoro\b', r'\bbromo\b', r'\biodo\b', r'\bcyano\b',
        r'\bcarboxy\b', r'\bsulfonyl\b', r'\bpyridyl\b', r'\bpyrimidinyl\b',
        r'\btert-\b', r'\bsec-\b', r'\bcis-\b', r'\btrans-\b', r'\biso-\b'
    ]
    
    # 化学后缀（表示化学键或官能团）
    chemical_suffixes = [
        r'ane\b', r'ene\b', r'yne\b', r'oate\b', r'amide\b', r'amine\b',
        r'benzene\b', r'pyridine\b', r'pyrimidine\b', r'oxazole\b', r'thiazole\b',
        r'one\b', r'ol\b', r'al\b', r'oic\b', r'yl\b'
    ]
    
    # 检查是否包含化学基团前缀
    prefix_count = sum(1 for pattern in chemical_prefixes if re.search(pattern, text, re.IGNORECASE))
    
    # 检查是否包含化学后缀
    suffix_count = sum(1 for pattern in chemical_suffixes if re.search(pattern, text, re.IGNORECASE))
    
    # 检查是否包含位置数字（如 2-, 3,4-, [3-(等）
    has_position_numbers = bool(re.search(r'\d+[-,\[\(]', text))
    
    # 检查是否包含方括号或多层括号（IUPAC 名称常用）
    has_brackets = '[' in text or '(' in text
    
    # 判断规则：
    # 1. 至少包含 2 个化学前缀或后缀
    # 2. 包含位置数字
    # 3. 包含括号
    # 满足以上任意 2 个条件，认为是 IUPAC 名称
    
    chemical_feature_count = prefix_count + suffix_count
    conditions_met = 0
    
    if chemical_feature_count >= 2:
        conditions_met += 1
    if has_position_numbers:
        conditions_met += 1
    if has_brackets:
        conditions_met += 1
    
    return conditions_met >= 2


def has_procedure_or_method_or_general(text: str) -> bool:
    """检查文本是否包含 Procedure、Method 或 General（不区分大小写，必须是完整单词）"""
    if not text:
        return False
    import re
    # 匹配 Procedure、Method 或 General（不区分大小写）
    return bool(re.search(r'\b(Procedure|Method|General)\b', text, re.IGNORECASE))


def filter_sections_by_title(sections: List[Dict]) -> List[Dict]:
    """
    过滤最外层的 sections：
    1. title 必须包含 example、preparation、intermediate、embodiment、synthesis/syntheses、description+数字（基础规则）
    2. 或者包含 Procedure、Method 或 General（不区分大小写），长度 <= 30 词
    3. 或者包含 'Synthesis of'（不区分大小写），长度 <= 30 词
    4. 或者是 IUPAC 名称，长度 <= 5 词
    5. 基础规则的标题长度 <= 30 词（如果关键词在开头）
    
    Args:
        sections: section 列表
        
    Returns:
        List[Dict]: 过滤后的 section 列表
    """
    filtered_sections = []
    removed_count = 0
    
    for section in sections:
        title = section.get('title', '')
        word_count = count_words(title)
        
        # 规则1：包含基础关键词（compound/synthesis必须是第1个词）
        has_keywords = has_required_keywords(title) or has_synthesis_of(title)
        if has_keywords:
            # 如果关键词是第1个或第2个词，放宽词数限制到30（因为可能包含长化学名称）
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
        
        # 规则2：包含 Procedure、Method 或 General（不区分大小写）
        if has_procedure_or_method_or_general(title):
            if word_count <= 30:
                filtered_sections.append(section)
                print(f"  [Filter] 保留 section（包含 Procedure/Method/General，{word_count} 词）: {title[:60]}...")
            else:
                print(f"  [Filter] 删除 section（包含 Procedure/Method/General 但过长 {word_count} 词 > 30）: {title[:60]}...")
                removed_count += 1
            continue
        
        # 规则3：包含 'Synthesis of'（不区分大小写）
        if has_synthesis_of(title):
            if word_count <= 30:
                filtered_sections.append(section)
                print(f"  [Filter] 保留 section（包含 Synthesis of，{word_count} 词）: {title[:60]}...")
            else:
                print(f"  [Filter] 删除 section（包含 Synthesis of 但过长 {word_count} 词 > 30）: {title[:60]}...")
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
    
    Args:
        section: section 字典
        
    Returns:
        Dict: 过滤后的 section
    """
    content_list = section.get('content', [])
    if not content_list:
        return section
    
    filtered_content = []
    skip_until_next_title = False
    removed_count = 0
    
    for i, item in enumerate(content_list):
        # 如果是 title
        if 'title' in item and 'content' not in item:
            title_text = item['title']
            word_count = count_words(title_text)
            
            if word_count > 20:
                # 标题过长，跳过该 title 及其后面的 content
                print(f"    [Filter] 删除子标题（{word_count} 词 > 20）: {title_text[:60]}...")
                skip_until_next_title = True
                removed_count += 1
                continue
            else:
                # 标题符合条件，停止跳过
                skip_until_next_title = False
                filtered_content.append(item)
        else:
            # 如果是 content 或其他类型
            if not skip_until_next_title:
                filtered_content.append(item)
            # 否则跳过该 content（因为它属于被删除的 title）
    
    if removed_count > 0:
        print(f"  [Filter] Section '{section.get('title', '')[:40]}...' 删除了 {removed_count} 个过长子标题及其内容")
    
    # 更新 section 的 content
    section['content'] = filtered_content
    return section


def filter_sections_by_content_length(sections: List[Dict]) -> List[Dict]:
    """
    过滤没有实际内容或内容过短的 sections：
    1. 如果 content_list 中没有任何 'content' 字段（只有 num、title 等），删除该 section
    2. 如果所有 content 内容的总字符串长度 < 50，删除该 section
    
    Args:
        sections: section 列表
        
    Returns:
        List[Dict]: 过滤后的 section 列表
    """
    filtered_sections = []
    removed_count = 0
    
    for section in sections:
        title = section.get('title', '')
        content_list = section.get('content', [])
        
        if not content_list:
            # 空 content_list，删除
            print(f"  [Filter] 删除 section（content_list 为空）: {title[:60]}...")
            removed_count += 1
            continue
        
        # 提取所有 content 字段的内容
        all_content_texts = []
        for item in content_list:
            if isinstance(item, dict) and 'content' in item:
                content_text = item['content']
                if isinstance(content_text, str):
                    all_content_texts.append(content_text)
        
        # 检查是否有 content 数据
        if not all_content_texts:
            # 没有任何 content 字段
            print(f"  [Filter] 删除 section（无 content 数据）: {title[:60]}...")
            removed_count += 1
            continue
        
        # 计算总字符串长度
        total_length = sum(len(text) for text in all_content_texts)
        
        if total_length < 50:
            # content 总长度过短
            print(f"  [Filter] 删除 section（content 总长度 {total_length} < 50）: {title[:60]}...")
            removed_count += 1
            continue
        
        # 通过过滤条件
        filtered_sections.append(section)
    
    if removed_count > 0:
        print(f"[Filter] 共删除 {removed_count} 个内容为空或过短的 section")
    
    return filtered_sections


def process_xml_file(input_file: Path, output_dir: Path, enable_token_split: bool = True, include_other_headings=True) -> Path:
    """
    处理XML文件，将其转换为结构化的JSON格式（适配pipeline接口）
    
    Args:
        input_file: 输入的XML文件路径
        output_dir: 输出目录路径
        enable_token_split: 是否启用 token 分割（默认启用）
        
    Returns:
        输出文件路径
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        # 调用原有的处理函数
        examples = extract_examples_from_xml(str(input_file), include_other_headings=include_other_headings)
        
        if not examples:
            print("警告：没有提取到任何提取单元内容，将创建空的 JSON 文件")
            # 创建输出文件路径
            output_file = output_dir / f"{input_file.stem}.json"
            # 保存空列表
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump([], f, ensure_ascii=False, indent=2)
            print(f"XML处理完成，结果保存到: {output_file}（空列表）")
            return output_file
        
        # 🔥 第零步：过滤谱图内容（NMR等）
        print("\n" + "=" * 80)
        print("第零步：过滤谱图相关内容（NMR等长段落）")
        print("=" * 80)
        examples = filter_spectroscopy_in_sections(examples)
        print("=" * 80 + "\n")
        
        if not examples:
            print("警告：过滤后没有剩余任何 section，将创建空的 JSON 文件")
            # 创建输出文件路径
            output_file = output_dir / f"{input_file.stem}.json"
            # 保存空列表
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump([], f, ensure_ascii=False, indent=2)
            print(f"XML处理完成，结果保存到: {output_file}（空列表）")
            return output_file
        
        # 🔥 第零点五步：合并连续的 num 块
        print("\n" + "=" * 80)
        print("第零点五步：合并连续的 num 块（用斜杠分隔）")
        print("=" * 80)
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
            print("警告：过滤后没有剩余任何 section，将创建空的 JSON 文件")
            # 创建输出文件路径
            output_file = output_dir / f"{input_file.stem}.json"
            # 保存空列表
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump([], f, ensure_ascii=False, indent=2)
            print(f"XML处理完成，结果保存到: {output_file}（空列表）")
            return output_file
        
        # 如果启用 token 分割，对所有 section 进行分割
        if enable_token_split:
            print("\n" + "=" * 80)
            print("开始进行 Token 分割优化（Stage1 预处理）...")
            print("=" * 80)
            examples = split_all_sections_by_tokens(examples)
            print("=" * 80 + "\n")
        else:
            # 即使不启用 token 分割，也要确保所有 section 都以 content 结尾
            print("\n[Ensure Content End] 检查所有 section 是否以 content 结尾...")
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
        
        # 🔥 检查 token 分割后是否为空
        if not examples:
            print("警告：token 分割后没有剩余任何 section，将创建空的 JSON 文件")
            # 创建输出文件路径
            output_file = output_dir / f"{input_file.stem}.json"
            # 保存空列表
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump([], f, ensure_ascii=False, indent=2)
            print(f"XML处理完成，结果保存到: {output_file}（空列表）")
            return output_file
        
        # 创建输出文件路径
        output_file = output_dir / f"{input_file.stem}.json"
        
        # 保存结果
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(examples, f, ensure_ascii=False, indent=2)
        
        print(f"XML处理完成，结果保存到: {output_file}")
        print(f"总计 {len(examples)} 个 section（已优化分割）")
        return output_file
        
    except Exception as e:
        print(f"处理XML文件时发生错误: {e}")
        raise


if __name__ == "__main__":
    import sys
    
    print("=" * 80)
    print("专利XML文件提取单元提取工具")
    print("支持关键词：Example, Preparation, Intermediate, Scheme, Experimental Procedures")
    print("=" * 80)
    print()
    
    # 使用示例
    if len(sys.argv) < 2:
        print("使用方法:")
        print("  处理单个文件: python extract_examples.py <xml_file_path> [output_json_file]")
        print("  处理目录: python extract_examples.py <directory_path> [output_json_file]")
        print()
        print("示例:")
        print("  python extract_examples.py /path/to/patent.XML")
        print("  python extract_examples.py /path/to/patent.XML output.json")
        print("  python extract_examples.py /path/to/directory/ output.json")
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

