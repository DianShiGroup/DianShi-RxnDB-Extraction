#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
USPTO旧格式固定宽度文本文件提取单元提取脚本

功能：从USPTO旧格式固定宽度文本文件中提取所有包含指定关键词的提取单元内容
支持的关键词：Example, Preparation, Intermediate, Scheme, Experimental Procedures
输入：USPTO旧格式固定宽度文本文件路径（以PATN开头）
输出：包含所有提取单元的列表，格式为[{"title":"","content":""}]

USPTO旧格式特点：
- 固定宽度文本格式，以PATN开头
- 使用固定宽度标签：PAC（标题）、PAR（段落）、PA1（段落项）、TBL（表格）等
- 标签后跟空格，然后是内容
"""

import re
import json
from pathlib import Path
from typing import List, Dict, Tuple

# 从 XML 处理器中导入 token 分割相关函数和 P_TAG 处理
from .markdown_processor_xml import (
    split_all_sections_by_tokens,
    merge_adjacent_content,
    truncate_long_title,
    MAX_TITLE_TOKENS,
    P_TAG,  # 🔥 导入特殊标记
    smart_replace_ptag  # 🔥 导入智能替换函数
)


def detect_patn_format(file_path):
    """
    检测文件是否是USPTO旧格式固定宽度文本文件
    
    Args:
        file_path: 文件路径
        
    Returns:
        bool: 是否是PATN格式
    """
    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            first_line = f.readline().strip()
            return first_line.startswith('PATN')
    except Exception:
        return False


def parse_patn_line(line: str) -> Tuple[str, str]:
    """
    解析PATN格式的一行
    
    Args:
        line: 原始行
        
    Returns:
        tuple: (tag, content) 标签和内容，如果格式不匹配返回 (None, None)
    """
    line = line.rstrip('\n\r')
    if not line.strip():
        return None, None
    
    # 匹配固定宽度格式：标签（3-4个字符）+ 空格 + 内容
    # 例如：PAC  FIELD OF THE INVENTION
    #      PAR  This invention relates...
    match = re.match(r'^([A-Z0-9]{2,5})\s+(.+)$', line)
    if match:
        tag = match.group(1).strip()
        content = match.group(2).strip()
        return tag, content
    
    # 如果匹配失败，可能是续行（以空格开头）
    if line.startswith(' ') or line.startswith('\t'):
        return 'CONT', line.strip()  # CONT表示续行内容
    
    return None, None


def extract_text_from_patn_lines(lines: List[str], start_idx: int, end_idx: int) -> str:
    """
    从PATN格式的行中提取文本内容
    
    Args:
        lines: 所有行的列表
        start_idx: 起始索引
        end_idx: 结束索引（不包含）
        
    Returns:
        str: 提取的文本内容
    """
    text_parts = []
    for i in range(start_idx, end_idx):
        tag, content = parse_patn_line(lines[i])
        if tag and content:
            # 跳过表格标签
            if tag in ['TBL', 'TABLE']:
                continue
            # 跳过某些元数据标签
            if tag in ['PAL', 'PARN', 'ABST', 'BSUM', 'DETD', 'DRWD', 'CLMS', 'STM', 'NUM']:
                continue
            # 提取PAR、PA1等段落内容
            if tag in ['PAR', 'PA1', 'PA2', 'PA3', 'CONT']:
                text_parts.append(content)
            # PAC作为标题，也提取
            elif tag == 'PAC':
                text_parts.append(content)
    
    # 合并文本，清理多余空白
    full_text = ' '.join(text_parts)
    full_text = re.sub(r'\s+', ' ', full_text)
    return full_text.strip()


def is_extraction_heading(heading_text):
    """
    判断heading文本是否包含提取单元的关键词
    
    Args:
        heading_text: heading的文本内容
        
    Returns:
        bool: 是否是提取单元heading
    """
    if not heading_text:
        return False
    
    # 检查example（显式排除examples复数）
    if re.search(r'\bexample\b', heading_text, re.IGNORECASE):
        if not re.search(r'\bexamples\b', heading_text, re.IGNORECASE):
            return True
    
    # 检查其他关键词
    other_keywords = [
        r'\bintermediate\b',
        r'\bpreparation\b',
    ]
    
    for keyword_pattern in other_keywords:
        if re.search(keyword_pattern, heading_text, re.IGNORECASE):
            return True
    
    return False


def find_extraction_units(lines: List[str], include_other_headings=True) -> List[Dict]:
    """
    分层提取单元识别策略（按优先级顺序处理，避免关键词相互影响）
    
    Args:
        lines: 所有行的列表
        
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
        
        if keyword == 'example':
            pattern = r'\bexample\b'
            if re.search(pattern, heading_text, re.IGNORECASE):
                plural_pattern = r'\bexamples\b'
                if not re.search(plural_pattern, heading_text, re.IGNORECASE):
                    return True
            return False
        else:
            pattern = r'\b' + keyword + r'\b'
            return re.search(pattern, heading_text, re.IGNORECASE) is not None
    
    # 辅助函数：检查某个索引是否被已有范围覆盖
    def is_covered(index, covered_ranges):
        for start, end in covered_ranges:
            if start <= index < end:
                return True
        return False
    
    # 辅助函数：计算最后一个关键词heading的结束位置
    def calculate_last_end(heading_idx, all_headings, covered_ranges, next_keywords=None):
        if next_keywords:
            for next_i, next_text in all_headings:
                if next_i > heading_idx:
                    if is_covered(next_i, covered_ranges):
                        return next_i
                    for keyword in next_keywords:
                        if contains_keyword(next_text, keyword):
                            return next_i
        
        uncovered_count = 0
        for next_i, next_text in all_headings:
            if next_i > heading_idx:
                if is_covered(next_i, covered_ranges):
                    return next_i
                uncovered_count += 1
                if uncovered_count == 2:
                    return next_i
        
        return len(lines)
    
    # 获取所有PAC标题及其索引（包括续行）
    all_headings = []
    i = 0
    while i < len(lines):
        tag, content = parse_patn_line(lines[i])
        if tag == 'PAC' and content:
            # 收集标题内容（可能包含续行）
            heading_parts = [content]
            heading_idx = i
            i += 1
            
            # 检查后续是否有续行（CONT标签）
            while i < len(lines):
                next_tag, next_content = parse_patn_line(lines[i])
                if next_tag == 'CONT' and next_content:
                    heading_parts.append(next_content)
                    i += 1
                else:
                    break
            
            # 合并标题和续行
            full_heading = ' '.join(heading_parts)
            all_headings.append((heading_idx, full_heading))
        else:
            i += 1
    
    if not all_headings:
        return []
    
    extraction_units = []
    covered_ranges = []
    
    print("\n========== 第1层：处理 Example ==========")
    # 第1层：处理 Example
    example_indices = [(i, text) for i, text in all_headings 
                      if contains_keyword(text, 'example')]
    
    for idx, (heading_idx, heading_text) in enumerate(example_indices):
        start_index = heading_idx
        
        if idx < len(example_indices) - 1:
            end_index = example_indices[idx + 1][0]
        else:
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
    # 第2层：处理 Intermediate
    intermediate_indices = [(i, text) for i, text in all_headings 
                           if contains_keyword(text, 'intermediate') and not is_covered(i, covered_ranges)]
    
    for idx, (heading_idx, heading_text) in enumerate(intermediate_indices):
        start_index = heading_idx
        
        if idx < len(intermediate_indices) - 1:
            end_index = intermediate_indices[idx + 1][0]
        else:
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
    # 第3层：处理 Preparation
    preparation_indices = [(i, text) for i, text in all_headings 
                          if contains_keyword(text, 'preparation') and not is_covered(i, covered_ranges)]
    
    for idx, (heading_idx, heading_text) in enumerate(preparation_indices):
        start_index = heading_idx
        
        if idx < len(preparation_indices) - 1:
            end_index = preparation_indices[idx + 1][0]
        else:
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
    # 第4层：处理剩余部分的所有heading
    remaining_headings = [(i, text) for i, text in all_headings 
                         if not is_covered(i, covered_ranges)]
    if not include_other_headings:
        remaining_headings = []
    
    for idx, (heading_idx, heading_text) in enumerate(remaining_headings):
        start_index = heading_idx
        
        next_heading_idx = None
        for next_i, next_text in all_headings:
            if next_i > heading_idx:
                next_heading_idx = next_i
                break
        
        if next_heading_idx is not None:
            end_index = next_heading_idx
        else:
            end_index = len(lines)
        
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


def extract_examples_from_patn(file_path: str, include_other_headings=True) -> List[Dict]:
    """
    从USPTO旧格式固定宽度文本文件中提取所有提取单元内容
    
    Args:
        file_path: 文件路径
        
    Returns:
        list: 提取单元列表，格式为[{"title":"","content":""}]
    """
    print(f"正在处理文件: {file_path}")
    
    if not detect_patn_format(file_path):
        print(f"错误：文件不是USPTO旧格式（PATN格式）")
        return []
    
    try:
        # 读取所有行
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            lines = f.readlines()
        description_start = next((i for i, line in enumerate(lines)
                                  if line.strip() == 'DETD'), None)
        if description_start is not None:
            description_end = next((i for i in range(description_start + 1, len(lines))
                                    if lines[i].strip() == 'CLMS'), len(lines))
            lines = ['' for _ in range(description_start + 1)] + lines[description_start + 1:description_end]
        
        # 查找所有提取单元
        extraction_units = find_extraction_units(lines, include_other_headings=include_other_headings)
        
        if not extraction_units:
            return []
        
        examples = []
        processed_indices = set()
        
        # 先标记所有提取单元的heading索引为已处理（包括续行）
        for unit in extraction_units:
            unit_heading_index = unit["start_index"] - 1
            processed_indices.add(unit_heading_index)
            
            # 检查主标题是否有续行（CONT标签），如果有，也标记为已处理
            i = unit_heading_index + 1
            while i < len(lines):
                if i in processed_indices:
                    i += 1
                    continue
                tag, content = parse_patn_line(lines[i])
                if tag == 'CONT' and content:
                    processed_indices.add(i)
                    i += 1
                else:
                    break
        
        # 对每个提取单元进行内容提取
        for unit in extraction_units:
            title = unit["title"]
            start_index = unit["start_index"]
            end_index = unit["end_index"]
            
            unit_heading_index = start_index - 1
            
            content_list = []
            current_paragraph = []
            current_para_lines = []  # 🔥 记录当前段落的行号
            
            # 收集这个范围内的所有内容
            for j in range(start_index, end_index):
                if j in processed_indices:
                    continue
                
                tag, content = parse_patn_line(lines[j])
                
                if not tag or not content:
                    continue
                
                # 收集PAC标题（作为子标题）
                if tag == 'PAC' and j != unit_heading_index:
                    # 先保存之前累积的段落
                    if current_paragraph:
                        # 🔥 每行作为单独的 list 元素，与 source_lines 一一对应
                        para_lines = [p.strip() for p in current_paragraph if p.strip()]
                        if para_lines:
                            para_item = {"content": para_lines}
                            if current_para_lines:
                                para_item["source_lines"] = current_para_lines[:len(para_lines)]
                            content_list.append(para_item)
                        current_paragraph = []
                        current_para_lines = []
                    
                    # 收集标题内容（可能包含续行）
                    heading_parts = [content]
                    heading_start_line = j + 1  # 🔥 记录标题起始行号（从1开始）
                    processed_indices.add(j)
                    
                    # 检查后续是否有续行（CONT标签）
                    k = j + 1
                    while k < end_index:
                        if k in processed_indices:
                            k += 1
                            continue
                        next_tag, next_content = parse_patn_line(lines[k])
                        if next_tag == 'CONT' and next_content:
                            heading_parts.append(next_content)
                            processed_indices.add(k)
                            k += 1
                        else:
                            break
                    
                    # 合并标题和续行
                    full_heading = ' '.join(heading_parts)
                    # 标准化引号
                    full_heading = full_heading.replace('\u201c', '"').replace('\u201d', '"')
                    heading_text = truncate_long_title(full_heading, MAX_TITLE_TOKENS)
                    # 🔥 记录标题的源文件行号范围（List[str] 格式）
                    title_item = {"title": [heading_text]}
                    title_item["source_lines"] = [heading_start_line]
                    content_list.append(title_item)
                    print(f"  找到子标题: {heading_text}")
                
                # 跳过表格标签（TBL）及其所有续行
                elif tag in ['TBL', 'TABLE']:
                    processed_indices.add(j)
                    # 跳过TBL标签后的所有续行（CONT标签），直到遇到下一个非CONT标签
                    k = j + 1
                    while k < end_index:
                        if k in processed_indices:
                            k += 1
                            continue
                        next_tag, next_content = parse_patn_line(lines[k])
                        if next_tag == 'CONT' and next_content:
                            processed_indices.add(k)
                            k += 1
                        else:
                            break
                
                # 收集PAR、PA1等段落内容
                elif tag in ['PAR', 'PA1', 'PA2', 'PA3']:
                    current_paragraph.append(content)
                    current_para_lines.append(j + 1)  # 🔥 记录段落行号（从1开始）
                    processed_indices.add(j)
                
                # 处理续行（CONT标签）
                elif tag == 'CONT':
                    if current_paragraph:
                        current_paragraph.append(content)
                        current_para_lines.append(j + 1)  # 🔥 记录续行的行号（从1开始）
                    processed_indices.add(j)
            
            # 处理最后剩余的段落
            if current_paragraph:
                # 🔥 每行作为单独的 list 元素，与 source_lines 一一对应
                para_lines = [p.strip() for p in current_paragraph if p.strip()]
                if para_lines:
                    para_item = {"content": para_lines}
                    if current_para_lines:
                        para_item["source_lines"] = current_para_lines[:len(para_lines)]
                    content_list.append(para_item)
            
            # 创建提取单元字典
            if len(content_list) == 0:
                print(f"  跳过空内容单元: {title}")
            else:
                # 检查title是否包含关键词
                title_lower = title.lower()
                has_keywords = any(keyword in title_lower for keyword in ['example', 'intermediate', 'preparation'])
                
                # 如果title不包含关键词，则检查content长度限制
                if not has_keywords and len(content_list) > 5:
                    print(f"  跳过内容项超过5的单元: {title}（{len(content_list)} 项）")
                else:
                    # 合并相邻的content元素
                    content_list = merge_adjacent_content(content_list)
                    
                    # 截断过长的主标题
                    title = truncate_long_title(title, MAX_TITLE_TOKENS)
                    
                    example = {
                        "title": title,
                        "content": content_list
                    }
                    examples.append(example)
                    print(f"  提取到 {len(content_list)} 个内容项（heading + 段落，合并后）")
        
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
        
    except Exception as e:
        print(f"处理文件时出错: {e}")
        import traceback
        traceback.print_exc()
        return []


def process_single_file(file_path, output_file=None):
    """
    处理单个PATN文件
    
    Args:
        file_path: PATN文件路径
        output_file: 输出JSON文件路径（可选）
    """
    examples = extract_examples_from_patn(file_path)
    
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


def process_patn_file(input_file: Path, output_dir: Path, enable_token_split: bool = True, include_other_headings=True) -> Path:
    """
    处理USPTO旧格式固定宽度文本文件，将其转换为结构化的JSON格式（适配pipeline接口）
    
    Args:
        input_file: 输入的文件路径
        output_dir: 输出目录路径
        enable_token_split: 是否启用 token 分割（默认启用）
        
    Returns:
        输出文件路径
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        # 调用处理函数
        examples = extract_examples_from_patn(str(input_file), include_other_headings=include_other_headings)
        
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
        # 使用从 XML 处理器导入的标题过滤函数
        from .markdown_processor_xml import filter_sections_by_title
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
    print("USPTO旧格式固定宽度文本文件提取单元提取工具")
    print("支持格式：USPTO旧格式（PATN开头）")
    print("支持关键词：Example, Preparation, Intermediate, Scheme, Experimental Procedures")
    print("=" * 80)
    print()
    
    if len(sys.argv) < 2:
        print("使用方法:")
        print("  python markdown_processor_patn.py <file_path> [output_json_file]")
        print()
        print("示例:")
        print("  python markdown_processor_patn.py /path/to/patent.sgm")
        print("  python markdown_processor_patn.py /path/to/patent.sgm output.json")
        sys.exit(1)
    
    input_path = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else None
    
    examples = extract_examples_from_patn(input_path)
    
    if not examples:
        print("警告：没有提取到任何提取单元内容")
    else:
        if output_file:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(examples, f, ensure_ascii=False, indent=2)
            print(f"结果已保存到: {output_file}")
        
        # 打印预览
        print("\n" + "=" * 80)
        print("提取结果预览：")
        print("=" * 80)
        for i, example in enumerate(examples[:3], 1):
            print(f"\n提取单元 {i}:")
            print(f"Title: {example['title']}")
            print(f"Content项数: {len(example['content'])}")
            for j, item in enumerate(example['content'][:2], 1):
                if 'title' in item:
                    print(f"  [{j}] Heading: {item['title']}")
                elif 'content' in item:
                    content_preview = item['content'][:100] if len(item['content']) > 100 else item['content']
                    print(f"  [{j}] Content: {content_preview}...")
