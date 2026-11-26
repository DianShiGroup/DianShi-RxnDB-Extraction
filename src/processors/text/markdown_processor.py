#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
专利文件提取单元提取统一入口

功能：自动检测文件格式（XML、SGM 或 PATN），并调用相应的处理器
支持的文件格式：
- XML (.xml, .XML)
- SGM (.sgm, .SGM)
- PATN (USPTO旧格式固定宽度文本文件)
"""

from pathlib import Path
from typing import Optional


def detect_file_format(file_path) -> str:
    """
    检测文件格式（XML、SGM 或 PATN）
    
    检测逻辑：
    1. 先根据文件扩展名判断是否为 SGM 格式
    2. 然后检查文件内容是否以 'PATN' 开头（USPTO旧格式）
    3. 否则默认为 XML 格式
    
    Args:
        file_path: 文件路径
        
    Returns:
        str: 'xml', 'sgm' 或 'patn'
    """
    file_ext = Path(file_path).suffix.lower()
    
    # 先根据扩展名判断 SGM
    if file_ext in ['.sgm', '.sgml']:
        return 'sgm'
    
    # 检查是否是 PATN 格式（文件内容以 'PATN' 开头）
    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            first_line = f.readline().strip()
            if first_line.startswith('PATN'):
                return 'patn'
    except Exception:
        pass
    
    # 默认为 XML 格式
    return 'xml'


def extract_examples_from_file(file_path):
    """
    从XML、SGM或PATN文件中提取所有提取单元内容
    自动检测文件格式并调用相应的处理器
    
    Args:
        file_path: XML、SGM或PATN文件路径
        
    Returns:
        list: 提取单元列表，格式为[{"title":"","content":""}]
    """
    file_format = detect_file_format(file_path)
    
    if file_format == 'sgm':
        from src.processors.text.markdown_processor_sgm import extract_examples_from_file as extract_sgm
        return extract_sgm(file_path)
    elif file_format == 'patn':
        from src.processors.text.markdown_processor_patn import extract_examples_from_patn
        return extract_examples_from_patn(file_path)
    else:
        from src.processors.text.markdown_processor_xml import extract_examples_from_xml as extract_xml
        return extract_xml(file_path)


def extract_examples_from_xml(xml_file_path):
    """
    从XML文件中提取所有提取单元内容（向后兼容的别名）
    
    此函数现在支持XML、SGM和PATN格式，会自动检测文件类型。
    
    Args:
        xml_file_path: XML、SGM或PATN文件路径
        
    Returns:
        list: 提取单元列表，格式为[{"title":"","content":""}]
    """
    return extract_examples_from_file(xml_file_path)


def process_xml_file(input_file: Path, output_dir: Path, include_other_headings=True) -> Optional[Path]:
    """
    处理XML、SGM或PATN文件，将其转换为结构化的JSON格式（适配pipeline接口）
    
    自动检测文件格式（XML、SGM或PATN）并调用相应的处理器。
    只处理与所在文件夹同名的文件（例如：文件夹 US20190211076A1-20190711 只处理 US20190211076A1-20190711.XML）
    
    支持的文件格式：
    - XML (.xml, .XML)
    - SGM (.sgm, .SGM)
    - PATN (USPTO旧格式固定宽度文本文件)
    
    Args:
        input_file: 输入的XML、SGM或PATN文件路径
        output_dir: 输出目录路径
    Returns:
        输出文件路径
    """
    # 🔥 检查文件名是否与所在目录同名
    file_stem = input_file.stem  # 文件名（不含扩展名）
    parent_dir_name = input_file.parent.name  # 父目录名
    
    if file_stem != parent_dir_name:
        print(f"跳过文件 '{input_file.name}'：文件名（{file_stem}）与目录名（{parent_dir_name}）不匹配")
        return None
    
    file_format = detect_file_format(input_file)
    
    print(f"检测到文件格式: {file_format.upper()}")
    
    if file_format == 'sgm':
        from src.processors.text.markdown_processor_sgm import process_xml_file as process_sgm
        return process_sgm(input_file, output_dir, include_other_headings=include_other_headings)
    elif file_format == 'patn':
        from src.processors.text.markdown_processor_patn import process_patn_file
        return process_patn_file(input_file, output_dir, include_other_headings=include_other_headings)
    else:
        from src.processors.text.markdown_processor_xml import process_xml_file as process_xml
        return process_xml(input_file, output_dir, include_other_headings=include_other_headings)


def process_single_file(file_path, output_file=None):
    """
    处理单个XML、SGM或PATN文件
    
    Args:
        file_path: XML、SGM或PATN文件路径
        output_file: 输出JSON文件路径（可选）
    """
    file_format = detect_file_format(file_path)
    
    if file_format == 'sgm':
        from src.processors.text.markdown_processor_sgm import process_single_file as process_sgm
        return process_sgm(file_path, output_file)
    elif file_format == 'patn':
        from src.processors.text.markdown_processor_patn import process_single_file as process_patn
        return process_patn(file_path, output_file)
    else:
        from src.processors.text.markdown_processor_xml import process_single_file as process_xml
        return process_xml(file_path, output_file)


def process_directory(directory_path, output_file=None):
    """
    处理目录中的所有XML、SGM和PATN文件
    只处理与文件夹同名的文件（例如：文件夹 US20040167355A1-20040826 只处理 US20040167355A1-20040826.XML）
    
    Args:
        directory_path: 目录路径
        output_file: 输出JSON文件路径（可选）
    """
    from pathlib import Path
    import json
    
    directory = Path(directory_path)
    
    if not directory.exists():
        print(f"错误：目录不存在 - {directory_path}")
        return
    
    # 获取目录名（不含路径）
    directory_name = directory.name
    
    # 查找所有支持格式的文件
    all_files = (
        list(directory.glob("*.XML")) + 
        list(directory.glob("*.xml")) +
        list(directory.glob("*.SGM")) +
        list(directory.glob("*.sgm")) +
        list(directory.glob("*.txt"))  # PATN 格式可能是 .txt
    )
    
    # 🔥 只保留与文件夹同名的文件（文件名不含扩展名与目录名匹配）
    files = []
    for file_path in all_files:
        # 获取文件名（不含扩展名）
        file_stem = file_path.stem
        # 检查文件名是否与目录名匹配
        if file_stem == directory_name:
            files.append(file_path)
    
    if not files:
        print(f"错误：目录中没有找到与文件夹名 '{directory_name}' 匹配的文件")
        print(f"  目录中的文件: {[f.name for f in all_files[:5]]}{'...' if len(all_files) > 5 else ''}")
        return
    
    print(f"找到 {len(files)} 个与文件夹名 '{directory_name}' 匹配的文件: {[f.name for f in files]}\n")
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


def find_patent_source(input_dir: Path) -> Optional[Path]:
    input_dir = Path(input_dir)
    if not input_dir.is_dir():
        return None
    for suffix in ('.xml', '.sgm', '.sgml', '.txt', '.patn'):
        candidate = next((p for p in sorted(input_dir.iterdir())
                          if p.is_file() and p.suffix.lower() == suffix
                          and p.stem == input_dir.name), None)
        if candidate:
            return candidate
    return None


def process_patent_file(input_file, output_dir, include_other_headings=True):
    return process_xml_file(Path(input_file), Path(output_dir), include_other_headings)


if __name__ == "__main__":
    import sys
    
    print("=" * 80)
    print("专利文件提取单元提取工具（统一入口）")
    print("支持格式：")
    print("  - XML (.xml, .XML)")
    print("  - SGM (.sgm, .SGM)")
    print("  - PATN (USPTO旧格式固定宽度文本文件)")
    print("支持关键词：Example, Preparation, Intermediate")
    print("=" * 80)
    print()
    
    if len(sys.argv) < 2:
        print("使用方法:")
        print("  处理单个文件: python markdown_processor.py <file_path> [output_json_file]")
        print("  处理目录: python markdown_processor.py <directory_path> [output_json_file]")
        print()
        print("示例:")
        print("  python markdown_processor.py /path/to/patent.XML")
        print("  python markdown_processor.py /path/to/patent.SGM")
        print("  python markdown_processor.py /path/to/patent.txt  # PATN格式")
        print("  python markdown_processor.py /path/to/patent.XML output.json")
        print("  python markdown_processor.py /path/to/directory/ output.json")
        sys.exit(1)
    
    input_path = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else None
    
    input_path_obj = Path(input_path)
    
    if input_path_obj.is_file():
        process_single_file(input_path, output_file)
    elif input_path_obj.is_dir():
        process_directory(input_path, output_file)
    else:
        print(f"错误：路径不存在 - {input_path}")
        sys.exit(1)
