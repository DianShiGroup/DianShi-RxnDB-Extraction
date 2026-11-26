import os
import json
import logging
from pathlib import Path
from dianshi_rxndb.paths import REPO_ROOT
from typing import Any, Dict, List, Optional, Union
from datetime import datetime
import threading
import hashlib
import uuid

def setup_logger(name: str, log_file: Optional[Path] = None) -> logging.Logger:
    """配置日志记录器
    Args:
        name: 日志记录器名称（建议使用唯一标识符，如包含路径信息）
        log_file: 日志文件路径（可选）
    Returns:
        配置好的日志记录器
    """
    # 如果提供了日志文件路径，使用文件路径作为 logger name 的一部分以确保唯一性
    if log_file:
        # 使用日志文件路径的字符串表示作为 logger name 的一部分，确保每个任务有唯一的 logger
        unique_name = f"{name}_{str(log_file)}"
    else:
        unique_name = name
    
    logger = logging.getLogger(unique_name)
    
    # 清除已有的 handler，避免多个任务共享 handler
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()
    
    # 防止日志传播到父 logger，避免重复输出
    logger.propagate = False
    
    logger.setLevel(logging.INFO)
    
    # 创建控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    
    # 设置格式
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # 如果提供了日志文件路径，添加文件处理器
    if log_file:
        # 使用 'a' 模式而不是默认模式，但每次初始化时清除内容（通过 mode='w'）
        # 实际上，对于 Ray 并发场景，每个任务应该有自己的日志文件，所以使用 'w' 模式
        file_handler = logging.FileHandler(log_file, mode='w', encoding='utf-8')
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger

def load_json(file_path: Path) -> Any:
    """加载JSON文件
    Args:
        file_path: JSON文件路径
    Returns:
        加载的JSON数据
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def save_json(data: Any, file_path: Path, indent: int = 4) -> None:
    """保存数据到JSON文件
    Args:
        data: 要保存的数据
        file_path: 输出文件路径
        indent: 缩进空格数
    """
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)

def ensure_dir(dir_path: Path) -> None:
    """确保目录存在，如果不存在则创建
    Args:
        dir_path: 目录路径
    """
    dir_path.mkdir(parents=True, exist_ok=True)

def find_files(dir_path: Path, pattern: str) -> List[Path]:
    """查找匹配指定模式的文件
    Args:
        dir_path: 目录路径
        pattern: 文件匹配模式（例如：*.pdf）
    Returns:
        匹配的文件路径列表
    """
    return list(dir_path.glob(pattern))

def normalize_text(text: str) -> str:
    """标准化文本，去除多余的空白字符
    Args:
        text: 输入文本
    Returns:
        标准化后的文本
    """
    return ' '.join(text.split())

def parse_json_safe(content: Union[str, bytes], default_value: Any = None) -> Any:
    """安全地解析JSON内容
    Args:
        content: JSON字符串或字节串
        default_value: 解析失败时返回的默认值
    Returns:
        解析后的数据，如果解析失败则返回default_value
    """
    if isinstance(content, bytes):
        try:
            content = content.decode('utf-8')
        except UnicodeDecodeError as e:
            logger = logging.getLogger('JSONParser')
            logger.error(f"解码JSON内容失败: {str(e)}")
            return default_value

    try:
        return json.loads(content)
    except json.JSONDecodeError as e:
        logger = logging.getLogger('JSONParser')
        logger.error(f"解析JSON失败: {str(e)}")
        print(content)
        return default_value

def load_json_safe(file_path: Path, default_value: Any = None) -> Any:
    """安全地加载JSON文件
    Args:
        file_path: JSON文件路径
        default_value: 加载失败时返回的默认值
    Returns:
        加载的JSON数据，如果加载失败则返回default_value
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return parse_json_safe(f.read(), default_value)
    except (FileNotFoundError, PermissionError) as e:
        logger = logging.getLogger('JSONLoader')
        logger.error(f"读取JSON文件失败: {str(e)}")
        return default_value

def save_json_safe(data: Any, file_path: Path, indent: int = 4) -> bool:
    """安全地保存数据到JSON文件
    Args:
        data: 要保存的数据
        file_path: 输出文件路径
        indent: 缩进空格数
    Returns:
        是否保存成功
    """
    try:
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=indent)
        return True
    except (TypeError, PermissionError, OSError) as e:
        logger = logging.getLogger('JSONSaver')
        logger.error(f"保存JSON文件失败: {str(e)}")
        return False

def load_text(file_path: Path) -> str:
    """读取文本文件
    Args:
        file_path: 文本文件路径
    Returns:
        文件内容
    """
    path = Path(file_path)
    if not path.is_absolute() and path.parts and path.parts[0] == 'prompts':
        path = REPO_ROOT / path
    with path.open('r', encoding='utf-8') as f:
        return f.read().strip()


# ============================================================
# LLM 日志保存工具函数
# ============================================================

# 全局计数器，用于生成唯一的日志序号（线程安全）
_llm_log_counter = 0
_llm_log_lock = threading.Lock()
_session_id = None  # 全局会话ID，每次运行时生成
_session_id_lock = threading.Lock()


def get_session_id() -> str:
    """获取当前运行的会话ID（线程安全）
    
    会话ID在首次调用时生成，同一次运行中保持不变
    格式：session_YYYYMMDD_HHMMSS_uuid
    
    Returns:
        会话ID字符串
    """
    global _session_id
    with _session_id_lock:
        if _session_id is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            short_uuid = str(uuid.uuid4())[:8]
            _session_id = f"session_{timestamp}_{short_uuid}"
        return _session_id


def get_next_llm_log_id() -> int:
    """获取下一个 LLM 日志 ID（线程安全）"""
    global _llm_log_counter
    with _llm_log_lock:
        _llm_log_counter += 1
        return _llm_log_counter


def reset_llm_log_counter():
    """重置 LLM 日志计数器（线程安全）
    
    用于在每个 stage 开始时重置计数器，使得 log_id 与 stage 相关。
    这样每个 stage 的 log_id 都从 1 开始，便于按 stage 组织日志。
    """
    global _llm_log_counter
    with _llm_log_lock:
        _llm_log_counter = 0


def generate_content_hash(content: str, max_length: int = 500) -> str:
    """生成内容哈希，用于跨运行追踪同一输入
    
    Args:
        content: 输入内容（通常是用户提示词）
        max_length: 用于哈希计算的最大内容长度（避免超长文本）
    
    Returns:
        16字符的哈希值（MD5的前16位）
    """
    # 取前max_length字符，去除首尾空白
    normalized_content = content[:max_length].strip()
    # 使用MD5生成哈希（速度快，不需要加密安全性）
    hash_obj = hashlib.md5(normalized_content.encode('utf-8'))
    # 返回前16位（8字节）
    return hash_obj.hexdigest()[:16]


def add_line_numbers_to_text(text: str) -> str:
    """为文本内容添加行号
    
    Args:
        text: 原始文本
    
    Returns:
        带行号的文本，格式: "1: 第一行\n2: 第二行\n..."
    """
    if not text:
        return text
    
    lines = text.split('\n')
    numbered_lines = [f"{i+1}: {line}" for i, line in enumerate(lines)]
    return '\n'.join(numbered_lines)


def add_line_numbers_to_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """为messages中的content添加行号
    
    Args:
        messages: 消息列表，每个消息包含 role 和 content
    
    Returns:
        处理后的消息列表（深拷贝，不修改原始数据）
    """
    import copy
    numbered_messages = copy.deepcopy(messages)
    
    for msg in numbered_messages:
        if 'content' in msg and isinstance(msg['content'], str):
            msg['content'] = add_line_numbers_to_text(msg['content'])
    
    return numbered_messages


def save_llm_request_response(
    stage_name: str,
    request_data: Dict[str, Any],
    response_data: Dict[str, Any],
    output_dir: Path,
    metadata: Optional[Dict[str, Any]] = None,
    log_id: Optional[int] = None
) -> Optional[Path]:
    """保存 LLM 的请求和响应到文件
    
    Args:
        stage_name: stage 名称（如 "stage2", "stage3", "stage4"）
        request_data: 请求数据，包含 model, messages, temperature 等
        response_data: 响应数据，包含 response_text, usage 等
        output_dir: 输出目录（通常是 processed/stageN 目录）
        metadata: 额外的元数据（如 section_index, section_title 等）
        log_id: 预先分配的日志ID（如果为None则自动生成）
    
    Returns:
        保存的日志文件路径，如果保存失败则返回 None
    """
    try:
        # 🔥 从 processed/stageN 获取 processed 目录，然后创建 processed/temp/llm_logs/{stage_name}
        # 这样 temp 文件夹就和 stage1, stage2 等并列了
        processed_dir = output_dir.parent  # 从 processed/stageN 获取 processed
        
        # 🔥 如果 metadata 中有 source_tag，创建子目录以区分不同的处理环节
        # 例如：processed/temp/llm_logs/stage2/reaction_extraction_step1/
        if metadata and 'source_tag' in metadata:
            source_tag = metadata['source_tag']
            llm_logs_dir = processed_dir / "temp" / "llm_logs" / stage_name / source_tag
        else:
            llm_logs_dir = processed_dir / "temp" / "llm_logs" / stage_name
        
        ensure_dir(llm_logs_dir)
        
        # 使用预先分配的log_id，如果没有则生成新的
        if log_id is None:
            log_id = get_next_llm_log_id()
        
        # 🔥 生成内容哈希（基于用户输入内容，用于跨运行追踪）
        content_hash = None
        if 'messages' in request_data and request_data['messages']:
            # 提取用户消息内容用于生成哈希
            user_content = ""
            for msg in request_data['messages']:
                if msg.get('role') == 'user' and msg.get('content'):
                    user_content = msg['content']
                    break
            if user_content:
                content_hash = generate_content_hash(user_content)
        
        # 🔥 获取会话ID
        session_id = get_session_id()
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        log_filename = f"{timestamp}_{log_id:06d}.json"
        log_filepath = llm_logs_dir / log_filename
        
        # 为request和response的内容添加行号
        request_with_line_numbers = request_data.copy()
        if 'messages' in request_with_line_numbers:
            request_with_line_numbers['messages'] = add_line_numbers_to_messages(request_with_line_numbers['messages'])
        
        response_with_line_numbers = response_data.copy()
        if 'response_text' in response_with_line_numbers:
            response_with_line_numbers['response_text'] = add_line_numbers_to_text(response_with_line_numbers['response_text'])
        
        # 构建日志内容
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "session_id": session_id,  # 🔥 新增：会话ID
            "content_hash": content_hash,  # 🔥 新增：内容哈希
            "stage": stage_name,
            "log_id": log_id,
            "request": request_with_line_numbers,
            "response": response_with_line_numbers,
            "metadata": metadata or {}
        }
        
        # 保存到文件
        if save_json_safe(log_entry, log_filepath, indent=2):
            return log_filepath
        else:
            return None
            
    except Exception as e:
        logger = logging.getLogger('LLMLogSaver')
        logger.error(f"保存 LLM 日志失败: {str(e)}")
        return None


def should_save_llm_logs() -> bool:
    """检查是否应该保存 LLM 日志
    
    Returns:
        是否应该保存 LLM 日志
    """
    try:
        from ..core.config import config
        return config.get("distill.save_llm_logs", False)
    except:
        return False