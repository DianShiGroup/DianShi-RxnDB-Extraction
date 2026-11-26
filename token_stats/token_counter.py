import json
import os
from typing import Dict, Any
from datetime import datetime

# 设置环境变量以避免tokenizer并行化警告
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

# 尝试导入transformers，如果失败则使用估算方法
try:
    import transformers
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False
    print("Warning: transformers库未安装，将使用估算方法计算token数量")

class TokenCounter:
    def __init__(self, tokenizer_dir: str = "./", verbose: bool = False):
        """初始化token计数器
        
        Args:
            tokenizer_dir: tokenizer文件所在目录
            verbose: 是否输出详细信息
        """
        self.tokenizer_dir = tokenizer_dir
        self.tokenizer = None
        self.verbose = verbose
        self.stats = {
            "total_requests": 0,
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "total_tokens": 0,
            "requests_by_file": {},
            "start_time": datetime.now().isoformat()
        }
        self._init_tokenizer()
    
    def _init_tokenizer(self):
        """初始化tokenizer"""
        if not HAS_TRANSFORMERS:
            if self.verbose:
                print("使用估算方法计算token数量")
            return
            
        try:
            self.tokenizer = transformers.AutoTokenizer.from_pretrained(
                self.tokenizer_dir, 
                trust_remote_code=False,
                local_files_only=True
            )
            if self.verbose:
                print("成功加载DeepSeek tokenizer")
        except Exception as e:
            if self.verbose:
                print(f"Warning: 加载tokenizer失败: {e}")
                print("将使用估算方法计算token数量")
    
    def count_tokens(self, text: str) -> int:
        """计算文本的token数量
        
        Args:
            text: 要计算的文本
            
        Returns:
            token数量，如果tokenizer未加载则返回估算值
        """
        if not text or not text.strip():
            return 1
            
        if self.tokenizer is None:
            # 改进的估算方法：中文字符按1:1计算，英文按4:1计算
            chinese_chars = sum(1 for char in text if '\u4e00' <= char <= '\u9fff')
            other_chars = len(text) - chinese_chars
            estimated_tokens = chinese_chars + max(1, other_chars // 4)
            return estimated_tokens
        
        try:
            tokens = self.tokenizer.encode(text)
            return len(tokens)
        except Exception as e:
            if self.verbose:
                print(f"Warning: Token计算失败: {e}")
            # 回退到估算方法
            chinese_chars = sum(1 for char in text if '\u4e00' <= char <= '\u9fff')
            other_chars = len(text) - chinese_chars
            estimated_tokens = chinese_chars + max(1, other_chars // 4)
            return estimated_tokens
    
    def record_api_call(self, input_text: str, output_text: str, source_file: str = "unknown"):
        """记录一次API调用的token使用情况
        
        Args:
            input_text: 输入文本
            output_text: 输出文本
            source_file: 调用来源文件
        """
        input_tokens = self.count_tokens(input_text)
        output_tokens = self.count_tokens(output_text)
        total_tokens = input_tokens + output_tokens
        
        # 更新总体统计
        self.stats["total_requests"] += 1
        self.stats["total_input_tokens"] += input_tokens
        self.stats["total_output_tokens"] += output_tokens
        self.stats["total_tokens"] += total_tokens
        
        # 更新按文件统计
        if source_file not in self.stats["requests_by_file"]:
            self.stats["requests_by_file"][source_file] = {
                "requests": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0
            }
        
        file_stats = self.stats["requests_by_file"][source_file]
        file_stats["requests"] += 1
        file_stats["input_tokens"] += input_tokens
        file_stats["output_tokens"] += output_tokens
        file_stats["total_tokens"] += total_tokens
        
        if self.verbose:
            print(f"[TOKEN STATS] Request #{self.stats['total_requests']} from {source_file}: "
                  f"Input: {input_tokens} tokens, Output: {output_tokens} tokens, Total: {total_tokens} tokens")
    
    def get_stats(self) -> Dict[str, Any]:
        """获取当前统计信息"""
        return self.stats.copy()
    
    def save_stats(self, output_file: str = "token_usage_stats.json"):
        """保存统计信息到文件
        
        Args:
            output_file: 输出文件路径
        """
        stats_with_end_time = self.stats.copy()
        stats_with_end_time["end_time"] = datetime.now().isoformat()
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(stats_with_end_time, f, ensure_ascii=False, indent=2)
        
        if self.verbose:
            print(f"Token usage statistics saved to: {output_file}")
    
    def print_summary(self):
        """打印统计摘要"""
        print("\n" + "="*60)
        print("TOKEN USAGE SUMMARY")
        print("="*60)
        print(f"Total API Requests: {self.stats['total_requests']}")
        print(f"Total Input Tokens: {self.stats['total_input_tokens']:,}")
        print(f"Total Output Tokens: {self.stats['total_output_tokens']:,}")
        print(f"Total Tokens: {self.stats['total_tokens']:,}")
        
        if self.stats["requests_by_file"]:
            print("\nBreakdown by File:")
            print("-" * 40)
            for file_name, file_stats in self.stats["requests_by_file"].items():
                print(f"{file_name}:")
                print(f"  Requests: {file_stats['requests']}")
                print(f"  Input Tokens: {file_stats['input_tokens']:,}")
                print(f"  Output Tokens: {file_stats['output_tokens']:,}")
                print(f"  Total Tokens: {file_stats['total_tokens']:,}")
        print("="*60)

# 全局token计数器实例
_global_counter = None
_global_verbose = False

def init_token_counter(verbose: bool = False):
    """初始化全局token计数器
    
    Args:
        verbose: 是否输出详细信息
    """
    global _global_counter, _global_verbose
    _global_verbose = verbose
    _global_counter = None

def get_token_counter() -> TokenCounter:
    """获取全局token计数器实例"""
    global _global_counter, _global_verbose
    if _global_counter is None:
        # Use only bundled local assets; no host-specific or remote fallback.
        tokenizer_dir = os.path.dirname(os.path.abspath(__file__))
        _global_counter = TokenCounter(tokenizer_dir, verbose=_global_verbose)
    return _global_counter

def record_deepseek_call(input_text: str, output_text: str, source_file: str = "unknown"):
    """记录DeepSeek API调用（便捷函数）"""
    counter = get_token_counter()
    counter.record_api_call(input_text, output_text, source_file)

def save_token_stats(output_file: str = "token_usage_stats.json"):
    """保存token统计信息（便捷函数）"""
    counter = get_token_counter()
    counter.save_stats(output_file)

def print_token_summary():
    """打印token使用摘要（便捷函数）"""
    counter = get_token_counter()
    counter.print_summary() 