from pathlib import Path
from dianshi_rxndb.paths import REPO_ROOT
from typing import Dict, Any
import os

from ..utils.common import load_json, save_json

class PipelineConfig:
    """Pipeline配置类"""
    
    def __init__(self, config_file: Path = None, base_dir: Path = None):
        """
        初始化配置
        Args:
            config_file: 配置文件路径，如果不提供则使用默认配置
            base_dir: 项目根目录路径，用于解析相对路径；默认使用源码所在项目根目录。
        """
        # 确定项目根目录
        if base_dir:
            self.base_dir = Path(base_dir).resolve()
        else:
            self.base_dir = REPO_ROOT
        
        self.config = self._get_default_config()
        # Load only an explicitly selected file. Local credentials are never
        # discovered implicitly. Environment values take precedence over JSON.
        if config_file is not None:
            config_path = Path(config_file).expanduser()
            if not config_path.is_file():
                raise FileNotFoundError(f"Configuration file does not exist: {config_path}")
            self._load_config(config_path)
        environment = {
            "distill.model": ("DIANSHI_LLM_MODEL",),
            "distill.base_url": ("DIANSHI_LLM_BASE_URL", "DEEPSEEK_BASE_URL"),
            "distill.api_key": ("DIANSHI_LLM_API_KEY", "DEEPSEEK_API_KEY"),
            "paths.opsin_jar": ("DIANSHI_OPSIN_JAR",),
            "paths.idt_dir": ("DIANSHI_IDT_DIR",),
        }
        for setting, variables in environment.items():
            for variable in variables:
                if os.environ.get(variable):
                    self.set(setting, os.environ[variable])
                    break
        
        # 将相对路径转换为绝对路径
        self._resolve_relative_paths()
        model = self.get("distill.model")
        if self.get("distill.api_key"):
            self.config["distill"]["api_keys"][model] = self.get("distill.api_key")
        if self.get("distill.base_url"):
            self.config["distill"]["model_endpoints"][model] = [self.get("distill.base_url")]
    
    def _get_default_config(self) -> Dict[str, Any]:
        """获取默认配置"""
        return {
            # 文件路径配置（使用相对路径，后续会转换为绝对路径）
            "paths": {
                "prompts_dir": "./prompts",
                "opsin_jar": "./tools/opsin-cli-2.8.0-jar-with-dependencies.jar",
                # IDT-SMILES 预匹配结果目录（每个专利一个JSON，格式: {图片名: [{idt, smiles, ...}, ...]}）
                "idt_dir": "./data/idt_mapping"
            },
            
            # 预处理配置
            "preprocess": {
                "skip_patterns": [
                    r"^\d+\.\s",  # 数字编号格式
                    r"^<html",    # HTML标签
                    r"^Figure",   # 图表标题
                    r"^Table",
                    r"^Scheme"
                ]
            },
            
            # 蒸馏配置
            "distill": {
                "model": "deepseek-v3-0324",
                "base_url": "",
                "api_key": "",
                "max_concurrent": 16,  # 异步并发数以避免API限流
                "n_jobs": 24,  # 多进程并行处理的作业数量（作为备用）
                "thinking": None,  # Optional provider-supported mode: "enabled" or "disabled".
                "enable_token_stats": True,  # 是否启用token统计（生产环境建议关闭以提高性能）
                "llm_timeout": 120.0,  # LLM API 调用超时时间（秒），同时用于 httpx 和 openai 客户端
                "api_keys": {},
                "model_endpoints": {}
            },
            
            # 过滤配置
            "filter": {
                "min_text_length": 200,  # description和spectrum文本总长度的最小值
                "max_id_length": 20,     # id的最大长度
                "max_concurrent": 16,    # 异步并发数
                "n_jobs": 24             # 多进程并行处理的作业数量（作为备用）
            },
            
            # IUPAC转换配置
            "iupac_conversion": {
                "batch_size": 50,
                "max_retries": 3
            },
            
            # 原子映射配置
            "atom_mapping": {
                "batch_size": 2,  # 降低 batch_size 以减少 GPU 显存使用
                "confidence_threshold": 0.01,
                "max_molecule_count": 6,
                "enable_visualization": False,  # 是否生成依赖关系可视化图
                "use_cpu": True  # 是否强制使用 CPU（当 GPU 显存不足时设为 True）
            }
        }
    
    def _load_config(self, config_file: Path):
        """从文件加载配置"""
        user_config = load_json(config_file)
        if not isinstance(user_config, dict):
            raise ValueError("Configuration must be a JSON object")
        
        # 递归更新配置
        def update_dict(d, u):
            for k, v in u.items():
                if isinstance(v, dict):
                    d[k] = update_dict(d.get(k, {}), v)
                else:
                    d[k] = v
            return d
        
        update_dict(self.config, user_config)
        # 重新解析相对路径（因为用户配置可能覆盖了路径）
        self._resolve_relative_paths()
    
    def _resolve_relative_paths(self):
        """将配置中的相对路径转换为绝对路径"""
        # 解析 paths 中的相对路径
        if "paths" in self.config:
            paths = self.config["paths"]
            for key in ["prompts_dir", "opsin_jar", "idt_dir"]:
                if key in paths:
                    path_value = paths[key]
                    if isinstance(path_value, str) and path_value:
                        # 相对路径，转换为绝对路径
                        resolved_path = (self.base_dir / Path(path_value).expanduser()).resolve()
                        paths[key] = str(resolved_path)
        
        # 解析 molecule_detection 中的相对路径
        if "molecule_detection" in self.config:
            mol_det = self.config["molecule_detection"]
            if "model_path" in mol_det:
                path_value = mol_det["model_path"]
                if isinstance(path_value, str) and not Path(path_value).is_absolute():
                    # 相对路径，转换为绝对路径
                    resolved_path = (self.base_dir / path_value).resolve()
                    mol_det["model_path"] = str(resolved_path)
    
    def save_config(self, config_file: Path):
        """保存配置到文件"""
        save_json(self.config, config_file)
    
    def get(self, key: str, default: Any = None) -> Any:
        """获取配置值"""
        keys = key.split('.')
        value = self.config
        for k in keys:
            if isinstance(value, dict):
                value = value.get(k)
            else:
                return default
        return value if value is not None else default
    
    def set(self, key: str, value: Any):
        """设置配置值"""
        keys = key.split('.')
        target = self.config
        for k in keys[:-1]:
            target = target.setdefault(k, {})
        target[keys[-1]] = value
    
    def __getitem__(self, key: str) -> Any:
        """通过字典方式访问配置"""
        return self.get(key)
    
    def __setitem__(self, key: str, value: Any):
        """通过字典方式设置配置"""
        self.set(key, value)

# 创建全局配置实例
config = PipelineConfig() 
