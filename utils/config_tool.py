"""
极简配置加载器
功能：
1. 加载 agent_config.yaml 为全局字典
2. 加载 prompts 目录下所有提示词
3. 全局只加载一次
"""

import yaml
from pathlib import Path
from utils.logger_tool import logger

# 路径锚定
_PROJECT_ROOT = Path(__file__).parent.parent.resolve()
_CONFIG_PATH = _PROJECT_ROOT / "config" / "agent_config.yaml"
_PROMPTS_DIR = _PROJECT_ROOT / "prompts"

# 全局缓存
_config: dict | None = None
_prompts: dict | None = None


def init_config() -> None:
    """初始化配置，全局只执行一次"""
    global _config, _prompts

    # 1. 加载 yaml 配置
    if not _CONFIG_PATH.exists():
        raise FileNotFoundError(f"配置文件不存在：{_CONFIG_PATH}")
    with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
        _config = yaml.safe_load(f) or {}
    logger.info("配置文件加载完成")

    # 2. 加载所有提示词
    _prompts = {}
    if _PROMPTS_DIR.is_dir():
        for file in _PROMPTS_DIR.glob("*.txt"):
            with open(file, "r", encoding="utf-8") as f:
                _prompts[file.stem] = f.read().strip()
    logger.info(f"提示词加载完成，共 {len(_prompts)} 个")


def agent_conf() -> dict:
    """获取配置字典，自动懒加载"""
    if _config is None:
        init_config()
    return _config


def get_prompt(name: str, default: str = "") -> str:
    """获取单个提示词"""
    if _prompts is None:
        init_config()
    return _prompts.get(name, default)

agent_conf = agent_conf()