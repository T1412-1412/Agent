"""
记忆模块抽象基类
接口契约：
- 内容操作：add_message / add_messages / get_context / restore_history
- 持久化：save_state(storage) / load_state(storage)  —— 接收 SessionStorage，不关心具体路径
- 全量历史：history
- 清空：clear
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, TYPE_CHECKING
from memory.types import ChatMessage

if TYPE_CHECKING:
    from memory.session_storage import SessionStorage


class BaseMemory(ABC):
    """所有记忆类的父类，Agent 只依赖这个抽象类"""

    @property
    @abstractmethod
    def history(self) -> List[Dict]:
        """全量原始历史（持久化用）"""
        pass

    @abstractmethod
    def add_message(self, message: Dict) -> None:
        pass

    @abstractmethod
    def add_messages(self, messages: List[Dict]) -> None:
        pass

    @abstractmethod
    def get_context(self) -> List[Dict]:
        """获取传给大模型的上下文（压缩/截断后）"""
        pass

    @abstractmethod
    def restore_history(self, messages: List[Dict]) -> None:
        """
        精确恢复历史（不重跑 policy）：
        - 内存型记忆：精确赋值
        - 外部存储型：空操作
        """
        pass

    @abstractmethod
    def save_state(self, storage: "SessionStorage") -> bool:
        """
        保存完整状态到 storage。
        :return True=保存成功（含"无需保存"），False=失败
        """
        pass

    @abstractmethod
    def load_state(self, storage: "SessionStorage") -> bool:
        """
        从 storage 恢复完整状态。
        :return True=成功恢复，False=无可恢复内容或失败（调用方走降级）
        """
        pass

    def clear(self) -> None:
        """清空记忆，可选实现"""
        pass

    # 以下是通用辅助方法（不是抽象的，子类直接继承用）
    @staticmethod
    def _normalize(message: Dict[str, Any] | ChatMessage) -> Dict[str, Any]:
        """
        统一把输入转成 dict 格式，兼容两种输入方式。
        现有代码里 add_message 接收的是 dict：
            self.base_memory.add_message({"role": "user", "content": query})
        但 assistant 消息是 model_dump() 出来的 dict。
        这个方法确保不管传什么进来，内部处理都是统一格式。
        """
        if isinstance(message, ChatMessage):
            return message.to_api_format()
        return message