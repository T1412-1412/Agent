"""
会话存储层：管理单个会话的所有持久化文件
职责边界（三权分立之"存储权"）：
- 知道文件在哪（路径管理）
- 提供原子读写
- 不关心文件内容语义（Memory 决定）
- 不关心读写时机（PlanAgent 决定）
- 不关心会话生命周期（SessionManager 决定）
"""
import json
import os
import shutil
import tempfile
from typing import Optional, Dict, Sequence, Any

from utils.logger_tool import logger


class SessionStorage:
    """单个会话目录下的文件读写封装"""

    # ========== 文件名常量（Memory 和 SessionManager 都引用这里，单一来源） ==========
    MEMORY_STATE = "memory_state.json"   # 短期记忆完整状态（Memory 写）
    HISTORY = "history_messages.json"    # 对话备份（PlanAgent 写）
    SNAPSHOT = "agent_snapshot.json"     # 任务断点（PlanAgent 写，任务终态删）
    TRANSCRIPT = "transcript.jsonl"      # 全量日志（PlanAgent 写，只追加）

    # 判断"是否为有效会话"的标记文件（SessionManager 用）
    VALID_MARKERS = (MEMORY_STATE, HISTORY, SNAPSHOT)

    def __init__(self, session_dir: str, create: bool = True):
        """
        :param session_dir: 会话目录绝对路径
        :param create: 是否创建目录。迁移扫描时传 False，避免副作用
        """
        self._session_dir = session_dir
        if create:
            os.makedirs(session_dir, exist_ok=True)

    # ==================== 路径 ====================
    @property
    def session_dir(self) -> str:
        return self._session_dir

    @property
    def memory_state_path(self) -> str:
        return os.path.join(self._session_dir, self.MEMORY_STATE)

    @property
    def history_path(self) -> str:
        return os.path.join(self._session_dir, self.HISTORY)

    @property
    def snapshot_path(self) -> str:
        return os.path.join(self._session_dir, self.SNAPSHOT)

    @property
    def transcript_path(self) -> str:
        return os.path.join(self._session_dir, self.TRANSCRIPT)

    # ==================== 读 ====================
    def read_json(self, path: str) -> Optional[Any]:
        """读 JSON，不存在或解析失败返回 None。返回类型可能是 dict / list / 标量，由调用方判断"""
        if not os.path.exists(path):
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"读取 JSON 失败 {path}：{e}")
            return None

    # ==================== 写 ====================
    def write_json_atomic(self, path: str, data: Any) -> bool:
        """
        原子写 JSON：临时文件 + os.replace，杜绝写一半崩溃
        data 可以是任何可 JSON 序列化的结构（dict / list / ...）
        """
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8",
                dir=os.path.dirname(path),
                delete=False, suffix=".tmp"
            ) as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
                tmp_path = f.name
            os.replace(tmp_path, path)
            return True
        except Exception as e:
            logger.error(f"原子写 JSON 失败 {path}：{e}")
            return False

    def append_jsonl(self, path: str, record: Dict) -> None:
        """JSONL 追加一行（追加型日志专用，永不覆盖）"""
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception as e:
            logger.error(f"追加 JSONL 失败 {path}：{e}")

    # ==================== 删 ====================
    def remove_file(self, path: str) -> None:
        """删单个文件，不存在忽略"""
        if os.path.exists(path):
            try:
                os.remove(path)
                logger.debug(f"删除文件：{path}")
            except Exception as e:
                logger.warning(f"删除文件失败 {path}：{e}")

    def remove_session(self) -> None:
        """删整个会话目录（含所有持久化文件）"""
        if os.path.isdir(self._session_dir):
            try:
                shutil.rmtree(self._session_dir, ignore_errors=True)
                logger.debug(f"删除会话目录：{self._session_dir}")
            except Exception as e:
                logger.warning(f"删除会话目录失败 {self._session_dir}：{e}")

    # ==================== 查询 ====================
    def has_any(self, names: Sequence[str]) -> bool:
        """目录下是否存在任一指定文件"""
        return any(
            os.path.exists(os.path.join(self._session_dir, n)) for n in names
        )

    def is_valid_session(self) -> bool:
        """是否为有效会话（有任一持久化标记文件）"""
        return self.has_any(self.VALID_MARKERS)