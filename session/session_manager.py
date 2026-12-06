"""
会话管理器：实现多会话隔离，每个会话拥有独立的agent和记忆
设计原则：无状态组件全局共享，有状态组件会话隔离
"""

from memory.session_storage import SessionStorage
import os
import uuid
import time
import json
from dataclasses import dataclass, field
from typing import Dict, Optional, Literal

# 导入你已有的模块
from plan_and_execute.planner import Planner
from plan_and_execute.executor import Executor
from plan_and_execute.reflector import Reflector
from agent_code.agent_with_plan_and_fsm import PlanAgent
from client.llm_client import LLMClient
from tools.tool_retriever import ToolRetriever
from memory.sliding_window import SlidingWindowMemory
from memory.long_term_memory import LongTermMemory
from utils.logger_tool import logger
from utils.path_tool import get_abs_path
from utils.config_tool import agent_conf
# 新增摘要记忆相关类
from memory.summary_memory import SummaryMemory
from pydantic_schemas.memory_schemas import MemoryConfig
from pydantic_schemas.memory_policy_schema import MemoryPolicyConfig


@dataclass
class SessionInfo:
    """
    会话信息结构体：保存单个会话的所有状态
    所有和会话相关的数据都存在这里，统一管理
    """
    session_id: str
    agent: Optional[PlanAgent]    # 每个会话独立的 FSM Agent 实例 ★ 改为可选，懒加载
    create_time: float = field(default_factory=time.time)
    last_active_time: float = field(default_factory=time.time)

    def touch(self) -> None:
        """更新最后活跃时间，每次访问会话都调用一次"""
        self.last_active_time = time.time()

    def to_meta(self) -> dict:
        """★ 新增：只序列化元数据，绝不序列化 agent"""
        return {
            "session_id": self.session_id,
            "create_time": self.create_time,
            "last_active_time": self.last_active_time,
        }

class SessionManager:
    """
    会话管理器：全局单例，负责所有会话的创建、查询、清理
    外部只和这个类交互，不用关心内部怎么创建agent
    """
    def __init__(
            self,
            llm_client: LLMClient,
            tool_retriever: ToolRetriever,
            planner: Planner,
            executor: Executor,
            reflector: Reflector,
            long_term_memory: LongTermMemory,
            # 会话过期时间，单位秒，默认三十分钟无活动就过期
            session_timeout: int | None = agent_conf["session_manager"]["timeout"],
            # 最大同时存在的会话数量，防止内存爆掉
            max_sessions: int = agent_conf["session_manager"]["max_sessions"],
            # 是否开启每个会话的断点快照
            enable_checkpoint: bool = True,
            # ========== 新增：记忆策略配置 ==========
            memory_type: Literal["summary", "sliding_window"] = "summary",
            memory_policy_config: MemoryPolicyConfig = None,
    ):
        """
        初始化：接受所有全局共享的无状态组件
        这些组件只在程序启动时创建一次，所有会话共用
        """
        # 全局共享的无状态组件
        self.llm_client = llm_client
        self.tool_retriever = tool_retriever
        self.planner = planner
        self.executor = executor
        self.reflector = reflector
        self.long_term_memory = long_term_memory

        # 会话配置
        self.session_timeout = session_timeout
        self.max_sessions = max_sessions
        self.enable_checkpoint = enable_checkpoint

        # 会话注册表，核心存储，key = session_id，value = SessionInfo
        self._sessions: Dict[str, SessionInfo] = {}

        # ★ 新增：registry 持久化路径
        self._registry_path = get_abs_path(agent_conf["storage"]["registry_file"])
        # ★ 新增：启动时从磁盘加载元数据（不重建 agent，毫秒级）
        self._load_registry()

        # 新增：保存记忆配置
        self.memory_type = memory_type
        self.memory_policy_config = memory_policy_config

        logger.info(
            f"会话管理器初始化完成 | "
            f"超时={session_timeout}s | 最大会话数={max_sessions} | "
            f"断点快照={'开启' if enable_checkpoint else '关闭'} | "
            f"记忆模式={memory_type}"
        )

    # ===================== ★ 新增：registry 持久化 =====================

    def _load_registry(self) -> None:
        """启动时加载元数据，不创建任何 agent（毫秒级）"""
        if not os.path.exists(self._registry_path):
            # 首次启动或旧数据升级：扫目录生成初始 registry
            self._migrate_legacy_sessions()
            return

        try:
            with open(self._registry_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for sid, meta in data.items():
                self._sessions[sid] = SessionInfo(
                    session_id=sid,
                    create_time=meta.get("create_time", time.time()),
                    last_active_time=meta.get("last_active_time", time.time()),
                    agent=None,   # ★ 懒加载：不重建 agent
                )
            logger.info(f"会话注册表加载完成，共 {len(self._sessions)} 个历史会话（懒加载模式）")
        except Exception as e:
            logger.error(f"加载会话注册表失败：{e}，将以空注册表启动")
            self._sessions = {}

    def _save_registry(self) -> None:
        """原子写入 registry，只写元数据"""
        try:
            os.makedirs(os.path.dirname(self._registry_path), exist_ok=True)
            data = {sid: info.to_meta() for sid, info in self._sessions.items()}
            tmp_path = self._registry_path + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            os.replace(tmp_path, self._registry_path)
        except Exception as e:
            # 持久化失败不影响内存使用，只记 warning
            logger.warning(f"保存会话注册表失败：{e}")

    def _migrate_legacy_sessions(self) -> None:
        """首次启动兼容旧数据：扫描磁盘生成初始 registry"""
        sessions_root = get_abs_path(agent_conf["storage"]["session_dir"])
        if not os.path.isdir(sessions_root):
            return

        migrated = 0
        for entry in os.listdir(sessions_root):
            if entry.startswith("_"):
                continue
            session_dir = os.path.join(sessions_root, entry)
            if not os.path.isdir(session_dir):
                continue

            # ★ 用 SessionStorage 判断有效性（多文件标记，不依赖快照）
            storage = SessionStorage(session_dir, create=False)
            if not storage.is_valid_session():
                continue

            self._sessions[entry] = SessionInfo(
                session_id=entry,
                create_time=os.path.getctime(session_dir),
                last_active_time=os.path.getmtime(session_dir),
                agent=None,
            )
            migrated += 1

        if migrated > 0:
            self._save_registry()
            logger.info(f"首次迁移：扫描生成注册表，共 {migrated} 个历史会话")

    def _create_session_memory(self, session_id: str):
        """
        为单个会话创建独立的记忆实例
        每个会话的记忆都是全新的，完全隔离
        根据 memory_type 自动选择滑动窗口 / 摘要记忆
        """
        # 共用的策略配置，两种记忆复用同一套分级规则
        policy_config = self.memory_policy_config

        if self.memory_type == "summary":
            # ========== 摘要记忆模式 ==========
            base_memory = SummaryMemory(
                llm_client=self.llm_client,
                chat_model=agent_conf["llm"]["chat_model"],
                config=MemoryConfig(
                    keep_recent_rounds=agent_conf["summary_memory"]["keep_recent_rounds"],
                    summary_token_threshold=agent_conf["summary_memory"]["summary_token_threshold"],
                    max_summary_tokens=agent_conf["summary_memory"]["max_summary_tokens"],
                    enable_incremental_summary=agent_conf["summary_memory"]["enable_incremental_summary"],
                    summary_round_interval=agent_conf["summary_memory"]["summary_round_interval"],
                ),
                policy_config=policy_config,
            )
        else:
            # ========== 滑动窗口模式 ==========
            base_memory = SlidingWindowMemory(
                policy_config=policy_config
            )

        return base_memory

    def _build_agent(self, session_id) -> PlanAgent:
        """为指定会话创建独立的 PlanAgent 实例"""
        base_memory = self._create_session_memory(session_id)

        # ★ 构造存储层，注入给 PlanAgent
        storage = SessionStorage(
            get_abs_path(f"{agent_conf["storage"]["session_dir"]}/{session_id}")
        )

        agent = PlanAgent(
            llm_client=self.llm_client,
            retriever=self.tool_retriever,
            planner=self.planner,
            executor=self.executor,
            reflector=self.reflector,
            base_memory=base_memory,
            long_term_memory=self.long_term_memory,
            storage=storage,  # ★ 替代 snapshot_path + storage_dir
            enable_checkpoint=self.enable_checkpoint,
        )
        return agent

    def create_session(self) -> str:
        """
        创建一个新会话，返回session_id
        创建前先清理过期会话，控制总数量
        """
        # 先清理一波过期会话，腾位置
        self.clean_expired()

        # 防御：如果会话数还是超限，就报错
        if len(self._sessions) >= self.max_sessions:
            raise RuntimeError(f"会话数量已达上限 {self.max_sessions}，请稍后再试")

        # 生成全局唯一的会话ID
        session_id = str(uuid.uuid4())

        # 创建该会话专属的Agent实例
        agent = self._build_agent(session_id)

        # 封装成SessionInfo并存入注册表
        session_info = SessionInfo(session_id, agent)
        self._sessions[session_id] = session_info

        # ★ 新增：把新会话元数据落盘
        self._save_registry()

        logger.info(f"创建新会话：{session_id}，当前总会话数：{len(self._sessions)}")
        return session_id

    def get_session(self, session_id: str) -> Optional[SessionInfo]:
        """
        根据session_id获取会话信息
        存在则更新活跃时间并返回会话信息，不存在则返回None
        """
        session_info = self._sessions.get(session_id)
        if not session_info:
            logger.warning(f"会话不存在：{session_id}")
            return None

        # 检查是否过期
        if time.time() - session_info.last_active_time > self.session_timeout:
            logger.info(f"会话已过期，自动移除：{session_id}")
            self._sessions.pop(session_id, None)
            self._save_registry()  # ★ 新增：过期删除同步到磁盘
            return None

        # 更新最后活跃时间
        session_info.touch()
        return session_info

    def get_agent(self, session_id: str) -> Optional[PlanAgent]:
        """
        快捷方法：根据会话id获取对应的agent实例
        获取 agent 实例（懒加载）
        首次访问时从磁盘重建 agent，后续直接命中缓存
        """
        session_info = self.get_session(session_id)
        if session_info is None:
            return None

        # ★ 新增：懒加载重建 agent
        if session_info.agent is None:
            try:
                logger.info(f"懒加载重建 agent：{session_id}")
                session_info.agent = self._build_agent(session_id)
                # 重建完成后立即刷新活跃时间
                session_info.touch()
            except Exception as e:
                logger.error(f"重建 agent 失败 {session_id}：{e}")
                return None

        return session_info.agent

    def clean_expired(self) -> int:
        """
        清理所有过期会话
        返回清理掉的会话数量
        """
        now = time.time()
        expired_ids = [
            sid for sid, session_info in self._sessions.items()
            if now - session_info.last_active_time > self.session_timeout
        ]

        for sid in expired_ids:
            self._sessions.pop(sid, None)
            logger.debug(f"清理过期会话：{sid}")

        if expired_ids:
            self._save_registry()  # ★ 新增：批量清理同步到磁盘
            logger.info(f"清理过期会话完成，共清理 {len(expired_ids)} 个，剩余 {len(self._sessions)} 个")
        return len(expired_ids)

    def remove_session(self, session_id: str) -> bool:
        """手动删除指定会话：删整个会话目录 + registry 条目"""
        if session_id not in self._sessions:
            return False

        # ★ 通过 storage 删整个目录（含 snapshot / memory_state / history_messages / transcript）
        storage = SessionStorage(
            get_abs_path(f"{agent_conf["storage"]["session_dir"]}/{session_id}"),
            create=False,
        )
        storage.remove_session()

        # 长期记忆是全局的（chroma_db/long_term），不随会话删除

        self._sessions.pop(session_id)
        self._save_registry()
        logger.info(f"手动删除会话：{session_id}")
        return True

    def list_sessions(self) -> list:
        """
        返回所有会话的基础信息（id、创建时间、最后活跃时间）
        用于前端展示历史会话列表
        """
        session_list = []
        for sid, info in self._sessions.items():
            session_list.append({
                "session_id": sid,
                "create_time": info.create_time,
                "last_active_time": info.last_active_time,
            })
        # 按最后活跃时间倒序，最新的排在最上面
        session_list.sort(key=lambda x: x["last_active_time"], reverse=True)
        return session_list
