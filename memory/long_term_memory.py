"""
长期记忆模块
核心能力：跨会话持久化核心事实、用户偏好、关键结论，支持语义召回
工业级特性：分级写入策略、相似度阈值过滤、失败自动降级、批量缓冲写入
设计原则：单一职责——只做记忆业务逻辑，向量存取完全交给VectorStore
"""

from memory.session_storage import SessionStorage
import threading
import hashlib
import os
from typing import List, Dict, Optional
from memory.base_memory import BaseMemory
from memory.memory_policy import MemoryPolicyMixin
from rag_knowledge.vector_store import VectorStore
from client.embedding_client import EmbeddingClient
from pydantic_schemas.memory_policy_schema import MemoryLevel, MemoryPolicyConfig
from utils.logger_tool import logger
from utils.path_tool import get_abs_path
from utils.config_tool import agent_conf

class LongTermMemory(BaseMemory, MemoryPolicyMixin):
    """
    长期记忆类
    继承BaseMemory：统一接口，agent可无缝替换记忆类型
    继承MemoryPolicyMixin：复用敏感检测、去重、分级打标能力
    """
    def __init__(
            self,
            embedding_client: EmbeddingClient,
            policy_config: MemoryPolicyConfig = None,
            persist_dir: str = None,
            top_k: int = agent_conf["long_term"]["top_k"],
            similarity_threshold: float = agent_conf["long_term"]["similarity_threshold"],
    ):
        """
        初始化长期记忆
        :param policy_config: 读写策略配置，复用全局策略
        :param persist_dir: 向量库持久化目录
        :param top_k: 单次召回返回的最大记忆条数
        :param similarity_threshold: 相似度阈值，低于该值的记忆不召回
        """
        # 1. 初始化记忆策略混入类（和 SummaryMemory 调用方式完全一致）
        self._init_policy(policy_config)

        # 2. 初始化向量存储层（底层存取完全复用VectorStore）
        if persist_dir is None:
            # 如果调用方没传，就用项目根目录下的绝对路径
            persist_dir = get_abs_path(agent_conf["storage"]["long_term_path"])
        else:
            # 如果调用方传了相对路径，也转成基于项目根目录的绝对路径
            if not os.path.isabs(persist_dir):
                persist_dir = get_abs_path(persist_dir)

        self.vector_store = VectorStore(
            persist_dir= persist_dir,
            collection_name= agent_conf["long_term"]["long_term_collection"],
            distance_metric= "cosine",
        )

        # 3. 初始化向量化客户端
        self.embedding_client = embedding_client

        # 4. 召回策略配置
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold

        # 5. 写入缓冲，攒批写入，减少IO，提升性能
        self._pending_buffer: List[Dict] = []
        # 缓冲阈值，攒够多少触发一次批量写入
        self._flush_threshold = agent_conf["long_term"]["flush_threshold"]

        # 给长期记忆加锁，防止多并发情况下丢失消失
        self._lock = threading.Lock()

        logger.info(f"长期记忆初始化完成，当前记忆条目数：{self.vector_store.count()}")

    # ====== 实现BaseMemory抽象接口 ======
    @property
    def history(self) -> List[Dict]:
        """
        实现基类抽象属性
        长期记忆的权威数据来源是向量库，内存不保留全量历史
        返回空列表兼容接口，持久化由VectorStore负责
        """
        return []

    def add_message(self, message: Dict) -> None:
        """
        添加单条消息到写入缓冲
        ★ 全程持锁：policy_add_message 里的 _dedup_cache 也是共享可变状态，必须一起保护
        """
        with self._lock:
            # 先过策略层，敏感检测、打元数据、去重
            processed_msg = self.policy_add_message(message)
            if processed_msg is None:
                return None

            msg_level = processed_msg.get("metadata", {}).get("level", MemoryLevel.PROCESS)
            if msg_level <= MemoryLevel.CORE_FACT:
                self._pending_buffer.append(processed_msg)
                logger.debug(f"消息加入长期记忆写入缓冲，当前缓冲长度：{len(self._pending_buffer)}")

            if len(self._pending_buffer) >= self._flush_threshold:
                self._flush_locked()  # ★ 调用内部版本，不再重复加锁
        return None

    def add_messages(self, messages: List[Dict]) -> None:
        """批量添加消息到缓冲"""
        for msg in messages:
            self.add_message(msg)

    def get_context(self) -> List[Dict]:
        """
        基类要求的接口，但长期记忆不能独立生成上下文
        长期记忆是「补充上下文」，需要配合短期记忆使用
        真正的召回逻辑是retrieve()
        """
        return []


    def save_state(self, storage: SessionStorage) -> bool:
        """
        长期记忆全局一份，不参与会话级持久化。
        权威数据源是向量库，写入由 flush() 负责。
        返回 True 表示"无需保存"，语义上是成功。
        """
        return True

    def load_state(self, storage: SessionStorage) -> bool:
        """
        长期记忆不从会话存储恢复（初始化时已从向量库加载）。
        返回 False 让调用方知道"没有会话级状态需要恢复"。
        """
        return False

    def clear(self) -> None:
        """清空所有长期记忆"""
        self._pending_buffer = []
        self.vector_store.clear()
        logger.info("长期记忆已清空")

    # ====== 长期记忆核心能力 ======

    def _sanitize_metadata(self, metadata: dict) -> dict:
        """把 metadata 转成 ChromaDB 支持的格式（只保留标量/list/None）"""
        import json
        clean = {}
        for k, v in metadata.items():
            if v is None or isinstance(v, (str, int, float, bool)):
                clean[k] = v
            elif isinstance(v, (list, tuple)):
                # list 里如果有 dict，也一并转成 JSON 字符串
                clean[k] = [
                    x if isinstance(x, (str, int, float, bool)) else json.dumps(x, ensure_ascii=False)
                    for x in v
                ]
            else:
                # dict / pydantic / 其它对象 → JSON 字符串
                try:
                    clean[k] = json.dumps(v, ensure_ascii=False, default=str)
                except Exception:
                    clean[k] = str(v)
        # IntEnum → int
        if "level" in clean:
            clean["level"] = int(clean["level"])
        return clean

    def flush(self) -> None:
        """外部调用入口：加锁后执行真正的 flush"""
        with self._lock:
            self._flush_locked()

    def _flush_locked(self) -> None:
        """
        真正的 flush 逻辑，调用方必须已持有 self._lock
        ★ 快照切换：先把 _pending_buffer 换走再处理，遍历期间新消息进新 buffer，不丢不崩
        """
        if not self._pending_buffer:
            return

        # ★ 关键：快照切换，替代原 finally 里的 self._pending_buffer = []
        buffer_snapshot = self._pending_buffer
        self._pending_buffer = []

        try:
            documents = []
            metadatas = []
            ids = []

            for msg in buffer_snapshot:
                content = msg.get("content", "").strip()
                if not content:
                    continue

                documents.append(content)
                metadata = msg.get("metadata", {})
                metadata["role"] = msg.get("role", "")
                metadatas.append(self._sanitize_metadata(metadata))
                long_memory_msg_id = hashlib.md5(content.encode("utf-8")).hexdigest()
                if long_memory_msg_id not in ids:
                    ids.append(long_memory_msg_id)

            if documents:
                embeddings = self.embedding_client.embedding_batch(documents)
                self.vector_store.add(
                    documents=documents,
                    metadatas=metadatas,
                    ids=ids,
                    embeddings=embeddings,
                )
                logger.info(f"长期记忆批量写入完成，共{len(documents)}条")

        except Exception as e:
            # 保持原语义：失败降级丢弃，不影响主流程
            # 如需失败重试，可改为 self._pending_buffer = buffer_snapshot + self._pending_buffer
            # 但会让持续失败时 buffer 无限增长，不推荐
            logger.error(f"长期记忆写入失败：{str(e)}，自动降级，不影响主流程")

    def retrieve(self, query:str) -> List[Dict]:
        """
        根据用户问题，语义召回相关的长期记忆
        :param query: 用户问题文本
        :return: 相关记忆列表，按照相似度从高到低排序
        """
        try:
            # 1. 用户问题向量化
            query_vec = self.embedding_client.embedding_completion(query)

            # 2. 向量库检索
            result = self.vector_store.search(
                query_embedding=query_vec,
                top_k=self.top_k,
            )

            # 3. 过滤低相似度结果
            # 余弦距离 = 1 - 余弦相似度，距离越小越相似
            filtered = [res for res in result if res["distance"] < 1 - self.similarity_threshold]

            logger.info(f"长期记忆召回完成，命中{len(filtered)}条相关记忆")
            return filtered

        except Exception as e:
            logger.error(f"长期记忆召回失败：{str(e)}，自动降级为无长期记忆")
            return []

    def build_memory_context(self, query:str) -> Optional[Dict]:
        """
        把召回的记忆条目，拼接成一条SYSTEM消息，方便直接插入上下文
        :param query: 用户问题
        :return: 格式化后的记忆消息，没有相关记忆则返回None
        """
        memories = self.retrieve(query)
        if not memories:
            return

        # 拼接成模型容易读的格式
        memory_text = "【相关历史记忆】\n"
        for i, mem in enumerate(memories, 1):
            memory_text += f"{i}. {mem['content']}\n"

        return {
            "role": "system",
            "content": memory_text.strip()
        }