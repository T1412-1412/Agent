from __future__ import annotations
import hashlib
import time
from typing import List, Optional
from openai import OpenAI
from utils.config_tool import agent_conf
from utils.logger_tool import logger


class EmbeddingClient:
    """向量化客户端（兼容 云端/ Ollama 版本）"""

    def __init__(self, enable_cache: bool | None = None):
        conf = agent_conf["embedding"]
        if conf["mode"] == "ollama":
            self.client = OpenAI(
                api_key="ollama",                       # Ollama 不校验，占位非空即可
                base_url=agent_conf["ollama_url"],  # http://localhost:11434/v1
            )
            self.model = conf["ollama_model"]
            self.dim = int(conf["ollama_dim"])

        else:
            from client.base_client import get_base_client
            self.client = get_base_client()
            self.model = conf["cloud_model"]
            self.dim = int(conf["cloud_dim"])

        self.enable_cache = conf["enable_cache"] if enable_cache is None else enable_cache
        self._cache: dict[str, List[float]] = {}

    def _text_hash(self, text: str) -> str:
        return hashlib.md5(text.encode("utf-8")).hexdigest()

    def _zero_vector(self) -> List[float]:
        return [0.0] * self.dim

    def _calibrate_dim(self, vec: List[float]) -> None:
        """首次拿到真实向量时校准维度，防止配置写错导致零向量维度对不上"""
        if len(vec) != self.dim:
            logger.warning(
                f"embedding 实际维度 {len(vec)} 与配置 {self.dim} 不一致，"
                f"已自动校准为 {len(vec)}"
            )
            self.dim = len(vec)

    def embedding_completion(self, text: str, model: str = None):
        if not text or not text.strip():
            return self._zero_vector()

        cache_key = self._text_hash(text)
        if self.enable_cache and cache_key in self._cache:
            logger.debug("从缓存返回向量")
            return self._cache[cache_key]

        model = model or self.model
        start = time.time()
        try:
            response = self.client.embeddings.create(model=model, input=text)
            vector = response.data[0].embedding
            self._calibrate_dim(vector)
            cost = time.time() - start
            logger.debug(f"本地向量化完成，耗时{cost:.2f}s，维度{len(vector)}")
            if self.enable_cache:
                self._cache[cache_key] = vector
            return vector
        except Exception as e:
            logger.error(f"本地向量化失败：{e}，返回零向量降级")
            return self._zero_vector()

    def embedding_batch(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []

        empty_indices = {i for i, t in enumerate(texts) if not t or not t.strip()}
        non_empty = [t for i, t in enumerate(texts) if i not in empty_indices]
        vectors: List[Optional[List[float]]] = [None] * len(texts)

        if non_empty:
            try:
                response = self.client.embeddings.create(model=self.model, input=non_empty)
                non_empty_idx_map = [i for i in range(len(texts)) if i not in empty_indices]
                for item in sorted(response.data, key=lambda x: x.index):
                    original_idx = non_empty_idx_map[item.index]
                    vectors[original_idx] = item.embedding
                    self._calibrate_dim(item.embedding)
            except Exception as e:
                # ★ 降级：不同 Ollama 版本对 batch 的支持有差异，批量失败就逐条补
                logger.warning(f"批量向量化失败：{e}，降级为逐条调用")
                for i, t in zip(
                    [j for j in range(len(texts)) if j not in empty_indices],
                    non_empty,
                ):
                    vectors[i] = self.embedding_completion(t)

        zero = self._zero_vector()
        return [v if v is not None else zero for v in vectors]

# 给 EmbeddingClient 也做全局单例
import threading
_instance = None
_lock = threading.Lock()
def get_global_embedding_client() -> "EmbeddingClient":
    global _instance
    if _instance is None:
        with _lock:
            if _instance is None:
                _instance = EmbeddingClient()
    return _instance