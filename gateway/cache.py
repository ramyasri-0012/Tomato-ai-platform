"""Per-team isolated semantic cache with cosine similarity, TTL, and safety guards."""

import hashlib
import math
import threading
import time
from dataclasses import dataclass
from typing import Any, Optional

from shared.config import settings


def _embed_text(text: str, dims: int = 256) -> list[float]:
    """Fast deterministic n-gram hashing embedding (word + char trigrams) normalized to unit L2."""
    vec = [0.0] * dims
    clean = " ".join(text.lower().strip().split())
    if not clean:
        return vec
    tokens = clean.split(" ")
    features: list[str] = []
    features.extend(tokens)
    for i in range(len(tokens) - 1):
        features.append(tokens[i] + "_" + tokens[i + 1])
    padded = f" {clean} "
    for i in range(max(0, len(padded) - 2)):
        features.append("c:" + padded[i : i + 3])

    for feat in features:
        h = int.from_bytes(hashlib.blake2b(feat.encode("utf-8"), digest_size=4).digest(), "little")
        idx = h % dims
        sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
        vec[idx] += sign

    norm = math.sqrt(sum(value * value for value in vec))
    if norm > 0:
        vec = [value / norm for value in vec]
    return vec


def _cosine_similarity(first: list[float], second: list[float]) -> float:
    return sum(a * b for a, b in zip(first, second))


@dataclass
class CacheEntry:
    team_id: str
    namespace: str
    embedding: list[float]
    response: dict[str, Any]
    created_at: float
    ttl_seconds: int


class SemanticCache:
    """Per-team isolated semantic cache with safety guards against serving wrong answers."""

    def __init__(self, similarity_threshold: float = settings.CACHE_SIMILARITY_THRESHOLD, default_ttl: int = settings.CACHE_TTL_SECONDS):
        self.similarity_threshold = similarity_threshold
        self.default_ttl = default_ttl
        self._entries: dict[str, list[CacheEntry]] = {}
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def is_cacheable(
        tools: Optional[list[dict[str, Any]]],
        temperature: Optional[float],
        messages: list[dict[str, Any]],
    ) -> bool:
        # Never cache tool-calling turns or multi-turn tool outputs (stateful)
        if tools:
            return False
        if any(m.get("role") == "tool" for m in messages):
            return False
        # High-temperature creative requests shouldn't return deterministic cached answers
        if temperature is not None and temperature > 0.7:
            return False
        return True

    @staticmethod
    def build_namespace(model: str, policy: str, system_prompt: str, response_format: Optional[dict[str, Any]]) -> str:
        raw = f"{model}|{policy}|{system_prompt}|{response_format or ''}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    @staticmethod
    def build_query_text(messages: list[dict[str, Any]]) -> str:
        non_sys = [f"{m.get('role')}:{m.get('content')}" for m in messages if m.get("role") != "system"]
        return "\n".join(non_sys)

    def lookup(self, team_id: str, namespace: str, query_text: str, threshold: Optional[float] = None) -> Optional[dict[str, Any]]:
        if not settings.CACHE_ENABLED:
            return None
        thresh = threshold if threshold is not None else self.similarity_threshold
        q_emb = _embed_text(query_text)
        now = time.time()
        best_sim = -1.0
        best_resp: Optional[dict[str, Any]] = None

        with self._lock:
            entries = self._entries.get(team_id, [])
            valid_entries: list[CacheEntry] = []
            for e in entries:
                if (now - e.created_at) <= e.ttl_seconds:
                    valid_entries.append(e)
                    if e.namespace == namespace:
                        sim = _cosine_similarity(q_emb, e.embedding)
                        if sim >= thresh and sim > best_sim:
                            best_sim = sim
                            best_resp = e.response
            self._entries[team_id] = valid_entries

            if best_resp is not None:
                self.hits += 1
                return best_resp
            self.misses += 1
            return None

    def store(self, team_id: str, namespace: str, query_text: str, response: dict[str, Any], ttl_seconds: Optional[int] = None) -> None:
        if not settings.CACHE_ENABLED:
            return
        emb = _embed_text(query_text)
        entry = CacheEntry(
            team_id=team_id,
            namespace=namespace,
            embedding=emb,
            response=response,
            created_at=time.time(),
            ttl_seconds=ttl_seconds if ttl_seconds is not None else self.default_ttl,
        )
        with self._lock:
            bucket = self._entries.setdefault(team_id, [])
            bucket.append(entry)
            if len(bucket) > 500:
                bucket.pop(0)

    def stats(self) -> dict[str, Any]:
        total = self.hits + self.misses
        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / total, 4) if total else 0.0,
            "teams_cached": len(self._entries),
            "entries_count": sum(len(v) for v in self._entries.values()),
        }

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self.hits = 0
            self.misses = 0


semantic_cache = SemanticCache()
