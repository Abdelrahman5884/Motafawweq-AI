"""Persistent SHA-256 Content-Hash AI Cache (SQLite WAL on D:\\Motafawweq-ai-runtime\\cache).

Eliminates redundant cloud token burn in EdTech LMS workloads where one teacher's lesson,
notebook photo, PDF, or audio recording is analyzed by hundreds or thousands of students:
- Vision OCR cache keyed by `sha256(image_bytes)` -> 0 tokens on repeat uploads
- Speech-to-Text cache keyed by `sha256(audio_bytes + language)` -> 0 tokens on repeat lectures
- LLM task cache keyed by `sha256(task + lang + normalized_text + params)` -> <10ms instant hits

Thread-safe, bounded size with automatic TTL & LRU eviction, and zero external dependencies.
"""

from __future__ import annotations

from contextlib import closing
import hashlib
import json
import logging
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from app.core.config import Settings, get_settings

logger = logging.getLogger(__name__)

CACHE_SCHEMA_VERSION = "v3.2"


def hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hash_file(file_path: Path) -> str:
    h = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_text_key(*parts: object) -> str:
    h = hashlib.sha256()
    h.update(CACHE_SCHEMA_VERSION.encode("utf-8"))
    for part in parts:
        h.update(b"\x1f")
        if isinstance(part, (dict, list)):
            h.update(json.dumps(part, ensure_ascii=False, sort_keys=True).encode("utf-8"))
        else:
            h.update(str(part or "").encode("utf-8"))
    return h.hexdigest()


class PersistentAiCache:
    """Thread-safe SQLite WAL content-addressed cache for Vision OCR, Audio STT & LLM JSON outputs."""

    def __init__(self, settings: Settings | None = None, db_path: Path | None = None) -> None:
        self.settings = settings or get_settings()
        self._enabled = bool(self.settings.ai_cache_enabled)
        self._ttl_seconds = max(60, int(self.settings.ai_cache_ttl_seconds))
        self._max_entries = max(100, int(self.settings.ai_cache_max_entries))

        cache_dir = Path(self.settings.ai_cache_dir)
        self._db_path = db_path or (cache_dir / "ai_cache.sqlite")
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None
        self._hits = 0
        self._misses = 0
        self._tokens_saved = 0
        self._initialized = False

        if self._enabled:
            try:
                self._init_db()
            except Exception as exc:
                logger.warning("Failed to initialize AI SQLite cache (%s); running without cache.", exc)
                self._enabled = False

    def _get_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            conn = sqlite3.connect(str(self._db_path), timeout=10.0, check_same_thread=False)
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            self._conn = conn
        return self._conn

    def _init_db(self) -> None:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            conn = self._get_conn()
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS ai_cache (
                        cache_key TEXT PRIMARY KEY,
                        namespace TEXT NOT NULL,
                        payload_json TEXT NOT NULL,
                        estimated_tokens INTEGER NOT NULL DEFAULT 0,
                        created_at REAL NOT NULL,
                        last_accessed_at REAL NOT NULL,
                        hit_count INTEGER NOT NULL DEFAULT 0
                    )
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_ai_cache_lru ON ai_cache (last_accessed_at)"
                )
            self._initialized = True

    @property
    def enabled(self) -> bool:
        return self._enabled and self._initialized

    def get(self, namespace: str, key: str) -> Any | None:
        if not self.enabled:
            return None
        full_key = f"{namespace}:{key}"
        now = time.time()
        try:
            with self._lock:
                conn = self._get_conn()
                row = conn.execute(
                    "SELECT payload_json, estimated_tokens, created_at, last_accessed_at FROM ai_cache WHERE cache_key = ?",
                    (full_key,),
                ).fetchone()
                if row is None:
                    self._misses += 1
                    return None
                payload_json, est_tokens, created_at, last_accessed_at = row
                if (now - float(created_at)) > self._ttl_seconds:
                    with conn:
                        conn.execute("DELETE FROM ai_cache WHERE cache_key = ?", (full_key,))
                    self._misses += 1
                    return None
                # Avoid turning every read hit into a SQLite write lock; refresh LRU timestamp at most once per hour
                if (now - float(last_accessed_at or 0.0)) > 3600.0:
                    with conn:
                        conn.execute(
                            "UPDATE ai_cache SET last_accessed_at = ?, hit_count = hit_count + 1 WHERE cache_key = ?",
                            (now, full_key),
                        )
                self._hits += 1
                self._tokens_saved += max(0, int(est_tokens or 0))
            return json.loads(payload_json)
        except Exception as exc:
            logger.debug("AI cache get error (%s): %s", namespace, exc)
            return None

    def set(self, namespace: str, key: str, value: Any, *, estimated_tokens: int = 0) -> None:
        if not self.enabled:
            return
        full_key = f"{namespace}:{key}"
        now = time.time()
        try:
            serialized = json.dumps(value, ensure_ascii=False)
            est = max(0, int(estimated_tokens))
            with self._lock:
                conn = self._get_conn()
                with conn:
                    conn.execute(
                        """
                        INSERT INTO ai_cache (cache_key, namespace, payload_json, estimated_tokens, created_at, last_accessed_at, hit_count)
                        VALUES (?, ?, ?, ?, ?, ?, 0)
                        ON CONFLICT(cache_key) DO UPDATE SET
                            payload_json = excluded.payload_json,
                            estimated_tokens = excluded.estimated_tokens,
                            created_at = excluded.created_at,
                            last_accessed_at = excluded.last_accessed_at
                        """,
                        (full_key, namespace, serialized, est, now, now),
                    )
                    # Prune expired + oldest entries if table grows beyond max_entries
                    count_row = conn.execute("SELECT COUNT(*) FROM ai_cache").fetchone()
                    total = int(count_row[0]) if count_row else 0
                    if total > self._max_entries:
                        overflow = total - int(self._max_entries * 0.9)
                        conn.execute(
                            """
                            DELETE FROM ai_cache
                            WHERE cache_key IN (
                                SELECT cache_key FROM ai_cache
                                ORDER BY last_accessed_at ASC
                                LIMIT ?
                            )
                            """,
                            (max(1, overflow),),
                        )
        except Exception as exc:
            logger.debug("AI cache set error (%s): %s", namespace, exc)

    def stats(self) -> dict:
        entries = 0
        if self.enabled:
            try:
                with self._lock:
                    conn = self._get_conn()
                    row = conn.execute("SELECT COUNT(*) FROM ai_cache").fetchone()
                    entries = int(row[0]) if row else 0
            except Exception:
                entries = 0
        total_lookups = self._hits + self._misses
        hit_rate = round((self._hits / total_lookups) * 100.0, 1) if total_lookups > 0 else 0.0
        return {
            "enabled": self.enabled,
            "entries": entries,
            "max_entries": self._max_entries,
            "ttl_days": round(self._ttl_seconds / 86400.0, 1),
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate_pct": hit_rate,
            "estimated_tokens_saved": self._tokens_saved,
        }


_cache_singleton: PersistentAiCache | None = None
_cache_lock = threading.Lock()


def get_ai_cache() -> PersistentAiCache:
    global _cache_singleton
    if _cache_singleton is None:
        with _cache_lock:
            if _cache_singleton is None:
                _cache_singleton = PersistentAiCache(get_settings())
    return _cache_singleton
