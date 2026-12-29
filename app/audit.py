import json
import os
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List


class AuditLogger:
    """Thread-safe append-only JSONL audit logger for RBAC & RAG query telemetry."""

    def __init__(self, log_path: str) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()

    def log_event(
        self,
        *,
        event_type: str,
        user_id: str,
        role: str,
        clearance_level: int,
        query: str = "",
        expanded_queries: List[str] | None = None,
        retrieved_sources: List[str] | None = None,
        blocked_chunks: int = 0,
        fallback_triggered: bool = False,
        latency_ms: float = 0.0,
        extra: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        record: Dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event_type": event_type,
            "user_id": user_id,
            "role": role,
            "clearance_level": clearance_level,
            "query": query,
            "expanded_queries": expanded_queries or [],
            "retrieved_sources": retrieved_sources or [],
            "blocked_chunks": blocked_chunks,
            "fallback_triggered": fallback_triggered,
            "latency_ms": round(latency_ms, 2),
        }
        if extra:
            record.update(extra)

        serialized = json.dumps(record, ensure_ascii=False)
        with self._lock:
            with open(self.log_path, "a", encoding="utf-8") as fh:
                fh.write(serialized + os.linesep)
        return record

    def read_recent(self, limit: int = 50) -> List[Dict[str, Any]]:
        if not self.log_path.exists():
            return []
        with self._lock:
            lines = self.log_path.read_text(encoding="utf-8").splitlines()
        events = [json.loads(line) for line in lines if line.strip()]
        return list(reversed(events[-limit:]))
