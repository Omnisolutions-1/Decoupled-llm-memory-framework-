#!/usr/bin/env python3
"""
Decoupled LLM Memory Framework v2.1 – Local Chat Runner
======================================================
Zero-extra-dependency Terminal chat client connecting a local OpenAI-compatible
`llama-cpp-python` server (default: http://localhost:8000/v1/chat/completions,
Qwen2.5-1.5B-Instruct-GGUF) to the v2.1 FrontRoomController with persistent
SQLite warehouse storage.

Uses only Python's standard library (`urllib.request`, `json`, `sqlite3`) plus
`numpy` already required by `FrontRoomController`.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.layers.front_room_controller import (
    ArchivedBundle,
    FrontRoomController,
    SemanticPointer,
)

DEFAULT_API_URL = "http://localhost:8000/v1/chat/completions"
DEFAULT_MODEL = "Qwen2.5-1.5B-Instruct-GGUF"
DEFAULT_WAREHOUSE_DB = os.path.join(_REPO_ROOT, ".local_memory_warehouse.db")
DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful, concise assistant. Use the provided recent conversation "
    "and retrieved consolidated memory to answer accurately."
)


class LocalSQLiteWarehouse:
    """Lightweight persistent SQLite warehouse for evicted ArchivedBundle turns."""

    def __init__(self, db_path: str = DEFAULT_WAREHOUSE_DB) -> None:
        self.db_path = db_path
        parent = os.path.dirname(os.path.abspath(db_path))
        if parent and not os.path.exists(parent):
            os.makedirs(parent, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS archived_turns (
                turn_id TEXT PRIMARY KEY,
                timestamp REAL NOT NULL,
                topic_label TEXT NOT NULL,
                entities_json TEXT NOT NULL,
                embedding_json TEXT NOT NULL,
                token_count INTEGER NOT NULL,
                user_input TEXT NOT NULL,
                assistant_response TEXT NOT NULL
            )
            """
        )
        self._conn.commit()

    def archive_bundle(self, bundle: ArchivedBundle) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO archived_turns (
                turn_id,
                timestamp,
                topic_label,
                entities_json,
                embedding_json,
                token_count,
                user_input,
                assistant_response
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                bundle.turn_id,
                float(bundle.pointer.timestamp),
                bundle.pointer.topic_label,
                json.dumps(bundle.pointer.entities),
                json.dumps(bundle.pointer.embedding.tolist()),
                int(bundle.pointer.token_count),
                bundle.user_input,
                bundle.assistant_response,
            ),
        )
        self._conn.commit()

    def query_similar_bundles(
        self,
        turn_id: str,
        embedding: np.ndarray,
        k: int,
        min_similarity: float = 0.05,
    ) -> List[ArchivedBundle]:
        if k <= 0:
            return []

        rows = self._conn.execute(
            """
            SELECT turn_id, timestamp, topic_label, entities_json,
                   embedding_json, token_count, user_input, assistant_response
            FROM archived_turns
            WHERE turn_id != ?
            """,
            (turn_id,),
        ).fetchall()

        query_vec = np.asarray(embedding, dtype=np.float32)
        query_norm = float(np.linalg.norm(query_vec))
        scored: List[tuple[float, ArchivedBundle]] = []

        for row in rows:
            (
                row_turn_id,
                timestamp,
                topic_label,
                entities_json,
                embedding_json,
                token_count,
                user_input,
                assistant_response,
            ) = row
            stored_vec = np.asarray(json.loads(embedding_json), dtype=np.float32)
            if stored_vec.shape != query_vec.shape or query_norm == 0.0:
                continue
            stored_norm = float(np.linalg.norm(stored_vec))
            if stored_norm == 0.0:
                continue
            sim = float(np.dot(query_vec, stored_vec) / (query_norm * stored_norm))
            if sim < min_similarity:
                continue

            pointer = SemanticPointer(
                turn_id=row_turn_id,
                timestamp=float(timestamp),
                topic_label=topic_label,
                entities=json.loads(entities_json),
                embedding=stored_vec,
                token_count=int(token_count),
            )
            bundle = ArchivedBundle(
                turn_id=row_turn_id,
                user_input=user_input,
                assistant_response=assistant_response,
                pointer=pointer,
            )
            scored.append((sim, bundle))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [bundle for _, bundle in scored[:k]]

    def close(self) -> None:
        self._conn.close()


def make_llm_engine(
    api_url: str = DEFAULT_API_URL,
    model: str = DEFAULT_MODEL,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    temperature: float = 0.7,
    max_tokens: int = 512,
    timeout: float = 120.0,
) -> Callable[[Union[str, List[Dict[str, str]]]], str]:
    """Builds a callable `llm_engine(messages_or_context) -> str` backed by localhost llama-cpp-python."""

    def _call_local_llm(context_or_messages: Union[str, List[Dict[str, str]]]) -> str:
        if isinstance(context_or_messages, list):
            messages = [{"role": "system", "content": system_prompt}, *context_or_messages]
        else:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": context_or_messages},
            ]

        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            api_url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"LLM server HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Could not reach local LLM server at {api_url} ({exc.reason}). "
                "Start llama_cpp.server first."
            ) from exc

        data = json.loads(raw)
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"Unexpected response from LLM server: {data}")
        message = choices[0].get("message") or {}
        return str(message.get("content", "")).strip()

    _call_local_llm.accepts_messages = True  # type: ignore[attr-defined]
    return _call_local_llm


def build_controller(
    max_context_tokens: int = 1764,
    db_path: Optional[str] = None,
    use_local_embeddings: bool = False,
) -> FrontRoomController:
    """Initializes FrontRoomController with persistent SQLite warehouse and v2.1 components."""
    warehouse = LocalSQLiteWarehouse(db_path=db_path or DEFAULT_WAREHOUSE_DB)
    controller = FrontRoomController(
        active_window_size=8,
        drift_threshold=None,
        max_retrieval_bundles=3,
        max_context_tokens=max_context_tokens,
        warehouse_query_fn=warehouse.query_similar_bundles,
        warehouse_archive_fn=warehouse.archive_bundle,
        use_local_embeddings=use_local_embeddings,
    )
    controller._warehouse = warehouse  # type: ignore[attr-defined]
    return controller


def handle_command(cmd: str, controller: FrontRoomController) -> Optional[str]:
    """
    Handles Terminal slash commands (`/compact`, `/telemetry`, `/quit`, `/help`).
    Returns a string to print, or None if the REPL should exit.
    """
    normalized = cmd.strip().lower()
    if normalized in {"/quit", "/exit"}:
        return None
    if normalized == "/compact":
        report = controller.compact_memory()
        return (
            "[Compaction] "
            f"purged_rules={report.purged_distorted_rules}, "
            f"merged_rules={report.merged_rule_count}, "
            f"created_elephants={report.created_elephants}, "
            f"remaining_active={report.remaining_active_nodes}"
        )
    if normalized == "/telemetry":
        stats = controller.get_telemetry()
        return f"[Telemetry] {json.dumps(stats)}"
    if normalized == "/help":
        return "Commands: /compact | /telemetry | /quit"
    return f"Unknown command '{cmd}'. Try /compact, /telemetry, or /quit."


def run_chat_loop(
    api_url: str = DEFAULT_API_URL,
    model: str = DEFAULT_MODEL,
    max_context_tokens: int = 1764,
    db_path: Optional[str] = None,
) -> None:
    controller = build_controller(
        max_context_tokens=max_context_tokens,
        db_path=db_path,
    )
    llm_engine = make_llm_engine(api_url=api_url, model=model)

    print("Decoupled LLM Memory Framework v2.1 – Local Chat")
    print(f"Server: {api_url} | Model: {model} | Token ceiling: {max_context_tokens}")
    print("Commands: /compact, /telemetry, /quit\n")

    try:
        while True:
            try:
                user_input = input("You> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nExiting.")
                break

            if not user_input:
                continue

            if user_input.startswith("/"):
                out = handle_command(user_input, controller)
                if out is None:
                    print("Goodbye.")
                    break
                print(out)
                continue

            try:
                reply = controller.process_turn(user_input, llm_engine)
                print(f"\nAssistant> {reply}\n")
            except Exception as exc:
                print(f"\n[Error] {exc}\n")
    finally:
        warehouse = getattr(controller, "_warehouse", None)
        if warehouse is not None:
            warehouse.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run local terminal chat with v2.1 FrontRoomController and llama-cpp-python."
    )
    parser.add_argument("--api-url", default=DEFAULT_API_URL, help="OpenAI-compatible chat completions URL")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Model name passed in payload")
    parser.add_argument("--max-tokens", type=int, default=1764, help="FrontRoom hard token ceiling")
    parser.add_argument("--db-path", default=DEFAULT_WAREHOUSE_DB, help="Path to local SQLite warehouse DB")
    args = parser.parse_args()
    run_chat_loop(
        api_url=args.api_url,
        model=args.model,
        max_context_tokens=args.max_tokens,
        db_path=args.db_path,
    )


if __name__ == "__main__":
    main()
