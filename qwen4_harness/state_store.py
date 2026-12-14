"""SQLite response DAG + append-only per-branch KV + checkpoint GDN store.

Design:
- Every completed Responses API turn mints an immutable `response_id` pointing to:
  (parent_id, branch_id, pos, gdn_saved, gdn_path, delta_tokens_json, ended_with_im_end, ...).
- A linear branch shares ONE append-only `branches/<branch_id>.kv` file updated via
  `KV_SAVE 0 <path> from_page=<prev_saved_pos // 64>`.
- GDN snapshots (`gdn/<response_id>.gdn`, ~34.74 MB each) are saved only at:
  1. User-facing assistant turn ends (no pending tool calls),
  2. Slot eviction before switching to another branch/response,
  3. Periodic token-interval guard during long autonomous tool loops.
- Branch forks (continuing from a response_id that already has a child on its branch)
  allocate a fresh branch_id and persist the prefix cleanly on the first save.
- Bounded disk quota (`max_cache_bytes`) evicts oldest interior `.gdn` snapshots first,
  then oldest inactive branches.
"""
from __future__ import annotations

import json
import math
import os
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .engine import EngineClient, EngineError

KV_PAGE_TOKENS = 64


class ResponseNotFoundError(KeyError):
    """Raised when `previous_response_id` is missing, evicted, or belongs to another model."""


@dataclass
class ResponseNode:
    response_id: str
    parent_id: str | None
    branch_id: str
    pos: int
    ended_with_im_end: bool
    gdn_saved: bool
    gdn_path: str | None
    delta_tokens: list[int]
    effort: str
    has_tool_calls: bool
    model_hash: str
    response_json: dict[str, Any] | None
    created_at: float
    last_used_at: float


@dataclass
class BranchRecord:
    branch_id: str
    kv_path: str
    kv_saved_pos: int
    kv_saved_pages: int
    tip_response_id: str | None
    model_hash: str
    last_used_at: float


class StateStore:
    """Harness-owned KV/GDN checkpoint & slot-0 residency manager."""

    def __init__(
        self,
        cache_dir: str | Path,
        engine: EngineClient,
        *,
        max_cache_gib: float = 16.0,
        checkpoint_interval_tokens: int = 4096,
    ) -> None:
        self.root = Path(cache_dir)
        self.branches_dir = self.root / "branches"
        self.gdn_dir = self.root / "gdn"
        self.branches_dir.mkdir(parents=True, exist_ok=True)
        self.gdn_dir.mkdir(parents=True, exist_ok=True)

        self.engine = engine
        self.model_hash = engine.model_fingerprint
        self.max_cache_bytes = max(int(max_cache_gib * (1024**3)), 128 * 1024 * 1024)
        self.checkpoint_interval_tokens = max(512, int(checkpoint_interval_tokens))

        self._lock = threading.RLock()
        self._db = sqlite3.connect(str(self.root / "index.sqlite"), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._init_schema()
        self._purge_mismatched_model_rows()

        # Live slot-0 residency state
        self.hot_response_id: str | None = None
        self.hot_branch_id: str | None = None
        self.hot_pos: int = 0
        self.hot_dirty: bool = False  # True when hot_response_id has no .gdn/.kv flushed yet

    def _init_schema(self) -> None:
        with self._db:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA synchronous=NORMAL")
            self._db.execute(
                """
                CREATE TABLE IF NOT EXISTS branches (
                    branch_id TEXT PRIMARY KEY,
                    kv_path TEXT NOT NULL,
                    kv_saved_pos INTEGER NOT NULL DEFAULT 0,
                    kv_saved_pages INTEGER NOT NULL DEFAULT 0,
                    tip_response_id TEXT,
                    model_hash TEXT NOT NULL,
                    last_used_at REAL NOT NULL
                )
                """
            )
            self._db.execute(
                """
                CREATE TABLE IF NOT EXISTS responses (
                    response_id TEXT PRIMARY KEY,
                    parent_id TEXT,
                    branch_id TEXT NOT NULL,
                    pos INTEGER NOT NULL,
                    ended_with_im_end INTEGER NOT NULL DEFAULT 1,
                    gdn_saved INTEGER NOT NULL DEFAULT 0,
                    gdn_path TEXT,
                    delta_tokens_json TEXT NOT NULL,
                    effort TEXT NOT NULL DEFAULT 'high',
                    has_tool_calls INTEGER NOT NULL DEFAULT 0,
                    model_hash TEXT NOT NULL,
                    response_json TEXT,
                    created_at REAL NOT NULL,
                    last_used_at REAL NOT NULL
                )
                """
            )
            self._db.execute("CREATE INDEX IF NOT EXISTS idx_resp_branch ON responses(branch_id)")
            self._db.execute("CREATE INDEX IF NOT EXISTS idx_resp_parent ON responses(parent_id)")

    def _purge_mismatched_model_rows(self) -> None:
        """Remove snapshots created by a different model checkpoint or KV format."""
        rows = self._db.execute(
            "SELECT gdn_path FROM responses WHERE model_hash != ? AND gdn_path IS NOT NULL",
            (self.model_hash,),
        ).fetchall()
        for r in rows:
            self._unlink_quiet(r["gdn_path"])
        brows = self._db.execute(
            "SELECT kv_path FROM branches WHERE model_hash != ?",
            (self.model_hash,),
        ).fetchall()
        for b in brows:
            self._unlink_quiet(b["kv_path"])
        with self._db:
            self._db.execute("DELETE FROM responses WHERE model_hash != ?", (self.model_hash,))
            self._db.execute("DELETE FROM branches WHERE model_hash != ?", (self.model_hash,))

    @staticmethod
    def _unlink_quiet(path: str | None) -> None:
        if not path:
            return
        try:
            Path(path).unlink(missing_ok=True)
        except OSError:
            pass

    def _row_to_node(self, row: sqlite3.Row) -> ResponseNode:
        return ResponseNode(
            response_id=row["response_id"],
            parent_id=row["parent_id"],
            branch_id=row["branch_id"],
            pos=int(row["pos"]),
            ended_with_im_end=bool(row["ended_with_im_end"]),
            gdn_saved=bool(row["gdn_saved"]),
            gdn_path=row["gdn_path"],
            delta_tokens=json.loads(row["delta_tokens_json"]),
            effort=row["effort"],
            has_tool_calls=bool(row["has_tool_calls"]),
            model_hash=row["model_hash"],
            response_json=json.loads(row["response_json"]) if row["response_json"] else None,
            created_at=float(row["created_at"]),
            last_used_at=float(row["last_used_at"]),
        )

    def _row_to_branch(self, row: sqlite3.Row) -> BranchRecord:
        return BranchRecord(
            branch_id=row["branch_id"],
            kv_path=row["kv_path"],
            kv_saved_pos=int(row["kv_saved_pos"]),
            kv_saved_pages=int(row["kv_saved_pages"]),
            tip_response_id=row["tip_response_id"],
            model_hash=row["model_hash"],
            last_used_at=float(row["last_used_at"]),
        )

    def get_response(self, response_id: str) -> ResponseNode | None:
        with self._lock:
            row = self._db.execute(
                "SELECT * FROM responses WHERE response_id = ? AND model_hash = ?",
                (response_id, self.model_hash),
            ).fetchone()
            return self._row_to_node(row) if row is not None else None

    def get_branch(self, branch_id: str) -> BranchRecord | None:
        with self._lock:
            row = self._db.execute(
                "SELECT * FROM branches WHERE branch_id = ? AND model_hash = ?",
                (branch_id, self.model_hash),
            ).fetchone()
            return self._row_to_branch(row) if row is not None else None

    def is_resumable(self, response_id: str) -> bool:
        """True if `response_id` is currently hot in slot 0 or restorable from disk."""
        with self._lock:
            node = self.get_response(response_id)
            if node is None:
                return False
            if self.hot_response_id == response_id:
                return True
            anc, _ = self._find_restorable_ancestor(node)
            return anc is not None

    def _find_restorable_ancestor(self, node: ResponseNode) -> tuple[ResponseNode | None, list[ResponseNode]]:
        """Walk parent links from `node` until a saved `.gdn` + valid `.kv` ancestor is found."""
        chain: list[ResponseNode] = []
        cur: ResponseNode | None = node
        visited: set[str] = set()
        while cur is not None and cur.response_id not in visited:
            visited.add(cur.response_id)
            if cur.gdn_saved and cur.gdn_path and Path(cur.gdn_path).exists():
                br = self.get_branch(cur.branch_id)
                need_pages = math.ceil(cur.pos / KV_PAGE_TOKENS)
                if br is not None and br.kv_saved_pages >= need_pages and Path(br.kv_path).exists():
                    chain.reverse()
                    return cur, chain
            chain.append(cur)
            cur = self.get_response(cur.parent_id) if cur.parent_id else None
        return None, []

    def _new_branch(self) -> BranchRecord:
        bid = f"br_{uuid.uuid4().hex[:16]}"
        kv_path = str(self.branches_dir / f"{bid}.kv")
        now = time.time()
        with self._db:
            self._db.execute(
                """
                INSERT INTO branches(branch_id, kv_path, kv_saved_pos, kv_saved_pages, tip_response_id, model_hash, last_used_at)
                VALUES (?, ?, 0, 0, NULL, ?, ?)
                """,
                (bid, kv_path, self.model_hash, now),
            )
        return BranchRecord(
            branch_id=bid,
            kv_path=kv_path,
            kv_saved_pos=0,
            kv_saved_pages=0,
            tip_response_id=None,
            model_hash=self.model_hash,
            last_used_at=now,
        )

    def invalidate_hot_slot(self) -> None:
        """Mark live slot 0 unknown (e.g. after a mid-turn error) so the next request reloads."""
        with self._lock:
            self.hot_response_id = None
            self.hot_branch_id = None
            self.hot_pos = 0
            self.hot_dirty = False

    def flush_hot_slot(self) -> None:
        """Persist the currently resident slot-0 tip if not yet flushed to disk."""
        with self._lock:
            if not self.hot_dirty or self.hot_response_id is None or self.hot_branch_id is None:
                return
            node = self.get_response(self.hot_response_id)
            br = self.get_branch(self.hot_branch_id)
            if node is None or br is None:
                self.hot_dirty = False
                return
            self._persist_slot_checkpoint(node, br)
            self.hot_dirty = False

    def _persist_slot_checkpoint(self, node: ResponseNode, br: BranchRecord) -> None:
        """Save incremental KV pages and GDN state for slot 0."""
        gdn_path = str(self.gdn_dir / f"{node.response_id}.gdn")
        # Re-write partial last page (floor division), append only new pages beyond it.
        if br.kv_saved_pages > 0 and Path(br.kv_path).exists():
            from_page = br.kv_saved_pos // KV_PAGE_TOKENS
        else:
            from_page = 0

        kv_res = self.engine.kv_save(0, br.kv_path, from_page=from_page)
        self.engine.gdn_save(0, gdn_path)

        now = time.time()
        with self._db:
            self._db.execute(
                """
                UPDATE branches
                SET kv_saved_pos = ?, kv_saved_pages = ?, tip_response_id = ?, last_used_at = ?
                WHERE branch_id = ?
                """,
                (node.pos, kv_res.total_pages, node.response_id, now, br.branch_id),
            )
            self._db.execute(
                """
                UPDATE responses
                SET gdn_saved = 1, gdn_path = ?, last_used_at = ?
                WHERE response_id = ?
                """,
                (gdn_path, now, node.response_id),
            )
        self._enforce_disk_quota(protected_branch=br.branch_id, protected_response=node.response_id)

    def prepare_for_request(
        self,
        previous_response_id: str | None,
    ) -> tuple[ResponseNode | None, str]:
        """Prepare engine slot 0 for either a fresh root request or a continuation.

        Returns `(parent_node_or_None, target_branch_id)`.
        Raises `ResponseNotFoundError` if `previous_response_id` cannot be restored.
        """
        with self._lock:
            if previous_response_id is None:
                # Fresh conversation: flush outgoing hot slot, reset slot 0, start a new branch.
                self.flush_hot_slot()
                self.engine.slot_reset(0)
                br = self._new_branch()
                self.hot_response_id = None
                self.hot_branch_id = br.branch_id
                self.hot_pos = 0
                self.hot_dirty = False
                return None, br.branch_id

            parent = self.get_response(previous_response_id)
            if parent is None:
                raise ResponseNotFoundError(f"Unknown previous_response_id: {previous_response_id}")

            # Check if parent already has a child on its branch -> fork into a new branch
            child_row = self._db.execute(
                "SELECT response_id FROM responses WHERE parent_id = ? AND branch_id = ? LIMIT 1",
                (parent.response_id, parent.branch_id),
            ).fetchone()
            is_fork = child_row is not None

            if self.hot_response_id == parent.response_id:
                # Hot hit in RAM!
                if is_fork:
                    new_br = self._new_branch()
                    target_branch_id = new_br.branch_id
                else:
                    target_branch_id = parent.branch_id
                self._touch(parent.response_id, target_branch_id)
                self.hot_branch_id = target_branch_id
                return parent, target_branch_id

            # Cold resume from disk: find nearest saved ancestor
            anc, replay_nodes = self._find_restorable_ancestor(parent)
            if anc is None:
                raise ResponseNotFoundError(
                    f"Checkpoint for previous_response_id={previous_response_id} was evicted from disk"
                )
            anc_branch = self.get_branch(anc.branch_id)
            assert anc_branch is not None and anc.gdn_path is not None

            # Flush outgoing hot state before resetting slot 0
            self.flush_hot_slot()
            self.engine.slot_reset(0)

            need_pages = math.ceil(anc.pos / KV_PAGE_TOKENS)
            self.engine.kv_load(0, anc_branch.kv_path, pages=need_pages)
            self.engine.gdn_load(0, anc.gdn_path)

            # Replay any uncheckpointed intermediate turns between anc and parent
            replay_ids: list[int] = []
            for rn in replay_nodes:
                replay_ids.extend(rn.delta_tokens)
            if replay_ids:
                self.engine.prefill(0, replay_ids)

            if is_fork:
                target_branch_id = self._new_branch().branch_id
            else:
                target_branch_id = parent.branch_id

            self.hot_response_id = parent.response_id
            self.hot_branch_id = target_branch_id
            self.hot_pos = parent.pos
            self.hot_dirty = False
            self._touch(parent.response_id, target_branch_id)
            return parent, target_branch_id

    def commit_response(
        self,
        *,
        response_id: str,
        parent_id: str | None,
        branch_id: str,
        pos: int,
        ended_with_im_end: bool,
        delta_tokens: list[int],
        effort: str,
        has_tool_calls: bool,
        response_json: dict[str, Any],
    ) -> ResponseNode:
        """Record a finished turn and apply the checkpoint persistence policy."""
        with self._lock:
            now = time.time()
            with self._db:
                self._db.execute(
                    """
                    INSERT INTO responses(
                        response_id, parent_id, branch_id, pos, ended_with_im_end,
                        gdn_saved, gdn_path, delta_tokens_json, effort, has_tool_calls,
                        model_hash, response_json, created_at, last_used_at
                    ) VALUES (?, ?, ?, ?, ?, 0, NULL, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        response_id,
                        parent_id,
                        branch_id,
                        pos,
                        1 if ended_with_im_end else 0,
                        json.dumps(delta_tokens),
                        effort,
                        1 if has_tool_calls else 0,
                        self.model_hash,
                        json.dumps(response_json, ensure_ascii=False),
                        now,
                        now,
                    ),
                )
                self._db.execute(
                    "UPDATE branches SET tip_response_id = ?, last_used_at = ? WHERE branch_id = ?",
                    (response_id, now, branch_id),
                )

            node = self.get_response(response_id)
            br = self.get_branch(branch_id)
            assert node is not None and br is not None

            self.hot_response_id = response_id
            self.hot_branch_id = branch_id
            self.hot_pos = pos

            # Checkpoint policy:
            # 1. Always save on user-facing turn end (no pending tool calls)
            # 2. Save periodically during long autonomous tool loops
            # 3. Always save first turn of a newly forked branch so its `.kv` is materialized
            should_save = (
                (not has_tool_calls)
                or (br.kv_saved_pages == 0 and parent_id is not None)
                or (pos - br.kv_saved_pos >= self.checkpoint_interval_tokens)
            )
            if should_save:
                self._persist_slot_checkpoint(node, br)
                self.hot_dirty = False
                node = self.get_response(response_id) or node
            else:
                self.hot_dirty = True

            return node

    def delete_response(self, response_id: str) -> bool:
        with self._lock:
            node = self.get_response(response_id)
            if node is None:
                return False
            self._unlink_quiet(node.gdn_path)
            with self._db:
                self._db.execute(
                    "UPDATE responses SET gdn_saved = 0, gdn_path = NULL WHERE response_id = ?",
                    (response_id,),
                )
            if self.hot_response_id == response_id:
                self.hot_response_id = None
                self.hot_dirty = False
            return True

    def _touch(self, response_id: str, branch_id: str) -> None:
        now = time.time()
        with self._db:
            self._db.execute("UPDATE responses SET last_used_at = ? WHERE response_id = ?", (now, response_id))
            self._db.execute("UPDATE branches SET last_used_at = ? WHERE branch_id = ?", (now, branch_id))

    def disk_usage_bytes(self) -> int:
        total = 0
        for d in (self.branches_dir, self.gdn_dir):
            for entry in os.scandir(d):
                if entry.is_file():
                    try:
                        total += entry.stat().st_size
                    except OSError:
                        pass
        return total

    def _enforce_disk_quota(self, *, protected_branch: str, protected_response: str) -> None:
        usage = self.disk_usage_bytes()
        if usage <= self.max_cache_bytes:
            return

        # Phase 1: Evict oldest interior `.gdn` snapshots (keep branch tips & protected response).
        tip_ids = {
            r["tip_response_id"]
            for r in self._db.execute("SELECT tip_response_id FROM branches WHERE tip_response_id IS NOT NULL")
        }
        tip_ids.add(protected_response)
        cand_rows = self._db.execute(
            """
            SELECT response_id, gdn_path FROM responses
            WHERE gdn_saved = 1 AND gdn_path IS NOT NULL
            ORDER BY last_used_at ASC
            """
        ).fetchall()
        for r in cand_rows:
            if usage <= self.max_cache_bytes:
                return
            rid = r["response_id"]
            if rid in tip_ids:
                continue
            p = Path(r["gdn_path"])
            sz = p.stat().st_size if p.exists() else 0
            self._unlink_quiet(r["gdn_path"])
            with self._db:
                self._db.execute(
                    "UPDATE responses SET gdn_saved = 0, gdn_path = NULL WHERE response_id = ?",
                    (rid,),
                )
            usage = max(0, usage - sz)

        # Phase 2: Evict oldest inactive entire branches (.kv + all .gdn on that branch).
        brows = self._db.execute(
            "SELECT branch_id, kv_path FROM branches WHERE branch_id != ? ORDER BY last_used_at ASC",
            (protected_branch,),
        ).fetchall()
        for b in brows:
            if usage <= self.max_cache_bytes:
                return
            bid = b["branch_id"]
            gdn_rows = self._db.execute(
                "SELECT gdn_path FROM responses WHERE branch_id = ? AND gdn_path IS NOT NULL",
                (bid,),
            ).fetchall()
            for gr in gdn_rows:
                p = Path(gr["gdn_path"])
                sz = p.stat().st_size if p.exists() else 0
                self._unlink_quiet(gr["gdn_path"])
                usage = max(0, usage - sz)
            kp = Path(b["kv_path"])
            ksz = kp.stat().st_size if kp.exists() else 0
            self._unlink_quiet(b["kv_path"])
            usage = max(0, usage - ksz)
            with self._db:
                self._db.execute("DELETE FROM responses WHERE branch_id = ?", (bid,))
                self._db.execute("DELETE FROM branches WHERE branch_id = ?", (bid,))

    def close(self) -> None:
        with self._lock:
            try:
                self.flush_hot_slot()
            except Exception:
                pass
            self._db.close()
