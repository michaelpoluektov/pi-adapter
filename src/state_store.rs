use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::{Connection, OptionalExtension, params};
use serde_json::Value;
use uuid::Uuid;

use crate::engine::{EngineClient, EngineError};

pub const KV_PAGE_TOKENS: usize = 64;

#[derive(Debug, Clone)]
pub enum StoreError {
    NotFound(String),
    Engine(EngineError),
    Db(String),
    Io(String),
}

impl std::fmt::Display for StoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StoreError::NotFound(s) => f.write_str(s),
            StoreError::Engine(e) => write!(f, "{e}"),
            StoreError::Db(s) => f.write_str(s),
            StoreError::Io(s) => f.write_str(s),
        }
    }
}

impl std::error::Error for StoreError {}

impl From<EngineError> for StoreError {
    fn from(e: EngineError) -> Self {
        StoreError::Engine(e)
    }
}

impl From<rusqlite::Error> for StoreError {
    fn from(e: rusqlite::Error) -> Self {
        StoreError::Db(e.to_string())
    }
}

#[derive(Debug, Clone)]
pub struct ResponseNode {
    pub response_id: String,
    pub parent_id: Option<String>,
    pub branch_id: String,
    pub pos: usize,
    pub ended_with_im_end: bool,
    pub gdn_saved: bool,
    pub gdn_path: Option<String>,
    pub delta_tokens: Vec<u32>,
    pub effort: String,
    pub has_tool_calls: bool,
    pub model_hash: String,
    pub response_json: Option<Value>,
    pub created_at: f64,
    pub last_used_at: f64,
}

#[derive(Debug, Clone)]
pub struct BranchRecord {
    pub branch_id: String,
    pub kv_path: String,
    pub kv_saved_pos: usize,
    pub kv_saved_pages: usize,
    pub tip_response_id: Option<String>,
    pub model_hash: String,
    pub last_used_at: f64,
}

pub struct CommitParams<'a> {
    pub response_id: &'a str,
    pub parent_id: Option<&'a str>,
    pub branch_id: &'a str,
    pub pos: usize,
    pub ended_with_im_end: bool,
    pub delta_tokens: &'a [u32],
    pub effort: &'a str,
    pub has_tool_calls: bool,
    pub response_json: &'a Value,
}

struct StoreInner {
    db: Connection,
    hot_response_id: Option<String>,
    hot_branch_id: Option<String>,
    hot_pos: usize,
    hot_dirty: bool,
    max_cache_bytes: u64,
}

pub struct StateStore {
    root: PathBuf,
    branches_dir: PathBuf,
    gdn_dir: PathBuf,
    engine: Arc<dyn EngineClient>,
    model_hash: String,
    checkpoint_interval_tokens: usize,
    inner: Mutex<StoreInner>,
}

fn now_unix() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn unlink_quiet(path: Option<&str>) {
    if let Some(p) = path {
        let _ = std::fs::remove_file(p);
    }
}

fn ceil_pages(pos: usize) -> usize {
    pos.div_ceil(KV_PAGE_TOKENS)
}

impl StateStore {
    pub fn new(
        cache_dir: impl AsRef<Path>,
        engine: Arc<dyn EngineClient>,
        max_cache_gib: f64,
        checkpoint_interval_tokens: usize,
    ) -> Result<Self, StoreError> {
        let root = cache_dir.as_ref().to_path_buf();
        let branches_dir = root.join("branches");
        let gdn_dir = root.join("gdn");
        std::fs::create_dir_all(&branches_dir).map_err(|e| StoreError::Io(e.to_string()))?;
        std::fs::create_dir_all(&gdn_dir).map_err(|e| StoreError::Io(e.to_string()))?;

        let model_hash = engine.model_fingerprint().to_string();
        let max_cache_bytes =
            ((max_cache_gib * (1024.0 * 1024.0 * 1024.0)) as u64).max(128 * 1024 * 1024);
        let db = Connection::open(root.join("index.sqlite"))?;
        Self::init_schema(&db)?;
        Self::purge_mismatched_model_rows(&db, &model_hash)?;

        Ok(Self {
            root,
            branches_dir,
            gdn_dir,
            engine,
            model_hash,
            checkpoint_interval_tokens: checkpoint_interval_tokens.max(512),
            inner: Mutex::new(StoreInner {
                db,
                hot_response_id: None,
                hot_branch_id: None,
                hot_pos: 0,
                hot_dirty: false,
                max_cache_bytes,
            }),
        })
    }

    pub fn set_max_cache_bytes_for_test(&self, bytes: u64) {
        self.inner.lock().unwrap().max_cache_bytes = bytes;
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn hot_response_id(&self) -> Option<String> {
        self.inner.lock().unwrap().hot_response_id.clone()
    }

    pub fn hot_pos(&self) -> usize {
        self.inner.lock().unwrap().hot_pos
    }

    fn init_schema(db: &Connection) -> Result<(), StoreError> {
        db.execute_batch(
            "PRAGMA journal_mode=WAL;
             PRAGMA synchronous=NORMAL;
             CREATE TABLE IF NOT EXISTS branches (
                 branch_id TEXT PRIMARY KEY,
                 kv_path TEXT NOT NULL,
                 kv_saved_pos INTEGER NOT NULL DEFAULT 0,
                 kv_saved_pages INTEGER NOT NULL DEFAULT 0,
                 tip_response_id TEXT,
                 model_hash TEXT NOT NULL,
                 last_used_at REAL NOT NULL
             );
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
             );
             CREATE INDEX IF NOT EXISTS idx_resp_branch ON responses(branch_id);
             CREATE INDEX IF NOT EXISTS idx_resp_parent ON responses(parent_id);",
        )?;
        Ok(())
    }

    fn purge_mismatched_model_rows(db: &Connection, model_hash: &str) -> Result<(), StoreError> {
        {
            let mut stmt = db.prepare(
                "SELECT gdn_path FROM responses WHERE model_hash != ?1 AND gdn_path IS NOT NULL",
            )?;
            let paths: Vec<String> = stmt
                .query_map(params![model_hash], |r| r.get(0))?
                .filter_map(Result::ok)
                .collect();
            for p in paths {
                unlink_quiet(Some(&p));
            }
        }
        {
            let mut stmt = db.prepare("SELECT kv_path FROM branches WHERE model_hash != ?1")?;
            let paths: Vec<String> = stmt
                .query_map(params![model_hash], |r| r.get(0))?
                .filter_map(Result::ok)
                .collect();
            for p in paths {
                unlink_quiet(Some(&p));
            }
        }
        db.execute("DELETE FROM responses WHERE model_hash != ?1", params![model_hash])?;
        db.execute("DELETE FROM branches WHERE model_hash != ?1", params![model_hash])?;
        Ok(())
    }

    fn row_to_node(row: &rusqlite::Row<'_>) -> rusqlite::Result<ResponseNode> {
        let delta_str: String = row.get("delta_tokens_json")?;
        let resp_str: Option<String> = row.get("response_json")?;
        Ok(ResponseNode {
            response_id: row.get("response_id")?,
            parent_id: row.get("parent_id")?,
            branch_id: row.get("branch_id")?,
            pos: row.get::<_, i64>("pos")? as usize,
            ended_with_im_end: row.get::<_, i64>("ended_with_im_end")? != 0,
            gdn_saved: row.get::<_, i64>("gdn_saved")? != 0,
            gdn_path: row.get("gdn_path")?,
            delta_tokens: serde_json::from_str(&delta_str).unwrap_or_default(),
            effort: row.get("effort")?,
            has_tool_calls: row.get::<_, i64>("has_tool_calls")? != 0,
            model_hash: row.get("model_hash")?,
            response_json: resp_str.and_then(|s| serde_json::from_str(&s).ok()),
            created_at: row.get("created_at")?,
            last_used_at: row.get("last_used_at")?,
        })
    }

    fn row_to_branch(row: &rusqlite::Row<'_>) -> rusqlite::Result<BranchRecord> {
        Ok(BranchRecord {
            branch_id: row.get("branch_id")?,
            kv_path: row.get("kv_path")?,
            kv_saved_pos: row.get::<_, i64>("kv_saved_pos")? as usize,
            kv_saved_pages: row.get::<_, i64>("kv_saved_pages")? as usize,
            tip_response_id: row.get("tip_response_id")?,
            model_hash: row.get("model_hash")?,
            last_used_at: row.get("last_used_at")?,
        })
    }

    fn get_response_locked(
        &self,
        db: &Connection,
        response_id: &str,
    ) -> Result<Option<ResponseNode>, StoreError> {
        let node = db
            .query_row(
                "SELECT * FROM responses WHERE response_id = ?1 AND model_hash = ?2",
                params![response_id, self.model_hash],
                Self::row_to_node,
            )
            .optional()?;
        Ok(node)
    }

    fn get_branch_locked(
        &self,
        db: &Connection,
        branch_id: &str,
    ) -> Result<Option<BranchRecord>, StoreError> {
        let br = db
            .query_row(
                "SELECT * FROM branches WHERE branch_id = ?1 AND model_hash = ?2",
                params![branch_id, self.model_hash],
                Self::row_to_branch,
            )
            .optional()?;
        Ok(br)
    }

    pub fn get_response(&self, response_id: &str) -> Result<Option<ResponseNode>, StoreError> {
        let inner = self.inner.lock().unwrap();
        self.get_response_locked(&inner.db, response_id)
    }

    pub fn is_resumable(&self, response_id: &str) -> bool {
        let inner = self.inner.lock().unwrap();
        let Ok(Some(node)) = self.get_response_locked(&inner.db, response_id) else {
            return false;
        };
        if inner.hot_response_id.as_deref() == Some(response_id) {
            return true;
        }
        self.find_restorable_ancestor_locked(&inner.db, &node)
            .map(|(anc, _)| anc.is_some())
            .unwrap_or(false)
    }

    fn find_restorable_ancestor_locked(
        &self,
        db: &Connection,
        node: &ResponseNode,
    ) -> Result<(Option<ResponseNode>, Vec<ResponseNode>), StoreError> {
        let mut chain = Vec::new();
        let mut cur = Some(node.clone());
        let mut visited = HashSet::new();

        while let Some(n) = cur {
            if !visited.insert(n.response_id.clone()) {
                break;
            }
            if n.gdn_saved
                && let Some(gdn_path) = &n.gdn_path
                    && Path::new(gdn_path).exists()
                        && let Some(br) = self.get_branch_locked(db, &n.branch_id)? {
                            let need_pages = ceil_pages(n.pos);
                            if br.kv_saved_pages >= need_pages && Path::new(&br.kv_path).exists() {
                                chain.reverse();
                                return Ok((Some(n), chain));
                            }
                        }
            let parent_id = n.parent_id.clone();
            chain.push(n);
            cur = match parent_id {
                Some(pid) => self.get_response_locked(db, &pid)?,
                None => None,
            };
        }
        Ok((None, Vec::new()))
    }

    fn new_branch_locked(&self, db: &Connection) -> Result<BranchRecord, StoreError> {
        let hex = Uuid::new_v4().simple().to_string();
        let bid = format!("br_{}", &hex[..16]);
        let kv_path = self
            .branches_dir
            .join(format!("{bid}.kv"))
            .to_string_lossy()
            .into_owned();
        let now = now_unix();
        db.execute(
            "INSERT INTO branches(branch_id, kv_path, kv_saved_pos, kv_saved_pages, tip_response_id, model_hash, last_used_at)
             VALUES (?1, ?2, 0, 0, NULL, ?3, ?4)",
            params![bid, kv_path, self.model_hash, now],
        )?;
        Ok(BranchRecord {
            branch_id: bid,
            kv_path,
            kv_saved_pos: 0,
            kv_saved_pages: 0,
            tip_response_id: None,
            model_hash: self.model_hash.clone(),
            last_used_at: now,
        })
    }

    pub fn invalidate_hot_slot(&self) {
        let mut inner = self.inner.lock().unwrap();
        inner.hot_response_id = None;
        inner.hot_branch_id = None;
        inner.hot_pos = 0;
        inner.hot_dirty = false;
    }

    pub fn flush_hot_slot(&self) -> Result<(), StoreError> {
        let mut inner = self.inner.lock().unwrap();
        self.flush_hot_slot_locked(&mut inner)
    }

    fn flush_hot_slot_locked(&self, inner: &mut StoreInner) -> Result<(), StoreError> {
        if !inner.hot_dirty {
            return Ok(());
        }
        let (Some(rid), Some(bid)) = (inner.hot_response_id.clone(), inner.hot_branch_id.clone())
        else {
            inner.hot_dirty = false;
            return Ok(());
        };
        let Some(node) = self.get_response_locked(&inner.db, &rid)? else {
            inner.hot_dirty = false;
            return Ok(());
        };
        let Some(br) = self.get_branch_locked(&inner.db, &bid)? else {
            inner.hot_dirty = false;
            return Ok(());
        };
        self.persist_slot_checkpoint_locked(inner, &node, &br)?;
        inner.hot_dirty = false;
        Ok(())
    }

    fn persist_slot_checkpoint_locked(
        &self,
        inner: &mut StoreInner,
        node: &ResponseNode,
        br: &BranchRecord,
    ) -> Result<(), StoreError> {
        let gdn_path_buf = self.gdn_dir.join(format!("{}.gdn", node.response_id));
        let gdn_path = gdn_path_buf.to_string_lossy().into_owned();
        let from_page = if br.kv_saved_pages > 0 && Path::new(&br.kv_path).exists() {
            br.kv_saved_pos / KV_PAGE_TOKENS
        } else {
            0
        };

        let kv_res = self.engine.kv_save(0, Path::new(&br.kv_path), from_page)?;
        self.engine.gdn_save(0, &gdn_path_buf)?;

        let now = now_unix();
        inner.db.execute(
            "UPDATE branches
             SET kv_saved_pos = ?1, kv_saved_pages = ?2, tip_response_id = ?3, last_used_at = ?4
             WHERE branch_id = ?5",
            params![
                node.pos as i64,
                kv_res.total_pages as i64,
                node.response_id,
                now,
                br.branch_id
            ],
        )?;
        inner.db.execute(
            "UPDATE responses
             SET gdn_saved = 1, gdn_path = ?1, last_used_at = ?2
             WHERE response_id = ?3",
            params![gdn_path, now, node.response_id],
        )?;

        self.enforce_disk_quota_locked(inner, &br.branch_id, &node.response_id)?;
        Ok(())
    }

    fn touch_locked(db: &Connection, response_id: &str, branch_id: &str) -> Result<(), StoreError> {
        let now = now_unix();
        db.execute(
            "UPDATE responses SET last_used_at = ?1 WHERE response_id = ?2",
            params![now, response_id],
        )?;
        db.execute(
            "UPDATE branches SET last_used_at = ?1 WHERE branch_id = ?2",
            params![now, branch_id],
        )?;
        Ok(())
    }

    pub fn prepare_for_request(
        &self,
        previous_response_id: Option<&str>,
    ) -> Result<(Option<ResponseNode>, String), StoreError> {
        let mut inner = self.inner.lock().unwrap();
        let Some(prev_id) = previous_response_id else {
            self.flush_hot_slot_locked(&mut inner)?;
            self.engine.slot_reset(0)?;
            let br = self.new_branch_locked(&inner.db)?;
            inner.hot_response_id = None;
            inner.hot_branch_id = Some(br.branch_id.clone());
            inner.hot_pos = 0;
            inner.hot_dirty = false;
            return Ok((None, br.branch_id));
        };

        let Some(parent) = self.get_response_locked(&inner.db, prev_id)? else {
            return Err(StoreError::NotFound(format!(
                "Unknown previous_response_id: {prev_id}"
            )));
        };

        let child_exists: Option<String> = inner
            .db
            .query_row(
                "SELECT response_id FROM responses WHERE parent_id = ?1 AND branch_id = ?2 LIMIT 1",
                params![parent.response_id, parent.branch_id],
                |r| r.get(0),
            )
            .optional()?;
        let is_fork = child_exists.is_some();

        if inner.hot_response_id.as_deref() == Some(parent.response_id.as_str()) {
            let target_branch_id = if is_fork {
                self.new_branch_locked(&inner.db)?.branch_id
            } else {
                parent.branch_id.clone()
            };
            Self::touch_locked(&inner.db, &parent.response_id, &target_branch_id)?;
            inner.hot_branch_id = Some(target_branch_id.clone());
            return Ok((Some(parent), target_branch_id));
        }

        // Cold resume from disk: find nearest saved ancestor.
        let (anc_opt, replay_nodes) = self.find_restorable_ancestor_locked(&inner.db, &parent)?;
        let Some(anc) = anc_opt else {
            return Err(StoreError::NotFound(format!(
                "Checkpoint for previous_response_id={prev_id} was evicted from disk"
            )));
        };
        let anc_branch = self
            .get_branch_locked(&inner.db, &anc.branch_id)?
            .ok_or_else(|| StoreError::NotFound("Missing ancestor branch".to_string()))?;
        let anc_gdn = anc
            .gdn_path
            .as_deref()
            .ok_or_else(|| StoreError::NotFound("Missing ancestor gdn_path".to_string()))?;

        self.flush_hot_slot_locked(&mut inner)?;
        self.engine.slot_reset(0)?;

        let need_pages = ceil_pages(anc.pos) as isize;
        self.engine
            .kv_load(0, Path::new(&anc_branch.kv_path), need_pages)?;
        self.engine.gdn_load(0, Path::new(anc_gdn))?;

        let mut replay_ids = Vec::new();
        for rn in &replay_nodes {
            replay_ids.extend_from_slice(&rn.delta_tokens);
        }
        if !replay_ids.is_empty() {
            self.engine.prefill(0, &replay_ids, &[], None, None)?;
        }

        let target_branch_id = if is_fork {
            self.new_branch_locked(&inner.db)?.branch_id
        } else {
            parent.branch_id.clone()
        };

        inner.hot_response_id = Some(parent.response_id.clone());
        inner.hot_branch_id = Some(target_branch_id.clone());
        inner.hot_pos = parent.pos;
        inner.hot_dirty = false;
        Self::touch_locked(&inner.db, &parent.response_id, &target_branch_id)?;
        Ok((Some(parent), target_branch_id))
    }

    pub fn commit_response(&self, p: CommitParams<'_>) -> Result<ResponseNode, StoreError> {
        let mut inner = self.inner.lock().unwrap();
        let now = now_unix();
        let delta_json = serde_json::to_string(p.delta_tokens).unwrap_or_else(|_| "[]".to_string());
        let resp_json = serde_json::to_string(p.response_json).unwrap_or_else(|_| "{}".to_string());

        inner.db.execute(
            "INSERT INTO responses(
                 response_id, parent_id, branch_id, pos, ended_with_im_end,
                 gdn_saved, gdn_path, delta_tokens_json, effort, has_tool_calls,
                 model_hash, response_json, created_at, last_used_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, 0, NULL, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
            params![
                p.response_id,
                p.parent_id,
                p.branch_id,
                p.pos as i64,
                if p.ended_with_im_end { 1i64 } else { 0i64 },
                delta_json,
                p.effort,
                if p.has_tool_calls { 1i64 } else { 0i64 },
                self.model_hash,
                resp_json,
                now,
                now,
            ],
        )?;
        inner.db.execute(
            "UPDATE branches SET tip_response_id = ?1, last_used_at = ?2 WHERE branch_id = ?3",
            params![p.response_id, now, p.branch_id],
        )?;

        let mut node = self
            .get_response_locked(&inner.db, p.response_id)?
            .ok_or_else(|| StoreError::Db("Committed response vanished".to_string()))?;
        let br = self
            .get_branch_locked(&inner.db, p.branch_id)?
            .ok_or_else(|| StoreError::Db("Committed branch vanished".to_string()))?;

        inner.hot_response_id = Some(p.response_id.to_string());
        inner.hot_branch_id = Some(p.branch_id.to_string());
        inner.hot_pos = p.pos;

        let should_save = (!p.has_tool_calls)
            || (br.kv_saved_pages == 0 && p.parent_id.is_some())
            || (p.pos.saturating_sub(br.kv_saved_pos) >= self.checkpoint_interval_tokens);

        if should_save {
            self.persist_slot_checkpoint_locked(&mut inner, &node, &br)?;
            inner.hot_dirty = false;
            if let Some(updated) = self.get_response_locked(&inner.db, p.response_id)? {
                node = updated;
            }
        } else {
            inner.hot_dirty = true;
        }

        Ok(node)
    }

    pub fn delete_response(&self, response_id: &str) -> Result<bool, StoreError> {
        let mut inner = self.inner.lock().unwrap();
        let Some(node) = self.get_response_locked(&inner.db, response_id)? else {
            return Ok(false);
        };
        unlink_quiet(node.gdn_path.as_deref());
        inner.db.execute(
            "UPDATE responses SET gdn_saved = 0, gdn_path = NULL WHERE response_id = ?1",
            params![response_id],
        )?;
        if inner.hot_response_id.as_deref() == Some(response_id) {
            inner.hot_response_id = None;
            inner.hot_dirty = false;
        }
        Ok(true)
    }

    pub fn disk_usage_bytes(&self) -> u64 {
        let mut total = 0u64;
        for d in [&self.branches_dir, &self.gdn_dir] {
            if let Ok(entries) = std::fs::read_dir(d) {
                for entry in entries.flatten() {
                    if let Ok(meta) = entry.metadata()
                        && meta.is_file() {
                            total = total.saturating_add(meta.len());
                        }
                }
            }
        }
        total
    }

    fn enforce_disk_quota_locked(
        &self,
        inner: &mut StoreInner,
        protected_branch: &str,
        protected_response: &str,
    ) -> Result<(), StoreError> {
        let mut usage = self.disk_usage_bytes();
        if usage <= inner.max_cache_bytes {
            return Ok(());
        }

        // Phase 1: Evict oldest interior `.gdn` snapshots (keep branch tips & protected response).
        let mut tip_ids: HashSet<String> = {
            let mut stmt = inner
                .db
                .prepare("SELECT tip_response_id FROM branches WHERE tip_response_id IS NOT NULL")?;
            stmt.query_map([], |r| r.get::<_, String>(0))?
                .filter_map(Result::ok)
                .collect()
        };
        tip_ids.insert(protected_response.to_string());

        let cands: Vec<(String, String)> = {
            let mut stmt = inner.db.prepare(
                "SELECT response_id, gdn_path FROM responses
                 WHERE gdn_saved = 1 AND gdn_path IS NOT NULL
                 ORDER BY last_used_at ASC",
            )?;
            stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
                .filter_map(Result::ok)
                .collect()
        };
        for (rid, gpath) in cands {
            if usage <= inner.max_cache_bytes {
                return Ok(());
            }
            if tip_ids.contains(&rid) {
                continue;
            }
            let sz = std::fs::metadata(&gpath).map(|m| m.len()).unwrap_or(0);
            unlink_quiet(Some(&gpath));
            inner.db.execute(
                "UPDATE responses SET gdn_saved = 0, gdn_path = NULL WHERE response_id = ?1",
                params![rid],
            )?;
            usage = usage.saturating_sub(sz);
        }

        // Phase 2: Evict oldest inactive entire branches (.kv + all .gdn on that branch).
        let branches: Vec<(String, String)> = {
            let mut stmt = inner.db.prepare(
                "SELECT branch_id, kv_path FROM branches WHERE branch_id != ?1 ORDER BY last_used_at ASC",
            )?;
            stmt.query_map(params![protected_branch], |r| Ok((r.get(0)?, r.get(1)?)))?
                .filter_map(Result::ok)
                .collect()
        };
        for (bid, kv_path) in branches {
            if usage <= inner.max_cache_bytes {
                return Ok(());
            }
            let gdns: Vec<String> = {
                let mut stmt = inner.db.prepare(
                    "SELECT gdn_path FROM responses WHERE branch_id = ?1 AND gdn_path IS NOT NULL",
                )?;
                stmt.query_map(params![bid], |r| r.get(0))?
                    .filter_map(Result::ok)
                    .collect()
            };
            for gp in gdns {
                let sz = std::fs::metadata(&gp).map(|m| m.len()).unwrap_or(0);
                unlink_quiet(Some(&gp));
                usage = usage.saturating_sub(sz);
            }
            let ksz = std::fs::metadata(&kv_path).map(|m| m.len()).unwrap_or(0);
            unlink_quiet(Some(&kv_path));
            usage = usage.saturating_sub(ksz);
            inner
                .db
                .execute("DELETE FROM responses WHERE branch_id = ?1", params![bid])?;
            inner
                .db
                .execute("DELETE FROM branches WHERE branch_id = ?1", params![bid])?;
        }
        Ok(())
    }

    pub fn close(&self) {
        let _ = self.flush_hot_slot();
    }
}
