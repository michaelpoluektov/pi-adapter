use std::collections::HashSet;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::{Connection, OptionalExtension, params};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::engine::{EngineClient, EngineError};
use crate::util::rand_hex;

pub const KV_PAGE_TOKENS: usize = 64;

/// Compute the deterministic 32-hex-char SHA-256 key for a prefix token sequence.
pub fn hash_prefix_tokens(tokens: &[u32]) -> String {
    let mut h = Sha256::new();
    for &t in tokens {
        h.update(t.to_le_bytes());
    }
    let digest = h.finalize();
    let mut out = String::with_capacity(32);
    for &b in &digest[..16] {
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PrefixPrepare {
    Hot { branch_id: String, pos: usize },
    Loaded { branch_id: String, pos: usize },
    Miss { branch_id: String },
}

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
    pub response_json: Option<Value>,
    pub created_at: f64,
}

#[derive(Debug, Clone)]
pub struct BranchRecord {
    pub branch_id: String,
    pub kv_path: String,
    pub kv_saved_pos: usize,
    pub kv_saved_pages: usize,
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
    hot_dirty: bool,
    hot_prefix_hash: Option<(String, usize)>,
    max_cache_bytes: u64,
    disk_usage_bytes: u64,
}

pub struct StateStore {
    branches_dir: PathBuf,
    gdn_dir: PathBuf,
    prefixes_dir: PathBuf,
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

fn file_len_quiet(path: &Path) -> u64 {
    std::fs::metadata(path).map(|m| m.len()).unwrap_or(0)
}

fn unlink_quiet(path: Option<&str>) {
    if let Some(p) = path {
        let _ = std::fs::remove_file(p);
    }
}

fn unlink_tracked(disk_usage: &mut u64, path: Option<&str>) {
    if let Some(p) = path {
        let sz = file_len_quiet(Path::new(p));
        if std::fs::remove_file(p).is_ok() {
            *disk_usage = disk_usage.saturating_sub(sz);
        }
    }
}

fn scan_disk_usage_bytes(dirs: &[&Path]) -> u64 {
    let mut total = 0u64;
    for d in dirs {
        if let Ok(entries) = std::fs::read_dir(d) {
            for entry in entries.flatten() {
                if let Ok(meta) = entry.metadata()
                    && meta.is_file()
                {
                    total = total.saturating_add(meta.len());
                }
            }
        }
    }
    total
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
        let root = cache_dir.as_ref();
        let branches_dir = root.join("branches");
        let gdn_dir = root.join("gdn");
        let prefixes_dir = root.join("prefixes");
        std::fs::create_dir_all(&branches_dir).map_err(|e| StoreError::Io(e.to_string()))?;
        std::fs::create_dir_all(&gdn_dir).map_err(|e| StoreError::Io(e.to_string()))?;
        std::fs::create_dir_all(&prefixes_dir).map_err(|e| StoreError::Io(e.to_string()))?;

        let model_hash = engine.model_fingerprint().to_string();
        let max_cache_bytes =
            ((max_cache_gib * (1024.0 * 1024.0 * 1024.0)) as u64).max(128 * 1024 * 1024);
        let mut db = Connection::open(root.join("index.sqlite"))?;
        Self::init_schema(&db)?;
        Self::purge_mismatched_model_rows(&mut db, &model_hash)?;
        let disk_usage_bytes = scan_disk_usage_bytes(&[&branches_dir, &gdn_dir, &prefixes_dir]);

        Ok(Self {
            branches_dir,
            gdn_dir,
            prefixes_dir,
            engine,
            model_hash,
            checkpoint_interval_tokens: checkpoint_interval_tokens.max(512),
            inner: Mutex::new(StoreInner {
                db,
                hot_response_id: None,
                hot_branch_id: None,
                hot_dirty: false,
                hot_prefix_hash: None,
                max_cache_bytes,
                disk_usage_bytes,
            }),
        })
    }

    fn lock_inner(&self) -> std::sync::MutexGuard<'_, StoreInner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn set_max_cache_bytes_for_test(&self, bytes: u64) {
        self.lock_inner().max_cache_bytes = bytes;
    }

    pub fn hot_response_id(&self) -> Option<String> {
        self.lock_inner().hot_response_id.clone()
    }

    pub fn hot_prefix_hash(&self) -> Option<String> {
        self.lock_inner()
            .hot_prefix_hash
            .as_ref()
            .map(|(h, _)| h.clone())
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
             CREATE TABLE IF NOT EXISTS prefix_cache (
                 prefix_hash TEXT PRIMARY KEY,
                 model_hash TEXT NOT NULL,
                 pos INTEGER NOT NULL,
                 kv_path TEXT NOT NULL,
                 gdn_path TEXT NOT NULL,
                 last_used_at REAL NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_resp_branch ON responses(branch_id);
             CREATE INDEX IF NOT EXISTS idx_resp_parent ON responses(parent_id);",
        )?;
        Ok(())
    }

    fn purge_mismatched_model_rows(
        db: &mut Connection,
        model_hash: &str,
    ) -> Result<(), StoreError> {
        for sql in [
            "SELECT gdn_path FROM responses WHERE model_hash != ?1 AND gdn_path IS NOT NULL",
            "SELECT kv_path FROM branches WHERE model_hash != ?1",
            "SELECT kv_path FROM prefix_cache WHERE model_hash != ?1",
            "SELECT gdn_path FROM prefix_cache WHERE model_hash != ?1",
        ] {
            let mut stmt = db.prepare(sql)?;
            let paths: Vec<String> = stmt
                .query_map(params![model_hash], |r| r.get(0))?
                .filter_map(Result::ok)
                .collect();
            for p in paths {
                unlink_quiet(Some(&p));
            }
        }
        let tx = db.transaction()?;
        tx.execute(
            "DELETE FROM responses WHERE model_hash != ?1",
            params![model_hash],
        )?;
        tx.execute(
            "DELETE FROM branches WHERE model_hash != ?1",
            params![model_hash],
        )?;
        tx.execute(
            "DELETE FROM prefix_cache WHERE model_hash != ?1",
            params![model_hash],
        )?;
        tx.commit()?;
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
            response_json: resp_str.and_then(|s| serde_json::from_str(&s).ok()),
            created_at: row.get("created_at")?,
        })
    }

    fn row_to_branch(row: &rusqlite::Row<'_>) -> rusqlite::Result<BranchRecord> {
        Ok(BranchRecord {
            branch_id: row.get("branch_id")?,
            kv_path: row.get("kv_path")?,
            kv_saved_pos: row.get::<_, i64>("kv_saved_pos")? as usize,
            kv_saved_pages: row.get::<_, i64>("kv_saved_pages")? as usize,
        })
    }

    fn get_response_locked(
        &self,
        db: &Connection,
        response_id: &str,
    ) -> Result<Option<ResponseNode>, StoreError> {
        Ok(db
            .query_row(
                "SELECT response_id, parent_id, branch_id, pos, ended_with_im_end,
                        gdn_saved, gdn_path, delta_tokens_json, effort, response_json, created_at
                 FROM responses WHERE response_id = ?1 AND model_hash = ?2",
                params![response_id, self.model_hash],
                Self::row_to_node,
            )
            .optional()?)
    }

    fn get_branch_locked(
        &self,
        db: &Connection,
        branch_id: &str,
    ) -> Result<Option<BranchRecord>, StoreError> {
        Ok(db
            .query_row(
                "SELECT branch_id, kv_path, kv_saved_pos, kv_saved_pages
                 FROM branches WHERE branch_id = ?1 AND model_hash = ?2",
                params![branch_id, self.model_hash],
                Self::row_to_branch,
            )
            .optional()?)
    }

    pub fn get_response(&self, response_id: &str) -> Result<Option<ResponseNode>, StoreError> {
        let inner = self.lock_inner();
        self.get_response_locked(&inner.db, response_id)
    }

    pub fn get_resumable_response(
        &self,
        response_id: &str,
    ) -> Result<Option<ResponseNode>, StoreError> {
        let inner = self.lock_inner();
        let Some(node) = self.get_response_locked(&inner.db, response_id)? else {
            return Ok(None);
        };
        if inner.hot_response_id.as_deref() == Some(response_id) {
            return Ok(Some(node));
        }
        if self
            .find_restorable_ancestor_locked(&inner.db, &node)?
            .0
            .is_some()
        {
            Ok(Some(node))
        } else {
            Ok(None)
        }
    }

    pub fn is_resumable(&self, response_id: &str) -> bool {
        self.get_resumable_response(response_id)
            .is_ok_and(|opt| opt.is_some())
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
                && let Some(br) = self.get_branch_locked(db, &n.branch_id)?
            {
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
        let bid = format!("br_{}", rand_hex(8));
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
        })
    }

    pub fn invalidate_hot_slot(&self) {
        let mut inner = self.lock_inner();
        inner.hot_response_id = None;
        inner.hot_branch_id = None;
        inner.hot_dirty = false;
        inner.hot_prefix_hash = None;
    }

    pub fn flush_hot_slot(&self) -> Result<(), StoreError> {
        let mut inner = self.lock_inner();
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
        self.persist_slot_checkpoint_locked(inner, &node.response_id, node.pos, &br)?;
        inner.hot_dirty = false;
        Ok(())
    }

    fn persist_slot_checkpoint_locked(
        &self,
        inner: &mut StoreInner,
        response_id: &str,
        pos: usize,
        br: &BranchRecord,
    ) -> Result<(), StoreError> {
        let kv_path = Path::new(&br.kv_path);
        let gdn_path_buf = self.gdn_dir.join(format!("{response_id}.gdn"));
        let gdn_path = gdn_path_buf.to_string_lossy().into_owned();
        let from_page = if br.kv_saved_pages > 0 && kv_path.exists() {
            br.kv_saved_pos / KV_PAGE_TOKENS
        } else {
            0
        };

        let old_kv_sz = file_len_quiet(kv_path);
        let old_gdn_sz = file_len_quiet(&gdn_path_buf);

        let total_pages = self.engine.kv_save(0, kv_path, from_page)?;
        let new_kv_sz = file_len_quiet(kv_path);
        inner.disk_usage_bytes = inner
            .disk_usage_bytes
            .saturating_sub(old_kv_sz)
            .saturating_add(new_kv_sz);

        self.engine.gdn_save(0, &gdn_path_buf)?;
        let new_gdn_sz = file_len_quiet(&gdn_path_buf);
        inner.disk_usage_bytes = inner
            .disk_usage_bytes
            .saturating_sub(old_gdn_sz)
            .saturating_add(new_gdn_sz);

        let now = now_unix();
        let tx = inner.db.transaction()?;
        tx.execute(
            "UPDATE branches
             SET kv_saved_pos = ?1, kv_saved_pages = ?2, tip_response_id = ?3, last_used_at = ?4
             WHERE branch_id = ?5",
            params![pos as i64, total_pages as i64, response_id, now, br.branch_id],
        )?;
        tx.execute(
            "UPDATE responses
             SET gdn_saved = 1, gdn_path = ?1, last_used_at = ?2
             WHERE response_id = ?3",
            params![gdn_path, now, response_id],
        )?;
        tx.commit()?;

        self.enforce_disk_quota_locked(inner, Some(&br.branch_id), Some(response_id), None)?;
        Ok(())
    }

    fn touch_locked(db: &mut Connection, response_id: &str, branch_id: &str) -> Result<(), StoreError> {
        let now = now_unix();
        let tx = db.transaction()?;
        tx.execute(
            "UPDATE responses SET last_used_at = ?1 WHERE response_id = ?2",
            params![now, response_id],
        )?;
        tx.execute(
            "UPDATE branches SET last_used_at = ?1 WHERE branch_id = ?2",
            params![now, branch_id],
        )?;
        tx.commit()?;
        Ok(())
    }

    fn lookup_prefix_locked(
        &self,
        inner: &mut StoreInner,
        prefix_hash: &str,
    ) -> Result<Option<(usize, String, String)>, StoreError> {
        let row: Option<(i64, String, String)> = inner
            .db
            .query_row(
                "SELECT pos, kv_path, gdn_path FROM prefix_cache
                 WHERE prefix_hash = ?1 AND model_hash = ?2",
                params![prefix_hash, self.model_hash],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .optional()?;
        let Some((pos, kv_path, gdn_path)) = row else {
            return Ok(None);
        };
        if Path::new(&kv_path).exists() && Path::new(&gdn_path).exists() {
            Ok(Some((pos as usize, kv_path, gdn_path)))
        } else {
            unlink_tracked(&mut inner.disk_usage_bytes, Some(&kv_path));
            unlink_tracked(&mut inner.disk_usage_bytes, Some(&gdn_path));
            let _ = inner.db.execute(
                "DELETE FROM prefix_cache WHERE prefix_hash = ?1",
                params![prefix_hash],
            );
            Ok(None)
        }
    }

    fn touch_prefix_locked(db: &Connection, prefix_hash: &str) {
        let now = now_unix();
        let _ = db.execute(
            "UPDATE prefix_cache SET last_used_at = ?1 WHERE prefix_hash = ?2",
            params![now, prefix_hash],
        );
    }

    /// Prepare slot 0 for a fresh conversation (`previous_response_id == None`) using the
    /// deterministic system-prompt + tools prefix cache. Always allocates a fresh `branch_id`
    /// so shared `prefixes/<hash>.kv` files remain immutable.
    pub fn prepare_for_prefix(&self, prefix_hash: &str) -> Result<PrefixPrepare, StoreError> {
        let mut inner = self.lock_inner();
        self.flush_hot_slot_locked(&mut inner)?;

        // 1. Already hot in slot 0 (e.g. from /v1/responses/warmup): zero reset, zero I/O!
        if let Some((ref hot_hash, pos)) = inner.hot_prefix_hash
            && hot_hash == prefix_hash
        {
            let br = self.new_branch_locked(&inner.db)?;
            Self::touch_prefix_locked(&inner.db, prefix_hash);
            inner.hot_prefix_hash = None;
            inner.hot_response_id = None;
            inner.hot_branch_id = Some(br.branch_id.clone());
            inner.hot_dirty = false;
            return Ok(PrefixPrepare::Hot {
                branch_id: br.branch_id,
                pos,
            });
        }

        // 2. Present on disk in prefix_cache: reset + load immutable prefix KV + GDN.
        if let Some((pos, kv_path, gdn_path)) = self.lookup_prefix_locked(&mut inner, prefix_hash)? {
            inner.hot_response_id = None;
            inner.hot_branch_id = None;
            inner.hot_dirty = false;
            inner.hot_prefix_hash = None;

            self.engine.slot_reset(0)?;
            self.engine.kv_load(0, Path::new(&kv_path), -1)?;
            self.engine.gdn_load(0, Path::new(&gdn_path))?;

            Self::touch_prefix_locked(&inner.db, prefix_hash);
            let br = self.new_branch_locked(&inner.db)?;
            inner.hot_branch_id = Some(br.branch_id.clone());
            return Ok(PrefixPrepare::Loaded {
                branch_id: br.branch_id,
                pos,
            });
        }

        // 3. Cache miss: reset slot 0 so caller can prefill prefix, checkpoint, and continue.
        inner.hot_response_id = None;
        inner.hot_branch_id = None;
        inner.hot_dirty = false;
        inner.hot_prefix_hash = None;

        self.engine.slot_reset(0)?;
        let br = self.new_branch_locked(&inner.db)?;
        inner.hot_branch_id = Some(br.branch_id.clone());
        Ok(PrefixPrepare::Miss {
            branch_id: br.branch_id,
        })
    }

    /// Save the current slot 0 state (after prefilling `prefix_tokens`) into the shared prefix
    /// cache. Set `keep_hot_prefix = true` during warmup so the next Turn 1 hits `PrefixPrepare::Hot`.
    pub fn save_prefix_checkpoint(
        &self,
        prefix_hash: &str,
        pos: usize,
        keep_hot_prefix: bool,
    ) -> Result<(), StoreError> {
        let mut inner = self.lock_inner();
        let kv_path_buf = self.prefixes_dir.join(format!("{prefix_hash}.kv"));
        let gdn_path_buf = self.prefixes_dir.join(format!("{prefix_hash}.gdn"));
        let kv_path = kv_path_buf.to_string_lossy().into_owned();
        let gdn_path = gdn_path_buf.to_string_lossy().into_owned();

        let old_kv_sz = file_len_quiet(&kv_path_buf);
        let old_gdn_sz = file_len_quiet(&gdn_path_buf);

        self.engine.kv_save(0, &kv_path_buf, 0)?;
        let new_kv_sz = file_len_quiet(&kv_path_buf);
        inner.disk_usage_bytes = inner
            .disk_usage_bytes
            .saturating_sub(old_kv_sz)
            .saturating_add(new_kv_sz);

        self.engine.gdn_save(0, &gdn_path_buf)?;
        let new_gdn_sz = file_len_quiet(&gdn_path_buf);
        inner.disk_usage_bytes = inner
            .disk_usage_bytes
            .saturating_sub(old_gdn_sz)
            .saturating_add(new_gdn_sz);

        let now = now_unix();
        inner.db.execute(
            "INSERT INTO prefix_cache(prefix_hash, model_hash, pos, kv_path, gdn_path, last_used_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)
             ON CONFLICT(prefix_hash) DO UPDATE SET
                 model_hash = excluded.model_hash,
                 pos = excluded.pos,
                 kv_path = excluded.kv_path,
                 gdn_path = excluded.gdn_path,
                 last_used_at = excluded.last_used_at",
            params![prefix_hash, self.model_hash, pos as i64, kv_path, gdn_path, now],
        )?;

        if keep_hot_prefix {
            inner.hot_response_id = None;
            inner.hot_branch_id = None;
            inner.hot_dirty = false;
            inner.hot_prefix_hash = Some((prefix_hash.to_string(), pos));
        } else {
            inner.hot_prefix_hash = None;
        }

        let protected_branch = inner.hot_branch_id.clone();
        self.enforce_disk_quota_locked(
            &mut inner,
            protected_branch.as_deref(),
            None,
            Some(prefix_hash),
        )?;
        Ok(())
    }

    /// Ensure slot 0 is warm with `prefix_hash` (for `POST /v1/responses/warmup`).
    /// Returns `Ok(Some(pos))` if already hot or loaded from disk; `Ok(None)` after `slot_reset(0)`
    /// if the caller must prefill the prefix and call `save_prefix_checkpoint(hash, pos, true)`.
    pub fn warmup_prefix_slot(&self, prefix_hash: &str) -> Result<Option<usize>, StoreError> {
        let mut inner = self.lock_inner();
        if let Some((ref hot_hash, pos)) = inner.hot_prefix_hash
            && hot_hash == prefix_hash
        {
            Self::touch_prefix_locked(&inner.db, prefix_hash);
            return Ok(Some(pos));
        }

        self.flush_hot_slot_locked(&mut inner)?;

        if let Some((pos, kv_path, gdn_path)) = self.lookup_prefix_locked(&mut inner, prefix_hash)? {
            inner.hot_response_id = None;
            inner.hot_branch_id = None;
            inner.hot_dirty = false;
            inner.hot_prefix_hash = None;

            self.engine.slot_reset(0)?;
            self.engine.kv_load(0, Path::new(&kv_path), -1)?;
            self.engine.gdn_load(0, Path::new(&gdn_path))?;

            Self::touch_prefix_locked(&inner.db, prefix_hash);
            inner.hot_prefix_hash = Some((prefix_hash.to_string(), pos));
            return Ok(Some(pos));
        }

        inner.hot_response_id = None;
        inner.hot_branch_id = None;
        inner.hot_dirty = false;
        inner.hot_prefix_hash = None;
        self.engine.slot_reset(0)?;
        Ok(None)
    }

    pub fn prepare_for_request(
        &self,
        previous_response_id: Option<&str>,
    ) -> Result<(Option<ResponseNode>, String), StoreError> {
        let mut inner = self.lock_inner();
        let Some(prev_id) = previous_response_id else {
            self.flush_hot_slot_locked(&mut inner)?;
            inner.hot_response_id = None;
            inner.hot_branch_id = None;
            inner.hot_dirty = false;
            inner.hot_prefix_hash = None;
            self.engine.slot_reset(0)?;
            let br = self.new_branch_locked(&inner.db)?;
            inner.hot_branch_id = Some(br.branch_id.clone());
            return Ok((None, br.branch_id));
        };

        let Some(parent) = self.get_response_locked(&inner.db, prev_id)? else {
            return Err(StoreError::NotFound(format!(
                "Unknown previous_response_id: {prev_id}"
            )));
        };

        let is_fork = inner
            .db
            .query_row(
                "SELECT 1 FROM responses WHERE parent_id = ?1 AND branch_id = ?2 LIMIT 1",
                params![parent.response_id, parent.branch_id],
                |r| r.get::<_, i64>(0),
            )
            .optional()?
            .is_some();

        if inner.hot_response_id.as_deref() == Some(parent.response_id.as_str()) {
            let target_branch_id = if is_fork {
                self.new_branch_locked(&inner.db)?.branch_id
            } else {
                parent.branch_id.clone()
            };
            Self::touch_locked(&mut inner.db, &parent.response_id, &target_branch_id)?;
            inner.hot_branch_id = Some(target_branch_id.clone());
            inner.hot_prefix_hash = None;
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
        inner.hot_response_id = None;
        inner.hot_branch_id = None;
        inner.hot_dirty = false;
        inner.hot_prefix_hash = None;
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
        inner.hot_dirty = false;
        inner.hot_prefix_hash = None;
        Self::touch_locked(&mut inner.db, &parent.response_id, &target_branch_id)?;
        Ok((Some(parent), target_branch_id))
    }

    pub fn commit_response(&self, p: CommitParams<'_>) -> Result<(), StoreError> {
        let mut inner = self.lock_inner();
        let now = now_unix();
        let delta_json = serde_json::to_string(p.delta_tokens).unwrap_or_else(|_| "[]".to_string());
        let resp_json = serde_json::to_string(p.response_json).unwrap_or_else(|_| "{}".to_string());

        {
            let tx = inner.db.transaction()?;
            tx.execute(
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
                    i64::from(p.ended_with_im_end),
                    delta_json,
                    p.effort,
                    i64::from(p.has_tool_calls),
                    self.model_hash,
                    resp_json,
                    now,
                    now,
                ],
            )?;
            tx.execute(
                "UPDATE branches SET tip_response_id = ?1, last_used_at = ?2 WHERE branch_id = ?3",
                params![p.response_id, now, p.branch_id],
            )?;
            tx.commit()?;
        }

        let br = self
            .get_branch_locked(&inner.db, p.branch_id)?
            .ok_or_else(|| StoreError::Db("Committed branch vanished".to_string()))?;

        inner.hot_response_id = Some(p.response_id.to_string());
        inner.hot_branch_id = Some(p.branch_id.to_string());
        inner.hot_prefix_hash = None;

        // Lazy checkpointing: keep the active branch hot in slot 0 with zero SSD writes per turn,
        // flushing only when crossing `checkpoint_interval_tokens` or on branch switch / unload / shutdown.
        let should_save = p.pos.saturating_sub(br.kv_saved_pos) >= self.checkpoint_interval_tokens;

        if should_save {
            self.persist_slot_checkpoint_locked(&mut inner, p.response_id, p.pos, &br)?;
            inner.hot_dirty = false;
        } else {
            inner.hot_dirty = true;
        }

        Ok(())
    }

    pub fn delete_response(&self, response_id: &str) -> Result<bool, StoreError> {
        let mut inner = self.lock_inner();
        let Some(node) = self.get_response_locked(&inner.db, response_id)? else {
            return Ok(false);
        };
        unlink_tracked(&mut inner.disk_usage_bytes, node.gdn_path.as_deref());
        let cleared_hot = inner.hot_response_id.as_deref() == Some(response_id);
        if cleared_hot {
            inner.hot_response_id = None;
            inner.hot_dirty = false;
        }
        let mut branch_kv_to_unlink: Option<String> = None;
        {
            let tx = inner.db.transaction()?;
            tx.execute(
                "DELETE FROM responses WHERE response_id = ?1",
                params![response_id],
            )?;
            let remaining: Option<i64> = tx
                .query_row(
                    "SELECT 1 FROM responses WHERE branch_id = ?1 LIMIT 1",
                    params![node.branch_id],
                    |r| r.get(0),
                )
                .optional()?;
            if remaining.is_none() {
                branch_kv_to_unlink = tx
                    .query_row(
                        "SELECT kv_path FROM branches WHERE branch_id = ?1",
                        params![node.branch_id],
                        |r| r.get(0),
                    )
                    .optional()?;
                tx.execute(
                    "DELETE FROM branches WHERE branch_id = ?1",
                    params![node.branch_id],
                )?;
            }
            tx.commit()?;
        }
        if let Some(kv_path) = branch_kv_to_unlink {
            unlink_tracked(&mut inner.disk_usage_bytes, Some(&kv_path));
            if inner.hot_branch_id.as_deref() == Some(node.branch_id.as_str()) {
                inner.hot_branch_id = None;
            }
        }
        Ok(true)
    }

    pub fn disk_usage_bytes(&self) -> u64 {
        self.lock_inner().disk_usage_bytes
    }

    fn enforce_disk_quota_locked(
        &self,
        inner: &mut StoreInner,
        protected_branch: Option<&str>,
        protected_response: Option<&str>,
        protected_prefix: Option<&str>,
    ) -> Result<(), StoreError> {
        if inner.disk_usage_bytes <= inner.max_cache_bytes {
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
        if let Some(pr) = protected_response {
            tip_ids.insert(pr.to_string());
        }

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
        let mut cleared_gdns: Vec<String> = Vec::new();
        for (rid, gpath) in cands {
            if inner.disk_usage_bytes <= inner.max_cache_bytes {
                break;
            }
            if tip_ids.contains(&rid) {
                continue;
            }
            unlink_tracked(&mut inner.disk_usage_bytes, Some(&gpath));
            cleared_gdns.push(rid);
        }
        if !cleared_gdns.is_empty() {
            let tx = inner.db.transaction()?;
            for rid in cleared_gdns {
                tx.execute(
                    "UPDATE responses SET gdn_saved = 0, gdn_path = NULL WHERE response_id = ?1",
                    params![rid],
                )?;
            }
            tx.commit()?;
        }
        if inner.disk_usage_bytes <= inner.max_cache_bytes {
            return Ok(());
        }

        // Phase 2: Global LRU eviction across inactive branches and unused prefix_cache entries.
        enum EvictItem {
            Branch {
                branch_id: String,
                kv_path: String,
            },
            Prefix {
                prefix_hash: String,
                kv_path: String,
                gdn_path: String,
            },
        }

        let hot_branch = inner.hot_branch_id.clone();
        let hot_prefix = inner.hot_prefix_hash.as_ref().map(|(h, _)| h.clone());
        let mut evictables: Vec<(f64, EvictItem)> = Vec::new();

        {
            let mut stmt = inner
                .db
                .prepare("SELECT branch_id, kv_path, last_used_at FROM branches")?;
            let rows = stmt
                .query_map([], |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, f64>(2)?,
                    ))
                })?
                .filter_map(Result::ok);
            for (bid, kv_path, ts) in rows {
                if protected_branch == Some(bid.as_str()) || hot_branch.as_deref() == Some(bid.as_str())
                {
                    continue;
                }
                evictables.push((ts, EvictItem::Branch { branch_id: bid, kv_path }));
            }
        }

        {
            let mut stmt = inner
                .db
                .prepare("SELECT prefix_hash, kv_path, gdn_path, last_used_at FROM prefix_cache")?;
            let rows = stmt
                .query_map([], |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, f64>(3)?,
                    ))
                })?
                .filter_map(Result::ok);
            for (ph, kv_path, gdn_path, ts) in rows {
                if protected_prefix == Some(ph.as_str()) || hot_prefix.as_deref() == Some(ph.as_str())
                {
                    continue;
                }
                evictables.push((
                    ts,
                    EvictItem::Prefix {
                        prefix_hash: ph,
                        kv_path,
                        gdn_path,
                    },
                ));
            }
        }

        evictables.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut evicted_branches: Vec<String> = Vec::new();
        let mut evicted_prefixes: Vec<String> = Vec::new();
        for (_, item) in evictables {
            if inner.disk_usage_bytes <= inner.max_cache_bytes {
                break;
            }
            match item {
                EvictItem::Branch { branch_id, kv_path } => {
                    let gdns: Vec<String> = {
                        let mut stmt = inner.db.prepare(
                            "SELECT gdn_path FROM responses WHERE branch_id = ?1 AND gdn_path IS NOT NULL",
                        )?;
                        stmt.query_map(params![branch_id], |r| r.get(0))?
                            .filter_map(Result::ok)
                            .collect()
                    };
                    for gp in gdns {
                        unlink_tracked(&mut inner.disk_usage_bytes, Some(&gp));
                    }
                    unlink_tracked(&mut inner.disk_usage_bytes, Some(&kv_path));
                    evicted_branches.push(branch_id);
                }
                EvictItem::Prefix {
                    prefix_hash,
                    kv_path,
                    gdn_path,
                } => {
                    unlink_tracked(&mut inner.disk_usage_bytes, Some(&kv_path));
                    unlink_tracked(&mut inner.disk_usage_bytes, Some(&gdn_path));
                    evicted_prefixes.push(prefix_hash);
                }
            }
        }

        if !evicted_branches.is_empty() || !evicted_prefixes.is_empty() {
            let tx = inner.db.transaction()?;
            for branch_id in evicted_branches {
                tx.execute(
                    "DELETE FROM responses WHERE branch_id = ?1",
                    params![branch_id],
                )?;
                tx.execute(
                    "DELETE FROM branches WHERE branch_id = ?1",
                    params![branch_id],
                )?;
            }
            for prefix_hash in evicted_prefixes {
                tx.execute(
                    "DELETE FROM prefix_cache WHERE prefix_hash = ?1",
                    params![prefix_hash],
                )?;
            }
            tx.commit()?;
        }
        Ok(())
    }

    pub fn close(&self) {
        let _ = self.flush_hot_slot();
    }
}
