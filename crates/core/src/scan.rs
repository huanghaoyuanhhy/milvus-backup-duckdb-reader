//! `milvus_backup_scan(root_path, backup_name, collection)` — read the rows
//! of one collection straight out of a Milvus backup.
//!
//! Two overloads share one execution path: the three-key form locates the
//! backup as `{root_path}/{backup_name}`, the two-key form
//! `(path, collection)` takes the backup directory itself. Bind reads only
//! the meta JSON (same helpers as the other functions),
//! resolves the collection's segments, and declares the output schema from
//! the collection schema. Execution claims one segment per batch (claim_batch
//! + a shared task counter), opens only the binlog files of projected columns
//! (plus pk/timestamp when delete filtering is on), decodes them with the
//! in-house parquet reader, and applies delta-log tombstones by default so
//! the output matches what a restored Milvus would return. Reads go through
//! DuckDB's FileSystem, so `s3://` paths work via httpfs credentials.

use std::collections::{HashMap, VecDeque};
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use duckdb_neo::{
    AsDuckDB, DuckDBType, Error, Parameters, Result, ToValue,
    bind_arguments::BindArguments,
    connection::{Context, FFILink},
    data_chunk::DataChunk,
    extension::Extension,
    file::{File, FileBuilder, FileSystem},
    logical_type::LogicalType,
    signature::{
        FunctionDocumentationBuilder, FunctionParameter, FunctionParameterKind, SignatureBuilder,
    },
    table_function::{
        BindFunctionHandle, ExecColumnInfo, InitColumnData, OrderPreservation,
        TableClaimBatchCallbacks, TableFunctionBuilder, TableFunctionCallbacks,
    },
    types::{BlobValue, List},
    value::Value,
    vector::{RowWriter, Unknown},
};

use crate::binlog::{self, BinlogKind};
use crate::meta::{
    LevelAttribution, SegmentMeta, backup_dir, constant_string, normalize_root, read_backup_meta,
    read_required_collections, resolve_collection,
};
use crate::parquet::{self, ChunkReader, ColumnData, FileView, Values};
use crate::paths::backup_log_paths;
use crate::schema::{self, MilvusField, TargetKind};
use crate::tombstone::{Pk, Tombstones};

pub(crate) struct ScanFunction;

/// Two-argument overload: the path is the backup directory itself.
pub(crate) struct ScanAtPathFunction;

/// Maximum rows produced per exec call; matches DuckDB's standard vector
/// size, keeping output chunks aligned with the engine's expectations.
const CHUNK_ROWS: usize = 2048;

// --- bind-time data ---------------------------------------------------------

pub(crate) struct BindData {
    /// Declared output columns in order: system columns first (when
    /// requested), then user fields in schema order.
    columns: Vec<OutputColumn>,
    /// Data segments sorted by segment id for deterministic claiming; L0
    /// segments are tombstone sources, not tasks.
    tasks: Vec<SegmentTask>,
    /// Sum of segment num_of_rows; an upper bound (deletes shrink it).
    estimated_rows: u64,
    apply_deletes: bool,
    /// Backup-relative deltalog candidate lists (deduped), read once by
    /// init_global_state when delete filtering is active.
    delta_sources: Vec<Vec<String>>,
    pk_field_id: Option<i64>,
    dir: String,
}

struct OutputColumn {
    name: String,
    source: ColumnSource,
    target: TargetKind,
}

#[derive(Clone)]
enum ColumnSource {
    /// Field 0 (RowID), exposed by `include_system`.
    RowId,
    /// Field 1 (Timestamp), exposed by `include_system`.
    Timestamp,
    Field(MilvusField),
}

impl ColumnSource {
    fn field_id(&self) -> i64 {
        match self {
            ColumnSource::RowId => 0,
            ColumnSource::Timestamp => 1,
            ColumnSource::Field(field) => field.field_id,
        }
    }
}

pub(crate) struct SegmentTask {
    pub(crate) segment_id: i64,
    /// Every insert-log file of the segment, in meta order. Milvus 2.6+
    /// writes column-group ids (or nothing) into the meta's `fieldID`, so the
    /// true field mapping is discovered by opening each file at task-cursor
    /// build time (envelope descriptor / parquet field ids); `declared` is
    /// only a fallback for footers without field-id annotations.
    pub(crate) files: Vec<SegmentFile>,
}

pub(crate) struct SegmentFile {
    pub(crate) candidates: Vec<String>,
    /// fieldID the meta attributes this file to, when present.
    pub(crate) declared: Option<i64>,
}

// --- duckdb-neo plumbing ----------------------------------------------------

pub(crate) struct GlobalState {
    next_task: AtomicUsize,
    rows_done: AtomicU64,
    estimated_rows: u64,
    /// Built once per scan when delete filtering is active and the backup has
    /// delta logs; empty otherwise.
    tombstones: OnceLock<Arc<Tombstones>>,
}

pub(crate) struct LocalState {
    task_index: Option<usize>,
    cursor: Option<TaskCursor>,
}

impl TableFunctionCallbacks for ScanFunction {
    type BindData = BindData;
    type GlobalState = GlobalState;
    type LocalState = LocalState;

    fn bind(
        &self,
        context: &Context,
        arguments: BindArguments<'_>,
        bind_handle: BindFunctionHandle<'_>,
    ) -> Result<Self::BindData> {
        let root = normalize_root(constant_string(&arguments, 0, "root_path")?);
        let backup_name = constant_string(&arguments, 1, "backup_name")?;
        let dir = backup_dir(&root, &backup_name)?;
        bind_after_dir(context, &arguments, &dir, 2, bind_handle)
    }

    fn init_global_state(
        &self,
        context: &Context,
        bind_data: &Self::BindData,
        column_data: InitColumnData<'_>,
    ) -> Result<Option<Self::GlobalState>> {
        init_global_state(context, bind_data, column_data)
    }

    fn max_threads(
        &self,
        _context: &Context,
        bind_data: &Self::BindData,
        _global_state: Option<&Self::GlobalState>,
        _column_data: InitColumnData<'_>,
    ) -> Result<Option<NonZeroUsize>> {
        Ok(NonZeroUsize::new(bind_data.tasks.len()))
    }

    fn init_local_state(
        &self,
        context: &Context,
        bind_data: &Self::BindData,
        global_state: Option<&Self::GlobalState>,
        column_data: InitColumnData<'_>,
    ) -> Result<Option<Self::LocalState>> {
        init_local_state(context, bind_data, global_state, column_data)
    }

    fn progress(
        &self,
        context: &Context,
        bind_data: &Self::BindData,
        global_state: Option<&Self::GlobalState>,
    ) -> Result<Option<f64>> {
        progress_report(context, bind_data, global_state)
    }

    fn exec(
        &self,
        context: &Context,
        bind_data: &Self::BindData,
        local_state: Option<&mut Self::LocalState>,
        global_state: Option<&Self::GlobalState>,
        output: &mut DataChunk<'_>,
        column_info: ExecColumnInfo<'_>,
    ) -> Result<()> {
        exec_chunk(context, bind_data, local_state, global_state, output, column_info)
    }
}

impl TableFunctionCallbacks for ScanAtPathFunction {
    type BindData = BindData;
    type GlobalState = GlobalState;
    type LocalState = LocalState;

    fn bind(
        &self,
        context: &Context,
        arguments: BindArguments<'_>,
        bind_handle: BindFunctionHandle<'_>,
    ) -> Result<Self::BindData> {
        let path = normalize_root(constant_string(&arguments, 0, "path")?);
        bind_after_dir(context, &arguments, &path, 1, bind_handle)
    }

    fn init_global_state(
        &self,
        context: &Context,
        bind_data: &Self::BindData,
        column_data: InitColumnData<'_>,
    ) -> Result<Option<Self::GlobalState>> {
        init_global_state(context, bind_data, column_data)
    }

    fn max_threads(
        &self,
        _context: &Context,
        bind_data: &Self::BindData,
        _global_state: Option<&Self::GlobalState>,
        _column_data: InitColumnData<'_>,
    ) -> Result<Option<NonZeroUsize>> {
        Ok(NonZeroUsize::new(bind_data.tasks.len()))
    }

    fn init_local_state(
        &self,
        context: &Context,
        bind_data: &Self::BindData,
        global_state: Option<&Self::GlobalState>,
        column_data: InitColumnData<'_>,
    ) -> Result<Option<Self::LocalState>> {
        init_local_state(context, bind_data, global_state, column_data)
    }

    fn progress(
        &self,
        context: &Context,
        bind_data: &Self::BindData,
        global_state: Option<&Self::GlobalState>,
    ) -> Result<Option<f64>> {
        progress_report(context, bind_data, global_state)
    }

    fn exec(
        &self,
        context: &Context,
        bind_data: &Self::BindData,
        local_state: Option<&mut Self::LocalState>,
        global_state: Option<&Self::GlobalState>,
        output: &mut DataChunk<'_>,
        column_info: ExecColumnInfo<'_>,
    ) -> Result<()> {
        exec_chunk(context, bind_data, local_state, global_state, output, column_info)
    }
}

impl TableClaimBatchCallbacks for ScanFunction {
    fn claim_batch(
        &self,
        context: &Context,
        bind_data: &Self::BindData,
        local_state: Option<&mut Self::LocalState>,
        global_state: Option<&Self::GlobalState>,
    ) -> Result<bool> {
        claim_batch(context, bind_data, local_state, global_state)
    }
}

impl TableClaimBatchCallbacks for ScanAtPathFunction {
    fn claim_batch(
        &self,
        context: &Context,
        bind_data: &Self::BindData,
        local_state: Option<&mut Self::LocalState>,
        global_state: Option<&Self::GlobalState>,
    ) -> Result<bool> {
        claim_batch(context, bind_data, local_state, global_state)
    }
}

// --- shared callbacks -------------------------------------------------------

/// Shared init for both overloads: tombstones are built once per scan, so
/// exec only reads the ready map.
fn init_global_state(
    context: &Context,
    bind_data: &BindData,
    _column_data: InitColumnData<'_>,
) -> Result<Option<GlobalState>> {
    let tombstones = OnceLock::new();
    if bind_data.apply_deletes && !bind_data.delta_sources.is_empty() {
        let built = build_tombstones(context, &bind_data.dir, &bind_data.delta_sources)?;
        tombstones
            .set(built)
            .map_err(|_| Error::api_error("tombstones already built"))?;
    }
    let global = GlobalState {
        next_task: AtomicUsize::new(0),
        rows_done: AtomicU64::new(0),
        estimated_rows: bind_data.estimated_rows,
        tombstones,
    };
    Ok(Some(global))
}

/// Shared local-state init for both overloads.
fn init_local_state(
    _context: &Context,
    _bind_data: &BindData,
    _global_state: Option<&GlobalState>,
    _column_data: InitColumnData<'_>,
) -> Result<Option<LocalState>> {
    Ok(Some(LocalState {
        task_index: None,
        cursor: None,
    }))
}

/// Shared progress for both overloads.
fn progress_report(
    _context: &Context,
    _bind_data: &BindData,
    global_state: Option<&GlobalState>,
) -> Result<Option<f64>> {
    let Some(global) = global_state else {
        return Ok(None);
    };
    if global.estimated_rows == 0 {
        return Ok(None);
    }
    let done = global.rows_done.load(Ordering::SeqCst);
    Ok(Some((done as f64 / global.estimated_rows as f64).min(1.0)))
}

/// Shared task claiming for both overloads: claim_batch runs before a
/// thread's first exec and after every exec that produced zero rows (task
/// finished) — each call advances to the next task. File opening happens
/// lazily in exec so this callback never blocks other threads on I/O.
fn claim_batch(
    _context: &Context,
    bind_data: &BindData,
    local_state: Option<&mut LocalState>,
    global_state: Option<&GlobalState>,
) -> Result<bool> {
    let Some(local) = local_state else {
        return Err(Error::api_error("scan local state missing"));
    };
    let Some(global) = global_state else {
        return Err(Error::api_error("scan global state missing"));
    };
    let claimed = global.next_task.fetch_add(1, Ordering::SeqCst);
    if claimed >= bind_data.tasks.len() {
        local.task_index = None;
        return Ok(false);
    }
    local.task_index = Some(claimed);
    local.cursor = None;
    Ok(true)
}

// --- bind -------------------------------------------------------------------

/// Shared bind tail for both overloads: everything after the backup
/// directory is known. `collection` and the named options sit two slots
/// earlier in the two-argument (path) form.
fn bind_after_dir(
    context: &Context,
    arguments: &BindArguments<'_>,
    dir: &str,
    collection_index: usize,
    bind_handle: BindFunctionHandle<'_>,
) -> Result<BindData> {
    let collection = constant_string(arguments, collection_index, "collection")?;
    let apply_deletes = optional_bool(arguments, collection_index + 1, "apply_deletes", true)?;
    let include_system = optional_bool(arguments, collection_index + 2, "include_system", false)?;
    bind_impl(
        context,
        dir,
        &collection,
        apply_deletes,
        include_system,
        bind_handle,
    )
}

fn bind_impl(
    context: &Context,
    dir: &str,
    collection_arg: &str,
    apply_deletes: bool,
    include_system: bool,
    bind_handle: BindFunctionHandle<'_>,
) -> Result<BindData> {
    let fs = FileSystem::new(context)?;
    let backup_meta = read_backup_meta(
        &fs,
        dir,
        Some("milvus_backup_scan(root_path, backup_name, collection)"),
    )?;
    let is_snapshot = backup_meta.is_snapshot();

    let colls = read_required_collections(&fs, dir, is_snapshot)?;
    let target = resolve_collection(&colls, collection_arg)?;
    let collection_id = target.collection_id.ok_or_else(|| {
        Error::invalid_input(format!(
            "collection {collection_arg} has no collection id in the meta; segment data \
             cannot be attributed (backup too old for milvus_backup_scan)"
        ))
    })?;

    let fields =
        schema::parse_fields(target.schema.as_ref().and_then(|schema| schema.fields.as_deref()))?;
    if fields.is_empty() {
        return Err(Error::invalid_input(format!(
            "collection {collection_arg} has an empty schema"
        )));
    }
    let pk_field_id = fields
        .iter()
        .find(|field| field.is_primary_key)
        .map(|field| field.field_id);

    let mut columns: Vec<OutputColumn> = Vec::new();
    if include_system {
        columns.push(OutputColumn {
            name: "__row_id".to_string(),
            source: ColumnSource::RowId,
            target: TargetKind::BigInt,
        });
        columns.push(OutputColumn {
            name: "__timestamp".to_string(),
            source: ColumnSource::Timestamp,
            target: TargetKind::BigInt,
        });
    }
    for field in &fields {
        columns.push(OutputColumn {
            name: field.name.clone(),
            source: ColumnSource::Field(field.clone()),
            target: schema::target_kind(field)?,
        });
    }

    let (tasks, delta_sources, estimated_rows) = if is_snapshot {
        let snapshot_backup = target.snapshot_backup.as_ref().ok_or_else(|| {
            Error::invalid_input(format!(
                "collection {collection_arg} is in a snapshot-format backup but records no \
                 snapshot bundle path; the backup was written by an older milvus-backup"
            ))
        })?;
        let bundle = crate::snapshot::load_bundle(&fs, dir, snapshot_backup)?;
        let plan = crate::snapshot::build_plan(&fs, dir, &bundle)?;
        (plan.tasks, plan.delta_sources, plan.estimated_rows)
    } else {
        let levels = LevelAttribution::load(&fs, dir)?;
        let mut tasks = Vec::new();
        let mut delta_sources: Vec<Vec<String>> = Vec::new();
        let mut estimated_rows = 0u64;
        for segment in levels.owned_segments(collection_id) {
            if segment.is_l0.unwrap_or(false) || !segment.has_insert_logs() {
                collect_delta_candidates(segment, &mut delta_sources);
                continue;
            }
            let mut files: Vec<SegmentFile> = Vec::new();
            for field_log in &segment.binlogs {
                for binlog_entry in &field_log.binlogs {
                    let Some(log_path) = &binlog_entry.log_path else { continue };
                    let candidates =
                        backup_log_paths(log_path, segment.group_id, segment.partition_id)?;
                    files.push(SegmentFile {
                        candidates,
                        declared: field_log.field_id,
                    });
                }
            }
            collect_delta_candidates(segment, &mut delta_sources);
            estimated_rows += segment.num_of_rows.unwrap_or(0).max(0) as u64;
            tasks.push(SegmentTask {
                segment_id: segment.segment_id.unwrap_or(-1),
                files,
            });
        }
        for l0 in target.l0_segments.as_deref().unwrap_or_default() {
            collect_delta_candidates(l0, &mut delta_sources);
        }
        tasks.sort_by_key(|task| task.segment_id);
        (tasks, delta_sources, estimated_rows)
    };

    if apply_deletes && pk_field_id.is_none() && !delta_sources.is_empty() {
        return Err(Error::invalid_input(format!(
            "collection {collection_arg} has delete logs but its schema has no primary \
             key field; pass apply_deletes = false to read raw rows"
        )));
    }

    bind_handle.set_cardinality(estimated_rows as usize, true)?;
    bind_handle.set_order(OrderPreservation::None)?;
    for column in &columns {
        let logical = logical_type_for(context, &column.target)?;
        bind_handle.add_result_column(&column.name, &logical)?;
    }

    Ok(BindData {
        columns,
        tasks,
        estimated_rows,
        apply_deletes,
        delta_sources,
        pk_field_id,
        dir: dir.to_string(),
    })
}

fn collect_delta_candidates(segment: &SegmentMeta, out: &mut Vec<Vec<String>>) {
    for field_log in &segment.deltalogs {
        for binlog_entry in &field_log.binlogs {
            let Some(log_path) = &binlog_entry.log_path else { continue };
            if let Ok(candidates) =
                backup_log_paths(log_path, segment.group_id, segment.partition_id)
                && !out.iter().any(|existing| existing.first() == candidates.first())
            {
                out.push(candidates);
            }
        }
    }
}

/// Build the tombstone map from every deltalog file, once per scan.
fn build_tombstones(
    context: &Context,
    dir: &str,
    delta_sources: &[Vec<String>],
) -> Result<Arc<Tombstones>> {
    let fs = FileSystem::new(context)?;
    let mut tombstones = Tombstones::default();
    for candidates in delta_sources {
        let (path, file) = open_first_candidate(&fs, dir, candidates)?;
        let view = binlog::open_view(file)?;
        let entries = Tombstones::read_file(&view).map_err(|error| {
            Error::invalid_input(format!("failed to read delta log {path}: {error}"))
        })?;
        for (pk, ts) in entries {
            tombstones.record(pk, ts);
        }
    }
    Ok(Arc::new(tombstones))
}

fn open_first_candidate(
    fs: &FileSystem<'_>,
    dir: &str,
    candidates: &[String],
) -> Result<(String, File)> {
    let mut last_error = None;
    for candidate in candidates {
        let path = format!("{dir}/{candidate}");
        match FileBuilder::new(fs, &path)?.read().open() {
            Ok(file) => return Ok((path, file)),
            Err(error) => last_error = Some(error),
        }
    }
    Err(Error::invalid_input(match last_error {
        Some(error) => format!(
            "binlog file not found in backup; tried {} candidate paths, last error: {error}",
            candidates.len()
        ),
        None => "binlog file has no candidate paths".to_string(),
    }))
}

// --- execution --------------------------------------------------------------

/// Per-segment execution state: one cursor per declared column (AllNull for
/// fields without files), plus pk/timestamp cursors when delete filtering is
/// active. Filter cursors are appended after the declared columns.
struct TaskCursor {
    segment_id: i64,
    columns: Vec<ColumnCursor>,
    /// Indices into `columns` of the (pk, ts) filter cursors.
    filter: Option<(usize, usize)>,
}

enum ColumnCursor {
    /// The field has no binlog in this segment (schema evolution): every row
    /// is NULL. Never drives row termination.
    AllNull,
    Field(FieldCursor),
}

impl ColumnCursor {
    fn has_row(&mut self) -> Result<bool> {
        match self {
            ColumnCursor::AllNull => Ok(false),
            ColumnCursor::Field(cursor) => {
                cursor.ensure_loaded()?;
                Ok(cursor.has_row())
            }
        }
    }

    fn peek(&self) -> Option<&Cell> {
        match self {
            ColumnCursor::AllNull => None,
            ColumnCursor::Field(cursor) => cursor.cells.front(),
        }
    }

    fn advance(&mut self) {
        if let ColumnCursor::Field(cursor) = self {
            cursor.cells.pop_front();
        }
    }
}

/// One insert-log file opened and resolved at task-cursor build time, so
/// every field cursor can pick up its share without reopening the file.
struct ResolvedFile {
    view: FileView,
    /// v1 envelope: the single field the file carries. Bare parquet: every
    /// field id found in the footer; when the footer carries no ids, the
    /// milvus-storage `group_field_id_list` footer entry, or failing both the
    /// meta-declared field.
    fields: UnattributedFields,
    /// For bare parquet attributed through footer key-value metadata: leaf
    /// column index per field id. Footer annotations make this unnecessary
    /// (process_view re-derives the leaf from the annotation), and envelopes
    /// carry a single payload leaf.
    leaf_by_field: Option<HashMap<i64, usize>>,
    path: String,
}

#[derive(Debug)]
enum UnattributedFields {
    Single(i64),
    Bare(Vec<i64>),
}

/// One already-opened insert-log file (resolved once per task, shared by the
/// field cursors that it serves).
struct FileSource {
    view: FileView,
    path: String,
    /// Leaf column fixed by key-value attribution; `None` lets process_view
    /// match the footer annotations.
    forced_leaf: Option<usize>,
}

struct FieldCursor {
    field_id: i64,
    field_name: String,
    target: TargetKind,
    /// Milvus TEXT fields in milvus-storage packed files carry a 1-byte LOB
    /// flag before every value (inline payload or a Vortex-file reference).
    text_lob: bool,
    /// Remaining files of this field, in meta order.
    files: VecDeque<FileSource>,
    /// Remaining (view, leaf, chunk) triples of the current unit.
    chunks: VecDeque<(FileView, parquet::SchemaLeaf, parquet::ColumnChunkMeta)>,
    cells: VecDeque<Cell>,
    exhausted: bool,
}

impl FieldCursor {
    fn has_row(&self) -> bool {
        !self.cells.is_empty()
    }

    /// Decode the next available chunk of rows into `cells`.
    fn ensure_loaded(&mut self) -> Result<()> {
        while self.cells.is_empty() && !self.exhausted {
            if self.chunks.is_empty() {
                self.open_next_file()?;
            }
            while self.cells.is_empty() {
                let Some((view, leaf, chunk)) = self.chunks.pop_front() else { break };
                let mut reader = ChunkReader::open(view, leaf.clone(), chunk)
                    .map_err(|error| field_error(&self.field_name, error))?;
                let data = parquet::read_chunk(&mut reader)
                    .map_err(|error| field_error(&self.field_name, error))?;
                self.cells.extend(cells_from_data(
                    &data,
                    &leaf,
                    &self.target,
                    &self.field_name,
                    self.text_lob,
                )?);
            }
            if self.cells.is_empty() && self.chunks.is_empty() && self.files.is_empty() {
                self.exhausted = true;
            }
        }
        Ok(())
    }

    fn open_next_file(&mut self) -> Result<()> {
        while let Some(source) = self.files.pop_front() {
            if self.process_view(source.view, source.forced_leaf, &source.path)? {
                return Ok(());
            }
        }
        Ok(())
    }

    /// Queue the chunks of `view` that serve this cursor's field. The file's
    /// served fields were resolved at task-cursor build time; this only
    /// double-checks the envelope case, where the descriptor is authoritative.
    fn process_view(&mut self, view: FileView, forced_leaf: Option<usize>, _path: &str) -> Result<bool> {
        match binlog::sniff(&view)? {
            BinlogKind::Envelope => {
                let envelope = binlog::parse_envelope(&view)?;
                if envelope.field_id != self.field_id {
                    return Ok(false);
                }
                for index in 0..envelope.events.len() {
                    let payload = envelope.event_payload(&view, index)?;
                    let meta = parquet::read_footer(&payload)?;
                    for group in &meta.row_groups {
                        self.chunks.push_back((
                            payload.clone(),
                            meta.leaves[0].clone(),
                            group.columns[0].clone(),
                        ));
                    }
                }
                Ok(!self.chunks.is_empty())
            }
            BinlogKind::BareParquet => {
                let meta = parquet::read_footer(&view)?;
                let leaf_index = match forced_leaf {
                    Some(index) => {
                        if index >= meta.leaves.len() {
                            return Err(Error::invalid_input(format!(
                                "key-value field attribution points at leaf {index} but the \
                                 file has {} leaves",
                                meta.leaves.len()
                            )));
                        }
                        Some(index)
                    }
                    None => meta
                        .leaves
                        .iter()
                        .position(|leaf| leaf.field_id == Some(self.field_id)),
                };
                let Some(leaf_index) = leaf_index else {
                    // Storage-v2 column groups: a field lives in exactly one
                    // group file; absence here is normal.
                    return Ok(false);
                };
                for group in &meta.row_groups {
                    self.chunks.push_back((
                        view.clone(),
                        meta.leaves[leaf_index].clone(),
                        group.columns[leaf_index].clone(),
                    ));
                }
                Ok(true)
            }
        }
    }
}

fn field_error(field_name: &str, error: duckdb_neo::Error) -> Error {
    Error::invalid_input(format!("segment field {field_name}: {error}"))
}

fn exec_chunk(
    context: &Context,
    bind_data: &BindData,
    local_state: Option<&mut LocalState>,
    global_state: Option<&GlobalState>,
    output: &mut DataChunk<'_>,
    column_info: ExecColumnInfo<'_>,
) -> Result<()> {
    let Some(local) = local_state else {
        return Err(Error::api_error("scan local state missing"));
    };
    let Some(global) = global_state else {
        return Err(Error::api_error("scan global state missing"));
    };
    let Some(task_index) = local.task_index.filter(|index| *index < bind_data.tasks.len()) else {
        // Claimed past the end: nothing to produce.
        for out_index in 0..column_info.count()? {
            set_column_size(output, out_index, 0)?;
        }
        return Ok(());
    };

    if local.cursor.is_none() {
        let fs = FileSystem::new(context)?;
        let projected: Vec<usize> = (0..column_info.count()?)
            .map(|position| column_info.get_column_index(position))
            .collect::<Result<Vec<_>>>()?;
        // Delete filtering reads pk + timestamp even when not projected.
        let tombstones = global.tombstones.get();
        let filtering = bind_data.apply_deletes
            && tombstones.is_some_and(|tombstones| !tombstones.is_empty());
        local.cursor = Some(build_task_cursor(
            &fs,
            &bind_data.dir,
            bind_data,
            task_index,
            &projected,
            filtering,
        )?);
    }
    let cursor = local.cursor.as_mut().expect("cursor built above");
    let tombstones = global.tombstones.get();

    // Output position -> declared column index.
    let projection: Vec<usize> = (0..column_info.count()?)
        .map(|position| column_info.get_column_index(position))
        .collect::<Result<Vec<_>>>()?;

    let mut col_cells: Vec<Vec<Option<Cell>>> = vec![Vec::new(); projection.len()];
    let mut rows = 0usize;
    loop {
        if rows == CHUNK_ROWS {
            break;
        }
        let mut any_row = false;
        for column in &mut cursor.columns {
            if column.has_row()? {
                any_row = true;
            }
        }
        if !any_row {
            break;
        }
        // Cross-field alignment: every field-backed cursor must move in
        // lockstep; a cursor that ran dry while others still have rows means
        // a corrupt segment.
        for column in &mut cursor.columns {
            if let ColumnCursor::Field(field) = column {
                if !field.has_row() {
                    return Err(Error::invalid_input(format!(
                        "segment {}: row count mismatch between field logs ({} ran out \
                         while other fields still have rows)",
                        cursor.segment_id, field.field_name
                    )));
                }
            }
        }

        // Delete filtering.
        if let Some((pk_index, ts_index)) = cursor.filter {
            let Some(tombstones) = tombstones else {
                return Err(Error::api_error("filter active without tombstones"));
            };
            let (pk_cell, ts_cell) = match (cursor.columns[pk_index].peek(), cursor.columns[ts_index].peek()) {
                (Some(pk), Some(ts)) => (pk, ts),
                _ => {
                    return Err(Error::invalid_input(format!(
                        "segment {}: pk/timestamp logs ended before data rows",
                        cursor.segment_id
                    )))
                }
            };
            if tombstone_kills(tombstones, pk_cell, ts_cell) {
                for column in &mut cursor.columns {
                    column.advance();
                }
                continue;
            }
        }

        // Collect surviving row cells per projected column so nested LIST/STRUCT
        // vectors can size their children once and write through a single writer.
        for (out_index, bind_index) in projection.iter().enumerate() {
            col_cells[out_index].push(cursor.columns[*bind_index].peek().cloned());
        }
        for column in &mut cursor.columns {
            column.advance();
        }
        rows += 1;
    }

    if rows == 0 {
        for out_index in 0..projection.len() {
            set_column_size(output, out_index, 0)?;
        }
    } else {
        for (out_index, bind_index) in projection.iter().enumerate() {
            write_column_cells(
                output,
                out_index,
                &bind_data.columns[*bind_index].target,
                &col_cells[out_index],
            )?;
        }
    }
    global
        .rows_done
        .fetch_add(rows as u64, Ordering::SeqCst);
    Ok(())
}

/// Resize one projected output vector.
fn set_column_size(output: &mut DataChunk<'_>, out_index: usize, size: usize) -> Result<()> {
    let mut vector = output.get_vector_at_mut::<Unknown>(out_index)?;
    vector.set_size(size)
}

fn tombstone_kills(tombstones: &Tombstones, pk_cell: &Cell, ts_cell: &Cell) -> bool {
    let pk = match pk_cell {
        Cell::Int(value) => Pk::Int(*value),
        Cell::Bytes(bytes) => match std::str::from_utf8(bytes) {
            Ok(text) => Pk::Str(text.to_string()),
            Err(_) => return false, // non-UTF8 pk cannot match a string tombstone
        },
        _ => return false,
    };
    let insert_ts = match ts_cell {
        Cell::Int(value) => *value as u64,
        _ => return false,
    };
    tombstones.is_deleted(&pk, insert_ts)
}

fn build_task_cursor(
    fs: &FileSystem<'_>,
    dir: &str,
    bind_data: &BindData,
    task_index: usize,
    projected: &[usize],
    filtering: bool,
) -> Result<TaskCursor> {
    let task = &bind_data.tasks[task_index];
    // Open every insert-log file once and discover which fields it actually
    // serves. The meta's fieldID cannot be trusted for this: Milvus 2.6
    // column-group logs store the group id (or nothing) there, while the
    // authoritative mapping lives in the parquet field-id annotations.
    let mut resolved: Vec<ResolvedFile> = Vec::new();
    for file in &task.files {
        let (path, file_handle) = open_first_candidate(fs, dir, &file.candidates)?;
        let view = binlog::open_view(file_handle)?;
        let mut leaf_by_field: Option<HashMap<i64, usize>> = None;
        let fields = match binlog::sniff(&view)? {
            BinlogKind::Envelope => {
                let envelope = binlog::parse_envelope(&view)?.field_id;
                if let Some(declared) = file.declared
                    && declared != envelope
                {
                    return Err(Error::invalid_input(format!(
                        "binlog {path} carries field {envelope} but the meta assigns it to \
                         field {declared}"
                    )));
                }
                UnattributedFields::Single(envelope)
            }
            BinlogKind::BareParquet => {
                let meta = parquet::read_footer(&view)?;
                let ids: Vec<i64> =
                    meta.leaves.iter().filter_map(|leaf| leaf.field_id).collect();
                if ids.is_empty() {
                    // No thrift field-id annotations: milvus-storage packed
                    // files record the mapping in footer key-value metadata
                    // (one group per leaf column), older bare-parquet writers
                    // leave only the meta-declared field.
                    let kv_ids = parquet::group_field_ids(&meta.key_value, meta.leaves.len());
                    if let Some(kv_ids) = kv_ids {
                        leaf_by_field = Some(
                            kv_ids
                                .iter()
                                .enumerate()
                                .map(|(leaf, field)| (*field, leaf))
                                .collect(),
                        );
                        UnattributedFields::Bare(kv_ids)
                    } else {
                        match file.declared {
                            Some(declared) => UnattributedFields::Single(declared),
                            None => UnattributedFields::Bare(Vec::new()),
                        }
                    }
                } else {
                    UnattributedFields::Bare(ids)
                }
            }
        };
        resolved.push(ResolvedFile { view, fields, leaf_by_field, path });
    }

    let mut columns: Vec<ColumnCursor> = Vec::new();
    let mut filter: Option<(usize, usize)> = None;

    for (bind_index, column) in bind_data.columns.iter().enumerate() {
        let needed = projected.contains(&bind_index);
        if !needed {
            columns.push(ColumnCursor::AllNull);
            continue;
        }
        columns.push(build_column_cursor(&resolved, column)?);
    }
    if filtering {
        let pk_field_id = bind_data.pk_field_id.ok_or_else(|| {
            Error::api_error("delete filtering without a primary key field")
        })?;
        let pk_column = OutputColumn {
            name: format!("pk:{pk_field_id}"),
            source: ColumnSource::Field(
                bind_data
                    .columns
                    .iter()
                    .find_map(|column| match &column.source {
                        ColumnSource::Field(field) if field.field_id == pk_field_id => {
                            Some(field.clone())
                        }
                        _ => None,
                    })
                    .ok_or_else(|| {
                        Error::invalid_input(format!(
                            "segment {}: primary key field {pk_field_id} is not in the schema",
                            task.segment_id
                        ))
                    })?,
            ),
            target: TargetKind::BigInt,
        };
        // The pk target must match the field's actual type (Int64 or VarChar).
        let mut pk_column = pk_column;
        if let ColumnSource::Field(field) = &pk_column.source {
            pk_column.target = schema::target_kind(field)?;
        }
        let ts_column = OutputColumn {
            name: "__timestamp".to_string(),
            source: ColumnSource::Timestamp,
            target: TargetKind::BigInt,
        };
        let pk_cursor = build_column_cursor(&resolved, &pk_column)?;
        if matches!(pk_cursor, ColumnCursor::AllNull) {
            return Err(Error::invalid_input(format!(
                "segment {}: primary key field {pk_field_id} has no binlog file",
                task.segment_id
            )));
        }
        let ts_cursor = build_column_cursor(&resolved, &ts_column)?;
        if matches!(ts_cursor, ColumnCursor::AllNull) {
            return Err(Error::invalid_input(format!(
                "segment {}: has delete logs to apply but no timestamp log (field 1)",
                task.segment_id
            )));
        }
        filter = Some((columns.len(), columns.len() + 1));
        columns.push(pk_cursor);
        columns.push(ts_cursor);
    }

    Ok(TaskCursor {
        segment_id: task.segment_id,
        columns,
        filter,
    })
}

fn build_column_cursor(
    resolved: &[ResolvedFile],
    column: &OutputColumn,
) -> Result<ColumnCursor> {
    let field_id = column.source.field_id();
    // Files whose discovered contents serve this field, in meta order. Empty
    // => the field has no data in this segment (schema evolution): every row
    // is NULL.
    let mut files: VecDeque<FileSource> = VecDeque::new();
    for file in resolved {
        let serves = match &file.fields {
            UnattributedFields::Single(single) => *single == field_id,
            UnattributedFields::Bare(fields) => fields.contains(&field_id),
        };
        if serves {
            files.push_back(FileSource {
                view: file.view.clone(),
                path: file.path.clone(),
                forced_leaf: file
                    .leaf_by_field
                    .as_ref()
                    .and_then(|map| map.get(&field_id))
                    .copied(),
            });
        }
    }
    if files.is_empty() {
        return Ok(ColumnCursor::AllNull);
    }
    let field_name = match &column.source {
        ColumnSource::Field(field) => field.name.clone(),
        ColumnSource::RowId => "__row_id".to_string(),
        ColumnSource::Timestamp => "__timestamp".to_string(),
    };
    Ok(ColumnCursor::Field(FieldCursor {
        field_id,
        field_name,
        target: column.target.clone(),
        text_lob: matches!(&column.source, ColumnSource::Field(field) if field.data_type == schema::T_TEXT),
        files,
        chunks: VecDeque::new(),
        cells: VecDeque::new(),
        exhausted: false,
    }))
}

// --- row assembly -----------------------------------------------------------

/// One decoded row value, converted from the parquet page representation.
#[derive(Clone)]
enum Cell {
    Null,
    Bool(bool),
    Int(i64),
    Float(f32),
    Double(f64),
    Bytes(Vec<u8>),
    Sparse(Vec<u32>, Vec<f32>),
    List(Vec<Cell>),
}

/// Convert one decoded chunk into row cells following the declared target.
fn cells_from_data(
    data: &ColumnData,
    leaf: &parquet::SchemaLeaf,
    target: &TargetKind,
    field_name: &str,
    text_lob: bool,
) -> Result<VecDeque<Cell>> {
    if matches!(target, TargetKind::List(_)) {
        return list_cells(data, leaf, target, field_name, text_lob);
    }
    let mut cells = VecDeque::with_capacity(data.rows());
    let mut value_index = 0usize;
    for row in 0..data.rows() {
        if !data.is_valid(row) {
            cells.push_back(Cell::Null);
            continue;
        }
        cells.push_back(value_cell(
            &data.values,
            value_index,
            target,
            field_name,
            text_lob,
        )?);
        value_index += 1;
    }
    Ok(cells)
}

fn value_cell(
    values: &parquet::Values,
    index: usize,
    target: &TargetKind,
    field_name: &str,
    text_lob: bool,
) -> Result<Cell> {
    let mismatch = |expected: &str| {
        Error::invalid_input(format!(
            "field {field_name}: parquet page holds {values:?}, incompatible with {expected}"
        ))
    };
    Ok(match target {
        TargetKind::Boolean => match values {
            parquet::Values::Bool(values) => {
                Cell::Bool(*values.get(index).ok_or_else(|| mismatch("BOOLEAN"))?)
            }
            other => return Err(mismatch(&format!("BOOLEAN (got {other:?})"))),
        },
        TargetKind::TinyInt | TargetKind::SmallInt | TargetKind::Int => match values {
            parquet::Values::Int32(values) => {
                let value = *values.get(index).ok_or_else(|| mismatch("INT"))?;
                let (min, max, name): (i64, i64, &str) = match target {
                    TargetKind::TinyInt => (i8::MIN as i64, i8::MAX as i64, "INT8"),
                    TargetKind::SmallInt => (i16::MIN as i64, i16::MAX as i64, "INT16"),
                    _ => (i32::MIN as i64, i32::MAX as i64, "INT32"),
                };
                if (value as i64) < min || (value as i64) > max {
                    return Err(Error::invalid_input(format!(
                        "field {field_name}: value {value} does not fit {name}"
                    )));
                }
                Cell::Int(value as i64)
            }
            other => return Err(mismatch(&format!("INT (got {other:?})"))),
        },
        TargetKind::BigInt => match values {
            parquet::Values::Int64(values) => {
                Cell::Int(*values.get(index).ok_or_else(|| mismatch("BIGINT"))?)
            }
            other => return Err(mismatch(&format!("BIGINT (got {other:?})"))),
        },
        TargetKind::Float => match values {
            parquet::Values::Float(values) => {
                Cell::Float(*values.get(index).ok_or_else(|| mismatch("FLOAT"))?)
            }
            other => return Err(mismatch(&format!("FLOAT (got {other:?})"))),
        },
        TargetKind::Double => match values {
            parquet::Values::Double(values) => {
                Cell::Double(*values.get(index).ok_or_else(|| mismatch("DOUBLE"))?)
            }
            other => return Err(mismatch(&format!("DOUBLE (got {other:?})"))),
        },
        TargetKind::VarChar => {
            let bytes = take_bytes(values, index, field_name)?;
            if text_lob {
                decode_text_lob(&bytes, field_name)?
            } else {
                Cell::Bytes(bytes)
            }
        }
        TargetKind::Blob => Cell::Bytes(take_bytes(values, index, field_name)?),
        TargetKind::FloatArray(dim) => {
            let bytes = take_bytes(values, index, field_name)?;
            if bytes.len() != dim * 4 {
                return Err(Error::invalid_input(format!(
                    "field {field_name}: vector row is {} bytes, expected {} (dim {dim} x float32)",
                    bytes.len(),
                    dim * 4
                )));
            }
            Cell::Bytes(bytes)
        }
        TargetKind::SparseStruct => {
            let bytes = take_bytes(values, index, field_name)?;
            let (indices, values) = decode_sparse(&bytes, field_name)?;
            Cell::Sparse(indices, values)
        }
        TargetKind::List(_) => {
            return Err(Error::invalid_input(format!(
                "field {field_name}: LIST column reached non-list decoding"
            )))
        }
    })
}

fn take_bytes(values: &parquet::Values, index: usize, field_name: &str) -> Result<Vec<u8>> {
    let Values::Bytes { data, offsets } = values else {
        return Err(Error::invalid_input(format!(
            "field {field_name}: expected a byte-array page, found {values:?}"
        )));
    };
    let start = *offsets
        .get(index)
        .ok_or_else(|| Error::invalid_input(format!("field {field_name}: page row out of range")))?
        as usize;
    let end = *offsets
        .get(index + 1)
        .ok_or_else(|| Error::invalid_input(format!("field {field_name}: page row out of range")))?
        as usize;
    Ok(data[start..end].to_vec())
}

/// SparseFloatVector blob: consecutive little-endian `<u32 index><f32 value>`
/// pairs (verified against real BM25 backups; no header, no prefix).
fn decode_sparse(bytes: &[u8], field_name: &str) -> Result<(Vec<u32>, Vec<f32>)> {
    if bytes.len() % 8 != 0 {
        return Err(Error::invalid_input(format!(
            "field {field_name}: sparse vector blob is {} bytes, not a multiple of 8",
            bytes.len()
        )));
    }
    let mut indices = Vec::with_capacity(bytes.len() / 8);
    let mut values = Vec::with_capacity(bytes.len() / 8);
    for pair in bytes.chunks_exact(8) {
        indices.push(u32::from_le_bytes(pair[..4].try_into().unwrap()));
        values.push(f32::from_le_bytes(pair[4..].try_into().unwrap()));
    }
    Ok((indices, values))
}

/// milvus-storage LOB encoding for TEXT fields (lob_reference.h): every value
/// is flagged — `0x00` + inline payload, or `0x01` + a 24-byte reference into
/// partition-level Vortex files. Values without a flag prefix come from
/// writers that never enabled LOB for the column and pass through as-is.
fn decode_text_lob(bytes: &[u8], field_name: &str) -> Result<Cell> {
    match bytes.first() {
        Some(0x00) => Ok(Cell::Bytes(bytes[1..].to_vec())),
        Some(0x01) if bytes.len() == 24 => Err(Error::invalid_input(format!(
            "field {field_name}: row is a LOB reference into a Vortex file, which this \
             build cannot read yet (large TEXT values only)"
        ))),
        _ => Ok(Cell::Bytes(bytes.to_vec())),
    }
}

/// Assemble LIST rows from definition + repetition levels (native Array
/// fields), following the standard parquet 3-level LIST mapping. Known
/// limitation: with an OPTIONAL list group AND optional element, a list whose
/// first element is NULL is indistinguishable from an empty list at the same
/// definition level; this reader reports the empty list.
fn list_cells(
    data: &ColumnData,
    leaf: &parquet::SchemaLeaf,
    target: &TargetKind,
    field_name: &str,
    text_lob: bool,
) -> Result<VecDeque<Cell>> {
    let Some(rep_levels) = &data.rep_levels else {
        return Err(Error::invalid_input(format!(
            "field {field_name}: LIST column has no repetition levels"
        )));
    };
    let Some(def_levels) = &data.def_levels else {
        return Err(Error::invalid_input(format!(
            "field {field_name}: LIST column has no definition levels"
        )));
    };
    let TargetKind::List(element) = target else {
        return Err(Error::invalid_input(format!(
            "field {field_name}: expected a LIST target"
        )));
    };

    let mut out = VecDeque::new();
    let mut current: Vec<Cell> = Vec::new();
    let mut current_null = false;
    let mut leading_null = false;
    let mut value_index = 0usize;

    for row in 0..data.rows() {
        if rep_levels[row] == 0 && row > 0 {
            out.push_back(if current_null {
                Cell::Null
            } else {
                Cell::List(std::mem::take(&mut current))
            });
            current = Vec::new();
            current_null = false;
            leading_null = false;
        }
        if leading_null && rep_levels[row] > 0 {
            // The rep==0 entry was a null FIRST element, not an empty list.
            current.push(Cell::Null);
            leading_null = false;
        }
        let level = def_levels[row];
        // Definition levels accumulate one bit per OPTIONAL node: the LIST
        // group (when optional), the repeated `list` wrapper, and the element
        // (when optional). Empty lists therefore sit at max_def - 2 when the
        // element is optional and at max_def - 1 when it is required.
        let element_optional =
            data.max_def - 1 - u16::from(leaf.list_group_optional) == 1;
        if level == data.max_def {
            current.push(value_cell(
                &data.values,
                value_index,
                element,
                field_name,
                text_lob,
            )?);
            value_index += 1;
        } else if level == 0 {
            if !leaf.list_group_optional {
                return Err(Error::invalid_input(format!(
                    "field {field_name}: null LIST row in a required list group"
                )));
            }
            current_null = true;
        } else if element_optional && level + 1 == data.max_def {
            if rep_levels[row] == 0 && !leaf.list_group_optional {
                // Required group: an empty list and a null first element
                // encode identically; disambiguate from later entries.
                leading_null = true;
            } else {
                current.push(Cell::Null);
            }
        } else if (element_optional && leaf.list_group_optional && level + 2 == data.max_def)
            || (!element_optional && level + 1 == data.max_def)
        {
            // Empty list: no element to append; the row closes empty.
        } else {
            return Err(Error::invalid_input(format!(
                "field {field_name}: unexpected definition level {level} (max {})",
                data.max_def
            )));
        }
    }
    out.push_back(if current_null {
        Cell::Null
    } else {
        Cell::List(current)
    });
    Ok(out)
}

// --- output writing ---------------------------------------------------------

/// Borrowed accessors with tied input/output lifetimes; closure shorthand
/// cannot express the elision the vector writers need.
fn bytes_of(cell: &Cell) -> Option<&[u8]> {
    match cell {
        Cell::Bytes(bytes) => Some(bytes),
        _ => None,
    }
}

fn str_of(cell: &Cell) -> Option<&str> {
    match cell {
        Cell::Bytes(bytes) => std::str::from_utf8(bytes).ok(),
        _ => None,
    }
}

/// Write one projected column's cells for the whole chunk.
fn write_column_cells(
    output: &mut DataChunk<'_>,
    out_index: usize,
    target: &TargetKind,
    cells: &[Option<Cell>],
) -> Result<()> {
    let rows = cells.len();
    macro_rules! scalar {
        ($ty:ty, $extract:expr) => {{
            let mut vector = output.get_vector_at_mut::<$ty>(out_index)?;
            vector.set_size(rows)?;
            let mut writer = vector.writer()?;
            for (row, cell) in cells.iter().enumerate() {
                match cell {
                    None | Some(Cell::Null) => writer.set_null(row)?,
                    Some(value) => match $extract(value) {
                        Some(converted) => writer.set(row, &converted)?,
                        None => {
                            return Err(Error::api_error(format!(
                                "scan output column {out_index}: unexpected cell for {}",
                                std::any::type_name::<$ty>()
                            )))
                        }
                    },
                }
            }
        }};
    }

    match target {
        TargetKind::Boolean => scalar!(bool, |cell: &Cell| match cell {
            Cell::Bool(value) => Some(*value),
            _ => None,
        }),
        TargetKind::TinyInt => scalar!(i8, |cell: &Cell| match cell {
            Cell::Int(value) => i8::try_from(*value).ok(),
            _ => None,
        }),
        TargetKind::SmallInt => scalar!(i16, |cell: &Cell| match cell {
            Cell::Int(value) => i16::try_from(*value).ok(),
            _ => None,
        }),
        TargetKind::Int => scalar!(i32, |cell: &Cell| match cell {
            Cell::Int(value) => i32::try_from(*value).ok(),
            _ => None,
        }),
        TargetKind::BigInt => scalar!(i64, |cell: &Cell| match cell {
            Cell::Int(value) => Some(*value),
            _ => None,
        }),
        TargetKind::Float => scalar!(f32, |cell: &Cell| match cell {
            Cell::Float(value) => Some(*value),
            _ => None,
        }),
        TargetKind::Double => scalar!(f64, |cell: &Cell| match cell {
            Cell::Double(value) => Some(*value),
            _ => None,
        }),
        TargetKind::VarChar => {
            let mut vector = output.get_vector_at_mut::<String>(out_index)?;
            vector.set_size(rows)?;
            let mut writer = vector.writer()?;
            for (row, cell) in cells.iter().enumerate() {
                match cell {
                    None | Some(Cell::Null) => writer.set_null(row)?,
                    Some(Cell::Bytes(bytes)) => {
                        let text = std::str::from_utf8(bytes).map_err(|error| {
                            Error::invalid_input(format!("VARCHAR column holds invalid UTF-8: {error}"))
                        })?;
                        writer.set(row, text)?;
                    }
                    Some(_) => {
                        return Err(Error::api_error("scan output: non-string cell in VARCHAR column"))
                    }
                }
            }
        }
        TargetKind::Blob => {
            let mut vector = output.get_vector_at_mut::<BlobValue>(out_index)?;
            vector.set_size(rows)?;
            let mut writer = vector.writer()?;
            for (row, cell) in cells.iter().enumerate() {
                match cell {
                    None | Some(Cell::Null) => writer.set_null(row)?,
                    Some(value) => match bytes_of(value) {
                        Some(bytes) => writer.set(row, bytes)?,
                        None => {
                            return Err(Error::api_error(format!(
                                "scan output column {out_index}: unexpected cell for BlobValue"
                            )))
                        }
                    },
                }
            }
        }
        TargetKind::FloatArray(dim) => {
            let dim = *dim;
            let mut vector = output.get_vector_at_mut::<Unknown>(out_index)?;
            vector.set_size(rows)?;
            for (row, cell) in cells.iter().enumerate() {
                match cell {
                    None | Some(Cell::Null) => vector.set_null_slow(row)?,
                    Some(Cell::Bytes(bytes)) => {
                        let floats = bytes
                            .chunks_exact(4)
                            .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
                            .collect::<Vec<_>>();
                        if floats.len() != dim {
                            return Err(Error::invalid_input(format!(
                                "vector row has {} elements, expected {dim}",
                                floats.len()
                            )));
                        }
                        let mut children = vector
                            .children_mut()
                            .ok_or_else(|| Error::api_error("ARRAY vector missing element child"))?;
                        let mut child = children.get_vector_at_mut::<f32>(0)?;
                        child.writer()?.write_slice(row * dim, &floats)?;
                    }
                    Some(_) => {
                        return Err(Error::api_error("scan output: non-blob cell in vector column"))
                    }
                }
            }
        }
        TargetKind::SparseStruct => {
            let mut total_nnz = 0usize;
            for cell in cells {
                match cell {
                    None | Some(Cell::Null) => {}
                    Some(Cell::Sparse(indices, values)) => {
                        if indices.len() != values.len() {
                            return Err(Error::api_error(
                                "scan output: sparse indices/values length mismatch",
                            ));
                        }
                        total_nnz += indices.len();
                    }
                    Some(_) => {
                        return Err(Error::api_error("scan output: non-sparse cell in sparse column"))
                    }
                }
            }
            let mut vector = output.get_vector_at_mut::<SparseRow>(out_index)?;
            vector.set_size(rows)?;
            {
                let mut children = vector
                    .children_mut()
                    .ok_or_else(|| Error::api_error("STRUCT vector missing children"))?;
                children
                    .get_vector_at_mut::<List<u32>>(0)?
                    .set_child_size(total_nnz)?;
                children
                    .get_vector_at_mut::<List<f32>>(1)?
                    .set_child_size(total_nnz)?;
            }
            let mut writer = vector.row_writer()?;
            for (row, cell) in cells.iter().enumerate() {
                match cell {
                    None | Some(Cell::Null) => writer.set_null(row)?,
                    Some(Cell::Sparse(indices, values)) => {
                        let value = SparseRow {
                            indices: List(indices.iter().copied().map(Some).collect()),
                            values: List(values.iter().copied().map(Some).collect()),
                        };
                        writer.set(row, &value)?;
                    }
                    Some(_) => unreachable!("validated above"),
                }
            }
        }
        TargetKind::List(element) => write_list_column(output, out_index, element, cells)?,
    }
    Ok(())
}

fn write_list_column(
    output: &mut DataChunk<'_>,
    out_index: usize,
    element: &TargetKind,
    cells: &[Option<Cell>],
) -> Result<()> {
    let rows = cells.len();
    let mut total_elems = 0usize;
    let mut row_lists: Vec<Option<&Vec<Cell>>> = Vec::with_capacity(rows);
    for cell in cells {
        match cell {
            None | Some(Cell::Null) => row_lists.push(None),
            Some(Cell::List(elements)) => {
                total_elems += elements.len();
                row_lists.push(Some(elements));
            }
            Some(_) => return Err(Error::api_error("scan output: non-list cell in LIST column")),
        }
    }

    // `$convert` maps a non-null Cell to the element's write value (None when
    // the cell variant does not fit the declared element type — an internal
    // inconsistency reported as an error).
    macro_rules! list_owned {
        ($ty:ty, $convert:expr) => {{
            let mut vector = output.get_vector_at_mut::<List<$ty>>(out_index)?;
            vector.set_size(rows)?;
            vector.set_child_size(total_elems)?;
            let mut writer = vector.list_writer()?;
            for (row, elements) in row_lists.iter().enumerate() {
                match elements {
                    None => writer.set_null(row)?,
                    Some(elems) => {
                        let converted = elems
                            .iter()
                            .map(|cell| match cell {
                                Cell::Null => Some(None),
                                cell => ($convert)(cell).map(Some),
                            })
                            .collect::<Option<Vec<Option<$ty>>>>()
                            .ok_or_else(|| {
                                Error::api_error(
                                    "scan output: list element does not match the declared column type",
                                )
                            })?;
                        writer.set_elements(row, converted.iter().map(|v| v.as_ref()))?;
                    }
                }
            }
        }};
    }

    macro_rules! list_ref {
        ($ty:ty, $ref_ty:ty, $convert:expr) => {{
            let mut vector = output.get_vector_at_mut::<List<$ty>>(out_index)?;
            vector.set_size(rows)?;
            vector.set_child_size(total_elems)?;
            let mut writer = vector.list_writer()?;
            for (row, elements) in row_lists.iter().enumerate() {
                match elements {
                    None => writer.set_null(row)?,
                    Some(elems) => {
                        let converted = elems
                            .iter()
                            .map(|cell| match cell {
                                Cell::Null => Some(None),
                                cell => ($convert)(cell).map(Some),
                            })
                            .collect::<Option<Vec<Option<$ref_ty>>>>()
                            .ok_or_else(|| {
                                Error::api_error(
                                    "scan output: list element does not match the declared column type",
                                )
                            })?;
                        writer.set_elements(row, converted)?;
                    }
                }
            }
        }};
    }

    match element {
        TargetKind::Boolean => {
            list_owned!(bool, |cell: &Cell| match cell {
                Cell::Bool(value) => Some(*value),
                _ => None,
            })
        }
        TargetKind::TinyInt => {
            list_owned!(i8, |cell: &Cell| match cell {
                Cell::Int(value) => i8::try_from(*value).ok(),
                _ => None,
            })
        }
        TargetKind::SmallInt => {
            list_owned!(i16, |cell: &Cell| match cell {
                Cell::Int(value) => i16::try_from(*value).ok(),
                _ => None,
            })
        }
        TargetKind::Int => {
            list_owned!(i32, |cell: &Cell| match cell {
                Cell::Int(value) => i32::try_from(*value).ok(),
                _ => None,
            })
        }
        TargetKind::BigInt => {
            list_owned!(i64, |cell: &Cell| match cell {
                Cell::Int(value) => Some(*value),
                _ => None,
            })
        }
        TargetKind::Float => {
            list_owned!(f32, |cell: &Cell| match cell {
                Cell::Float(value) => Some(*value),
                _ => None,
            })
        }
        TargetKind::Double => {
            list_owned!(f64, |cell: &Cell| match cell {
                Cell::Double(value) => Some(*value),
                _ => None,
            })
        }
        TargetKind::VarChar => {
            list_ref!(String, &str, str_of)
        }
        TargetKind::Blob => {
            list_ref!(BlobValue, &[u8], bytes_of)
        }
        other => {
            return Err(Error::invalid_input(format!(
                "nested {other:?} list elements are not supported yet"
            )))
        }
    }
    Ok(())
}

// --- logical types ----------------------------------------------------------

/// DuckDB STRUCT schema of the sparse-vector output column.
#[derive(AsDuckDB)]
#[duckdb(writer)]
struct SparseRow {
    indices: List<u32>,
    values: List<f32>,
}

fn logical_type_for(link: &Context, target: &TargetKind) -> Result<LogicalType> {
    Ok(match target {
        TargetKind::Boolean => bool::logical_type(link)?,
        TargetKind::TinyInt => i8::logical_type(link)?,
        TargetKind::SmallInt => i16::logical_type(link)?,
        TargetKind::Int => i32::logical_type(link)?,
        TargetKind::BigInt => i64::logical_type(link)?,
        TargetKind::Float => f32::logical_type(link)?,
        TargetKind::Double => f64::logical_type(link)?,
        TargetKind::VarChar => String::logical_type(link)?,
        TargetKind::Blob => BlobValue::logical_type(link)?,
        TargetKind::FloatArray(dim) => {
            let child = f32::logical_type(link)?;
            let child_value = Value::from_logical_type(link, &child)?;
            let length = (*dim as u64).value(link)?;
            link.logical_type_create("ARRAY", Parameters::positional(&[&child_value, &length]))?
        }
        TargetKind::SparseStruct => SparseRow::logical_type(link)?,
        TargetKind::List(element) => {
            let child = logical_type_for(link, element)?;
            let child_value = Value::from_logical_type(link, &child)?;
            link.logical_type_create("LIST", Parameters::positional(&[&child_value]))?
        }
    })
}

// --- helpers ----------------------------------------------------------------

/// Named boolean option; absent or NULL falls back to the default.
fn optional_bool(
    arguments: &BindArguments<'_>,
    index: usize,
    name: &str,
    default: bool,
) -> Result<bool> {
    if index >= arguments.len()? {
        return Ok(default);
    }
    let argument = arguments.arg(index)?;
    let Some(value) = argument.value()? else {
        return Ok(default);
    };
    value.get::<bool>()?.ok_or_else(|| {
        Error::invalid_input(format!("{name} must not be NULL"))
    })
}

// --- registration -----------------------------------------------------------

pub(crate) fn register(extension: &Extension) -> Result<()> {
    TableFunctionBuilder::new(
        "milvus_backup_scan",
        SignatureBuilder::new()
            .param(FunctionParameter::new::<String>("root_path"))
            .param(FunctionParameter::new::<String>("backup_name"))
            .param(FunctionParameter::new::<String>("collection"))
            .param(
                FunctionParameter::with_default::<bool>("apply_deletes", true)
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<bool>("include_system", false)
                    .kind(FunctionParameterKind::Named),
            )
            .documentation(
                FunctionDocumentationBuilder::new()
                    .add_category("milvus")
                    .description(
                        "Read the rows of one collection inside a Milvus backup as a table. \
                         Delta-log tombstones are applied by default (pass apply_deletes = \
                         false to see raw inserted rows); vector columns decode to FLOAT[dim] \
                         arrays and sparse vectors to STRUCT(indices, values). Reads binlog \
                         data, so it touches every matching file.",
                    )
                    .add_example(
                        "scan a collection",
                        "SELECT * FROM milvus_backup_scan('/mnt/milvus-backup', \
                         'backup_20260101', 'messages')",
                    )
                    .add_example(
                        "count rows without decoding vectors",
                        "SELECT count(*) FROM milvus_backup_scan('/mnt/milvus-backup', \
                         'backup_20260101', 'messages')",
                    ),
            ),
        ScanFunction,
    )
    .with_projection_pushdown(true)
    .with_claim_batch()
    .with_progress()
    .register(extension)?;

    // Overload: address the backup directory directly, without naming a root.
    TableFunctionBuilder::new(
        "milvus_backup_scan",
        SignatureBuilder::new()
            .param(FunctionParameter::new::<String>("path"))
            .param(FunctionParameter::new::<String>("collection"))
            .param(
                FunctionParameter::with_default::<bool>("apply_deletes", true)
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<bool>("include_system", false)
                    .kind(FunctionParameterKind::Named),
            )
            .documentation(
                FunctionDocumentationBuilder::new()
                    .add_category("milvus")
                    .description(
                        "Read the rows of one collection inside the Milvus backup directory \
                         given by path (the directory containing meta/backup_meta.json). \
                         Delta-log tombstones are applied by default (pass apply_deletes = \
                         false to see raw inserted rows); vector columns decode to FLOAT[dim] \
                         arrays and sparse vectors to STRUCT(indices, values). Reads binlog \
                         data, so it touches every matching file.",
                    )
                    .add_example(
                        "scan a collection of a backup directory",
                        "SELECT * FROM milvus_backup_scan('/mnt/milvus-backup/backup_20260101', \
                         'messages')",
                    ),
            ),
        ScanAtPathFunction,
    )
    .with_projection_pushdown(true)
    .with_claim_batch()
    .with_progress()
    .register(extension)?;

    Ok(())
}
