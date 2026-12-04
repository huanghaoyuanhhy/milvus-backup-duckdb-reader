//! `milvus_backup_scan(root_path, backup_name, collection)` and
//! `milvus_backup_scan(path, collection)` — read the rows of one collection
//! straight out of a Milvus backup.
//!
//! Two overloads share one execution path via `ScanFunction { at_path }`:
//! the three-key form locates the backup as `{root_path}/{backup_name}`, while
//! the two-key form `(path, collection)` takes the backup directory itself.
//! Bind resolves metadata and segment splits, declares the output schema from
//! the collection schema, and hands off to parallel `claim_batch` execution
//! driven by [`cursor::TaskCursor`] and written by [`sink::write_column_cells`].

mod cursor;
mod decode;
mod sink;

use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use duckdb_neo::{
    Error, Result,
    bind_arguments::BindArguments,
    connection::Context,
    data_chunk::DataChunk,
    extension::Extension,
    file::FileSystem,
    signature::{
        FunctionDocumentationBuilder, FunctionParameter, FunctionParameterKind, SignatureBuilder,
    },
    table_function::{
        BindFunctionHandle, ExecColumnInfo, InitColumnData, OrderPreservation,
        TableClaimBatchCallbacks, TableFunctionBuilder, TableFunctionCallbacks,
    },
};

use crate::io::{FileView, open_first_candidate};
use crate::meta::{
    CollectionSplits, SegmentSplit, backup_dir, constant_string, normalize_root, read_backup_meta,
    read_required_collections, resolve_collection,
};
use crate::output::set_column_size;
use crate::schema::{self, MilvusField, TargetKind};
use crate::tombstone::Tombstones;

use cursor::TaskCursor;
use sink::{logical_type_for, write_column_cells};

pub(crate) struct ScanFunction {
    at_path: bool,
}

/// Maximum rows produced per exec call; matches DuckDB's standard vector
/// size, keeping output chunks aligned with the engine's expectations.
const CHUNK_ROWS: usize = 2048;

// --- bind-time data ---------------------------------------------------------

pub(crate) struct BindData {
    /// Declared output columns in order: system columns first (when
    /// requested), then user fields in schema order.
    columns: Vec<OutputColumn>,
    /// Data segments sorted by segment id for deterministic claiming; L0
    /// segments are tombstone sources, not splits.
    splits: Vec<SegmentSplit>,
    /// Sum of segment `num_of_rows`; an upper bound (deletes shrink it).
    estimated_rows: u64,
    apply_deletes: bool,
    /// Backup-relative deltalog candidate lists (deduped), read once by
    /// `init_global_state` when delete filtering is active.
    delta_sources: Vec<Vec<String>>,
    pk_field_id: Option<i64>,
    dir: String,
}

pub(super) struct OutputColumn {
    pub(super) name: String,
    pub(super) source: ColumnSource,
    pub(super) target: TargetKind,
}

#[derive(Clone)]
pub(super) enum ColumnSource {
    /// Field 0 (RowID), exposed by `include_system`.
    RowId,
    /// Field 1 (Timestamp), exposed by `include_system`.
    Timestamp,
    Field(MilvusField),
}

impl ColumnSource {
    pub(super) fn field_id(&self) -> i64 {
        match self {
            ColumnSource::RowId => 0,
            ColumnSource::Timestamp => 1,
            ColumnSource::Field(field) => field.field_id,
        }
    }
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
        let (dir, collection_index) = if self.at_path {
            let path = normalize_root(constant_string(&arguments, 0, "path")?);
            (path, 1)
        } else {
            let root = normalize_root(constant_string(&arguments, 0, "root_path")?);
            let backup_name = constant_string(&arguments, 1, "backup_name")?;
            (backup_dir(&root, &backup_name)?, 2)
        };
        bind_after_dir(context, &arguments, &dir, collection_index, bind_handle)
    }

    fn init_global_state(
        &self,
        context: &Context,
        bind_data: &Self::BindData,
        _column_data: InitColumnData<'_>,
    ) -> Result<Option<Self::GlobalState>> {
        let tombstones = OnceLock::new();
        if bind_data.apply_deletes && !bind_data.delta_sources.is_empty() {
            let built = build_tombstones(context, &bind_data.dir, &bind_data.delta_sources)?;
            tombstones
                .set(built)
                .map_err(|_| Error::api_error("tombstones already built"))?;
        }
        Ok(Some(GlobalState {
            next_task: AtomicUsize::new(0),
            rows_done: AtomicU64::new(0),
            estimated_rows: bind_data.estimated_rows,
            tombstones,
        }))
    }

    fn max_threads(
        &self,
        _context: &Context,
        bind_data: &Self::BindData,
        _global_state: Option<&Self::GlobalState>,
        _column_data: InitColumnData<'_>,
    ) -> Result<Option<NonZeroUsize>> {
        Ok(NonZeroUsize::new(bind_data.splits.len()))
    }

    fn init_local_state(
        &self,
        _context: &Context,
        _bind_data: &Self::BindData,
        _global_state: Option<&Self::GlobalState>,
        _column_data: InitColumnData<'_>,
    ) -> Result<Option<Self::LocalState>> {
        Ok(Some(LocalState {
            task_index: None,
            cursor: None,
        }))
    }

    fn progress(
        &self,
        _context: &Context,
        _bind_data: &Self::BindData,
        global_state: Option<&Self::GlobalState>,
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

    fn exec(
        &self,
        context: &Context,
        bind_data: &Self::BindData,
        local_state: Option<&mut Self::LocalState>,
        global_state: Option<&Self::GlobalState>,
        output: &mut DataChunk<'_>,
        column_info: ExecColumnInfo<'_>,
    ) -> Result<()> {
        let Some(local) = local_state else {
            return Err(Error::api_error("scan local state missing"));
        };
        let Some(global) = global_state else {
            return Err(Error::api_error("scan global state missing"));
        };
        let Some(task_index) = local
            .task_index
            .filter(|index| *index < bind_data.splits.len())
        else {
            // Claimed past the end: nothing to produce.
            for out_index in 0..column_info.count()? {
                set_column_size(output, out_index, 0)?;
            }
            return Ok(());
        };

        // Output position -> declared column index.
        let projection: Vec<usize> = (0..column_info.count()?)
            .map(|position| column_info.get_column_index(position))
            .collect::<Result<Vec<_>>>()?;

        if local.cursor.is_none() {
            let fs = FileSystem::new(context)?;
            // Delete filtering reads pk + timestamp even when not projected.
            let tombstones = global.tombstones.get();
            let filtering = bind_data.apply_deletes
                && tombstones.is_some_and(|tombstones| !tombstones.is_empty());
            local.cursor = Some(TaskCursor::open(
                &fs,
                &bind_data.dir,
                &bind_data.columns,
                bind_data.pk_field_id,
                &bind_data.splits[task_index],
                &projection,
                filtering,
            )?);
        }
        let cursor = local.cursor.as_mut().expect("cursor built above");
        let tombstones = global.tombstones.get().map(Arc::as_ref);

        let (rows, col_cells) = cursor.next_chunk(&projection, tombstones, CHUNK_ROWS)?;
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
}

impl TableClaimBatchCallbacks for ScanFunction {
    /// `claim_batch` runs before a thread's first `exec` and after every `exec`
    /// that produced zero rows (split finished) — each call advances to the
    /// next split. File opening happens lazily in `exec` so this callback never
    /// blocks other threads on I/O.
    fn claim_batch(
        &self,
        _context: &Context,
        bind_data: &Self::BindData,
        local_state: Option<&mut Self::LocalState>,
        global_state: Option<&Self::GlobalState>,
    ) -> Result<bool> {
        let Some(local) = local_state else {
            return Err(Error::api_error("scan local state missing"));
        };
        let Some(global) = global_state else {
            return Err(Error::api_error("scan global state missing"));
        };
        let claimed = global.next_task.fetch_add(1, Ordering::SeqCst);
        if claimed >= bind_data.splits.len() {
            local.task_index = None;
            return Ok(false);
        }
        local.task_index = Some(claimed);
        local.cursor = None;
        Ok(true)
    }
}

// --- bind -------------------------------------------------------------------

/// Shared bind tail for both overloads: everything after the backup
/// directory is known. `collection` and the named options sit one slot earlier
/// in the two-argument (`path`) form.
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

    let splits = CollectionSplits::load(&fs, dir, is_snapshot, collection_arg, collection_id, target)?;

    if apply_deletes && pk_field_id.is_none() && !splits.delta_sources.is_empty() {
        return Err(Error::invalid_input(format!(
            "collection {collection_arg} has delete logs but its schema has no primary \
             key field; pass apply_deletes = false to read raw rows"
        )));
    }

    bind_handle.set_cardinality(splits.estimated_rows as usize, true)?;
    bind_handle.set_order(OrderPreservation::None)?;
    for column in &columns {
        let logical = logical_type_for(context, &column.target)?;
        bind_handle.add_result_column(&column.name, &logical)?;
    }

    Ok(BindData {
        columns,
        splits: splits.segments,
        estimated_rows: splits.estimated_rows,
        apply_deletes,
        delta_sources: splits.delta_sources,
        pk_field_id,
        dir: dir.to_string(),
    })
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
        let view = FileView::from_file(file)?;
        let entries = Tombstones::read_file(&view).map_err(|error| {
            Error::invalid_input(format!("failed to read delta log {path}: {error}"))
        })?;
        for (pk, ts) in entries {
            tombstones.record(pk, ts);
        }
    }
    Ok(Arc::new(tombstones))
}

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
        ScanFunction { at_path: false },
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
        ScanFunction { at_path: true },
    )
    .with_projection_pushdown(true)
    .with_claim_batch()
    .with_progress()
    .register(extension)?;

    Ok(())
}
