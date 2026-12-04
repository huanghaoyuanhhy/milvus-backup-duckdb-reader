//! `milvus_backups(root_path)` — one row per backup under a backup root.
//!
//! Reads only metadata JSON (`meta/*.json` plus per-collection bundle metadata
//! JSON for snapshot backups), never binlogs or Avro manifests. All reads go
//! through DuckDB's `FileSystem`, so `s3://` roots work wherever `httpfs` is
//! loaded.

use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicUsize, Ordering};

use duckdb_neo::{
    DuckDBType, Result,
    bind_arguments::BindArguments,
    connection::Context,
    data_chunk::DataChunk,
    extension::Extension,
    file::FileSystem,
    signature::{FunctionDocumentationBuilder, FunctionParameter, SignatureBuilder},
    table_function::{
        BindFunctionHandle, ExecColumnInfo, InitColumnData, OrderPreservation,
        TableFunctionBuilder, TableFunctionCallbacks,
    },
    types::{List, TimestampTzValue},
};

use crate::meta::{
    BackupStats, CollectionMeta, LevelAttribution, constant_string, normalize_root,
    read_backup_meta, read_collections,
};

pub(crate) struct BackupsFunction;

pub(crate) struct BindData {
    backup_dirs: Vec<String>,
}

pub(crate) struct GlobalState {
    next_backup: AtomicUsize,
}

const META_SUFFIX: &str = "/meta/backup_meta.json";

impl TableFunctionCallbacks for BackupsFunction {
    type BindData = BindData;
    type GlobalState = GlobalState;
    type LocalState = ();

    fn bind(
        &self,
        context: &Context,
        arguments: BindArguments<'_>,
        bind_handle: BindFunctionHandle<'_>,
    ) -> Result<Self::BindData> {
        let root = normalize_root(constant_string(&arguments, 0, "root_path")?);

        let fs = FileSystem::new(context)?;
        // DuckDB's v2 C API exposes glob rather than directory listing; httpfs
        // evaluates this pattern hierarchically by delimiter per level.
        let mut backup_dirs: Vec<String> = fs
            .glob(&format!("{root}/*{META_SUFFIX}"))?
            .into_iter()
            .filter_map(|meta_path| meta_path.strip_suffix(META_SUFFIX).map(str::to_string))
            .collect();
        backup_dirs.sort();

        bind_handle.set_cardinality(backup_dirs.len(), true)?;
        bind_handle.set_order(OrderPreservation::None)?;

        bind_handle.add_result_column("path", &String::logical_type(context)?)?;
        bind_handle.add_result_column("name", &String::logical_type(context)?)?;
        bind_handle.add_result_column("id", &String::logical_type(context)?)?;
        bind_handle.add_result_column("milvus_version", &String::logical_type(context)?)?;
        bind_handle.add_result_column("format", &String::logical_type(context)?)?;
        bind_handle.add_result_column("created_at", &TimestampTzValue::logical_type(context)?)?;
        bind_handle.add_result_column("backup_timestamp", &u64::logical_type(context)?)?;
        bind_handle.add_result_column("size_bytes", &i64::logical_type(context)?)?;
        bind_handle.add_result_column("databases", &List::<String>::logical_type(context)?)?;
        bind_handle
            .add_result_column("collection_names", &List::<String>::logical_type(context)?)?;
        bind_handle.add_result_column("collection_count", &i64::logical_type(context)?)?;
        bind_handle.add_result_column("partition_count", &i64::logical_type(context)?)?;
        bind_handle.add_result_column("segment_count", &i64::logical_type(context)?)?;
        bind_handle.add_result_column("num_rows_inserted", &i64::logical_type(context)?)?;
        bind_handle.add_result_column("has_delete_logs", &bool::logical_type(context)?)?;
        bind_handle.add_result_column("has_rbac", &bool::logical_type(context)?)?;

        Ok(BindData { backup_dirs })
    }

    fn init_global_state(
        &self,
        _context: &Context,
        _bind_data: &Self::BindData,
        _column_data: InitColumnData<'_>,
    ) -> Result<Option<Self::GlobalState>> {
        Ok(Some(GlobalState {
            next_backup: AtomicUsize::new(0),
        }))
    }

    fn max_threads(
        &self,
        _context: &Context,
        bind_data: &Self::BindData,
        _global_state: Option<&Self::GlobalState>,
        _column_data: InitColumnData<'_>,
    ) -> Result<Option<NonZeroUsize>> {
        Ok(NonZeroUsize::new(bind_data.backup_dirs.len()))
    }

    fn exec(
        &self,
        context: &Context,
        bind_data: &Self::BindData,
        _local_state: Option<&mut Self::LocalState>,
        global_state: Option<&Self::GlobalState>,
        output: &mut DataChunk<'_>,
        _column_info: ExecColumnInfo<'_>,
    ) -> Result<()> {
        let index = global_state
            .expect("global state is always created by init_global_state")
            .next_backup
            .fetch_add(1, Ordering::SeqCst);

        if index >= bind_data.backup_dirs.len() {
            output.get_vector_at_mut::<String>(0)?.set_size(0)?;
            return Ok(());
        }

        let dir = bind_data.backup_dirs[index].as_str();
        let fs = FileSystem::new(context)?;
        let row = BackupRow::read(&fs, dir)?;

        macro_rules! write_column {
            ($index:expr, $ty:ty, $value:expr) => {{
                let mut vector = output.get_vector_at_mut::<$ty>($index)?;
                vector.set_size(1)?;
                vector.writer()?.set_option(0, $value)?;
            }};
        }

        write_column!(0, String, Some(dir));
        write_column!(1, String, row.name.as_deref());
        write_column!(2, String, row.id.as_deref());
        write_column!(3, String, row.milvus_version.as_deref());
        write_column!(4, String, Some(row.format.as_str()));
        write_column!(5, TimestampTzValue, row.created_at.as_ref());
        write_column!(6, u64, row.backup_timestamp.as_ref());
        write_column!(7, i64, row.size_bytes.as_ref());
        write_string_list(output, 8, row.databases.as_deref())?;
        write_string_list(output, 9, row.collection_names.as_deref())?;
        write_column!(10, i64, row.collection_count.as_ref());
        write_column!(11, i64, row.stats.partition_count.as_ref());
        write_column!(12, i64, row.stats.segment_count.as_ref());
        write_column!(13, i64, row.stats.num_rows_inserted.as_ref());
        write_column!(14, bool, row.stats.has_delete_logs.as_ref());
        write_column!(15, bool, row.has_rbac.as_ref());

        Ok(())
    }
}

fn write_string_list(
    output: &mut DataChunk<'_>,
    index: usize,
    values: Option<&[String]>,
) -> Result<()> {
    let mut vector = output.get_vector_at_mut::<List<String>>(index)?;
    vector.set_size(1)?;
    match values {
        Some(names) => {
            vector.set_child_size(names.len())?;
            vector
                .list_writer()?
                .set_elements(0, names.iter().map(|name| Some(name.as_str())))?;
        }
        None => {
            vector.set_child_size(0)?;
            vector.list_writer()?.set_null(0)?;
        }
    }
    Ok(())
}

struct BackupRow {
    name: Option<String>,
    id: Option<String>,
    milvus_version: Option<String>,
    format: String,
    created_at: Option<TimestampTzValue>,
    backup_timestamp: Option<u64>,
    size_bytes: Option<i64>,
    databases: Option<Vec<String>>,
    collection_names: Option<Vec<String>>,
    collection_count: Option<i64>,
    stats: BackupStats,
    has_rbac: Option<bool>,
}

impl BackupRow {
    fn read(fs: &FileSystem, dir: &str) -> Result<BackupRow> {
        let meta = read_backup_meta(fs, dir, None)?;
        let is_snapshot = meta.is_snapshot();
        let format = meta.format_name().to_string();
        let has_rbac = meta.has_rbac();

        let colls = read_collections(fs, dir, is_snapshot)?;

        // `start_time` is ms (older writer); newer writers stamp per-collection
        // `backup_physical_timestamp` in seconds.
        let created_at = meta
            .start_time
            .and_then(|ms| ms.checked_mul(1_000))
            .map(TimestampTzValue)
            .or_else(|| {
                colls
                    .as_ref()?
                    .iter()
                    .filter_map(|coll| coll.backup_physical_timestamp)
                    .max()
                    .and_then(|s| i64::try_from(s).ok())
                    .and_then(|s| s.checked_mul(1_000_000))
                    .map(TimestampTzValue)
            });

        let backup_timestamp = meta.backup_timestamp.or_else(|| {
            colls
                .as_ref()?
                .iter()
                .filter_map(|coll| coll.backup_timestamp)
                .max()
        });

        let databases = meta
            .database_backups
            .map(|dbs| dbs.into_iter().filter_map(|db| db.db_name).collect())
            .or_else(|| {
                colls.as_ref().map(|colls| {
                    let mut names = Vec::new();
                    for name in colls.iter().filter_map(|coll| coll.db_name.clone()) {
                        if !names.contains(&name) {
                            names.push(name);
                        }
                    }
                    names
                })
            });

        let collection_names = colls.as_ref().map(|colls| {
            colls
                .iter()
                .filter_map(CollectionMeta::qualified_name)
                .collect()
        });
        let collection_count = colls.as_ref().map(|colls| colls.len() as i64);

        let stats = if is_snapshot {
            BackupStats::from_snapshot(fs, dir, colls.as_deref())
        } else {
            LevelAttribution::load(fs, dir)?.backup_stats(colls.as_deref())
        };

        Ok(BackupRow {
            name: meta.name,
            id: meta.id,
            milvus_version: meta.milvus_version,
            format,
            created_at,
            backup_timestamp,
            size_bytes: meta.size,
            databases,
            collection_names,
            collection_count,
            stats,
            has_rbac,
        })
    }
}

pub(crate) fn register(extension: &Extension) -> Result<()> {
    TableFunctionBuilder::new(
        "milvus_backups",
        SignatureBuilder::new()
            .param(FunctionParameter::new::<String>("root_path"))
            .documentation(
                FunctionDocumentationBuilder::new()
                    .add_category("milvus")
                    .description(
                        "List the Milvus backups stored under a backup root path (local \
                         directory or object storage such as s3:// via httpfs). One row per \
                         backup; reads only metadata JSON files, never binlogs or manifests.",
                    )
                    .add_example(
                        "list backups",
                        "SELECT * FROM milvus_backups('/mnt/milvus-backup')",
                    ),
            ),
        BackupsFunction,
    )
    .register(extension)?;

    Ok(())
}
