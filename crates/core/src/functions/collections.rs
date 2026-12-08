//! `milvus_backup_collections(root_path, backup_name)` and
//! `milvus_backup_collections(path)` — one row per collection inside a single
//! Milvus backup.
//!
//! Lifecycle alignment:
//! * `bind`: reads only `backup_meta.json` and `collection_meta.json` to
//!   validate the backup directory, set exact cardinality, and declare columns.
//! * `init_global_state`: loads `partition_meta.json` + `segment_meta.json`
//!   once for binlog backups (`EXPLAIN` / `DESCRIBE` skip level files).
//! * `exec`: workers claim one collection at a time and resolve per-collection
//!   stats (reading snapshot bundle metadata JSON concurrently across threads).

use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicUsize, Ordering};

use duckdb_neo::{
    AsDuckDB, DuckDBType, Result,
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
    types::List,
};

use crate::backup::meta::{
    CollectionMeta, CollectionStats, LevelAttribution, read_backup_meta, read_required_collections,
};
use crate::backup::schema::{consistency_level_name, data_type_name};

use super::output::{backup_dir, constant_string, normalize_root, write_string_list};

pub(crate) struct CollectionsFunction {
    at_path: bool,
}

pub(crate) struct BindData {
    dir: String,
    backup_name: Option<String>,
    backup_timestamp: Option<u64>,
    is_snapshot: bool,
    colls: Vec<CollectionMeta>,
}

pub(crate) struct GlobalState {
    next_collection: AtomicUsize,
    levels: Option<LevelAttribution>,
}

#[derive(AsDuckDB)]
#[duckdb(writer)]
struct IndexEntry {
    index_name: Option<String>,
    index_type: Option<String>,
    field_name: Option<String>,
}

#[derive(AsDuckDB)]
#[duckdb(writer)]
struct FieldEntry {
    name: Option<String>,
    field_id: Option<i64>,
    data_type: Option<String>,
    is_primary_key: Option<bool>,
    element_type: Option<String>,
    dim: Option<i64>,
    auto_id: Option<bool>,
    is_dynamic: Option<bool>,
}

impl TableFunctionCallbacks for CollectionsFunction {
    type BindData = BindData;
    type GlobalState = GlobalState;
    type LocalState = ();

    fn bind(
        &self,
        context: &Context,
        arguments: BindArguments<'_>,
        bind_handle: BindFunctionHandle<'_>,
    ) -> Result<Self::BindData> {
        let (dir, provided_name) = if self.at_path {
            let path = normalize_root(constant_string(&arguments, 0, "path")?);
            (path, None)
        } else {
            let root = normalize_root(constant_string(&arguments, 0, "root_path")?);
            let backup_name = constant_string(&arguments, 1, "backup_name")?;
            let dir = backup_dir(&root, &backup_name)?;
            (dir, Some(backup_name))
        };
        bind_backup_dir(context, dir, provided_name, bind_handle)
    }

    fn init_global_state(
        &self,
        context: &Context,
        bind_data: &Self::BindData,
        _column_data: InitColumnData<'_>,
    ) -> Result<Option<Self::GlobalState>> {
        let levels = if bind_data.is_snapshot {
            None
        } else {
            let fs = FileSystem::new(context)?;
            Some(LevelAttribution::load(&fs, &bind_data.dir)?)
        };
        Ok(Some(GlobalState {
            next_collection: AtomicUsize::new(0),
            levels,
        }))
    }

    fn max_threads(
        &self,
        _context: &Context,
        bind_data: &Self::BindData,
        _global_state: Option<&Self::GlobalState>,
        _column_data: InitColumnData<'_>,
    ) -> Result<Option<NonZeroUsize>> {
        Ok(NonZeroUsize::new(bind_data.colls.len()))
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
        let global = global_state.expect("global state is always created by init_global_state");
        let claimed = global.next_collection.fetch_add(1, Ordering::SeqCst);

        if claimed >= bind_data.colls.len() {
            output.get_vector_at_mut::<String>(0)?.set_size(0)?;
            return Ok(());
        }

        let coll = &bind_data.colls[claimed];
        let stats = match &global.levels {
            Some(levels) => levels.collection_stats(coll),
            None => {
                let fs = FileSystem::new(context)?;
                CollectionStats::from_snapshot(&fs, &bind_data.dir, coll)
            }
        };
        let backup_timestamp = coll.backup_timestamp.or(bind_data.backup_timestamp);
        let consistency_level = coll.consistency_level.map(consistency_level_name);
        let indexes: Option<Vec<IndexEntry>> = coll.index_infos.as_ref().map(|infos| {
            infos
                .iter()
                .map(|info| IndexEntry {
                    index_name: info.index_name.clone(),
                    index_type: info.index_type.clone(),
                    field_name: info.field_name.clone(),
                })
                .collect()
        });
        let fields: Option<Vec<FieldEntry>> = coll.schema.as_ref().map(|schema| {
            schema
                .fields
                .as_deref()
                .unwrap_or_default()
                .iter()
                .map(|field| FieldEntry {
                    name: field.name.clone(),
                    field_id: field.field_id,
                    data_type: field.data_type.map(data_type_name),
                    is_primary_key: field.is_primary_key,
                    element_type: field.element_type.map(data_type_name),
                    dim: field.dim(),
                    auto_id: field.auto_id,
                    is_dynamic: field.is_dynamic,
                })
                .collect()
        });

        macro_rules! write_column {
            ($index:expr, $ty:ty, $value:expr) => {{
                let mut vector = output.get_vector_at_mut::<$ty>($index)?;
                vector.set_size(1)?;
                vector.writer()?.set_option(0, $value)?;
            }};
        }

        macro_rules! write_struct_list {
            ($index:expr, $ty:ty, $values:expr) => {{
                let mut vector = output.get_vector_at_mut::<List<$ty>>($index)?;
                vector.set_size(1)?;
                match $values {
                    Some(items) => {
                        vector.set_child_size(items.len())?;
                        vector
                            .list_writer()?
                            .set_elements(0, items.iter().map(Some))?;
                    }
                    None => {
                        vector.set_child_size(0)?;
                        vector.list_writer()?.set_null(0)?;
                    }
                }
            }};
        }

        write_column!(0, String, bind_data.backup_name.as_deref());
        write_column!(1, String, coll.db_name.as_deref());
        write_column!(2, String, coll.collection_name.as_deref());
        write_column!(3, i64, coll.collection_id.as_ref());
        write_column!(4, u64, backup_timestamp.as_ref());
        write_column!(5, u64, coll.backup_physical_timestamp.as_ref());
        write_column!(6, i64, coll.shards_num.as_ref());
        write_column!(7, String, consistency_level.as_deref());
        write_column!(8, i64, coll.size.as_ref());
        write_column!(9, i64, stats.partition_count.as_ref());
        write_column!(10, i64, stats.segment_count.as_ref());
        write_column!(11, i64, stats.num_rows_inserted.as_ref());
        write_column!(12, bool, stats.has_delete_logs.as_ref());
        write_column!(13, bool, coll.has_index.as_ref());
        write_string_list(output, 14, coll.aliases.as_deref())?;
        write_string_list(output, 15, stats.partition_names.as_deref())?;
        write_struct_list!(16, IndexEntry, indexes.as_deref());
        write_struct_list!(17, FieldEntry, fields.as_deref());

        Ok(())
    }
}

fn bind_backup_dir(
    context: &Context,
    dir: String,
    provided_name: Option<String>,
    bind_handle: BindFunctionHandle<'_>,
) -> Result<BindData> {
    let fs = FileSystem::new(context)?;
    let backup_meta = read_backup_meta(
        &fs,
        &dir,
        Some("milvus_backup_collections(root_path, backup_name)"),
    )?;
    let is_snapshot = backup_meta.is_snapshot();
    let colls = read_required_collections(&fs, &dir, is_snapshot)?;

    bind_handle.set_cardinality(colls.len(), true)?;
    bind_handle.set_order(OrderPreservation::None)?;

    bind_handle.add_result_column("backup_name", &String::logical_type(context)?)?;
    bind_handle.add_result_column("db_name", &String::logical_type(context)?)?;
    bind_handle.add_result_column("collection_name", &String::logical_type(context)?)?;
    bind_handle.add_result_column("collection_id", &i64::logical_type(context)?)?;
    bind_handle.add_result_column("backup_timestamp", &u64::logical_type(context)?)?;
    bind_handle.add_result_column("backup_physical_timestamp", &u64::logical_type(context)?)?;
    bind_handle.add_result_column("shards_num", &i64::logical_type(context)?)?;
    bind_handle.add_result_column("consistency_level", &String::logical_type(context)?)?;
    bind_handle.add_result_column("size_bytes", &i64::logical_type(context)?)?;
    bind_handle.add_result_column("partition_count", &i64::logical_type(context)?)?;
    bind_handle.add_result_column("segment_count", &i64::logical_type(context)?)?;
    bind_handle.add_result_column("num_rows_inserted", &i64::logical_type(context)?)?;
    bind_handle.add_result_column("has_delete_logs", &bool::logical_type(context)?)?;
    bind_handle.add_result_column("has_index", &bool::logical_type(context)?)?;
    bind_handle.add_result_column("aliases", &List::<String>::logical_type(context)?)?;
    bind_handle.add_result_column("partition_names", &List::<String>::logical_type(context)?)?;
    bind_handle.add_result_column("indexes", &List::<IndexEntry>::logical_type(context)?)?;
    bind_handle.add_result_column("fields", &List::<FieldEntry>::logical_type(context)?)?;

    let backup_name = provided_name.or(backup_meta.name);
    let backup_timestamp = backup_meta.backup_timestamp;
    Ok(BindData {
        dir,
        backup_name,
        backup_timestamp,
        is_snapshot,
        colls,
    })
}

pub(crate) fn register(extension: &Extension) -> Result<()> {
    TableFunctionBuilder::new(
        "milvus_backup_collections",
        SignatureBuilder::new()
            .param(FunctionParameter::new::<String>("root_path"))
            .param(FunctionParameter::new::<String>("backup_name"))
            .documentation(
                FunctionDocumentationBuilder::new()
                    .add_category("milvus")
                    .description(
                        "List the collections stored inside one Milvus backup, addressed by \
                         backup root path and backup name. One row per collection; reads only \
                         metadata JSON files, never binlogs or manifests.",
                    )
                    .add_example(
                        "list collections of a backup",
                        "SELECT * FROM milvus_backup_collections('/mnt/milvus-backup', \
                         'backup_20260101')",
                    ),
            ),
        CollectionsFunction { at_path: false },
    )
    .register(extension)?;

    TableFunctionBuilder::new(
        "milvus_backup_collections",
        SignatureBuilder::new()
            .param(FunctionParameter::new::<String>("path"))
            .documentation(
                FunctionDocumentationBuilder::new()
                    .add_category("milvus")
                    .description(
                        "List the collections stored inside the Milvus backup directory given \
                         by path (the directory containing meta/backup_meta.json). One row per \
                         collection; reads only metadata JSON files, never binlogs or manifests.",
                    )
                    .add_example(
                        "list collections of a backup directory",
                        "SELECT * FROM \
                         milvus_backup_collections('/mnt/milvus-backup/backup_20260101')",
                    ),
            ),
        CollectionsFunction { at_path: true },
    )
    .register(extension)?;

    Ok(())
}
