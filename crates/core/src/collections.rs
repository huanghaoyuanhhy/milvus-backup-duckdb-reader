//! `milvus_backup_collections(root_path, backup_name)` and
//! `milvus_backup_collections(path)` — one row per collection inside a single
//! Milvus backup.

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

use crate::meta::{
    BackupMeta, CollectionMeta, CollectionStats, IndexMeta, LevelAttribution, backup_dir,
    constant_string, normalize_root, read_backup_meta, read_required_collections,
};
use crate::schema::{consistency_level_name, data_type_name};

pub(crate) struct CollectionsFunction {
    at_path: bool,
}

pub(crate) struct BindData {
    backup_name: Option<String>,
    rows: Vec<CollectionRow>,
}

pub(crate) struct GlobalState {
    next_collection: AtomicUsize,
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
        bind_backup_dir(context, &dir, provided_name, bind_handle)
    }

    fn init_global_state(
        &self,
        _context: &Context,
        _bind_data: &Self::BindData,
        _column_data: InitColumnData<'_>,
    ) -> Result<Option<Self::GlobalState>> {
        Ok(Some(GlobalState {
            next_collection: AtomicUsize::new(0),
        }))
    }

    fn max_threads(
        &self,
        _context: &Context,
        bind_data: &Self::BindData,
        _global_state: Option<&Self::GlobalState>,
        _column_data: InitColumnData<'_>,
    ) -> Result<Option<NonZeroUsize>> {
        Ok(NonZeroUsize::new(bind_data.rows.len()))
    }

    fn exec(
        &self,
        _context: &Context,
        bind_data: &Self::BindData,
        _local_state: Option<&mut Self::LocalState>,
        global_state: Option<&Self::GlobalState>,
        output: &mut DataChunk<'_>,
        _column_info: ExecColumnInfo<'_>,
    ) -> Result<()> {
        let claimed = global_state
            .expect("global state is always created by init_global_state")
            .next_collection
            .fetch_add(1, Ordering::SeqCst);

        if claimed >= bind_data.rows.len() {
            output.get_vector_at_mut::<String>(0)?.set_size(0)?;
            return Ok(());
        }

        let row = &bind_data.rows[claimed];

        macro_rules! write_column {
            ($index:expr, $ty:ty, $value:expr) => {{
                let mut vector = output.get_vector_at_mut::<$ty>($index)?;
                vector.set_size(1)?;
                vector.writer()?.set_option(0, $value)?;
            }};
        }

        write_column!(0, String, bind_data.backup_name.as_deref());
        write_column!(1, String, row.db_name.as_deref());
        write_column!(2, String, row.collection_name.as_deref());
        write_column!(3, i64, row.collection_id.as_ref());
        write_column!(4, u64, row.backup_timestamp.as_ref());
        write_column!(5, u64, row.backup_physical_timestamp.as_ref());
        write_column!(6, i64, row.shards_num.as_ref());
        write_column!(7, String, row.consistency_level.as_deref());
        write_column!(8, i64, row.size_bytes.as_ref());
        write_column!(9, i64, row.stats.partition_count.as_ref());
        write_column!(10, i64, row.stats.segment_count.as_ref());
        write_column!(11, i64, row.stats.num_rows_inserted.as_ref());
        write_column!(12, bool, row.stats.has_delete_logs.as_ref());
        write_column!(13, bool, row.has_index.as_ref());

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

        write_string_list(output, 14, row.aliases.as_deref())?;
        write_string_list(output, 15, row.stats.partition_names.as_deref())?;
        write_struct_list!(16, IndexMeta, row.indexes.as_deref());
        write_struct_list!(17, FieldEntry, row.fields.as_deref());

        Ok(())
    }
}

fn bind_backup_dir(
    context: &Context,
    dir: &str,
    provided_name: Option<String>,
    bind_handle: BindFunctionHandle<'_>,
) -> Result<BindData> {
    let fs = FileSystem::new(context)?;
    let backup_meta = read_backup_meta(
        &fs,
        dir,
        Some("milvus_backup_collections(root_path, backup_name)"),
    )?;
    let is_snapshot = backup_meta.is_snapshot();
    let colls = read_required_collections(&fs, dir, is_snapshot)?;
    let levels = if is_snapshot {
        None
    } else {
        Some(LevelAttribution::load(&fs, dir)?)
    };

    let rows: Vec<CollectionRow> = colls
        .into_iter()
        .map(|coll| build_row(&fs, dir, &backup_meta, levels.as_ref(), coll))
        .collect();

    bind_handle.set_cardinality(rows.len(), true)?;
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
    bind_handle.add_result_column("indexes", &List::<IndexMeta>::logical_type(context)?)?;
    bind_handle.add_result_column("fields", &List::<FieldEntry>::logical_type(context)?)?;

    let backup_name = provided_name.or(backup_meta.name);
    Ok(BindData { backup_name, rows })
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

struct CollectionRow {
    db_name: Option<String>,
    collection_name: Option<String>,
    collection_id: Option<i64>,
    backup_timestamp: Option<u64>,
    backup_physical_timestamp: Option<u64>,
    shards_num: Option<i64>,
    consistency_level: Option<String>,
    size_bytes: Option<i64>,
    stats: CollectionStats,
    has_index: Option<bool>,
    aliases: Option<Vec<String>>,
    indexes: Option<Vec<IndexMeta>>,
    fields: Option<Vec<FieldEntry>>,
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

fn build_row(
    fs: &FileSystem,
    dir: &str,
    backup_meta: &BackupMeta,
    levels: Option<&LevelAttribution>,
    coll: CollectionMeta,
) -> CollectionRow {
    let stats = match levels {
        Some(levels) => levels.collection_stats(&coll),
        None => CollectionStats::from_snapshot(fs, dir, &coll),
    };
    let backup_timestamp = coll.backup_timestamp.or(backup_meta.backup_timestamp);
    let fields = coll.schema.map(|schema| {
        schema
            .fields
            .unwrap_or_default()
            .into_iter()
            .map(|field| {
                let dim = field.dim();
                FieldEntry {
                    name: field.name,
                    field_id: field.field_id,
                    data_type: field.data_type.map(data_type_name),
                    is_primary_key: field.is_primary_key,
                    element_type: field.element_type.map(data_type_name),
                    dim,
                    auto_id: field.auto_id,
                    is_dynamic: field.is_dynamic,
                }
            })
            .collect()
    });

    CollectionRow {
        db_name: coll.db_name,
        collection_name: coll.collection_name,
        collection_id: coll.collection_id,
        backup_timestamp,
        backup_physical_timestamp: coll.backup_physical_timestamp,
        shards_num: coll.shards_num,
        consistency_level: coll.consistency_level.map(consistency_level_name),
        size_bytes: coll.size,
        stats,
        has_index: coll.has_index,
        aliases: coll.aliases,
        indexes: coll.index_infos,
        fields,
    }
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
