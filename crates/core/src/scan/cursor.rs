//! Per-segment lockstep cursor: resolves which insert files serve each field,
//! advances all projected columns (plus hidden pk/timestamp filter cursors) in
//! lockstep, and applies tombstone filtering.

use std::collections::{HashMap, VecDeque};

use duckdb_neo::{Error, Result, file::FileSystem};

use crate::binlog::{self, BinlogKind};
use crate::io::{FileView, open_first_candidate};
use crate::meta::SegmentSplit;
use crate::parquet::{self, ChunkReader};
use crate::schema::{self, TargetKind};
use crate::tombstone::{Pk, Tombstones};

use super::decode::{Cell, cells_from_data};
use super::{ColumnSource, OutputColumn};

/// Per-segment execution state: one cursor per declared column (`AllNull` for
/// fields without files or unprojected columns), plus pk/timestamp cursors when
/// delete filtering is active. Filter cursors are appended after the declared
/// columns.
pub(super) struct TaskCursor {
    segment_id: i64,
    columns: Vec<ColumnCursor>,
    /// Indices into `columns` of the (pk, ts) filter cursors.
    filter: Option<(usize, usize)>,
}

impl TaskCursor {
    pub(super) fn open(
        fs: &FileSystem<'_>,
        dir: &str,
        declared_columns: &[OutputColumn],
        pk_field_id: Option<i64>,
        split: &SegmentSplit,
        projected: &[usize],
        filtering: bool,
    ) -> Result<Self> {
        // Open every insert-log file once and discover which fields it actually
        // serves. The meta's fieldID cannot be trusted for this: Milvus 2.6
        // column-group logs store the group id (or nothing) there, while the
        // authoritative mapping lives in the parquet field-id annotations.
        let mut resolved: Vec<ResolvedFile> = Vec::new();
        for file in &split.files {
            let (path, file_handle) = open_first_candidate(fs, dir, &file.candidates)?;
            let view = FileView::from_file(file_handle)?;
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
            resolved.push(ResolvedFile {
                view,
                fields,
                leaf_by_field,
                path,
            });
        }

        let mut columns: Vec<ColumnCursor> = Vec::new();
        let mut filter: Option<(usize, usize)> = None;

        for (bind_index, column) in declared_columns.iter().enumerate() {
            let needed = projected.contains(&bind_index);
            if !needed {
                columns.push(ColumnCursor::AllNull);
                continue;
            }
            columns.push(build_column_cursor(&resolved, column)?);
        }
        if filtering {
            let pk_field_id = pk_field_id.ok_or_else(|| {
                Error::api_error("delete filtering without a primary key field")
            })?;
            let mut pk_column = OutputColumn {
                name: format!("pk:{pk_field_id}"),
                source: ColumnSource::Field(
                    declared_columns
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
                                split.segment_id
                            ))
                        })?,
                ),
                target: TargetKind::BigInt,
            };
            // The pk target must match the field's actual type (Int64 or VarChar).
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
                    split.segment_id
                )));
            }
            let ts_cursor = build_column_cursor(&resolved, &ts_column)?;
            if matches!(ts_cursor, ColumnCursor::AllNull) {
                return Err(Error::invalid_input(format!(
                    "segment {}: has delete logs to apply but no timestamp log (field 1)",
                    split.segment_id
                )));
            }
            filter = Some((columns.len(), columns.len() + 1));
            columns.push(pk_cursor);
            columns.push(ts_cursor);
        }

        Ok(TaskCursor {
            segment_id: split.segment_id,
            columns,
            filter,
        })
    }

    /// Pull up to `max_rows` surviving rows in lockstep across every projected
    /// column, returning `(row_count, cells_per_projected_column)`.
    pub(super) fn next_chunk(
        &mut self,
        projection: &[usize],
        tombstones: Option<&Tombstones>,
        max_rows: usize,
    ) -> Result<(usize, Vec<Vec<Option<Cell>>>)> {
        let mut col_cells: Vec<Vec<Option<Cell>>> = vec![Vec::new(); projection.len()];
        let mut rows = 0usize;
        loop {
            if rows == max_rows {
                break;
            }
            let mut any_row = false;
            for column in &mut self.columns {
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
            for column in &mut self.columns {
                if let ColumnCursor::Field(field) = column
                    && !field.has_row()
                {
                    return Err(Error::invalid_input(format!(
                        "segment {}: row count mismatch between field logs ({} ran out \
                         while other fields still have rows)",
                        self.segment_id, field.field_name
                    )));
                }
            }

            // Delete filtering.
            if let Some((pk_index, ts_index)) = self.filter {
                let Some(tombstones) = tombstones else {
                    return Err(Error::api_error("filter active without tombstones"));
                };
                let (pk_cell, ts_cell) = match (
                    self.columns[pk_index].peek(),
                    self.columns[ts_index].peek(),
                ) {
                    (Some(pk), Some(ts)) => (pk, ts),
                    _ => {
                        return Err(Error::invalid_input(format!(
                            "segment {}: pk/timestamp logs ended before data rows",
                            self.segment_id
                        )))
                    }
                };
                if tombstone_kills(tombstones, pk_cell, ts_cell) {
                    for column in &mut self.columns {
                        column.advance();
                    }
                    continue;
                }
            }

            // Collect surviving row cells per projected column so nested LIST/STRUCT
            // vectors can size their children once and write through a single writer.
            for (out_index, bind_index) in projection.iter().enumerate() {
                col_cells[out_index].push(self.columns[*bind_index].peek().cloned());
            }
            for column in &mut self.columns {
                column.advance();
            }
            rows += 1;
        }
        Ok((rows, col_cells))
    }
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
    /// Leaf column fixed by key-value attribution; `None` lets `process_view`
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
                let Some((view, leaf, chunk)) = self.chunks.pop_front() else {
                    break;
                };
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
    fn process_view(
        &mut self,
        view: FileView,
        forced_leaf: Option<usize>,
        _path: &str,
    ) -> Result<bool> {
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

fn field_error(field_name: &str, error: duckdb_neo::Error) -> Error {
    Error::invalid_input(format!("segment field {field_name}: {error}"))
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
