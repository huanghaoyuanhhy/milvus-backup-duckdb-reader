//! DuckDB logical-type construction and direct columnar `DataChunk` vector
//! writers for `milvus_backup_scan`.
//!
//! Format-specific decoding (Dremel LIST assembly, `TEXT` LOB prefix stripping,
//! and `SparseFloatVector` binary unpacking) happens upstream in [`super::decode`];
//! this module strictly copies typed batches into DuckDB vectors.

use duckdb_neo::{
    AsDuckDB, DuckDBType, Error, Parameters, Result, ToValue,
    connection::{Context, FFILink},
    data_chunk::DataChunk,
    logical_type::LogicalType,
    types::{BlobValue, List, ListIndex},
    value::Value,
    vector::{RowWriter, Unknown},
};

use crate::backup::schema::TargetKind;
use crate::format::parquet::Values;

use super::decode::{ColumnBatch, FlatBatch, ListBatch, SparseBatch};

/// Which rows to project out of a batch, relative to the batch's current `pos`.
#[derive(Clone, Copy)]
pub(super) enum RowSelection<'a> {
    /// Contiguous `0..len` rows starting at `batch.pos`.
    Range(usize),
    /// Relative offsets within `0..step` starting at `batch.pos`.
    Offsets(&'a [usize]),
}

impl RowSelection<'_> {
    #[inline]
    pub(super) fn len(&self) -> usize {
        match self {
            RowSelection::Range(len) => *len,
            RowSelection::Offsets(offsets) => offsets.len(),
        }
    }

    #[inline]
    fn src_row(&self, base: usize, out_row: usize) -> usize {
        match self {
            RowSelection::Range(_) => base + out_row,
            RowSelection::Offsets(offsets) => base + offsets[out_row],
        }
    }
}

/// DuckDB STRUCT schema of the sparse-vector output column.
#[derive(AsDuckDB)]
#[duckdb(writer)]
struct SparseRow {
    indices: List<u32>,
    values: List<f32>,
}

pub(super) fn logical_type_for(link: &Context, target: &TargetKind) -> Result<LogicalType> {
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

/// Fill an output column with `rows` SQL NULLs (for schema-evolved `AllNull`
/// fields absent from the current segment).
pub(super) fn write_all_null(
    output: &mut DataChunk<'_>,
    out_index: usize,
    target: &TargetKind,
    rows: usize,
) -> Result<()> {
    macro_rules! null_scalar {
        ($ty:ty) => {{
            let mut vector = output.get_vector_at_mut::<$ty>(out_index)?;
            vector.set_size(rows)?;
            let mut writer = vector.writer()?;
            for row in 0..rows {
                writer.set_null(row)?;
            }
        }};
    }

    macro_rules! null_list {
        ($ty:ty) => {{
            let mut vector = output.get_vector_at_mut::<List<$ty>>(out_index)?;
            vector.set_size(rows)?;
            vector.set_child_size(0)?;
            let mut writer = vector.list_writer()?;
            for row in 0..rows {
                writer.set_null(row)?;
            }
        }};
    }

    match target {
        TargetKind::Boolean => null_scalar!(bool),
        TargetKind::TinyInt => null_scalar!(i8),
        TargetKind::SmallInt => null_scalar!(i16),
        TargetKind::Int => null_scalar!(i32),
        TargetKind::BigInt => null_scalar!(i64),
        TargetKind::Float => null_scalar!(f32),
        TargetKind::Double => null_scalar!(f64),
        TargetKind::VarChar => null_scalar!(String),
        TargetKind::Blob => null_scalar!(BlobValue),
        TargetKind::FloatArray(_) => {
            let mut vector = output.get_vector_at_mut::<Unknown>(out_index)?;
            vector.set_size(rows)?;
            for row in 0..rows {
                vector.set_null_slow(row)?;
            }
        }
        TargetKind::SparseStruct => {
            let mut vector = output.get_vector_at_mut::<SparseRow>(out_index)?;
            vector.set_size(rows)?;
            {
                let mut children = vector
                    .children_mut()
                    .ok_or_else(|| Error::api_error("STRUCT vector missing children"))?;
                children.get_vector_at_mut::<List<u32>>(0)?.set_child_size(0)?;
                children.get_vector_at_mut::<List<f32>>(1)?.set_child_size(0)?;
            }
            let mut writer = vector.row_writer()?;
            for row in 0..rows {
                writer.set_null(row)?;
            }
        }
        TargetKind::List(element) => match element.as_ref() {
            TargetKind::Boolean => null_list!(bool),
            TargetKind::TinyInt => null_list!(i8),
            TargetKind::SmallInt => null_list!(i16),
            TargetKind::Int => null_list!(i32),
            TargetKind::BigInt => null_list!(i64),
            TargetKind::Float => null_list!(f32),
            TargetKind::Double => null_list!(f64),
            TargetKind::VarChar => null_list!(String),
            TargetKind::Blob => null_list!(BlobValue),
            other => {
                return Err(Error::invalid_input(format!(
                    "nested {other:?} list elements are not supported yet"
                )))
            }
        },
    }
    Ok(())
}

/// Write one projected column's selected rows directly from its [`ColumnBatch`]
/// into DuckDB's `DataChunk`.
pub(super) fn write_column_batch(
    output: &mut DataChunk<'_>,
    out_index: usize,
    target: &TargetKind,
    field_name: &str,
    batch: &ColumnBatch,
    selection: RowSelection<'_>,
) -> Result<()> {
    match (target, batch) {
        (TargetKind::List(element), ColumnBatch::List(list)) => {
            write_list_batch(output, out_index, element, field_name, list, selection)
        }
        (TargetKind::SparseStruct, ColumnBatch::Sparse(sparse)) => {
            write_sparse_batch(output, out_index, sparse, selection)
        }
        (_, ColumnBatch::Flat(flat)) if !matches!(target, TargetKind::List(_) | TargetKind::SparseStruct) => {
            write_flat_batch(output, out_index, target, field_name, flat, selection)
        }
        _ => Err(Error::invalid_input(format!(
            "field {field_name}: column batch variant does not match target {target:?}"
        ))),
    }
}

fn page_mismatch(field_name: &str, values: &Values, expected: &str) -> Error {
    Error::invalid_input(format!(
        "field {field_name}: parquet page holds {values:?}, incompatible with {expected}"
    ))
}

fn write_flat_batch(
    output: &mut DataChunk<'_>,
    out_index: usize,
    target: &TargetKind,
    field_name: &str,
    flat: &FlatBatch,
    selection: RowSelection<'_>,
) -> Result<()> {
    let rows = selection.len();
    let base = flat.pos;

    macro_rules! write_plain_native {
        ($ty:ty, $variant:path, $label:expr) => {{
            let $variant(src) = &flat.values else {
                return Err(page_mismatch(field_name, &flat.values, $label));
            };
            let mut vector = output.get_vector_at_mut::<$ty>(out_index)?;
            vector.set_size(rows)?;
            let mut writer = vector.writer()?;
            if !flat.has_nulls() && matches!(selection, RowSelection::Range(_)) {
                writer.write_slice(0, &src[base..base + rows])?;
            } else {
                for out_row in 0..rows {
                    let src_row = selection.src_row(base, out_row);
                    match flat.value_index(src_row) {
                        None => writer.set_null(out_row)?,
                        Some(val_idx) => {
                            let value = src
                                .get(val_idx)
                                .ok_or_else(|| page_mismatch(field_name, &flat.values, $label))?;
                            writer.set(out_row, value)?;
                        }
                    }
                }
            }
        }};
    }

    macro_rules! write_narrow_int {
        ($ty:ty, $label:expr) => {{
            let Values::Int32(src) = &flat.values else {
                return Err(page_mismatch(field_name, &flat.values, "INT"));
            };
            let mut vector = output.get_vector_at_mut::<$ty>(out_index)?;
            vector.set_size(rows)?;
            let mut writer = vector.writer()?;
            for out_row in 0..rows {
                let src_row = selection.src_row(base, out_row);
                match flat.value_index(src_row) {
                    None => writer.set_null(out_row)?,
                    Some(val_idx) => {
                        let raw = *src
                            .get(val_idx)
                            .ok_or_else(|| page_mismatch(field_name, &flat.values, "INT"))?;
                        let narrowed = <$ty>::try_from(raw).map_err(|_| {
                            Error::invalid_input(format!(
                                "field {field_name}: value {raw} does not fit {}",
                                $label
                            ))
                        })?;
                        writer.set(out_row, &narrowed)?;
                    }
                }
            }
        }};
    }

    match target {
        TargetKind::Boolean => {
            let Values::Bool(src) = &flat.values else {
                return Err(page_mismatch(field_name, &flat.values, "BOOLEAN"));
            };
            let mut vector = output.get_vector_at_mut::<bool>(out_index)?;
            vector.set_size(rows)?;
            let mut writer = vector.writer()?;
            for out_row in 0..rows {
                let src_row = selection.src_row(base, out_row);
                match flat.value_index(src_row) {
                    None => writer.set_null(out_row)?,
                    Some(val_idx) => {
                        let value = src
                            .get(val_idx)
                            .ok_or_else(|| page_mismatch(field_name, &flat.values, "BOOLEAN"))?;
                        writer.set(out_row, value)?;
                    }
                }
            }
        }
        TargetKind::TinyInt => write_narrow_int!(i8, "INT8"),
        TargetKind::SmallInt => write_narrow_int!(i16, "INT16"),
        TargetKind::Int => write_plain_native!(i32, Values::Int32, "INT"),
        TargetKind::BigInt => write_plain_native!(i64, Values::Int64, "BIGINT"),
        TargetKind::Float => write_plain_native!(f32, Values::Float, "FLOAT"),
        TargetKind::Double => write_plain_native!(f64, Values::Double, "DOUBLE"),
        TargetKind::VarChar => {
            let mut vector = output.get_vector_at_mut::<String>(out_index)?;
            vector.set_size(rows)?;
            let mut writer = vector.writer()?;
            for out_row in 0..rows {
                let src_row = selection.src_row(base, out_row);
                match flat.value_index(src_row) {
                    None => writer.set_null(out_row)?,
                    Some(val_idx) => {
                        writer.set(out_row, flat.str_at(val_idx, field_name)?)?;
                    }
                }
            }
        }
        TargetKind::Blob => {
            let mut vector = output.get_vector_at_mut::<BlobValue>(out_index)?;
            vector.set_size(rows)?;
            let mut writer = vector.writer()?;
            for out_row in 0..rows {
                let src_row = selection.src_row(base, out_row);
                match flat.value_index(src_row) {
                    None => writer.set_null(out_row)?,
                    Some(val_idx) => {
                        writer.set(out_row, flat.bytes_at(val_idx, field_name)?)?;
                    }
                }
            }
        }
        TargetKind::FloatArray(dim) => {
            let dim = *dim;
            let expected_bytes = dim * 4;
            let mut vector = output.get_vector_at_mut::<Unknown>(out_index)?;
            vector.set_size(rows)?;
            let mut scratch = vec![0f32; dim];
            {
                let mut children = vector
                    .children_mut()
                    .ok_or_else(|| Error::api_error("ARRAY vector missing element child"))?;
                let mut child = children.get_vector_at_mut::<f32>(0)?;
                let mut child_writer = child.writer()?;
                for out_row in 0..rows {
                    let src_row = selection.src_row(base, out_row);
                    if let Some(val_idx) = flat.value_index(src_row) {
                        let raw = flat.bytes_at(val_idx, field_name)?;
                        if raw.len() != expected_bytes {
                            return Err(Error::invalid_input(format!(
                                "field {field_name}: vector row is {} bytes, expected \
                                 {expected_bytes} (dim {dim} x float32)",
                                raw.len()
                            )));
                        }
                        for (dst, &chunk) in scratch.iter_mut().zip(raw.as_chunks::<4>().0) {
                            *dst = f32::from_le_bytes(chunk);
                        }
                        child_writer.write_slice(out_row * dim, &scratch)?;
                    }
                }
            }
            if flat.has_nulls() {
                for out_row in 0..rows {
                    let src_row = selection.src_row(base, out_row);
                    if flat.value_index(src_row).is_none() {
                        vector.set_null_slow(out_row)?;
                    }
                }
            }
        }
        TargetKind::SparseStruct | TargetKind::List(_) => {
            unreachable!("dispatched by write_column_batch")
        }
    }
    Ok(())
}

fn write_sparse_batch(
    output: &mut DataChunk<'_>,
    out_index: usize,
    sparse: &SparseBatch,
    selection: RowSelection<'_>,
) -> Result<()> {
    let rows = selection.len();
    let base = sparse.pos;
    let mut total_nnz = 0usize;
    for out_row in 0..rows {
        let src_row = selection.src_row(base, out_row);
        if let Some(range) = &sparse.rows[src_row] {
            total_nnz += range.len();
        }
    }

    let mut vector = output.get_vector_at_mut::<SparseRow>(out_index)?;
    vector.set_size(rows)?;
    {
        let mut children = vector
            .children_mut()
            .ok_or_else(|| Error::api_error("STRUCT vector missing children"))?;

        {
            let mut idx_vec = children.get_vector_at_mut::<List<u32>>(0)?;
            idx_vec.set_child_size(total_nnz)?;
            let mut idx_writer = idx_vec.list_writer()?;
            for out_row in 0..rows {
                let src_row = selection.src_row(base, out_row);
                match &sparse.rows[src_row] {
                    None => idx_writer.set_null(out_row)?,
                    Some(range) => {
                        let start = idx_writer.child_offset();
                        let len = range.len();
                        if len > 0 {
                            idx_writer
                                .elements()
                                .write_slice(start, &sparse.indices[range.clone()])?;
                        }
                        idx_writer.set_entry(out_row, ListIndex::new(start as u64, len as u64))?;
                    }
                }
            }
        }

        {
            let mut val_vec = children.get_vector_at_mut::<List<f32>>(1)?;
            val_vec.set_child_size(total_nnz)?;
            let mut val_writer = val_vec.list_writer()?;
            for out_row in 0..rows {
                let src_row = selection.src_row(base, out_row);
                match &sparse.rows[src_row] {
                    None => val_writer.set_null(out_row)?,
                    Some(range) => {
                        let start = val_writer.child_offset();
                        let len = range.len();
                        if len > 0 {
                            val_writer
                                .elements()
                                .write_slice(start, &sparse.values[range.clone()])?;
                        }
                        val_writer.set_entry(out_row, ListIndex::new(start as u64, len as u64))?;
                    }
                }
            }
        }
    }

    if sparse.has_nulls() {
        for out_row in 0..rows {
            let src_row = selection.src_row(base, out_row);
            if sparse.rows[src_row].is_none() {
                vector.set_null_slow(out_row)?;
            }
        }
    }
    Ok(())
}

fn write_list_batch(
    output: &mut DataChunk<'_>,
    out_index: usize,
    element: &TargetKind,
    field_name: &str,
    list: &ListBatch,
    selection: RowSelection<'_>,
) -> Result<()> {
    let rows = selection.len();
    let base = list.pos;
    let mut total_elems = 0usize;
    for out_row in 0..rows {
        let src_row = selection.src_row(base, out_row);
        if let Some(range) = &list.rows[src_row] {
            total_elems += range.len();
        }
    }

    macro_rules! write_list_elements {
        ($ty:ty, $write_elem:expr) => {{
            let mut vector = output.get_vector_at_mut::<List<$ty>>(out_index)?;
            vector.set_size(rows)?;
            vector.set_child_size(total_elems)?;
            let mut writer = vector.list_writer()?;
            for out_row in 0..rows {
                let src_row = selection.src_row(base, out_row);
                match &list.rows[src_row] {
                    None => writer.set_null(out_row)?,
                    Some(range) => {
                        let start = writer.child_offset();
                        let len = range.len();
                        for (offset, &elem_val) in list.elements[range.clone()].iter().enumerate() {
                            match elem_val {
                                None => writer.elements().set_null(start + offset)?,
                                Some(val_idx) => ($write_elem)(writer.elements(), start + offset, val_idx)?,
                            }
                        }
                        writer.set_entry(out_row, ListIndex::new(start as u64, len as u64))?;
                    }
                }
            }
        }};
    }

    macro_rules! write_list_primitive {
        ($ty:ty, $variant:path, $label:expr) => {{
            let $variant(src) = &list.values else {
                return Err(page_mismatch(field_name, &list.values, $label));
            };
            write_list_elements!($ty, |elems: &mut duckdb_neo::vector::VectorWriter<'_, $ty>, idx: usize, val_idx: usize| -> Result<()> {
                let value = src
                    .get(val_idx)
                    .ok_or_else(|| page_mismatch(field_name, &list.values, $label))?;
                elems.set(idx, value)
            });
        }};
    }

    macro_rules! write_list_narrow_int {
        ($ty:ty, $label:expr) => {{
            let Values::Int32(src) = &list.values else {
                return Err(page_mismatch(field_name, &list.values, "INT"));
            };
            write_list_elements!($ty, |elems: &mut duckdb_neo::vector::VectorWriter<'_, $ty>, idx: usize, val_idx: usize| -> Result<()> {
                let raw = *src
                    .get(val_idx)
                    .ok_or_else(|| page_mismatch(field_name, &list.values, "INT"))?;
                let narrowed = <$ty>::try_from(raw).map_err(|_| {
                    Error::invalid_input(format!(
                        "field {field_name}: value {raw} does not fit {}",
                        $label
                    ))
                })?;
                elems.set(idx, &narrowed)
            });
        }};
    }

    match element {
        TargetKind::Boolean => write_list_primitive!(bool, Values::Bool, "BOOLEAN"),
        TargetKind::TinyInt => write_list_narrow_int!(i8, "INT8"),
        TargetKind::SmallInt => write_list_narrow_int!(i16, "INT16"),
        TargetKind::Int => write_list_primitive!(i32, Values::Int32, "INT"),
        TargetKind::BigInt => write_list_primitive!(i64, Values::Int64, "BIGINT"),
        TargetKind::Float => write_list_primitive!(f32, Values::Float, "FLOAT"),
        TargetKind::Double => write_list_primitive!(f64, Values::Double, "DOUBLE"),
        TargetKind::VarChar => {
            write_list_elements!(String, |elems: &mut duckdb_neo::vector::VectorWriter<'_, String>, idx: usize, val_idx: usize| -> Result<()> {
                elems.set(idx, list.str_at(val_idx, field_name)?)
            });
        }
        TargetKind::Blob => {
            write_list_elements!(BlobValue, |elems: &mut duckdb_neo::vector::VectorWriter<'_, BlobValue>, idx: usize, val_idx: usize| -> Result<()> {
                elems.set(idx, list.bytes_at(val_idx, field_name)?)
            });
        }
        other => {
            return Err(Error::invalid_input(format!(
                "nested {other:?} list elements are not supported yet"
            )))
        }
    }
    Ok(())
}
