//! DuckDB logical-type construction and `DataChunk` vector writers for
//! `milvus_backup_scan`.

use duckdb_neo::{
    AsDuckDB, DuckDBType, Error, Parameters, Result, ToValue,
    connection::{Context, FFILink},
    data_chunk::DataChunk,
    logical_type::LogicalType,
    types::{BlobValue, List},
    value::Value,
    vector::{RowWriter, Unknown},
};

use crate::schema::TargetKind;

use super::decode::Cell;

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
pub(super) fn write_column_cells(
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
                            Error::invalid_input(format!(
                                "VARCHAR column holds invalid UTF-8: {error}"
                            ))
                        })?;
                        writer.set(row, text)?;
                    }
                    Some(_) => {
                        return Err(Error::api_error(
                            "scan output: non-string cell in VARCHAR column",
                        ))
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
                        return Err(Error::api_error(
                            "scan output: non-blob cell in vector column",
                        ))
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
                        return Err(Error::api_error(
                            "scan output: non-sparse cell in sparse column",
                        ))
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
