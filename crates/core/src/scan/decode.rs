//! Logical decoding from Parquet `ColumnData` into row-level `Cell` values,
//! including 3-level Dremel `LIST` assembly, `TEXT` LOB prefix stripping, and
//! `SparseFloatVector` unpacking.

use std::collections::VecDeque;

use duckdb_neo::{Error, Result};

use crate::parquet::{self, ColumnData, Values};
use crate::schema::TargetKind;

/// One decoded row value, converted from the parquet page representation.
#[derive(Clone)]
pub(super) enum Cell {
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
pub(super) fn cells_from_data(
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
        .ok_or_else(|| Error::invalid_input(format!("field {field_name}: page row out of range")))?;
    let end = *offsets
        .get(index + 1)
        .ok_or_else(|| Error::invalid_input(format!("field {field_name}: page row out of range")))?;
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
