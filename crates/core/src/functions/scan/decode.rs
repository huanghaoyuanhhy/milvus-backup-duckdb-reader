//! Columnar batch representations decoded from Parquet pages/chunks without
//! per-row boxing:
//!
//! * [`FlatBatch`] wraps one decoded Parquet `Page` (streamed page-by-page for
//!   non-repeated columns), handling nullable definition levels and inline
//!   `milvus-storage` `TEXT` LOB prefix stripping.
//! * [`SparseBatch`] unpacks one Parquet `Page` of Milvus `SparseFloatVector`
//!   `(u32, f32)` pairs into flat index/value buffers without per-row `Vec`s.
//! * [`ListBatch`] wraps one row-group [`ColumnData`] for 3-level Dremel `LIST`
//!   columns, recording row boundaries and element indices.

use std::ops::Range;

use duckdb_neo::{Error, Result};

use crate::format::parquet::{ColumnData, Page, SchemaLeaf, Values};

/// Columnar batch buffered inside a [`super::cursor::FieldCursor`].
pub(super) enum ColumnBatch {
    Flat(FlatBatch),
    Sparse(SparseBatch),
    List(ListBatch),
}

impl ColumnBatch {
    #[inline]
    pub(super) fn remaining(&self) -> usize {
        match self {
            ColumnBatch::Flat(flat) => flat.remaining(),
            ColumnBatch::Sparse(sparse) => sparse.remaining(),
            ColumnBatch::List(list) => list.remaining(),
        }
    }

    #[inline]
    pub(super) fn advance(&mut self, n: usize) {
        match self {
            ColumnBatch::Flat(flat) => flat.advance(n),
            ColumnBatch::Sparse(sparse) => sparse.advance(n),
            ColumnBatch::List(list) => list.advance(n),
        }
    }
}

/// Decode a page's definition levels into `(logical_rows, optional_row_to_val_map)`.
/// Returns `None` for the map when every row in the page is non-null (1:1).
fn decode_def_map(
    def_levels: Option<Vec<u16>>,
    max_def: u16,
    values_len: usize,
) -> Result<(usize, Option<Vec<Option<usize>>>)> {
    let rows = def_levels.as_ref().map_or(values_len, Vec::len);
    let row_to_val = match def_levels {
        Some(defs) if defs.iter().any(|&level| level != max_def) => {
            let mut map = Vec::with_capacity(rows);
            let mut val_index = 0usize;
            for level in defs {
                if level == max_def {
                    map.push(Some(val_index));
                    val_index += 1;
                } else {
                    map.push(None);
                }
            }
            if val_index > values_len {
                return Err(Error::invalid_input(format!(
                    "parquet page claims {val_index} non-null values but decoded only {values_len}"
                )));
            }
            Some(map)
        }
        _ => {
            if rows > values_len {
                return Err(Error::invalid_input(format!(
                    "parquet page claims {rows} values but decoded only {values_len}"
                )));
            }
            None
        }
    };
    Ok((rows, row_to_val))
}

/// One decoded Parquet data page of a flat (non-repeated) column.
pub(super) struct FlatBatch {
    pub(super) values: Values,
    /// `None` when every row in the page is non-null (row `r` maps 1:1 to
    /// `values[r]`). `Some(map)` when at least one row is NULL.
    row_to_val: Option<Vec<Option<usize>>>,
    /// Whether values carry `milvus-storage`'s 1-byte `TEXT` LOB flag prefix.
    text_lob: bool,
    rows: usize,
    pub(super) pos: usize,
}

impl FlatBatch {
    pub(super) fn from_page(page: Page, max_def: u16, text_lob: bool) -> Result<Self> {
        let (rows, row_to_val) = decode_def_map(page.def_levels, max_def, page.values.len())?;
        Ok(FlatBatch {
            values: page.values,
            row_to_val,
            text_lob,
            rows,
            pos: 0,
        })
    }

    #[inline]
    pub(super) fn has_nulls(&self) -> bool {
        self.row_to_val.is_some()
    }

    #[inline]
    pub(super) fn remaining(&self) -> usize {
        self.rows - self.pos
    }

    #[inline]
    pub(super) fn value_index(&self, row: usize) -> Option<usize> {
        match &self.row_to_val {
            None => Some(row),
            Some(map) => map[row],
        }
    }

    #[inline]
    pub(super) fn bytes_at(&self, val_idx: usize, field_name: &str) -> Result<&[u8]> {
        bytes_slice(&self.values, val_idx, field_name)
    }

    #[inline]
    pub(super) fn str_at(&self, val_idx: usize, field_name: &str) -> Result<&str> {
        decode_utf8_value(&self.values, val_idx, self.text_lob, field_name, "VARCHAR column")
    }

    #[inline]
    pub(super) fn advance(&mut self, n: usize) {
        self.pos += n;
    }
}

/// One decoded Parquet page of a Milvus `SparseFloatVector` column, unpacked
/// once into flat `(indices, values)` arrays without per-row allocations.
pub(super) struct SparseBatch {
    /// Per logical row: `None` = NULL sparse vector, `Some(start..end)` = slice
    /// into `indices` and `values`.
    pub(super) rows: Vec<Option<Range<usize>>>,
    pub(super) indices: Vec<u32>,
    pub(super) values: Vec<f32>,
    pub(super) pos: usize,
}

impl SparseBatch {
    pub(super) fn from_page(page: Page, max_def: u16, field_name: &str) -> Result<Self> {
        let (num_rows, row_to_val) = decode_def_map(page.def_levels, max_def, page.values.len())?;
        let Values::Bytes { data, offsets } = &page.values else {
            return Err(Error::invalid_input(format!(
                "field {field_name}: expected a byte-array page for sparse vector, found {:?}",
                page.values
            )));
        };
        if data.len() % 8 != 0 {
            return Err(Error::invalid_input(format!(
                "field {field_name}: sparse vector page data is {} bytes, not a multiple of 8",
                data.len()
            )));
        }
        let total_nnz = data.len() / 8;
        let mut indices = Vec::with_capacity(total_nnz);
        let mut values = Vec::with_capacity(total_nnz);
        let mut rows = Vec::with_capacity(num_rows);

        for row in 0..num_rows {
            let val_idx = match &row_to_val {
                None => Some(row),
                Some(map) => map[row],
            };
            let Some(val_idx) = val_idx else {
                rows.push(None);
                continue;
            };
            let start_byte = *offsets
                .get(val_idx)
                .ok_or_else(|| Error::invalid_input(format!("field {field_name}: page row out of range")))?;
            let end_byte = *offsets
                .get(val_idx + 1)
                .ok_or_else(|| Error::invalid_input(format!("field {field_name}: page row out of range")))?;
            let raw = &data[start_byte..end_byte];
            if raw.len() % 8 != 0 {
                return Err(Error::invalid_input(format!(
                    "field {field_name}: sparse vector blob is {} bytes, not a multiple of 8",
                    raw.len()
                )));
            }
            let elem_start = indices.len();
            for &[i0, i1, i2, i3, v0, v1, v2, v3] in raw.as_chunks::<8>().0 {
                indices.push(u32::from_le_bytes([i0, i1, i2, i3]));
                values.push(f32::from_le_bytes([v0, v1, v2, v3]));
            }
            rows.push(Some(elem_start..indices.len()));
        }

        Ok(SparseBatch {
            rows,
            indices,
            values,
            pos: 0,
        })
    }

    #[inline]
    pub(super) fn has_nulls(&self) -> bool {
        self.rows[self.pos..].iter().any(Option::is_none)
    }

    #[inline]
    pub(super) fn remaining(&self) -> usize {
        self.rows.len() - self.pos
    }

    #[inline]
    pub(super) fn advance(&mut self, n: usize) {
        self.pos += n;
    }
}

/// Columnar 3-level Dremel `LIST` batch assembled from one column chunk.
/// Keeps the underlying Parquet `Values` buffer untouched (no per-element byte
/// copying) and records row boundaries into `elements`.
pub(super) struct ListBatch {
    pub(super) values: Values,
    /// Per logical row: `None` = NULL list, `Some(start..end)` = slice of `elements`.
    pub(super) rows: Vec<Option<Range<usize>>>,
    /// Per element: `None` = NULL element, `Some(val_idx)` = index into `values`.
    pub(super) elements: Vec<Option<usize>>,
    text_lob: bool,
    pub(super) pos: usize,
}

impl ListBatch {
    /// Assemble LIST row boundaries from definition + repetition levels (native
    /// Array fields), following the standard Parquet 3-level LIST mapping.
    /// Known limitation: with an OPTIONAL list group AND optional element, a
    /// list whose first element is NULL is indistinguishable from an empty list
    /// at the same definition level; this reader reports the empty list.
    pub(super) fn from_column_data(
        data: ColumnData,
        leaf: &SchemaLeaf,
        field_name: &str,
        text_lob: bool,
    ) -> Result<Self> {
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

        let total_levels = data.rows();
        if total_levels == 0 {
            return Ok(ListBatch {
                values: data.values,
                rows: Vec::new(),
                elements: Vec::new(),
                text_lob,
                pos: 0,
            });
        }

        // Definition levels accumulate one bit per OPTIONAL node: the LIST
        // group (when optional), the repeated `list` wrapper, and the element
        // (when optional). Empty lists therefore sit at max_def - 2 when the
        // element is optional and at max_def - 1 when it is required.
        let element_optional = data.max_def - 1 - u16::from(leaf.list_group_optional) == 1;

        let mut rows: Vec<Option<Range<usize>>> = Vec::new();
        let mut elements: Vec<Option<usize>> = Vec::with_capacity(total_levels);
        let mut row_start = 0usize;
        let mut current_null = false;
        let mut leading_null = false;
        let mut value_index = 0usize;

        for row in 0..total_levels {
            if rep_levels[row] == 0 && row > 0 {
                if current_null {
                    rows.push(None);
                } else {
                    rows.push(Some(row_start..elements.len()));
                }
                row_start = elements.len();
                current_null = false;
                leading_null = false;
            }
            if leading_null && rep_levels[row] > 0 {
                // The rep==0 entry was a null FIRST element, not an empty list.
                elements.push(None);
                leading_null = false;
            }
            let level = def_levels[row];
            if level == data.max_def {
                elements.push(Some(value_index));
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
                    elements.push(None);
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
        if current_null {
            rows.push(None);
        } else {
            rows.push(Some(row_start..elements.len()));
        }

        Ok(ListBatch {
            values: data.values,
            rows,
            elements,
            text_lob,
            pos: 0,
        })
    }

    #[inline]
    pub(super) fn bytes_at(&self, val_idx: usize, field_name: &str) -> Result<&[u8]> {
        bytes_slice(&self.values, val_idx, field_name)
    }

    #[inline]
    pub(super) fn str_at(&self, val_idx: usize, field_name: &str) -> Result<&str> {
        decode_utf8_value(
            &self.values,
            val_idx,
            self.text_lob,
            field_name,
            "VARCHAR list element",
        )
    }

    #[inline]
    pub(super) fn remaining(&self) -> usize {
        self.rows.len() - self.pos
    }

    #[inline]
    pub(super) fn advance(&mut self, n: usize) {
        self.pos += n;
    }
}

/// Borrow one byte-array element from [`Values::Bytes`] without copying.
#[inline]
pub(super) fn bytes_slice<'a>(
    values: &'a Values,
    index: usize,
    field_name: &str,
) -> Result<&'a [u8]> {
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
    Ok(&data[start..end])
}

#[inline]
fn decode_utf8_value<'a>(
    values: &'a Values,
    val_idx: usize,
    text_lob: bool,
    field_name: &str,
    context: &str,
) -> Result<&'a str> {
    let raw = bytes_slice(values, val_idx, field_name)?;
    let payload = if text_lob {
        decode_text_lob_slice(raw, field_name)?
    } else {
        raw
    };
    std::str::from_utf8(payload)
        .map_err(|error| Error::invalid_input(format!("{context} holds invalid UTF-8: {error}")))
}

/// `milvus-storage` LOB encoding for `TEXT` fields (`lob_reference.h`): every
/// value is flagged — `0x00` + inline payload, or `0x01` + a 24-byte reference
/// into partition-level Vortex files. Values without a flag prefix come from
/// writers that never enabled LOB for the column and pass through as-is.
#[inline]
fn decode_text_lob_slice<'a>(bytes: &'a [u8], field_name: &str) -> Result<&'a [u8]> {
    match bytes.first() {
        Some(0x00) => Ok(&bytes[1..]),
        Some(0x01) if bytes.len() == 24 => Err(Error::invalid_input(format!(
            "field {field_name}: row is a LOB reference into a Vortex file, which this \
             build cannot read yet (large TEXT values only)"
        ))),
        _ => Ok(bytes),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::parquet::PhysicalType;

    fn dummy_leaf(list_group_optional: bool, max_def: u16) -> SchemaLeaf {
        SchemaLeaf {
            path: vec!["arr".into(), "list".into(), "element".into()],
            physical: PhysicalType::Int32,
            logical: Default::default(),
            max_def,
            max_rep: 1,
            field_id: Some(102),
            list_group_optional,
        }
    }

    #[test]
    fn flat_batch_fast_path_and_nullable_mapping() {
        // Dense non-null page: no row_to_val map allocated.
        let dense = FlatBatch::from_page(
            Page {
                num_values: 3,
                values: Values::Int64(vec![10, 20, 30]),
                def_levels: Some(vec![1, 1, 1]),
                rep_levels: None,
            },
            1,
            false,
        )
        .unwrap();
        assert!(!dense.has_nulls());
        assert_eq!(dense.remaining(), 3);
        assert_eq!(dense.value_index(0), Some(0));
        assert_eq!(dense.value_index(2), Some(2));

        // Nullable page: row indices map cleanly around NULL slots.
        let mut nullable = FlatBatch::from_page(
            Page {
                num_values: 4,
                values: Values::Int64(vec![100, 300]),
                def_levels: Some(vec![1, 0, 1, 0]),
                rep_levels: None,
            },
            1,
            false,
        )
        .unwrap();
        assert!(nullable.has_nulls());
        assert_eq!(nullable.value_index(0), Some(0));
        assert_eq!(nullable.value_index(1), None);
        assert_eq!(nullable.value_index(2), Some(1));
        assert_eq!(nullable.value_index(3), None);
        nullable.advance(2);
        assert_eq!(nullable.remaining(), 2);
    }

    #[test]
    fn list_batch_assembles_optional_and_required_dremel_lists() {
        // Optional list + optional element: [1, 2], NULL, [], [3]
        let data = ColumnData {
            values: Values::Int32(vec![1, 2, 3]),
            def_levels: Some(vec![3, 3, 0, 1, 3]),
            rep_levels: Some(vec![0, 1, 0, 0, 0]),
            max_def: 3,
        };
        let batch =
            ListBatch::from_column_data(data, &dummy_leaf(true, 3), "arr", false).unwrap();
        assert_eq!(batch.rows, vec![Some(0..2), None, Some(2..2), Some(2..3)]);
        assert_eq!(batch.elements, vec![Some(0), Some(1), Some(2)]);

        // Required list + optional element: [NULL, 7], []
        let req_data = ColumnData {
            values: Values::Int32(vec![7]),
            def_levels: Some(vec![1, 2, 1]),
            rep_levels: Some(vec![0, 1, 0]),
            max_def: 2,
        };
        let req_batch =
            ListBatch::from_column_data(req_data, &dummy_leaf(false, 2), "arr", false).unwrap();
        assert_eq!(req_batch.rows, vec![Some(0..2), Some(2..2)]);
        assert_eq!(req_batch.elements, vec![None, Some(0)]);
    }

    #[test]
    fn sparse_batch_unpacks_pairs_and_nulls() {
        let mut raw = Vec::new();
        raw.extend_from_slice(&2u32.to_le_bytes());
        raw.extend_from_slice(&1.5f32.to_le_bytes());
        raw.extend_from_slice(&9u32.to_le_bytes());
        raw.extend_from_slice(&0.25f32.to_le_bytes());
        let page = Page {
            num_values: 3,
            values: Values::Bytes {
                data: raw,
                offsets: vec![0, 16, 16],
            },
            def_levels: Some(vec![1, 0, 1]),
            rep_levels: None,
        };
        let batch = SparseBatch::from_page(page, 1, "sp").unwrap();
        assert_eq!(batch.rows, vec![Some(0..2), None, Some(2..2)]);
        assert_eq!(batch.indices, vec![2, 9]);
        assert_eq!(batch.values, vec![1.5, 0.25]);
    }

    #[test]
    fn text_lob_strips_inline_and_rejects_vortex_ref() {
        assert_eq!(decode_text_lob_slice(b"\x00hello", "txt").unwrap(), b"hello");
        assert_eq!(decode_text_lob_slice(b"plain", "txt").unwrap(), b"plain");
        let mut vortex_ref = vec![0x01];
        vortex_ref.resize(24, 0xaa);
        assert!(decode_text_lob_slice(&vortex_ref, "txt").is_err());
    }
}
