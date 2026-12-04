//! Shared DuckDB `DataChunk` vector writing helpers used across table functions.

use duckdb_neo::{Result, data_chunk::DataChunk, types::List, vector::Unknown};

/// Write a single-row `VARCHAR[]` column value (or NULL) at column `index`.
pub(crate) fn write_string_list(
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

/// Resize one projected output vector.
pub(crate) fn set_column_size(
    output: &mut DataChunk<'_>,
    out_index: usize,
    size: usize,
) -> Result<()> {
    let mut vector = output.get_vector_at_mut::<Unknown>(out_index)?;
    vector.set_size(size)
}
