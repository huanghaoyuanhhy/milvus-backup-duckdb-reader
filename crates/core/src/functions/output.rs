//! Shared DuckDB table-function argument and `DataChunk` vector helpers.

use duckdb_neo::{
    Error, Result, bind_arguments::BindArguments, data_chunk::DataChunk, types::List,
    vector::Unknown,
};

// --- bind argument & path helpers -------------------------------------------

/// Path of a backup directory inside a backup root, rejecting names that
/// could escape the root (`..`, path separators).
pub(crate) fn backup_dir(root: &str, backup_name: &str) -> Result<String> {
    if backup_name.is_empty()
        || backup_name == "."
        || backup_name == ".."
        || backup_name.contains('/')
        || backup_name.contains('\\')
    {
        return Err(Error::invalid_parameter(format!(
            "invalid backup name: {backup_name:?}"
        )));
    }
    Ok(format!("{root}/{backup_name}"))
}

pub(crate) fn normalize_root(root: String) -> String {
    let trimmed = root.trim_end_matches('/');
    if trimmed.is_empty() {
        "/".to_string()
    } else {
        trimmed.to_string()
    }
}

pub(crate) fn constant_string(
    arguments: &BindArguments<'_>,
    index: usize,
    name: &str,
) -> Result<String> {
    if index >= arguments.len()? {
        return Err(Error::invalid_parameter(format!("{name} is required")));
    }
    let argument = arguments.arg(index)?;
    let value = argument.value()?.ok_or_else(|| {
        Error::invalid_input(format!(
            "{name} must be a constant string, e.g. milvus_backups('/mnt/backups')"
        ))
    })?;
    value
        .get::<String>()?
        .ok_or_else(|| Error::invalid_input(format!("{name} must not be NULL")))
}

/// Named boolean option; absent argument falls back to `default`, explicit NULL errors.
pub(crate) fn optional_bool(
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
    value
        .get::<bool>()?
        .ok_or_else(|| Error::invalid_input(format!("{name} must not be NULL")))
}

// --- DataChunk vector helpers -----------------------------------------------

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
