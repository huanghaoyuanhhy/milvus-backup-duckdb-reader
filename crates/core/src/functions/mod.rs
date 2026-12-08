//! DuckDB SQL function entry points (L3).
//!
//! Each SQL function lives in its own module and registers itself through
//! [`register`], which is the sole entry point called by `crates/native` and
//! `crates/wasm`.

mod backups;
mod collections;
mod output;
mod scan;
mod version;

use duckdb_neo::{Result, extension::Extension};

pub(crate) fn register(extension: &Extension) -> Result<()> {
    backups::register(extension)?;
    collections::register(extension)?;
    scan::register(extension)?;
    version::register(extension)?;

    Ok(())
}
