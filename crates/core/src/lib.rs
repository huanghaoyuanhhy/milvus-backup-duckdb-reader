mod backup;
mod format;
mod functions;
mod io;

use duckdb_neo::{Result, extension::Extension};

pub fn register(extension: &Extension) -> Result<()> {
    functions::register(extension)
}
