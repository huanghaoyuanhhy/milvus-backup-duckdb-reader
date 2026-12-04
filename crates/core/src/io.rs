//! Base I/O primitives shared across all format decoders and metadata readers.
//!
//! [`FileView`] provides a zero-copy `(offset, len)` byte window over a
//! [`BlockSource`] so Parquet and binlog envelope readers treat local files,
//! S3 range requests (via `httpfs`), embedded v1 payloads, and in-memory test
//! buffers uniformly.

use std::sync::Arc;

use duckdb_neo::{
    Error, Result,
    file::{File, FileBuilder, FileSystem},
};

/// Underlying byte source of a scan region. `Mem` backs the unit tests.
#[allow(dead_code)]
pub(crate) enum BlockSource {
    File(File),
    Mem(Arc<Vec<u8>>),
}

// SAFETY: `File` wraps an opaque duckdb file-handle pointer; duckdb file
// handles are safe for concurrent reads (the engine's own parallel readers
// share one handle across worker threads), and `Mem` is immutable.
unsafe impl Send for BlockSource {}
unsafe impl Sync for BlockSource {}

fn u64_to_usize(value: u64, what: &str) -> Result<usize> {
    usize::try_from(value).map_err(|_| {
        Error::invalid_input(format!(
            "{what} {value} exceeds platform addressable range"
        ))
    })
}

impl BlockSource {
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        let start = u64_to_usize(offset, "file offset")?;
        match self {
            BlockSource::File(file) => file.read_exact_at(start, buf),
            BlockSource::Mem(bytes) => {
                let end = start.checked_add(buf.len()).ok_or_else(|| {
                    Error::invalid_input(format!(
                        "read offset overflow: {start} + {}",
                        buf.len()
                    ))
                })?;
                let src = bytes.get(start..end).ok_or_else(|| {
                    Error::invalid_input(format!(
                        "read {start}..{end} beyond in-memory source of {} bytes",
                        bytes.len()
                    ))
                })?;
                buf.copy_from_slice(src);
                Ok(())
            }
        }
    }

    #[allow(dead_code)] // used by whole-file callers and tests
    fn size(&self) -> Result<u64> {
        Ok(match self {
            BlockSource::File(file) => file.size()?,
            BlockSource::Mem(bytes) => bytes.len() as u64,
        })
    }
}

/// An (offset, length) window over a [`BlockSource`]. Cloning shares the
/// source; `slice` derives sub-windows (one per row group or v1 envelope
/// payload) cheaply.
#[derive(Clone)]
pub(crate) struct FileView {
    source: Arc<BlockSource>,
    base: u64,
    len: u64,
}

impl FileView {
    pub(crate) fn new(source: Arc<BlockSource>, base: u64, len: u64) -> Self {
        FileView { source, base, len }
    }

    /// Wrap a whole opened DuckDB [`File`] as a [`FileView`].
    pub(crate) fn from_file(file: File) -> Result<Self> {
        let len = file.size()?;
        Ok(FileView::new(Arc::new(BlockSource::File(file)), 0, len))
    }

    pub(crate) fn size(&self) -> u64 {
        self.len
    }

    /// A sub-window; used to open one row group or embedded payload of a larger file.
    pub(crate) fn slice(&self, base: u64, len: u64) -> Result<FileView> {
        let end = base.checked_add(len).ok_or_else(|| {
            Error::invalid_input(format!("slice range overflow: {base} + {len}"))
        })?;
        if end > self.len {
            return Err(Error::invalid_input(format!(
                "slice {base}..{end} beyond file view of {} bytes",
                self.len
            )));
        }
        let abs_base = self.base.checked_add(base).ok_or_else(|| {
            Error::invalid_input(format!("slice base overflow: {} + {base}", self.base))
        })?;
        Ok(FileView {
            source: Arc::clone(&self.source),
            base: abs_base,
            len,
        })
    }

    pub(crate) fn read(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        let end = offset.checked_add(buf.len() as u64).ok_or_else(|| {
            Error::invalid_input(format!("read range overflow: {offset} + {}", buf.len()))
        })?;
        if end > self.len {
            return Err(Error::invalid_input(format!(
                "read {offset}..{end} beyond file view of {} bytes",
                self.len
            )));
        }
        let abs_offset = self.base.checked_add(offset).ok_or_else(|| {
            Error::invalid_input(format!("read base overflow: {} + {offset}", self.base))
        })?;
        self.source.read_at(abs_offset, buf)
    }

    pub(crate) fn read_vec(&self, offset: u64, len: usize) -> Result<Vec<u8>> {
        let mut buf = vec![0u8; len];
        self.read(offset, &mut buf)?;
        Ok(buf)
    }
}

// --- whole-file & JSON helpers ----------------------------------------------

pub(crate) fn read_required(fs: &FileSystem, path: &str) -> Result<Vec<u8>> {
    read_optional(fs, path)?.ok_or_else(|| Error::invalid_input(format!("file not found: {path}")))
}

pub(crate) fn read_optional(fs: &FileSystem, path: &str) -> Result<Option<Vec<u8>>> {
    if !fs.exists(path)? {
        return Ok(None);
    }
    let file = FileBuilder::new(fs, path)?.read().open()?;
    let size = usize::try_from(file.size()?).map_err(|_| {
        Error::invalid_input(format!("file {path} exceeds platform addressable size"))
    })?;
    Ok(Some(file.read_at(0, size)?))
}

pub(crate) fn parse_json<T: serde::de::DeserializeOwned>(bytes: &[u8], path: &str) -> Result<T> {
    serde_json::from_slice(bytes)
        .map_err(|error| Error::invalid_input(format!("failed to parse {path}: {error}")))
}

/// Probe backup-relative candidate paths in order and return the first file
/// that opens cleanly.
pub(crate) fn open_first_candidate(
    fs: &FileSystem<'_>,
    dir: &str,
    candidates: &[String],
) -> Result<(String, File)> {
    let mut last_error = None;
    for candidate in candidates {
        let path = format!("{dir}/{candidate}");
        match FileBuilder::new(fs, &path)?.read().open() {
            Ok(file) => return Ok((path, file)),
            Err(error) => last_error = Some(error),
        }
    }
    Err(Error::invalid_input(match last_error {
        Some(error) => format!(
            "binlog file not found in backup; tried {} candidate paths, last error: {error}",
            candidates.len()
        ),
        None => "binlog file has no candidate paths".to_string(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_view_rejects_range_overflow_and_out_of_bounds() {
        let view = FileView::new(Arc::new(BlockSource::Mem(Arc::new(vec![1, 2, 3, 4]))), 0, 4);
        assert!(view.slice(u64::MAX, 1).is_err());
        assert!(view.slice(2, 3).is_err());
        let mut buf = [0u8; 2];
        assert!(view.read(u64::MAX, &mut buf).is_err());
        assert!(view.read(3, &mut buf).is_err());
    }
}
