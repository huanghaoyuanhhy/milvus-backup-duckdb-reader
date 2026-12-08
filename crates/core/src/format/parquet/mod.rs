//! Minimal parquet reader covering exactly the subset Milvus binlogs use
//! (verified against real backups and the milvus writer sources):
//! physical types BOOLEAN/INT32/INT64/FLOAT/DOUBLE/BYTE_ARRAY/FLBA, logical
//! STRING and INT(width), DATA_PAGE V1/V2, PLAIN + dictionary encodings,
//! RLE/bit-packed hybrid levels, ZSTD/SNAPPY/UNCOMPRESSED, and standard
//! 3-level LIST columns.
//!
//! Files are read through [`crate::io::FileView`] — an (offset, length) window
//! over a byte source — so the same reader handles whole parquet files and
//! parquet payloads embedded in storage-v1 binlog envelopes, and reads go
//! through DuckDB's FileSystem (S3 range requests via httpfs included).

mod codec;
mod decode;
mod footer;
mod rle;
mod thrift;

#[cfg(test)]
mod tests;

pub(crate) use decode::{ChunkReader, ColumnData, Page, Values, read_chunk};
pub(crate) use footer::{
    ColumnChunkMeta, ParquetMeta, PhysicalType, SchemaLeaf, group_field_ids, read_footer,
};
