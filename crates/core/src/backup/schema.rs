//! Milvus collection-schema parsing, proto enum names, and Milvus -> DuckDB
//! type mapping.

use duckdb_neo::{Error, Result};

use super::meta::FieldMeta;

/// One parsed schema field of a collection.
#[derive(Debug, Clone)]
pub(crate) struct MilvusField {
    pub(crate) field_id: i64,
    pub(crate) name: String,
    pub(crate) data_type: i64,
    pub(crate) dim: Option<i64>,
    pub(crate) element_type: Option<i64>,
    pub(crate) is_primary_key: bool,
}

/// The DuckDB shape a Milvus field maps to; scan turns this into a
/// `LogicalType` through the connection link.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum TargetKind {
    Boolean,
    TinyInt,
    SmallInt,
    Int,
    BigInt,
    Float,
    Double,
    VarChar,
    /// FLOAT[dim].
    FloatArray(usize),
    /// STRUCT(indices UINTEGER[], values FLOAT[]).
    SparseStruct,
    /// LIST of an element kind (native Array fields).
    List(Box<TargetKind>),
    Blob,
}

/// Milvus `DataType` proto enum codes.
pub(crate) const T_NONE: i64 = 0;
pub(crate) const T_BOOL: i64 = 1;
pub(crate) const T_INT8: i64 = 2;
pub(crate) const T_INT16: i64 = 3;
pub(crate) const T_INT32: i64 = 4;
pub(crate) const T_INT64: i64 = 5;
pub(crate) const T_FLOAT: i64 = 10;
pub(crate) const T_DOUBLE: i64 = 11;
pub(crate) const T_STRING: i64 = 20;
pub(crate) const T_VARCHAR: i64 = 21;
pub(crate) const T_ARRAY: i64 = 22;
pub(crate) const T_JSON: i64 = 23;
pub(crate) const T_GEOMETRY: i64 = 24;
pub(crate) const T_TEXT: i64 = 25;
pub(crate) const T_TIMESTAMPTZ: i64 = 26;
pub(crate) const T_BINARY_VECTOR: i64 = 100;
pub(crate) const T_FLOAT_VECTOR: i64 = 101;
pub(crate) const T_FLOAT16_VECTOR: i64 = 102;
pub(crate) const T_BFLOAT16_VECTOR: i64 = 103;
pub(crate) const T_SPARSE_FLOAT_VECTOR: i64 = 104;
pub(crate) const T_INT8_VECTOR: i64 = 105;
pub(crate) const T_ARRAY_OF_VECTOR: i64 = 106;
pub(crate) const T_ARRAY_OF_STRUCT: i64 = 200;
pub(crate) const T_STRUCT: i64 = 201;

/// Render a Milvus `DataType` proto code as its canonical name; unknown codes
/// fall back to their decimal value rather than turning into NULL.
pub(crate) fn data_type_name(code: i64) -> String {
    match code {
        T_NONE => "None",
        T_BOOL => "Bool",
        T_INT8 => "Int8",
        T_INT16 => "Int16",
        T_INT32 => "Int32",
        T_INT64 => "Int64",
        T_FLOAT => "Float",
        T_DOUBLE => "Double",
        T_STRING => "String",
        T_VARCHAR => "VarChar",
        T_ARRAY => "Array",
        T_JSON => "JSON",
        T_GEOMETRY => "Geometry",
        T_TEXT => "Text",
        T_TIMESTAMPTZ => "Timestamptz",
        T_BINARY_VECTOR => "BinaryVector",
        T_FLOAT_VECTOR => "FloatVector",
        T_FLOAT16_VECTOR => "Float16Vector",
        T_BFLOAT16_VECTOR => "BFloat16Vector",
        T_SPARSE_FLOAT_VECTOR => "SparseFloatVector",
        T_INT8_VECTOR => "Int8Vector",
        T_ARRAY_OF_VECTOR => "ArrayOfVector",
        T_ARRAY_OF_STRUCT => "ArrayOfStruct",
        T_STRUCT => "Struct",
        other => return other.to_string(),
    }
    .to_string()
}

/// Render a Milvus `ConsistencyLevel` proto code as its canonical name.
pub(crate) fn consistency_level_name(code: i64) -> String {
    match code {
        0 => "Strong",
        1 => "Session",
        2 => "Bounded",
        3 => "Eventually",
        4 => "Customized",
        other => return other.to_string(),
    }
    .to_string()
}

/// Parse `schema.fields` entries for `milvus_backup_scan`.
pub(crate) fn parse_fields(raw: Option<&[FieldMeta]>) -> Result<Vec<MilvusField>> {
    raw.unwrap_or_default()
        .iter()
        .map(|field| {
            let field_id = field
                .field_id
                .ok_or_else(|| Error::invalid_input("schema field without fieldID"))?;
            let name = field
                .name
                .clone()
                .ok_or_else(|| Error::invalid_input(format!("field {field_id} without name")))?;
            let data_type = field
                .data_type
                .ok_or_else(|| Error::invalid_input(format!("field {name} without data_type")))?;
            Ok(MilvusField {
                field_id,
                name,
                data_type,
                dim: field.dim(),
                element_type: field.element_type,
                is_primary_key: field.is_primary_key.unwrap_or(false),
            })
        })
        .collect()
}

/// Map a Milvus data type (and its dim/element type) to the DuckDB target.
pub(crate) fn target_kind(field: &MilvusField) -> Result<TargetKind> {
    target_kind_of_code(field.data_type, field.dim, field.element_type, &field.name)
}

pub(crate) fn target_kind_of_code(
    code: i64,
    dim: Option<i64>,
    element_type: Option<i64>,
    field_name: &str,
) -> Result<TargetKind> {
    match code {
        T_BOOL => Ok(TargetKind::Boolean),
        T_INT8 => Ok(TargetKind::TinyInt),
        T_INT16 => Ok(TargetKind::SmallInt),
        T_INT32 => Ok(TargetKind::Int),
        T_INT64 => Ok(TargetKind::BigInt),
        T_FLOAT => Ok(TargetKind::Float),
        T_DOUBLE => Ok(TargetKind::Double),
        T_STRING | T_VARCHAR | T_JSON | T_TEXT => Ok(TargetKind::VarChar),
        T_GEOMETRY | T_BINARY_VECTOR | T_FLOAT16_VECTOR | T_BFLOAT16_VECTOR | T_INT8_VECTOR => {
            Ok(TargetKind::Blob)
        }
        T_FLOAT_VECTOR => {
            let dim = dim.ok_or_else(|| {
                Error::invalid_input(format!(
                    "field {field_name} is a FloatVector but the schema has no dim type param"
                ))
            })?;
            if dim <= 0 {
                return Err(Error::invalid_input(format!(
                    "field {field_name} has invalid vector dim {dim}"
                )));
            }
            Ok(TargetKind::FloatArray(dim as usize))
        }
        T_SPARSE_FLOAT_VECTOR => Ok(TargetKind::SparseStruct),
        T_ARRAY => match element_type {
            Some(element) => {
                let element_kind = target_kind_of_code(element, None, None, field_name)?;
                Ok(TargetKind::List(Box::new(match element_kind {
                    TargetKind::FloatArray(_) => TargetKind::Blob,
                    other => other,
                })))
            }
            // Pre-2.5 arrays store a protobuf ScalarField blob.
            None => Ok(TargetKind::Blob),
        },
        other => Err(Error::invalid_input(format!(
            "field {field_name} has Milvus DataType {other}, which this build cannot \
             decode yet (unknown on-disk layout)"
        ))),
    }
}
