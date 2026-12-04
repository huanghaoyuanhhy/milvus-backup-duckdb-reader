.PHONY: clean clean_all test test_unit test_debug test_release

PROJ_DIR := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))

EXTENSION_NAME=milvus_backup

# Mark the extension as C_STRUCT_UNSTABLE: DuckDB 2.x requires the _init_c_api_v2 entrypoint.
# Binaries load only in the exact TARGET_DUCKDB_VERSION, not in newer DuckDB releases.
USE_UNSTABLE_C_API=1
CAPI_VERSION=2

# Target DuckDB version
TARGET_DUCKDB_VERSION=v2.0.1

all: configure debug

# Include makefiles from DuckDB
include extension-ci-tools/makefiles/c_api_extensions/base.Makefile
include extension-ci-tools/makefiles/c_api_extensions/rust.Makefile

# Build workspace libraries rather than the CI tools' Wasm example target.
IS_EXAMPLE=
ifneq ($(DUCKDB_WASM_PLATFORM),)
	TARGET_INFO=--target $(TARGET) --package milvus_backup_wasm
	# Side modules (-sSIDE_MODULE=2) require PIC object files; cc-rs omits
	# -fPIC on wasm32 by default, which breaks linking C deps like zstd-sys.
	export CFLAGS_wasm32_unknown_emscripten ?= -fPIC
else
	TARGET_INFO+=--package milvus_backup
endif

configure: venv platform extension_version

debug: build_extension_library_debug build_extension_with_metadata_debug
release: build_extension_library_release build_extension_with_metadata_release

test_unit:
	cargo test -p milvus_backup_core

test: test_debug
test_debug: test_unit test_extension_debug
test_release: $(if $(filter 1,$(SKIP_TESTS)),,test_unit) test_extension_release

clean: clean_build clean_rust
clean_all: clean_configure clean
