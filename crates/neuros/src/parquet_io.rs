//! Native Zstd Apache Parquet writer & reader conforming to `docs/trace-schema.md` (`v0.1`).

use arrow_array::builder::{Int32Builder, ListBuilder, StringBuilder};
use arrow_array::{Array, ArrayRef, BooleanArray, Int32Array, ListArray, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use neuros_isa::TraceRecord;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

pub fn trace_arrow_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("episode_id", DataType::Utf8, false),
        Field::new("schema_version", DataType::Utf8, false),
        Field::new("release_tag", DataType::Utf8, false),
        Field::new("generation", DataType::Utf8, false),
        Field::new("isa_hash", DataType::Utf8, false),
        Field::new("hardware_pack", DataType::Utf8, false),
        Field::new("target_mode", DataType::Utf8, false),
        Field::new("task_id", DataType::Utf8, false),
        Field::new("task_prompt", DataType::Utf8, false),
        Field::new(
            "capability_slots",
            DataType::List(Arc::new(Field::new("item", DataType::Utf8, true))),
            false,
        ),
        Field::new(
            "op_token_ids",
            DataType::List(Arc::new(Field::new("item", DataType::Int32, true))),
            false,
        ),
        Field::new("op_token_asm", DataType::Utf8, false),
        Field::new("op_token_count", DataType::Int32, false),
        Field::new("shadow_trace", DataType::Utf8, false),
        Field::new("verifier_status", DataType::Utf8, false),
        Field::new("verifier_detail", DataType::Utf8, false),
        Field::new("task_passed", DataType::Boolean, false),
        Field::new("fuel_used", DataType::Int32, false),
        Field::new("fuel_limit", DataType::Int32, false),
        Field::new("exec_us", DataType::Int32, false),
        Field::new("jit_compiled", DataType::Boolean, false),
        Field::new("memory_zeroed", DataType::Boolean, false),
        Field::new("safe_state_teardown", DataType::Boolean, false),
        Field::new("source", DataType::Utf8, false),
        Field::new("replayed_verified", DataType::Boolean, false),
        Field::new("contributor_bucket", DataType::Utf8, false),
        Field::new("created_at", DataType::Utf8, false),
    ]))
}

pub fn write_traces_parquet(path: &Path, records: &[TraceRecord]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed creating parent dir {}: {e}", parent.display()))?;
        }
    }

    let schema = trace_arrow_schema();

    let mut cap_slots_builder = ListBuilder::new(StringBuilder::new());
    let mut op_ids_builder = ListBuilder::new(Int32Builder::new());
    for rec in records {
        for slot in &rec.capability_slots {
            cap_slots_builder.values().append_value(slot);
        }
        cap_slots_builder.append(true);

        for &id in &rec.op_token_ids {
            op_ids_builder.values().append_value(id);
        }
        op_ids_builder.append(true);
    }

    let columns: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from(
            records
                .iter()
                .map(|r| r.episode_id.as_str())
                .collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            records
                .iter()
                .map(|r| r.schema_version.as_str())
                .collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            records
                .iter()
                .map(|r| r.release_tag.as_str())
                .collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            records
                .iter()
                .map(|r| r.generation.as_str())
                .collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            records
                .iter()
                .map(|r| r.isa_hash.as_str())
                .collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            records
                .iter()
                .map(|r| r.hardware_pack.as_str())
                .collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            records
                .iter()
                .map(|r| r.target_mode.as_str())
                .collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            records
                .iter()
                .map(|r| r.task_id.as_str())
                .collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            records
                .iter()
                .map(|r| r.task_prompt.as_str())
                .collect::<Vec<_>>(),
        )),
        Arc::new(cap_slots_builder.finish()),
        Arc::new(op_ids_builder.finish()),
        Arc::new(StringArray::from(
            records
                .iter()
                .map(|r| r.op_token_asm.as_str())
                .collect::<Vec<_>>(),
        )),
        Arc::new(Int32Array::from(
            records.iter().map(|r| r.op_token_count).collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            records
                .iter()
                .map(|r| r.shadow_trace.as_str())
                .collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            records
                .iter()
                .map(|r| r.verifier_status.as_str())
                .collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            records
                .iter()
                .map(|r| r.verifier_detail.as_str())
                .collect::<Vec<_>>(),
        )),
        Arc::new(BooleanArray::from(
            records.iter().map(|r| r.task_passed).collect::<Vec<_>>(),
        )),
        Arc::new(Int32Array::from(
            records.iter().map(|r| r.fuel_used).collect::<Vec<_>>(),
        )),
        Arc::new(Int32Array::from(
            records.iter().map(|r| r.fuel_limit).collect::<Vec<_>>(),
        )),
        Arc::new(Int32Array::from(
            records.iter().map(|r| r.exec_us).collect::<Vec<_>>(),
        )),
        Arc::new(BooleanArray::from(
            records.iter().map(|r| r.jit_compiled).collect::<Vec<_>>(),
        )),
        Arc::new(BooleanArray::from(
            records.iter().map(|r| r.memory_zeroed).collect::<Vec<_>>(),
        )),
        Arc::new(BooleanArray::from(
            records
                .iter()
                .map(|r| r.safe_state_teardown)
                .collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            records
                .iter()
                .map(|r| r.source.as_str())
                .collect::<Vec<_>>(),
        )),
        Arc::new(BooleanArray::from(
            records
                .iter()
                .map(|r| r.replayed_verified)
                .collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            records
                .iter()
                .map(|r| r.contributor_bucket.as_str())
                .collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            records
                .iter()
                .map(|r| r.created_at.as_str())
                .collect::<Vec<_>>(),
        )),
    ];

    let batch = RecordBatch::try_new(schema.clone(), columns)
        .map_err(|e| format!("failed building RecordBatch: {e}"))?;

    let file = File::create(path)
        .map_err(|e| format!("failed creating Parquet file {}: {e}", path.display()))?;
    let props = WriterProperties::builder()
        .set_compression(Compression::ZSTD(Default::default()))
        .build();
    let mut writer = ArrowWriter::try_new(file, schema, Some(props))
        .map_err(|e| format!("failed initializing Parquet writer: {e}"))?;
    writer
        .write(&batch)
        .map_err(|e| format!("failed writing Parquet batch: {e}"))?;
    writer
        .close()
        .map_err(|e| format!("failed finalizing Parquet file: {e}"))?;
    Ok(())
}

pub fn read_traces_parquet(path: &Path) -> Result<Vec<TraceRecord>, String> {
    let file = File::open(path)
        .map_err(|e| format!("failed opening Parquet file {}: {e}", path.display()))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|e| format!("invalid Parquet file {}: {e}", path.display()))?;
    let reader = builder
        .build()
        .map_err(|e| format!("failed building Parquet reader: {e}"))?;

    let mut out = Vec::new();
    for batch_res in reader {
        let batch = batch_res.map_err(|e| format!("error reading Parquet batch: {e}"))?;
        let str_col = |name: &str| -> Result<&StringArray, String> {
            batch
                .column_by_name(name)
                .and_then(|c| c.as_any().downcast_ref::<StringArray>())
                .ok_or_else(|| format!("missing string column '{name}'"))
        };
        let i32_col = |name: &str| -> Result<&Int32Array, String> {
            batch
                .column_by_name(name)
                .and_then(|c| c.as_any().downcast_ref::<Int32Array>())
                .ok_or_else(|| format!("missing int32 column '{name}'"))
        };
        let bool_col = |name: &str| -> Result<&BooleanArray, String> {
            batch
                .column_by_name(name)
                .and_then(|c| c.as_any().downcast_ref::<BooleanArray>())
                .ok_or_else(|| format!("missing bool column '{name}'"))
        };
        let list_col = |name: &str| -> Result<&ListArray, String> {
            batch
                .column_by_name(name)
                .and_then(|c| c.as_any().downcast_ref::<ListArray>())
                .ok_or_else(|| format!("missing list column '{name}'"))
        };

        let episode_id = str_col("episode_id")?;
        let schema_version = str_col("schema_version")?;
        let release_tag = str_col("release_tag")?;
        let generation = str_col("generation")?;
        let isa_hash = str_col("isa_hash")?;
        let hardware_pack = str_col("hardware_pack")?;
        let target_mode = str_col("target_mode")?;
        let task_id = str_col("task_id")?;
        let task_prompt = str_col("task_prompt")?;
        let capability_slots = list_col("capability_slots")?;
        let op_token_ids = list_col("op_token_ids")?;
        let op_token_asm = str_col("op_token_asm")?;
        let op_token_count = i32_col("op_token_count")?;
        let shadow_trace = str_col("shadow_trace")?;
        let verifier_status = str_col("verifier_status")?;
        let verifier_detail = str_col("verifier_detail")?;
        let task_passed = bool_col("task_passed")?;
        let fuel_used = i32_col("fuel_used")?;
        let fuel_limit = i32_col("fuel_limit")?;
        let exec_us = i32_col("exec_us")?;
        let jit_compiled = bool_col("jit_compiled")?;
        let memory_zeroed = bool_col("memory_zeroed")?;
        let safe_state_teardown = bool_col("safe_state_teardown")?;
        let source = str_col("source")?;
        let replayed_verified = bool_col("replayed_verified")?;
        let contributor_bucket = str_col("contributor_bucket")?;
        let created_at = str_col("created_at")?;

        for row in 0..batch.num_rows() {
            let req_str = |arr: &StringArray, name: &str| -> Result<String, String> {
                if arr.is_null(row) {
                    return Err(format!(
                        "null value in required string column '{name}' at row {row}"
                    ));
                }
                Ok(arr.value(row).to_string())
            };
            let req_i32 = |arr: &Int32Array, name: &str| -> Result<i32, String> {
                if arr.is_null(row) {
                    return Err(format!(
                        "null value in required int32 column '{name}' at row {row}"
                    ));
                }
                Ok(arr.value(row))
            };
            let req_bool = |arr: &BooleanArray, name: &str| -> Result<bool, String> {
                if arr.is_null(row) {
                    return Err(format!(
                        "null value in required bool column '{name}' at row {row}"
                    ));
                }
                Ok(arr.value(row))
            };

            if capability_slots.is_null(row) {
                return Err(format!(
                    "null list in required column 'capability_slots' at row {row}"
                ));
            }
            let slots_arr = capability_slots.value(row);
            let slots_str = slots_arr
                .as_any()
                .downcast_ref::<StringArray>()
                .ok_or("capability_slots elements must be utf8")?;
            let mut slots = Vec::with_capacity(slots_str.len());
            for i in 0..slots_str.len() {
                if slots_str.is_null(i) {
                    return Err(format!(
                        "null element in 'capability_slots' at row {row} index {i}"
                    ));
                }
                slots.push(slots_str.value(i).to_string());
            }

            if op_token_ids.is_null(row) {
                return Err(format!(
                    "null list in required column 'op_token_ids' at row {row}"
                ));
            }
            let ids_arr = op_token_ids.value(row);
            let ids_i32 = ids_arr
                .as_any()
                .downcast_ref::<Int32Array>()
                .ok_or("op_token_ids elements must be int32")?;
            let mut ids = Vec::with_capacity(ids_i32.len());
            for i in 0..ids_i32.len() {
                if ids_i32.is_null(i) {
                    return Err(format!(
                        "null element in 'op_token_ids' at row {row} index {i}"
                    ));
                }
                ids.push(ids_i32.value(i));
            }

            out.push(TraceRecord {
                episode_id: req_str(episode_id, "episode_id")?,
                schema_version: req_str(schema_version, "schema_version")?,
                release_tag: req_str(release_tag, "release_tag")?,
                generation: req_str(generation, "generation")?,
                isa_hash: req_str(isa_hash, "isa_hash")?,
                hardware_pack: req_str(hardware_pack, "hardware_pack")?,
                target_mode: req_str(target_mode, "target_mode")?,
                task_id: req_str(task_id, "task_id")?,
                task_prompt: req_str(task_prompt, "task_prompt")?,
                capability_slots: slots,
                op_token_ids: ids,
                op_token_asm: req_str(op_token_asm, "op_token_asm")?,
                op_token_count: req_i32(op_token_count, "op_token_count")?,
                shadow_trace: req_str(shadow_trace, "shadow_trace")?,
                verifier_status: req_str(verifier_status, "verifier_status")?,
                verifier_detail: req_str(verifier_detail, "verifier_detail")?,
                task_passed: req_bool(task_passed, "task_passed")?,
                fuel_used: req_i32(fuel_used, "fuel_used")?,
                fuel_limit: req_i32(fuel_limit, "fuel_limit")?,
                exec_us: req_i32(exec_us, "exec_us")?,
                jit_compiled: req_bool(jit_compiled, "jit_compiled")?,
                memory_zeroed: req_bool(memory_zeroed, "memory_zeroed")?,
                safe_state_teardown: req_bool(safe_state_teardown, "safe_state_teardown")?,
                source: req_str(source, "source")?,
                replayed_verified: req_bool(replayed_verified, "replayed_verified")?,
                contributor_bucket: req_str(contributor_bucket, "contributor_bucket")?,
                created_at: req_str(created_at, "created_at")?,
            });
        }
    }
    Ok(out)
}
