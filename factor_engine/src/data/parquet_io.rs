use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

use arrow_array::{new_null_array, BooleanArray, LargeStringArray, RecordBatch, StringArray};
use arrow_schema::{DataType, Schema};
use parquet::arrow::arrow_reader::{ArrowPredicateFn, ParquetRecordBatchReaderBuilder, RowFilter};
use parquet::arrow::{ArrowWriter, ProjectionMask};
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;

use crate::data::table::{ColumnData, Table};
use crate::error::{err, Result};

pub fn read_parquet(path: &Path, columns: Option<&[String]>) -> Result<Table> {
    read_parquet_impl(path, columns, None, &BTreeMap::new())
}

pub(crate) fn read_annual_financial_parquet(path: &Path, columns: &[String]) -> Result<Table> {
    let file = crate::artifact_io::open_reader(path)?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|e| err(format!("failed to read parquet {}: {e}", path.display())))?;
    let end = builder.schema().index_of("end_date")?;
    let report_type = builder.schema().index_of("report_type").ok();
    let projection = ProjectionMask::roots(
        builder.parquet_schema(),
        std::iter::once(end).chain(report_type),
    );
    let consolidated = crate::factor::common::ReportTypePreference::consolidated();
    let predicate = ArrowPredicateFn::new(projection, move |batch: RecordBatch| {
        let mask = (|| -> Result<BooleanArray> {
            let table = table_from_record_batch(&batch, &BTreeMap::new())?;
            let ends = table.required_i32_date_cast("end_date")?;
            let types = if report_type.is_some() {
                table.required_i64_cast("report_type")?
            } else {
                vec![Some(1); table.len]
            };
            Ok(BooleanArray::from_iter(ends.into_iter().zip(types).map(|(end, kind)| {
                Some(end.is_some_and(|date| date % 10_000 == 1231)
                    && kind.is_some_and(|kind| consolidated.contains(kind)))
            })))
        })();
        mask.map_err(|e| arrow_schema::ArrowError::ComputeError(e.to_string()))
    });
    read_parquet_builder(
        builder.with_row_filter(RowFilter::new(vec![Box::new(predicate)])),
        path,
        Some(columns),
        None,
        &BTreeMap::new(),
    )
}

/// Filter symbols before materializing the remaining projected columns into Table.
pub(crate) fn read_parquet_symbols(
    path: &Path,
    columns: &[String],
    predicate: impl Fn(&str) -> bool + Send + 'static,
) -> Result<Table> {
    read_parquet_impl(
        path,
        Some(columns),
        Some(Box::new(predicate)),
        &BTreeMap::new(),
    )
}

/// Resolve untyped all-null columns using the source schema declared by the caller.
/// Non-null column types are never coerced; values remain null, not empty/zero.
pub fn read_parquet_with_null_types(
    path: &Path,
    columns: &[String],
    null_types: &BTreeMap<String, DataType>,
) -> Result<Table> {
    read_parquet_impl(path, Some(columns), None, null_types)
}

type SymbolPredicate = Box<dyn Fn(&str) -> bool + Send>;

pub(crate) struct PreparedProjection {
    file: crate::artifact_io::StorageReader,
    builder: ParquetRecordBatchReaderBuilder<crate::artifact_io::StorageReader>,
    columns: Vec<String>,
    ranges: Vec<(u64, usize)>,
    symbols: Option<BTreeSet<String>>,
}

impl PreparedProjection {
    pub(crate) fn new(
        file: crate::artifact_io::StorageReader,
        path: &Path,
        columns: &[String],
        excluded: &BTreeSet<&str>,
    ) -> Result<Self> {
        let builder = ParquetRecordBatchReaderBuilder::try_new(file.clone())
            .map_err(|e| err(format!("failed to read parquet {}: {e}", path.display())))?;
        let columns = columns
            .iter()
            .filter(|name| !excluded.contains(name.as_str()))
            .cloned()
            .collect::<Vec<_>>();
        let mut ranges = Vec::<(u64, usize)>::new();
        for group in builder.metadata().row_groups() {
            for column in group.columns() {
                if !columns
                    .iter()
                    .any(|name| name == &column.column_path().parts()[0])
                {
                    continue;
                }
                let (offset, length) = column.byte_range();
                let length = usize::try_from(length)?;
                ranges.push((offset, length));
            }
        }
        ranges.sort_unstable_by_key(|range| range.0);
        let mut merged = Vec::<(u64, usize)>::new();
        for (offset, length) in ranges {
            if let Some((start, size)) = merged.last_mut() {
                let end = start
                    .checked_add(*size as u64)
                    .ok_or_else(|| err("projected offset overflow"))?;
                if offset <= end {
                    *size = usize::try_from(
                        end.max(
                            offset
                                .checked_add(length as u64)
                                .ok_or_else(|| err("projected length overflow"))?,
                        ) - *start,
                    )?;
                    continue;
                }
            }
            merged.push((offset, length));
        }
        Ok(Self {
            file,
            builder,
            columns,
            ranges: merged,
            symbols: None,
        })
    }

    /// Preserve row predicates through projected prefetch.
    pub(crate) fn with_symbols(mut self, symbols: BTreeSet<String>) -> Self {
        self.symbols = Some(symbols);
        self
    }

    pub(crate) fn prefetch(&self) -> Result<()> {
        self.file.prefetch_projected(&self.ranges)?;
        Ok(())
    }

    pub(crate) fn read(self, path: &Path) -> Result<Table> {
        let predicate = self.symbols.map(|symbols| {
            Box::new(move |symbol: &str| symbols.contains(symbol)) as SymbolPredicate
        });
        read_parquet_builder(
            self.builder,
            path,
            Some(&self.columns),
            predicate,
            &BTreeMap::new(),
        )
    }
}

fn read_parquet_impl(
    path: &Path,
    columns: Option<&[String]>,
    predicate: Option<SymbolPredicate>,
    null_types: &BTreeMap<String, DataType>,
) -> Result<Table> {
    let file = crate::artifact_io::open_reader(path)
        .map_err(|e| err(format!("failed to read parquet {}: {e}", path.display())))?;
    read_parquet_from_reader(file, path, columns, predicate, null_types)
}

pub(crate) fn read_projected_reader(
    file: crate::artifact_io::StorageReader,
    path: &Path,
    columns: Option<&[String]>,
) -> Result<Table> {
    read_parquet_from_reader(file, path, columns, None, &BTreeMap::new())
}

pub(crate) fn read_projected_symbols(
    file: crate::artifact_io::StorageReader,
    path: &Path,
    columns: &[String],
    predicate: impl Fn(&str) -> bool + Send + 'static,
) -> Result<Table> {
    read_parquet_from_reader(
        file,
        path,
        Some(columns),
        Some(Box::new(predicate)),
        &BTreeMap::new(),
    )
}

pub(crate) fn read_projected_reader_excluding(
    file: crate::artifact_io::StorageReader,
    path: &Path,
    columns: Option<&[String]>,
    excluded: &BTreeSet<&str>,
) -> Result<Table> {
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|e| err(format!("failed to read parquet {}: {e}", path.display())))?;
    let projection = match columns {
        Some(names) => names
            .iter()
            .filter(|name| !excluded.contains(name.as_str()))
            .cloned()
            .collect(),
        None => builder
            .schema()
            .fields()
            .iter()
            .map(|field| field.name())
            .filter(|name| !excluded.contains(name.as_str()))
            .cloned()
            .collect::<Vec<_>>(),
    };
    read_parquet_builder(builder, path, Some(&projection), None, &BTreeMap::new())
}

fn read_parquet_from_reader(
    file: crate::artifact_io::StorageReader,
    path: &Path,
    columns: Option<&[String]>,
    predicate: Option<SymbolPredicate>,
    null_types: &BTreeMap<String, DataType>,
) -> Result<Table> {
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|e| err(format!("failed to read parquet {}: {e}", path.display())))?;
    read_parquet_builder(builder, path, columns, predicate, null_types)
}

fn read_parquet_builder(
    builder: ParquetRecordBatchReaderBuilder<crate::artifact_io::StorageReader>,
    path: &Path,
    columns: Option<&[String]>,
    predicate: Option<SymbolPredicate>,
    null_types: &BTreeMap<String, DataType>,
) -> Result<Table> {
    let context = |error| {
        err(format!(
            "failed to read parquet {}: {error}",
            path.display()
        ))
    };
    let mut builder = builder.with_batch_size(65_536);

    if let Some(requested_columns) = columns {
        let schema = builder.schema().clone();
        let missing_required = requested_columns
            .iter()
            .filter(|requested| {
                matches!(requested.as_str(), "trade_date" | "trade_time" | "ts_code")
                    && !schema
                        .fields()
                        .iter()
                        .any(|field| field.name() == *requested)
            })
            .cloned()
            .collect::<Vec<_>>();
        if !missing_required.is_empty() {
            return Err(err(format!(
                "missing required parquet column(s) {} in {}; requested columns {:?}",
                missing_required.join(","),
                path.display(),
                requested_columns
            )));
        }
        let mut projection_indices = Vec::new();
        for requested in requested_columns {
            if let Some((idx, _)) = schema
                .fields()
                .iter()
                .enumerate()
                .find(|(_, field)| field.name() == requested)
            {
                projection_indices.push(idx);
            }
        }
        if projection_indices.is_empty() && !requested_columns.is_empty() {
            return Err(err(format!(
                "none of requested columns {:?} exist in {}",
                requested_columns,
                path.display()
            )));
        }
        let mask = ProjectionMask::roots(builder.parquet_schema(), projection_indices);
        builder = builder.with_projection(mask);
    }

    if let Some(predicate) = predicate {
        let index = builder.schema().index_of("ts_code")?;
        let projection = ProjectionMask::roots(builder.parquet_schema(), [index]);
        let filter = ArrowPredicateFn::new(projection, move |batch: RecordBatch| {
            let column = batch.column(0).as_any();
            let matches = |code: Option<&str>| code.is_some_and(&predicate);
            if let Some(codes) = column.downcast_ref::<StringArray>() {
                Ok(BooleanArray::from_iter(codes.iter().map(matches)))
            } else if let Some(codes) = column.downcast_ref::<LargeStringArray>() {
                Ok(BooleanArray::from_iter(codes.iter().map(matches)))
            } else {
                Err(arrow_schema::ArrowError::ComputeError(format!(
                    "expected Utf8 or LargeUtf8 for ts_code, got {}",
                    batch.column(0).data_type()
                )))
            }
        });
        builder = builder.with_row_filter(RowFilter::new(vec![Box::new(filter)]));
    }
    // Keep the schema even when a predicate selects no rows.
    let empty_batch = RecordBatch::new_empty(
        builder
            .schema()
            .clone()
            .project(
                &builder
                    .schema()
                    .fields()
                    .iter()
                    .enumerate()
                    .filter(|(_, field)| columns.map_or(true, |names| names.contains(field.name())))
                    .map(|(index, _)| index)
                    .collect::<Vec<_>>(),
            )?
            .into(),
    );
    let reader = builder
        .build()
        .map_err(|error| context(error.to_string()))?;
    let mut table = table_from_record_batch(&empty_batch, null_types)
        .map_err(|error| context(error.to_string()))?;
    for batch_result in reader {
        let batch = batch_result.map_err(|error| context(error.to_string()))?;
        let batch_table = table_from_record_batch(&batch, null_types)
            .map_err(|error| context(error.to_string()))?;
        table.append(&batch_table)?;
    }
    Ok(table)
}

// Keep Arrow batches bounded by width as well as by row count.
fn wide_batch_rows(columns: usize) -> usize {
    (8 * 1024 * 1024 / columns.max(1)).clamp(128, 8_192)
}

pub(crate) fn read_parquet_wide_excluding(
    path: &Path,
    exclude: impl Fn(&str) -> bool,
) -> Result<Table> {
    let file = crate::artifact_io::open_reader(path)?;
    let context = |error: parquet::errors::ParquetError| {
        err(format!("failed to read parquet {}: {error}", path.display()))
    };
    let builder = ParquetRecordBatchReaderBuilder::try_new(file).map_err(context)?;
    let indices = builder.schema().fields().iter().enumerate()
        .filter_map(|(i, field)| (!exclude(field.name())).then_some(i))
        .collect::<Vec<_>>();
    let schema = Arc::new(builder.schema().project(&indices)?);
    let projection = ProjectionMask::roots(builder.parquet_schema(), indices);
    let reader = builder.with_projection(projection)
        .with_batch_size(wide_batch_rows(schema.fields().len()))
        .build().map_err(context)?;
    let null_types = BTreeMap::new();
    let mut table = None::<Table>;
    for batch in reader {
        let incoming = table_from_record_batch(&batch?, &null_types)?;
        match table.as_mut() {
            Some(table) => table.append(&incoming)?,
            None => table = Some(incoming),
        }
    }
    match table {
        Some(table) => Ok(table),
        None => table_from_record_batch(&RecordBatch::new_empty(schema), &null_types),
    }
}

pub fn parquet_column_names(path: &Path) -> Result<BTreeSet<String>> {
    let file = crate::artifact_io::open_reader(path).map_err(|error| {
        err(format!(
            "failed to read parquet {}: {error}",
            path.display()
        ))
    })?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file).map_err(|error| {
        err(format!(
            "failed to read parquet {}: {error}",
            path.display()
        ))
    })?;
    Ok(builder
        .schema()
        .fields()
        .iter()
        .map(|field| field.name().clone())
        .collect())
}

pub fn write_parquet(path: &Path, table: &Table) -> Result<()> {
    write_parquet_with_compression(path, table, Compression::SNAPPY)
}

pub fn write_parquet_with_compression(
    path: &Path,
    table: &Table,
    compression: Compression,
) -> Result<()> {
    let props = WriterProperties::builder()
        .set_compression(compression)
        .build();
    write_parquet_batch(path, &table_record_batch(table)?, props)
}

pub(crate) fn write_parquet_wide(path: &Path, table: &Table) -> Result<()> {
    let names = ordered_column_names(table);
    let columns: Vec<_> = names.iter().map(|name| &table.columns[name]).collect();
    let schema = Arc::new(Schema::new(names.iter().zip(&columns)
        .map(|(name, column)| column.field(name)).collect::<Vec<_>>()));
    let rows_per_batch = wide_batch_rows(columns.len());
    let props = WriterProperties::builder()
        .set_compression(Compression::SNAPPY)
        .set_max_row_group_size(rows_per_batch)
        .build();
    let file = crate::artifact_io::open_writer(path)?;
    let mut writer = ArrowWriter::try_new(file, schema.clone(), Some(props))?;
    for start in (0..table.len).step_by(rows_per_batch) {
        let end = (start + rows_per_batch).min(table.len);
        let arrays = columns.iter().map(|column| column.to_arrow_range(start..end)).collect();
        writer.write(&RecordBatch::try_new(schema.clone(), arrays)?)?;
        writer.flush()?;
    }
    writer.into_inner()?.commit()
}

pub(crate) fn write_parquet_batch(
    path: &Path,
    batch: &RecordBatch,
    props: WriterProperties,
) -> Result<()> {
    let file = crate::artifact_io::open_writer(path)?;
    let mut writer = ArrowWriter::try_new(file, batch.schema(), Some(props))?;
    writer.write(batch)?;
    writer.into_inner()?.commit()
}

/// Incremental Parquet output. Only publish after the footer is complete and synced.
pub(crate) struct ParquetStreamWriter {
    path: std::path::PathBuf,
    writer: Option<ArrowWriter<crate::artifact_io::AtomicWriter>>,
}

impl ParquetStreamWriter {
    pub(crate) fn new(path: &Path, empty: &Table) -> Result<Self> {
        let batch = table_record_batch(empty)?;
        let props = WriterProperties::builder()
            .set_compression(Compression::SNAPPY)
            .build();
        Self::with_properties(path, batch.schema(), props)
    }

    pub(crate) fn with_properties(
        path: &Path,
        schema: Arc<Schema>,
        props: WriterProperties,
    ) -> Result<Self> {
        let file = crate::artifact_io::open_writer(path)?;
        Ok(Self {
            path: path.to_path_buf(),
            writer: Some(ArrowWriter::try_new(file, schema, Some(props))?),
        })
    }

    pub(crate) fn write(&mut self, table: &Table) -> Result<()> {
        self.write_batch(&table_record_batch(table)?)
    }

    pub(crate) fn write_batch(&mut self, batch: &RecordBatch) -> Result<()> {
        let writer = self.writer.as_mut().expect("writer already finished");
        writer.write(batch)?;
        // Do not let ArrowWriter retain row groups across our bounded batches.
        writer.flush()?;
        Ok(())
    }

    pub(crate) fn finish(mut self) -> Result<std::path::PathBuf> {
        self.writer
            .take()
            .expect("writer already finished")
            .into_inner()?
            .commit()?;
        Ok(self.path.clone())
    }
}

impl Drop for ParquetStreamWriter {
    fn drop(&mut self) {
        drop(self.writer.take());
    }
}

pub fn table_record_batch(table: &Table) -> Result<RecordBatch> {
    let names = ordered_column_names(table);
    let schema = Arc::new(Schema::new(
        names
            .iter()
            .map(|name| table.columns[name].field(name))
            .collect::<Vec<_>>(),
    ));
    Ok(RecordBatch::try_new(
        schema,
        names
            .iter()
            .map(|name| table.columns[name].to_arrow())
            .collect(),
    )?)
}

fn ordered_column_names(table: &Table) -> Vec<String> {
    let priority = [
        "trade_date",
        "trade_time",
        "bar_index",
        "ts_code",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "amount",
        "vwap",
        "minute_count",
        "raw_id",
        "factor_id",
        "version",
        "source_dataset",
        "source_bar_size",
        "output_column",
        "name",
        "asset_class",
        "frequency",
        "columns_json",
        "window_days",
        "tags_json",
        "dependencies_json",
        "description",
        "updated_at",
    ];
    let mut names = Vec::new();
    for column in priority {
        if table.columns.contains_key(column) {
            names.push(column.to_string());
        }
    }
    for column in table.columns.keys() {
        if !names.iter().any(|name| name == column) {
            names.push(column.clone());
        }
    }
    names
}

pub fn table_from_record_batch(
    batch: &RecordBatch,
    null_types: &BTreeMap<String, DataType>,
) -> Result<Table> {
    let mut columns = BTreeMap::new();
    for (field, array) in batch.schema().fields().iter().zip(batch.columns()) {
        let typed_null = if array.data_type() == &DataType::Null {
            null_types
                .get(field.name())
                .map(|kind| new_null_array(kind, array.len()))
        } else {
            None
        };
        let column = ColumnData::from_arrow(typed_null.as_ref().unwrap_or(array))
            .map_err(|error| err(format!("column {}: {error}", field.name())))?;
        columns.insert(field.name().clone(), column);
    }
    Table::new(columns)
}

#[cfg(test)]
mod null_column_tests {
    use super::*;
    use arrow_schema::Field;

    #[test]
    fn declared_null_string_keeps_rows_and_missing_values() {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "suspend_timing",
            DataType::Null,
            true,
        )]));
        let types = BTreeMap::from([("suspend_timing".to_string(), DataType::Utf8)]);
        for len in [0, 3] {
            let batch =
                RecordBatch::try_new(schema.clone(), vec![new_null_array(&DataType::Null, len)])
                    .unwrap();
            let table = table_from_record_batch(&batch, &types).unwrap();
            assert_eq!(table.len, len);
            assert_eq!(
                table.required_utf8("suspend_timing").unwrap(),
                &vec![None; len]
            );
            let error = table_from_record_batch(&batch, &BTreeMap::new()).unwrap_err();
            assert!(error.to_string().contains("suspend_timing"));
        }
    }
}
