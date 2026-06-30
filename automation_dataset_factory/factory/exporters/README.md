# Exporters

Multi-format dataset export system that converts generated SFT records into various output formats. Supports JSONL, Parquet, CSV, SQLite, DuckDB, Apache Arrow, and HuggingFace Datasets formats with configurable compression and schema options.

## Major Classes

- **BaseExporter**: Abstract base class defining the export interface (export, export_batch, get_format_name, get_file_extension)
- **BatchExporter**: Abstract base for exporters that support batched writes with flush and close
- **JSONLExporter**: Line-delimited JSON export with optional gzip compression
- **ParquetExporter**: Columnar Apache Parquet export with optional compression codec
- **CSVExporter**: Comma-separated values export with configurable delimiter and quoting
- **SQLiteExporter**: SQLite database export with auto-schema creation and append mode
- **DuckDBExporter**: DuckDB database export for analytical query support
- **ArrowExporter**: Apache Arrow IPC format export for zero-copy sharing
- **HuggingFaceExporter**: HuggingFace Datasets export with optional Hub push
- **ExportFormat**: Enum for format selection and dispatch

## Extension Points

- New export formats can be added by extending BaseExporter or BatchExporter
- ExportFormat enum should be extended to register new formats

## Design Notes

- BatchExporter provides buffered writes for memory-efficient streaming to large datasets
- All exporters support field filtering via the export_fields configuration
- Compression is handled at the exporter level (gzip for JSONL, codec for Parquet)
