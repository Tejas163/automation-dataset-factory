# Ingest

Repository ingestion pipeline components for scanning, fetching, detecting technologies, and extracting workflow content from source repositories. Provides the data acquisition layer for the corpus pipeline.

## Major Components

- **scanner.py**: RepositoryScanner — scans sources (GitHub, local directories) for RPA-related repositories
- **fetcher.py**: RepositoryFetcher — clones or pulls repositories with sparse checkout support
- **detector.py**: TechnologyDetector — detects RPA technologies and automation framework usage in repositories
- **extractor.py**: WorkflowExtractor — extracts workflow definitions from repository files
- **doc_extractor.py**: DocExtractor — extracts documentation, comments, and inline docs from workflow code

## Extension Points

- New repository sources can be added by extending RepositoryScanner.scan_sources
- Technology detection patterns are extensible in TechnologyDetector.patterns
- Workflow extractors for new formats can be added to WorkflowExtractor

## Design Notes

- RepositoryFetcher uses sparse checkout and shallow clone for efficient fetching
- TechnologyDetector uses file extension and content pattern matching
- WorkflowExtractor supports multiple RPA/automation backend formats
- DocExtractor parses both structured docs and unstructured comments
