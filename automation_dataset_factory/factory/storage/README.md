# Storage

Storage management for pipeline outputs, checkpoints, and intermediate data. Provides disk space management, path resolution, and storage lifecycle utilities for large-scale dataset generation.

## Major Classes

- **DiskManager**: Main class for managing disk storage including space monitoring, directory organization, file lifecycle, and cleanup strategies
- **StorageConfig**: Configuration for workspace root, outputs directory, temp directory, and cleanup policies
- **StorageStats**: Dataclass holding storage usage statistics (total, used, free, available)

## Extension Points

- Custom storage backends (e.g., S3, GCS) can be implemented by extending DiskManager
- Cleanup policies can be customized for different file types and retention requirements

## Design Notes

- Automatic cleanup of temporary files and intermediate artifacts
- Configurable retention policies for pipeline outputs and checkpoints
- Thread-safe operations for concurrent pipeline access
- Works with the cleanup module for emergency space reclamation
