# Cleanup

Workspace and repository cleanup utilities for managing disk space during large-scale repository ingestion. Provides both active cleanup of cloned repositories and passive disk monitoring to prevent out-of-disk errors.

## Major Classes

- **RepositoryCleanup**: Manages tracked repository directories with methods to remove individual repos, batch remove, cleanup all tracked repos, and emergency workspace cleanup
- **DiskMonitor**: Background thread that periodically checks disk space on the workspace drive and pauses pipeline execution when free space drops below configurable thresholds
- **DiskStatus**: Enum (OK, LOW, CRITICAL) representing disk space health
- **DiskInfo**: Dataclass with total/used/free bytes, free GB, used percentage, and status

## Extension Points

- Custom cleanup strategies can be added by extending RepositoryCleanup
- DiskMonitor thresholds are configurable at initialization

## Design Notes

- DiskMonitor runs in a daemon thread and uses threading.Event for pause/resume signaling
- Emergency cleanup removes all tracked repos and cache when space is critically low
- Cleanup-on-exit mode ensures workspace doesn't accumulate stale repositories
