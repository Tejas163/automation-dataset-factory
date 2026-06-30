# Repositories

Repository fetching and management utilities for cloning and maintaining local copies of source repositories. Supports authentication, sparse checkout, and incremental updates for efficient repository ingestion.

## Major Classes

- **RepositoryFetcher**: Main class that clones repositories with configurable options (shallow, sparse, branch-specific) and supports incremental pulls with authentication
- **FetchConfig**: Configuration for clone depth, sparse paths, authentication credentials, and retry policy
- **FetchResult**: Dataclass holding clone/pull status, commit hash, file count, and size

## Extension Points

- Custom authentication providers can be integrated via FetchConfig
- Additional VCS backends (e.g., GitLab, BitBucket) can be added by extending RepositoryFetcher

## Design Notes

- Supports shallow clones (depth=1) for efficient fetching at scale
- Sparse checkout can limit cloned files to relevant directories (e.g., workflows/)
- Incremental pulls avoid re-cloning already fetched repositories
- Authentication supports both SSH keys and personal access tokens
