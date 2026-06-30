import os
import shutil
import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set
from datetime import datetime


@dataclass
class StorageStats:
    """Snapshot of storage usage statistics.

    Attributes:
        total_bytes: Total disk capacity in bytes.
        used_bytes: Total used disk space in bytes.
        free_bytes: Available free disk space in bytes.
        workspace_bytes: Workspace directory size in bytes.
        cache_bytes: Cache directory size in bytes.
        repo_count: Number of tracked repositories.
        max_workspace_bytes: Maximum allowed workspace size.
        max_repo_bytes: Maximum allowed size per repository.
    """
    total_bytes: int = 0
    used_bytes: int = 0
    free_bytes: int = 0
    workspace_bytes: int = 0
    cache_bytes: int = 0
    repo_count: int = 0
    max_workspace_bytes: int = 0
    max_repo_bytes: int = 0


@dataclass
class StorageLimits:
    """Limits for disk storage management.

    Attributes:
        max_workspace_bytes: Maximum total workspace size in bytes.
        max_repo_bytes: Maximum size per repository in bytes.
        max_cache_bytes: Maximum cache size in bytes.
        min_free_bytes: Minimum required free disk space in bytes.
    """
    max_workspace_bytes: int = 20 * 1024 ** 3
    max_repo_bytes: int = 2 * 1024 ** 3
    max_cache_bytes: int = 5 * 1024 ** 3
    min_free_bytes: int = 2 * 1024 ** 3


class DiskManager:
    def __init__(self, workspace_path: str, limits: Optional[StorageLimits] = None):
        """Initialize the disk manager.

        Creates the workspace directory if it does not exist.

        Args:
            workspace_path: Path to the workspace directory.
            limits: Optional storage limits configuration.
        """
        self.workspace_path = os.path.abspath(workspace_path)
        self.limits = limits or StorageLimits()
        self._lock = threading.Lock()
        self._reserved: Dict[str, int] = {}
        self._repos: Set[str] = set()
        os.makedirs(self.workspace_path, exist_ok=True)

    def reserve(self, repo_id: str, size_bytes: int) -> bool:
        """Reserve space for a repository in the workspace.

        Checks against maximum per-repo and total workspace limits.

        Args:
            repo_id: Identifier for the repository.
            size_bytes: Estimated size in bytes to reserve.

        Returns:
            True if the space was reserved, False if limits would be exceeded.
        """
        with self._lock:
            if size_bytes > self.limits.max_repo_bytes:
                return False
            current_usage = self._get_workspace_size()
            if current_usage + size_bytes > self.limits.max_workspace_bytes:
                return False
            self._reserved[repo_id] = size_bytes
            return True

    def release(self, repo_id: str):
        """Release a previously reserved repository slot.

        Args:
            repo_id: Identifier for the repository to release.
        """
        with self._lock:
            self._reserved.pop(repo_id, None)
            self._repos.discard(repo_id)

    def register_repo(self, repo_id: str):
        """Register a repository as active in the workspace.

        Args:
            repo_id: Identifier for the repository.
        """
        with self._lock:
            self._repos.add(repo_id)

    def get_stats(self) -> StorageStats:
        """Get current storage usage statistics.

        Returns:
            StorageStats with current disk usage information.
        """
        usage = shutil.disk_usage(self.workspace_path)
        ws_size = self._get_workspace_size()
        cache_size = self._get_cache_size()
        return StorageStats(
            total_bytes=usage.total,
            used_bytes=usage.used,
            free_bytes=usage.free,
            workspace_bytes=ws_size,
            cache_bytes=cache_size,
            repo_count=len(self._repos),
            max_workspace_bytes=self.limits.max_workspace_bytes,
            max_repo_bytes=self.limits.max_repo_bytes,
        )

    def ensure_free_space(self, required_bytes: Optional[int] = None) -> bool:
        """Ensure the workspace has sufficient free space.

        Triggers emergency cleanup if free space is below the required level.

        Args:
            required_bytes: Minimum free bytes required. Defaults to min_free_bytes limit.

        Returns:
            True if sufficient free space is available, False otherwise.
        """
        req = required_bytes or self.limits.min_free_bytes
        usage = shutil.disk_usage(self.workspace_path)
        if usage.free < req:
            self._emergency_cleanup()
            usage = shutil.disk_usage(self.workspace_path)
        return usage.free >= req

    def can_fetch(self, size_bytes: int) -> bool:
        """Check whether a repository of the given size can be fetched.

        Verifies both per-repo and total workspace limits.

        Args:
            size_bytes: Estimated size of the repository in bytes.

        Returns:
            True if the repository can be fetched within limits.
        """
        if size_bytes > self.limits.max_repo_bytes:
            return False
        usage = shutil.disk_usage(self.workspace_path)
        ws_usage = self._get_workspace_size()
        return (usage.free >= self.limits.min_free_bytes and
                ws_usage + size_bytes <= self.limits.max_workspace_bytes)

    def _get_workspace_size(self) -> int:
        total = 0
        for entry in os.scandir(self.workspace_path):
            if entry.is_dir(follow_symlinks=False):
                total += self._dir_size(entry.path)
            elif entry.is_file(follow_symlinks=False):
                total += entry.stat().st_size
        return total

    def _get_cache_size(self) -> int:
        cache_dir = os.path.join(self.workspace_path, ".cache")
        if os.path.isdir(cache_dir):
            return self._dir_size(cache_dir)
        return 0

    def _dir_size(self, path: str) -> int:
        total = 0
        for dirpath, _, filenames in os.walk(path):
            for fn in filenames:
                fp = os.path.join(dirpath, fn)
                try:
                    total += os.path.getsize(fp)
                except OSError:
                    pass
        return total

    def _emergency_cleanup(self):
        cache_dir = os.path.join(self.workspace_path, ".cache")
        if os.path.isdir(cache_dir):
            shutil.rmtree(cache_dir, ignore_errors=True)
        for repo_id in list(self._repos):
            rpath = os.path.join(self.workspace_path, repo_id)
            if os.path.isdir(rpath):
                try:
                    shutil.rmtree(rpath, ignore_errors=True)
                except Exception:
                    pass
        self._repos.clear()
        self._reserved.clear()
