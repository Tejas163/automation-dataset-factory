import os
import shutil
import threading
from typing import Optional, Set


class RepositoryCleanup:
    def __init__(self, workspace_path: str, cleanup_on_exit: bool = True):
        """Initialize the repository cleanup manager.

        Args:
            workspace_path: Path to the workspace directory.
            cleanup_on_exit: Whether to clean up all repos on exit.
        """
        self.workspace_path = os.path.abspath(workspace_path)
        self.cleanup_on_exit = cleanup_on_exit
        self._active_repos: Set[str] = set()
        self._lock = threading.Lock()

    def track(self, repo_path: str):
        """Add a repository path to the active tracking set.

        Args:
            repo_path: Filesystem path to the repository.
        """
        with self._lock:
            self._active_repos.add(repo_path)

    def untrack(self, repo_path: str):
        """Remove a repository path from the active tracking set.

        Args:
            repo_path: Filesystem path to the repository.
        """
        with self._lock:
            self._active_repos.discard(repo_path)

    def remove(self, repo_path: str) -> bool:
        """Remove a repository from disk and untrack it.

        Args:
            repo_path: Filesystem path to the repository.

        Returns:
            True if the removal was successful, False otherwise.
        """
        if not repo_path or not os.path.exists(repo_path):
            return True
        try:
            if os.path.isdir(repo_path):
                shutil.rmtree(repo_path, ignore_errors=True)
            elif os.path.isfile(repo_path):
                os.remove(repo_path)
            self.untrack(repo_path)
            return True
        except Exception:
            return False

    def remove_batch(self, repo_paths: list) -> int:
        """Remove multiple repositories from disk.

        Args:
            repo_paths: List of filesystem paths to remove.

        Returns:
            Number of successfully removed repositories.
        """
        removed = 0
        for rp in repo_paths:
            if self.remove(rp):
                removed += 1
        return removed

    def cleanup_all(self) -> int:
        """Remove all currently tracked repositories.

        Clears the active repository set after removal.

        Returns:
            Number of repositories removed.
        """
        with self._lock:
            repos = list(self._active_repos)
            self._active_repos.clear()
        return self.remove_batch(repos)

    def cleanup_workspace(self) -> int:
        """Remove all directories and files in the workspace.

        Scans the workspace directory and removes all contents.

        Returns:
            Number of items removed.
        """
        removed = 0
        if os.path.isdir(self.workspace_path):
            for entry in os.scandir(self.workspace_path):
                if entry.is_dir(follow_symlinks=False):
                    if self.remove(entry.path):
                        removed += 1
                elif entry.is_file(follow_symlinks=False):
                    try:
                        os.remove(entry.path)
                        removed += 1
                    except Exception:
                        pass
        return removed

    def emergency_cleanup(self) -> int:
        """Perform an emergency cleanup of the entire workspace.

        Delegates to cleanup_workspace for immediate space reclamation.

        Returns:
            Number of items removed.
        """
        return self.cleanup_workspace()
