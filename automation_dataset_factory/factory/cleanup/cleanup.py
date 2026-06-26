import os
import shutil
import threading
from typing import Optional, Set


class RepositoryCleanup:
    def __init__(self, workspace_path: str, cleanup_on_exit: bool = True):
        self.workspace_path = os.path.abspath(workspace_path)
        self.cleanup_on_exit = cleanup_on_exit
        self._active_repos: Set[str] = set()
        self._lock = threading.Lock()

    def track(self, repo_path: str):
        with self._lock:
            self._active_repos.add(repo_path)

    def untrack(self, repo_path: str):
        with self._lock:
            self._active_repos.discard(repo_path)

    def remove(self, repo_path: str) -> bool:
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
        removed = 0
        for rp in repo_paths:
            if self.remove(rp):
                removed += 1
        return removed

    def cleanup_all(self) -> int:
        with self._lock:
            repos = list(self._active_repos)
            self._active_repos.clear()
        return self.remove_batch(repos)

    def cleanup_workspace(self) -> int:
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
        return self.cleanup_workspace()
