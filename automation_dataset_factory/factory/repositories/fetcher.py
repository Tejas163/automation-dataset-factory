import os
import shutil
import tempfile
import zipfile
import hashlib
import time
import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, List, Optional, Set
from urllib.parse import urlparse


class RepoSource(Enum):
    """Source type for repository fetching.

    Attributes:
        GIT: Remote git repository.
        LOCAL: Local filesystem directory.
        ZIP: Local ZIP archive.
        LIST: List of repository URLs.
    """
    GIT = "git"
    LOCAL = "local"
    ZIP = "zip"
    LIST = "list"


@dataclass
class RepoInfo:
    """Information about a fetched repository.

    Attributes:
        url: Original URL or path of the repository.
        source: Source type of the repository.
        branch: Git branch that was checked out.
        local_path: Local filesystem path.
        size_bytes: Size of the repository in bytes.
        license: Repository license identifier.
        stars: GitHub star count.
        hash: Content hash of the repository.
        name: Short name identifier for the repository.
    """
    url: str
    source: RepoSource = RepoSource.GIT
    branch: str = ""
    local_path: str = ""
    size_bytes: int = 0
    license: str = ""
    stars: int = 0
    hash: str = ""
    name: str = ""


@dataclass
class FetchResult:
    """Result of a repository fetch operation.

    Attributes:
        repo_path: Local path to the fetched repository.
        repo_info: Information about the fetched repository.
        success: Whether the fetch was successful.
        error: Error message if the fetch failed.
    """
    repo_path: str
    repo_info: RepoInfo
    success: bool
    error: str = ""


class RepositoryFetcher:
    def __init__(self, workspace_path: str, max_size_bytes: int = 2 * 1024 ** 3,
                 shallow_depth: int = 1, sparse_checkout: bool = True,
                 branches: Optional[List[str]] = None,
                 licenses: Optional[List[str]] = None,
                 exclude_licenses: Optional[List[str]] = None,
                 on_progress: Optional[Callable] = None,
                 max_retries: int = 3, retry_delay: float = 5.0):
        """Initialize the repository fetcher.

        Creates the workspace directory and configures fetch behavior.

        Args:
            workspace_path: Directory for storing fetched repositories.
            max_size_bytes: Maximum repository size in bytes.
            shallow_depth: Git shallow clone depth.
            sparse_checkout: Whether to enable sparse checkout.
            branches: List of git branches to try.
            licenses: List of allowed licenses.
            exclude_licenses: List of licenses to exclude.
            on_progress: Optional progress callback function.
            max_retries: Maximum fetch retry attempts.
            retry_delay: Delay in seconds between retries.
        """
        self.workspace_path = os.path.abspath(workspace_path)
        self.max_size_bytes = max_size_bytes
        self.shallow_depth = shallow_depth
        self.sparse_checkout = sparse_checkout
        self.branches = branches or ["main", "master"]
        self.licenses = licenses or []
        self.exclude_licenses = exclude_licenses or []
        self.on_progress = on_progress
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self._lock = threading.Lock()
        self._rate_limit_timestamps: List[float] = []
        os.makedirs(self.workspace_path, exist_ok=True)

    def fetch(self, url: str, source: RepoSource = RepoSource.GIT,
              branch: str = "", repo_hash: str = "") -> Optional[FetchResult]:
        """Fetch a repository from the given source.

        Retries on failure up to max_retries times with exponential backoff.

        Args:
            url: Repository URL or local path.
            source: Source type (git, local, or zip).
            branch: Specific git branch to check out.
            repo_hash: Optional expected repository hash.

        Returns:
            FetchResult with repository path and info, or None on failure.
        """
        for attempt in range(self.max_retries):
            try:
                return self._fetch_impl(url, source, branch, repo_hash)
            except Exception as e:
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay * (attempt + 1))
                    continue
                return FetchResult(repo_path="", repo_info=RepoInfo(url=url),
                                   success=False, error=str(e))

    def fetch_list(self, list_path: str) -> List[FetchResult]:
        """Fetch all repositories listed in a file.

        Loads URLs from the given file and fetches each one.

        Args:
            list_path: Path to a file with repository URLs, one per line.

        Returns:
            List of FetchResult objects for each repository.
        """
        results = []
        urls = self._load_repo_list(list_path)
        for url in urls:
            result = self.fetch(url)
            if result:
                results.append(result)
        return results

    def _fetch_impl(self, url: str, source: RepoSource, branch: str, repo_hash: str) -> FetchResult:
        self._rate_limit()
        repo_id = self._repo_id(url, source)
        repo_path = os.path.join(self.workspace_path, repo_id)

        if source == RepoSource.GIT:
            return self._fetch_git(url, repo_id, repo_path, branch)
        elif source == RepoSource.LOCAL:
            return self._fetch_local(url, repo_id, repo_path)
        elif source == RepoSource.ZIP:
            return self._fetch_zip(url, repo_id, repo_path)
        else:
            return FetchResult(repo_path="", repo_info=RepoInfo(url=url),
                               success=False, error=f"Unknown source: {source}")

    def _fetch_git(self, url: str, repo_id: str, repo_path: str, branch: str = "") -> FetchResult:
        if os.path.isdir(repo_path):
            return FetchResult(repo_path=repo_path,
                               repo_info=RepoInfo(url=url, source=RepoSource.GIT,
                                                  branch=branch or "main", name=repo_id),
                               success=True)
        branch_flag = f"--branch={branch or self.branches[0]}"
        depth_flag = f"--depth={self.shallow_depth}"
        cmd = f"git clone {depth_flag} {branch_flag} --single-branch {url} {repo_path}"
        ret = os.system(cmd)
        if ret != 0:
            for alt_branch in self.branches:
                if os.path.isdir(repo_path):
                    shutil.rmtree(repo_path, ignore_errors=True)
                alt_cmd = f"git clone --depth={self.shallow_depth} --branch={alt_branch} --single-branch {url} {repo_path}"
                if os.system(alt_cmd) == 0:
                    branch = alt_branch
                    ret = 0
                    break
        if ret != 0:
            shutil.rmtree(repo_path, ignore_errors=True)
            return FetchResult(repo_path="", repo_info=RepoInfo(url=url, source=RepoSource.GIT),
                               success=False, error=f"Failed to clone {url}")
        info = RepoInfo(url=url, source=RepoSource.GIT, branch=branch or self.branches[0],
                        name=repo_id, hash=self._compute_hash(repo_path))
        return FetchResult(repo_path=repo_path, repo_info=info, success=True)

    def _fetch_local(self, source_path: str, repo_id: str, repo_path: str) -> FetchResult:
        abs_source = os.path.abspath(source_path)
        if not os.path.isdir(abs_source):
            return FetchResult(repo_path="", repo_info=RepoInfo(url=source_path, source=RepoSource.LOCAL),
                               success=False, error=f"Local path not found: {abs_source}")
        if os.path.isdir(repo_path):
            shutil.rmtree(repo_path, ignore_errors=True)
        shutil.copytree(abs_source, repo_path, symlinks=False,
                        ignore=shutil.ignore_patterns(".git", "__pycache__", "node_modules"))
        info = RepoInfo(url=source_path, source=RepoSource.LOCAL,
                        name=repo_id, hash=self._compute_hash(repo_path))
        return FetchResult(repo_path=repo_path, repo_info=info, success=True)

    def _fetch_zip(self, zip_path: str, repo_id: str, repo_path: str) -> FetchResult:
        abs_zip = os.path.abspath(zip_path)
        if not os.path.isfile(abs_zip):
            return FetchResult(repo_path="", repo_info=RepoInfo(url=zip_path, source=RepoSource.ZIP),
                               success=False, error=f"ZIP not found: {abs_zip}")
        if os.path.isdir(repo_path):
            shutil.rmtree(repo_path, ignore_errors=True)
        os.makedirs(repo_path, exist_ok=True)
        with zipfile.ZipFile(abs_zip, "r") as zf:
            zf.extractall(repo_path)
        info = RepoInfo(url=zip_path, source=RepoSource.ZIP,
                        name=repo_id, hash=self._compute_hash(repo_path))
        return FetchResult(repo_path=repo_path, repo_info=info, success=True)

    def _repo_id(self, url: str, source: RepoSource) -> str:
        if source == RepoSource.LOCAL:
            return os.path.basename(os.path.normpath(url))
        if source == RepoSource.ZIP:
            return os.path.splitext(os.path.basename(url))[0]
        parsed = urlparse(url)
        path = parsed.path.strip("/")
        parts = path.replace(".git", "").split("/")
        return "_".join(parts[-2:]) if len(parts) >= 2 else parts[-1]

    def _compute_hash(self, path: str) -> str:
        hasher = hashlib.md5()
        paths = sorted(os.listdir(path)) if os.path.isdir(path) else []
        for name in paths[:100]:
            hasher.update(name.encode())
        return hasher.hexdigest()[:16]

    def _rate_limit(self):
        with self._lock:
            now = time.time()
            self._rate_limit_timestamps = [t for t in self._rate_limit_timestamps if now - t < 60]
            if len(self._rate_limit_timestamps) >= 30:
                sleep_time = 60.0 - (now - self._rate_limit_timestamps[0])
                if sleep_time > 0:
                    time.sleep(sleep_time)
            self._rate_limit_timestamps.append(now)

    def _load_repo_list(self, path: str) -> List[str]:
        urls = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    urls.append(line)
        return urls

    def check_size(self, url: str) -> int:
        """Check the size of a repository or archive.

        For remote git URLs, attempts a lightweight check. For local paths,
        calculates actual size.

        Args:
            url: Repository URL, local path, or archive path.

        Returns:
            Size in bytes, 0 for remote if check succeeds, -1 on failure.
        """
        if url.startswith("http") or url.startswith("git@"):
            cmd = f"git ls-remote {url} 2>nul"
            ret = os.system(cmd)
            return -1 if ret != 0 else 0
        if os.path.isfile(url):
            return os.path.getsize(url)
        if os.path.isdir(url):
            total = 0
            for dirpath, _, filenames in os.walk(url):
                for fn in filenames:
                    try:
                        total += os.path.getsize(os.path.join(dirpath, fn))
                    except OSError:
                        pass
            return total
        return -1
