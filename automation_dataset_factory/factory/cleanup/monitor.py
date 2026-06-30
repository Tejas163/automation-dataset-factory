import os
import shutil
import time
import threading
from dataclasses import dataclass
from enum import Enum
from typing import Optional


class DiskStatus(Enum):
    """Disk space status levels.

    Attributes:
        OK: Sufficient disk space available.
        LOW: Below minimum free space threshold.
        CRITICAL: Below pause threshold, processing should halt.
    """
    OK = "ok"
    LOW = "low"
    CRITICAL = "critical"


@dataclass
class DiskInfo:
    """Information about current disk status.

    Attributes:
        total_bytes: Total disk capacity in bytes.
        used_bytes: Used disk space in bytes.
        free_bytes: Free disk space in bytes.
        free_gb: Free disk space in gigabytes.
        used_pct: Percentage of disk used.
        status: Current DiskStatus level.
    """
    total_bytes: int = 0
    used_bytes: int = 0
    free_bytes: int = 0
    free_gb: float = 0.0
    used_pct: float = 0.0
    status: DiskStatus = DiskStatus.OK


class DiskMonitor:
    def __init__(self, workspace_path: str, min_free_gb: float = 2.0,
                 pause_threshold_gb: float = 1.0, check_interval_s: float = 5.0):
        """Initialize the disk monitor.

        Args:
            workspace_path: Path to the workspace to monitor.
            min_free_gb: Minimum free space in GB before warning.
            pause_threshold_gb: Free space threshold in GB that triggers pause.
            check_interval_s: Interval in seconds between disk checks.
        """
        self.workspace_path = os.path.abspath(workspace_path)
        self.min_free_gb = min_free_gb
        self.pause_threshold_gb = pause_threshold_gb
        self.check_interval_s = check_interval_s
        self._paused = threading.Event()
        self._paused.clear()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self):
        """Start the background disk monitoring thread.
        """
        if self._thread is None:
            self._stop.clear()
            self._thread = threading.Thread(target=self._monitor_loop, daemon=True)
            self._thread.start()

    def stop(self):
        """Stop the background disk monitoring thread.
        """
        self._stop.set()
        self._paused.clear()
        if self._thread:
            self._thread.join(timeout=3)
            self._thread = None

    def check(self) -> DiskInfo:
        """Check current disk space status.

        Returns:
            DiskInfo with current usage statistics and status level.
        """
        try:
            usage = shutil.disk_usage(self.workspace_path)
            free_gb = usage.free / (1024 ** 3)
            used_pct = (usage.used / usage.total) * 100 if usage.total > 0 else 0

            if free_gb < self.pause_threshold_gb:
                status = DiskStatus.CRITICAL
            elif free_gb < self.min_free_gb:
                status = DiskStatus.LOW
            else:
                status = DiskStatus.OK

            return DiskInfo(
                total_bytes=usage.total,
                used_bytes=usage.used,
                free_bytes=usage.free,
                free_gb=round(free_gb, 2),
                used_pct=round(used_pct, 1),
                status=status,
            )
        except Exception:
            return DiskInfo(status=DiskStatus.OK)

    def wait_if_low(self) -> bool:
        """Check disk and signal pause if space is low or critical.

        Returns:
            True if processing should pause, False otherwise.
        """
        info = self.check()
        if info.status in (DiskStatus.LOW, DiskStatus.CRITICAL):
            self._paused.set()
            return True
        return False

    def resume_if_ok(self) -> bool:
        """Check disk and clear pause signal if space is OK.

        Returns:
            True if processing was resumed, False if still low.
        """
        info = self.check()
        if info.status == DiskStatus.OK:
            self._paused.clear()
            return True
        return False

    def is_paused(self) -> bool:
        """Check whether processing is currently paused.

        Returns:
            True if paused due to low disk space.
        """
        return self._paused.is_set()

    def wait_until_resumed(self, timeout: Optional[float] = None):
        """Block until disk space is OK again or timeout expires.

        Args:
            timeout: Maximum time in seconds to wait.
        """
        self._paused.wait(timeout=timeout)

    def _monitor_loop(self):
        while not self._stop.is_set():
            info = self.check()
            if info.status == DiskStatus.OK and self._paused.is_set():
                self._paused.clear()
            elif info.status in (DiskStatus.LOW, DiskStatus.CRITICAL) and not self._paused.is_set():
                self._paused.set()
            time.sleep(self.check_interval_s)
