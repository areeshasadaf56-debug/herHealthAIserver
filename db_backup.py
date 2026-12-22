"""
db_backup.py

Copies the SQLite databases to a backup folder once a day.

PythonAnywhere's free plan has no scheduled tasks, so the server does it
itself: the first request of the day triggers the backup, after its
response has been sent. A failed backup is logged and tried again an
hour later; it never affects the request.

Files are named like the ones the manual ~/backup.sh script makes
(accounts-2026-12-22.db, health-2026-12-22.db), and the newest 7 of each
are kept. They go to ~/backups, or to BACKUP_DIR if that is set.

Several workers may start the same backup at once. That is harmless:
each writes its own temporary file and renames it into place when it is
complete, so a dated file is always a whole, checked copy.

How to restore one: docs/BACKUPS.md.
"""

import logging
import os
import re
import sqlite3
import tempfile
import threading
import time
from contextlib import closing
from datetime import date
from pathlib import Path

import auth_utils
import health_profile_api

KEEP = 7
RETRY_SECONDS = 60 * 60  # wait this long after a failed backup
MAX_BACKUP_SECONDS = 5  # give up if a database stays locked this long

log = logging.getLogger(__name__)

_lock = threading.Lock()
_done_on = None  # the date this worker last saw a complete backup for
_retry_at = 0.0  # time.monotonic() before which not to try again


def init_app(app) -> None:
    """Makes every request to `app` check whether today's backup is due."""

    @app.after_request
    def _schedule_backup(response):
        # Runs once the response has been sent, so nobody waits for it.
        # Not a background thread: PythonAnywhere doesn't run those.
        response.call_on_close(backup_if_due)
        return response


def backup_if_due() -> None:
    """Makes today's backup unless it already exists. Never raises."""
    global _done_on, _retry_at
    today = date.today()
    if _done_on == today or time.monotonic() < _retry_at:
        return
    if not _lock.acquire(blocking=False):
        return  # another thread is on it
    try:
        if _back_up_all(today):
            _done_on = today
        else:
            _retry_at = time.monotonic() + RETRY_SECONDS
    finally:
        _lock.release()


def _back_up_all(today: date) -> bool:
    """Backs up each database that has no copy for `today` yet. One
    failing doesn't stop the others. True if all of them have a copy."""
    sources = {
        "accounts": auth_utils.DB_PATH,
        "health": health_profile_api.DB_PATH,
    }
    ok = True
    for name, source in sources.items():
        try:
            folder = _backup_dir()
            target = folder / f"{name}-{today.isoformat()}.db"
            if not target.exists():
                _copy_database(source, target)
                _delete_old(folder, name)
        except Exception:
            log.exception("Daily backup of the %s database failed", name)
            ok = False
    return ok


def _backup_dir() -> Path:
    folder = Path(os.environ.get("BACKUP_DIR") or "~/backups").expanduser()
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    return folder


def _copy_database(source: str, target: Path) -> None:
    """Copies `source` with SQLite's online backup, which is safe while
    other requests are writing to it."""
    deadline = time.monotonic() + MAX_BACKUP_SECONDS

    def stop_if_too_slow(_status, _remaining, _total):
        # Without this, backup() waits forever for a locked database.
        if time.monotonic() > deadline:
            raise TimeoutError(f"{source} stayed locked")

    # mkstemp makes the file readable by its owner only.
    fd, temp = tempfile.mkstemp(prefix=f".{target.stem}-", suffix=".tmp", dir=target.parent)
    os.close(fd)
    try:
        # mode=rw: fail if the database is missing instead of creating it.
        uri = Path(source).resolve().as_uri() + "?mode=rw"
        with closing(sqlite3.connect(uri, uri=True)) as src, closing(sqlite3.connect(temp)) as dst:
            src.backup(dst, progress=stop_if_too_slow)
            result = dst.execute("PRAGMA quick_check").fetchone()[0]
            if result != "ok":
                raise sqlite3.DatabaseError(f"backup of {source} is damaged: {result}")
        os.replace(temp, target)
    except BaseException:
        Path(temp).unlink(missing_ok=True)
        raise


def _delete_old(folder: Path, name: str) -> None:
    """Keeps the newest KEEP dated copies of one database. Files with any
    other name are left alone."""
    dated = re.compile(rf"{name}-\d{{4}}-\d{{2}}-\d{{2}}\.db")
    copies = sorted(p for p in folder.iterdir() if dated.fullmatch(p.name))
    for old in copies[:-KEEP]:
        old.unlink(missing_ok=True)
