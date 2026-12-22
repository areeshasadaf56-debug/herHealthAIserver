"""The daily database backup made by the server itself."""

import multiprocessing
import os
import sqlite3
from datetime import date

import pytest

import auth_utils
import db_backup
import health_profile_api

TODAY = date.today().isoformat()
TODAYS_FILES = [f"accounts-{TODAY}.db", f"health-{TODAY}.db"]


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """An empty backup folder, with no backup made yet today."""
    path = tmp_path / "backups"
    monkeypatch.setenv("BACKUP_DIR", str(path))
    monkeypatch.setattr(db_backup, "_done_on", None)
    monkeypatch.setattr(db_backup, "_retry_at", 0.0)
    return path


def names(folder):
    return sorted(p.name for p in folder.iterdir())


def test_first_request_of_the_day_makes_the_backup(folder, make_user, client):
    make_user(email="saved@example.com")
    with client.get("/") as r:
        assert r.status_code == 200
        assert not folder.exists()  # not before the response is sent
    assert names(folder) == TODAYS_FILES
    conn = sqlite3.connect(folder / TODAYS_FILES[0])
    assert conn.execute("SELECT email FROM accounts").fetchall() == [("saved@example.com",)]
    conn.close()


def test_only_one_backup_a_day(folder, monkeypatch):
    db_backup.backup_if_due()
    before = [(folder / n).stat().st_mtime_ns for n in TODAYS_FILES]
    db_backup.backup_if_due()
    monkeypatch.setattr(db_backup, "_done_on", None)  # a restarted worker
    db_backup.backup_if_due()
    assert [(folder / n).stat().st_mtime_ns for n in TODAYS_FILES] == before


def test_keeps_the_newest_seven_and_leaves_other_files_alone(folder):
    folder.mkdir()
    for day in range(1, 11):
        (folder / f"accounts-2020-01-{day:02}.db").touch()
    (folder / "accounts-before-update.db").touch()
    (folder / "notes.txt").touch()
    db_backup.backup_if_due()
    assert names(folder) == sorted(
        [f"accounts-2020-01-{day:02}.db" for day in range(5, 11)]
        + TODAYS_FILES + ["accounts-before-update.db", "notes.txt"]
    )


def test_failed_backup_never_breaks_a_request(folder, client, monkeypatch, tmp_path):
    (tmp_path / "a_file").touch()
    monkeypatch.setenv("BACKUP_DIR", str(tmp_path / "a_file"))
    with client.get("/") as r:
        assert r.status_code == 200

    # Not tried again on every request, but tried again later.
    monkeypatch.setenv("BACKUP_DIR", str(folder))
    db_backup.backup_if_due()
    assert not folder.exists()
    monkeypatch.setattr(db_backup, "_retry_at", 0.0)
    db_backup.backup_if_due()
    assert names(folder) == TODAYS_FILES


def test_one_missing_database_does_not_stop_the_other(folder, monkeypatch, tmp_path):
    missing = tmp_path / "missing.db"
    monkeypatch.setattr(auth_utils, "DB_PATH", str(missing))
    db_backup.backup_if_due()
    assert names(folder) == [TODAYS_FILES[1]]
    assert not missing.exists()


def test_damaged_database_does_not_replace_good_copies(folder, monkeypatch, tmp_path):
    folder.mkdir()
    good = [f"health-2020-01-{day:02}.db" for day in range(1, 8)]
    for name in good:
        (folder / name).touch()
    damaged = tmp_path / "damaged.db"
    damaged.write_bytes(b"not a database" * 1000)
    monkeypatch.setattr(health_profile_api, "DB_PATH", str(damaged))
    db_backup.backup_if_due()
    assert names(folder) == [TODAYS_FILES[0]] + good


def test_gives_up_on_a_locked_database(folder, monkeypatch):
    monkeypatch.setattr(db_backup, "MAX_BACKUP_SECONDS", 0.3)
    conn = sqlite3.connect(auth_utils.DB_PATH, isolation_level=None)
    conn.execute("BEGIN EXCLUSIVE")
    try:
        db_backup.backup_if_due()
    finally:
        conn.execute("ROLLBACK")
        conn.close()
    assert names(folder) == [TODAYS_FILES[1]]


def _worker(barrier):
    barrier.wait()
    db_backup.backup_if_due()
    os._exit(0 if db_backup._done_on == date.today() else 1)


def test_several_workers_at_once(folder):
    ctx = multiprocessing.get_context("fork")
    barrier = ctx.Barrier(6)
    workers = [ctx.Process(target=_worker, args=(barrier,)) for _ in range(6)]
    for w in workers:
        w.start()
    for w in workers:
        w.join(30)
    assert [w.exitcode for w in workers] == [0] * 6
    assert names(folder) == TODAYS_FILES
    for name in TODAYS_FILES:
        conn = sqlite3.connect(folder / name)
        assert conn.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        conn.close()
