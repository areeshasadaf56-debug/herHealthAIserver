"""Several workers starting at the same moment on the same database."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import main_flask


def test_workers_starting_together_can_all_update_the_database(monkeypatch, tmp_path):
    workers = 6
    barrier = Barrier(workers)

    def start(_):
        barrier.wait()
        main_flask._init_accounts_table()

    with ThreadPoolExecutor(workers) as pool:
        for round_ in range(20):  # without the lock most rounds fail
            monkeypatch.setattr(main_flask, "DB_PATH", str(tmp_path / f"{round_}.db"))
            list(pool.map(start, range(workers)))
