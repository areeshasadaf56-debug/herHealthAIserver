# Database backups

The server copies both databases to `~/backups` once a day, on the first
request of the day (`db_backup.py`). The newest 7 copies of each are
kept:

| File | What it holds |
|---|---|
| `accounts-YYYY-MM-DD.db` | accounts, sessions, codes, premium, chat counts |
| `health-YYYY-MM-DD.db` | synced health profiles and diaries |

* On a day with no requests, no backup is made.
* If a backup fails, the reason is in the server's error log and it is
  tried again after an hour. The app keeps working.
* The copies are on the same machine as the originals. Download the
  newest pair now and then, and keep it private: it is real health data.
* A deleted account stays in the older copies until they rotate out,
  normally after 7 days.

* Once `HEALTH_DATA_KEY` is set, the health copies are encrypted and need
  that key to be restored. See [ENCRYPTION.md](ENCRYPTION.md).

## Restoring a copy

This replaces the live data with the data from that day. In a
PythonAnywhere Bash console, with the date you want:

```bash
cp ~/backups/accounts-2026-12-22.db ~/herHealthAIserver/accounts.db
cp ~/backups/health-2026-12-22.db ~/herHealthAIserver/app_deployment/health_profiles.db
```

Then press **Reload** on the **Web** tab. Accounts deleted since that day
come back with the copy, so delete them again.
