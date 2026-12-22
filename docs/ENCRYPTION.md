# Encrypted health data on the server

Profiles, diaries and period dates in `health_profiles.db` are encrypted
with a key that only the server's settings hold (`field_crypto.py`). A
copied database or backup is unreadable without it. Names, emails and
password hashes in `accounts.db` are not covered.

## Turning it on

1. In a PythonAnywhere Bash console, make a key:

   ```bash
   cd ~/herHealthAIserver && python3 field_crypto.py
   ```

2. **Save the key first** in a password manager, or on paper in a safe
   place. **If the key is lost, everyone's server data is lost. Nobody can
   recover it.**
3. On the **Web** tab open the *WSGI configuration file* and add this under
   the `GROQ_API_KEY` line (it must be above `from main_flask import app`):

   ```python
   os.environ["HEALTH_DATA_KEY"] = "the key"
   ```

4. Save and press **Reload**. The data already stored is encrypted now, all
   of it or none.
5. Open the server's address in a browser. It must say
   `"health_data_encryption": "on"`.

| It says | Meaning |
|---|---|
| `on` | Everything stored is encrypted. |
| `off` | No key is set, so data is stored as plain text, as before. |
| `error` | The key is wrong or missing, or `cryptography` isn't installed. No data is lost; the app keeps new entries on the phone. Fix it and reload. The *Error log* on the Web tab says why. |

If the log says `run: pip install cryptography`, open a console with
*Start a console in this virtualenv* on the Web tab and run that.

## Backups

- Backups made **after** this are encrypted. Restoring one needs the key
  that was in use that day, so never throw an old key away while you keep
  its backups. Don't store the key next to the backups.
- Backups made **before** are plain text. The daily ones disappear after 7
  newer copies. Delete older or hand-made copies yourself once you have
  checked that the app works.
- Restoring an old plain backup works: it is encrypted at the next reload.

## Changing the key

Put the new key first and keep the old one after a comma:
`"new-key,old-key"`. New saves use the new key and both can be read. A
profile is moved to the new key when it is next saved, so keep the old key.
