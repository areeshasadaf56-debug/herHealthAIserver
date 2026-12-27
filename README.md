# Wellness Saheli server

The Python (Flask) server behind the [Wellness Saheli app](https://github.com/areeshasadaf56-debug/herHealthAI).
It handles accounts, saves each user's encrypted health data, runs the PCOS model and the
contraception checker, and passes Saheli's chats to the AI.

Live at <https://areeshasadaf56.pythonanywhere.com>. Opening that address shows whether the server
is running, whether encryption is on, and which email service it uses.

## Run it on your computer

Needs Python 3.13.

```bash
python -m venv venv
venv\Scripts\activate            # Windows
source venv/bin/activate         # Mac or Linux
pip install -r requirements.txt
python main_flask.py             # http://localhost:8080
```

On Windows you can double-click `setup_and_run.bat` instead. To see email codes in the answer
instead of sending real emails, set `AUTH_DEV_MODE=1`. **Never set that on the live server.**

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

GitHub runs them on every pull request.

## Settings

On PythonAnywhere these go in the WSGI configuration file, above `from main_flask import app`.
Never put real values in this repository.

| Setting | Needed for | More |
|---|---|---|
| `GROQ_API_KEY` | Saheli's chat and weekly insights | [console.groq.com](https://console.groq.com) |
| `HEALTH_DATA_KEY` | Encrypting stored health data. Losing it loses the data | [ENCRYPTION.md](docs/ENCRYPTION.md) |
| `BREVO_API_KEY`, `EMAIL_FROM` | Sending sign-up and reset codes | [EMAIL_SETUP.md](docs/EMAIL_SETUP.md) |
| `CONTACT_EMAIL` | The contact address on the privacy and account deletion pages | below |
| `FREE_CHAT_PER_DAY` | Free chat limit (default 15) | [PREMIUM_PAYMENTS.md](docs/PREMIUM_PAYMENTS.md) |
| `PREMIUM_DEMO_ENABLED` | Free Premium for testing. Leave unset on the live server | [PREMIUM_PAYMENTS.md](docs/PREMIUM_PAYMENTS.md) |

## Update the live server

In a PythonAnywhere Bash console:

```bash
cd ~/herHealthAIserver && git pull && touch /var/www/areeshasadaf56_pythonanywhere_com_wsgi.py
```

Then open the live address above and check that `status` is `ok`. If `requirements.txt` changed, run
`pip install --user -r requirements.txt` first.

## Public pages

| Page | Used for |
|---|---|
| `/privacy` | Privacy policy address for Google Play and the App Store |
| `/delete-account` | Account deletion address for Google Play |

Set `CONTACT_EMAIL` before submitting the app, so both pages show a way to reach you.

## Routes

| Route | What it does |
|---|---|
| `POST /signup`, `/signin`, `/logout` | Accounts and sessions |
| `POST /verify_email/request`, `/verify_email/confirm`, `/reset_password` | Emailed 6-digit codes |
| `DELETE /account` | Deletes the account and everything in it |
| `GET`, `PUT`, `DELETE /profile/<user_id>` | Encrypted health profile |
| `GET`, `PUT /cycle` | Period dates and daily logs |
| `POST /predict` | PCOS screening estimate (not a diagnosis) |
| `GET /conditions`, `/methods_reference`, `/effectiveness`, `POST /eligibility` | Contraception checker |
| `POST /chat`, `/insights` | Saheli AI |
| `GET /premium` | Free or Premium status |

## Folders

| Folder | What it holds |
|---|---|
| `app_deployment/` | The trained model the server uses |
| `data/`, `src/`, `research/`, `results/` | Datasets, training scripts and comparisons. Not used by the live server |
| `templates/` | The public pages |
| `docs/` | Setup guides |
| `tests/` | Automatic tests |
