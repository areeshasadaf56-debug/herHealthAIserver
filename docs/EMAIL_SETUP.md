# Sending the app's emails through Brevo

Verification and password-reset codes are sent by [Brevo](https://www.brevo.com),
free for 300 emails a day. Until `BREVO_API_KEY` is set, the server keeps
using the old SMTP (Gmail) settings, so nothing stops working meanwhile.

1. **Make an email address for the app,** for example a new Gmail account
   just for Wellness Saheli. Don't use your personal one: part of it can
   show in the emails.
2. **Create a free Brevo account** at <https://www.brevo.com>.
3. **Add the sender.** In Brevo: *Settings → Senders, Domains, IPs →
   Senders → Add a sender*. Name `Wellness Saheli`, email the address from
   step 1. Brevo emails a 6-digit code to it; type the code in.
4. **Make an API key.** *Settings → SMTP & API → API keys → Generate a new
   API key*. It starts with `xkeysib-` and is shown once. Treat it like a
   password.
5. **Turn off IP blocking for API keys.** *Settings → Security → Authorized
   IPs*: in the *API keys* row, if it says *Activated*, click *Deactivate
   for API*. PythonAnywhere's address changes, so with blocking on, emails
   would suddenly stop.
6. **Tell the server.** On PythonAnywhere's **Web** tab open the *WSGI
   configuration file* and add these lines right under the `GROQ_API_KEY`
   line (they must be above `from main_flask import app`):

   ```python
   os.environ["BREVO_API_KEY"] = "xkeysib-..."
   os.environ["EMAIL_FROM"] = "the address from step 3"
   ```

   Save, then press **Reload** on the Web tab.
7. **Check the setting.** Open the server's address in a browser. It should
   say `"email_service": "brevo"`. If it says `smtp`, the server still uses
   the old Gmail settings: `BREVO_API_KEY` is missing. If it says `error`,
   `EMAIL_FROM` is missing.
8. **Test it:** in the app tap *Forgot password* and ask for a code. Check
   the spam folder too.
9. When it works, delete the `SMTP_...` lines from the WSGI file and delete
   the old App Password at <https://myaccount.google.com/apppasswords>.

If no email comes, open the *Server log* on the Web tab and look for a line
starting with `Brevo`. It gives Brevo's own reason.

**Later, with your own domain:** Brevo can't send as `@gmail.com`, so it
replaces the address with one of its own ending in `t-sender-sib.com`.
The name still shows as "Wellness Saheli". With a domain of your own, add it
under *Senders, Domains, IPs → Domains* and set `EMAIL_FROM` to an address
on it; emails then come from you and land in spam less often.
