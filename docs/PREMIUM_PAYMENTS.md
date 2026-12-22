# Wellness Saheli Premium

## Free vs Premium

| Feature | Free | Premium |
| --- | --- | --- |
| Period and cycle tracking, predictions, calendar | ✓ | ✓ |
| Health diary, mood and symptom logging | ✓ | ✓ |
| PCOS check, endometriosis checker, protection guide, Learn | ✓ | ✓ |
| Reminders, app lock, discreet notifications, Kali's pop-ups | ✓ | ✓ |
| Patterns the phone finds in your logs (on the "Saheli noticed" card) | ✓ | ✓ |
| Doctor report preview (what the doctor will see) | ✓ | ✓ |
| Chat with Saheli | 15 replies a day | Unlimited |
| Saheli's weekly insights (AI write-up of your patterns) | 🔒 | ✓ |
| Doctor report PDF (create and share) | 🔒 | ✓ |

Messages that sound like a crisis are always answered, even after the
free daily chats are used up: first with up to 10 more AI replies
(`CRISIS_CHAT_EXTRA_PER_DAY`), then with a fixed reply that lists
helplines and doesn't use the AI quota.

## Where it is enforced

* **Server** (`herHealthAIserver/premium.py`): `/insights` answers 402
  `premium_required` for free accounts; `/chat` answers 429 `chat_limit`
  after `FREE_CHAT_PER_DAY` replies (default 15). These can't be
  bypassed by changing the app.
* **App** (`lib/services/premium_service.dart`): reads `GET /premium`
  and locks the doctor report PDF (made on the phone) and the weekly
  insights button, showing a "See Premium" card instead.

## Payments are not live yet

Until real billing is connected:

* "Get Premium" explains that payments aren't set up and offers
  **Demo Premium (testing only)**: a switch that turns Premium on or off
  for free through `POST /premium/demo`.
* The server only allows that switch while `PREMIUM_DEMO_ENABLED=1`.
  It is **off by default**. While it is on, any signed-in user can give
  themselves Premium, so turn it on only to test and then remove it.
  Turning it off also ends Premium that was switched on this way.

## What's needed for real payments

1. **Decide prices and plans.** The app shows preview prices
   (Rs 499 a month, Rs 3,999 a year) in `kPremiumPlans`
   (`lib/screens/premium_screen.dart`).
2. **Android: Google Play Billing.**
   * Google Play Console: a paid developer account and a merchant
     (payments) profile.
   * Create two subscription products, e.g. `premium_monthly` and
     `premium_yearly`.
   * Create a Google Cloud service account with access to the Play
     Developer API, so the server can check purchases.
3. **iPhone: Apple In-App Purchase.**
   * Apple Developer Program membership, with the Paid Apps agreement,
     banking and tax forms signed in App Store Connect.
   * Create the same two auto-renewable subscriptions.
   * An App Store Server API key for the server.
   * Apple requires In-App Purchase for digital subscriptions in iOS
     apps, so Stripe can't be used there.
4. **Web (optional): Stripe.** A Stripe account, two Prices, and
   Stripe Checkout plus a webhook that tells the server when someone
   pays or cancels.
5. **App code.** Add the `in_app_purchase` package and write a
   `PaymentProvider` (see `premium_service.dart`) that:
   * starts the store purchase for the chosen plan, then
   * sends the receipt or purchase token to `POST /premium/verify_purchase`.

   Set `PremiumService.instance.payments` to it at app start.
6. **Server code.** In `premium.py` → `verify_purchase()`:
   * check the token with Google, Apple or Stripe, then call
     `grant(user_id, plan, platform)`;
   * handle renewals and cancellations, using store notifications
     (Google Real-time Developer Notifications, App Store Server
     Notifications, Stripe webhooks) to call `grant` or `revoke`.
7. **Check the demo is off** (`PREMIUM_DEMO_ENABLED` not set), and add
   "Restore purchases" and "Manage subscription" links on the Premium
   page, which both stores require.
