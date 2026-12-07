# Cyberastryx web

The Cyberastryx site: landing page, sign-in, a user dashboard and an admin
console. React 19 + Vite + Tailwind CSS 4, with Recharts for the charts.

The design came from a Figma Make prototype in which every figure was sample
data. Here the screens are wired to the real API and the n8n webhook.

## Run

```bash
npm install        # first time only
npm run dev        # http://127.0.0.1:5173
```

Then:

1. **Create the first admin** on the machine running the API (once):

   ```bash
   python spam_detection/manage_users.py add you@example.com --name "Your Name" --admin
   ```

   It asks for a password. Use the same `CYBERASTRYX_STATE_DIR` as the API
   server, if you set one.
2. **Sign in** with that email and password. The API's address is under
   **Settings**; it defaults to `127.0.0.1:8000`.
3. Add the other people under **Admin → Users**, and connect each person's
   inbox there (see `spam_detection/N8N_INTEGRATION.md`).

`npm run build` type-checks and writes a static site to `dist/`, which any
static file server can host.

## What is live

| Screen | Where the data comes from |
|---|---|
| Dashboard, Analytics | `GET /v1/stats` — the API's prediction log |
| Analyze Email | `POST /v1/classify` (with `explain`), `/v1/check-link`, `/v1/check-image`; the Yes/No buttons call `POST /feedback` |
| Inbox Scanner | `GET /v1/inbox/scan`: the API reads the account's own connected Gmail (`/v1/gmail/*`), or else calls its copy of the n8n workflow; its Spam / Not spam buttons call `POST /feedback` |
| Prediction History, Alerts, Profile | this browser's own history (see below) |
| Reports | CSV/JSON generated in the browser from the above |
| Admin → Dashboard, Predictions, Analytics, API Monitoring | `/v1/stats`, `/v1/keys`, `/health` |
| Sign-in, Profile, Admin → Users | `/auth/*` and `/admin/users` — accounts stored by the API |
| Admin → System Logs, Notifications | `/admin/logs`, `/admin/notifications` — the API's event log |
| Admin → Dataset, ML Model | `/v1/model`, `/feedback/stats`, `/feedback/history`; Retrain calls `POST /feedback/retrain` |

## What is not

- **Password reset by email** and **sign-in with Google**. Cyberastryx sends no
  email; an admin sets a new password under Admin → Users, or with
  `manage_users.py passwd`.
- **Pricing** on the landing page is part of the design; there is no paid
  product.

## Accounts

Accounts are kept by the API in `users.db` (SQLite, in the state directory),
with passwords hashed using scrypt. Signing in returns a session token that
the site sends with every request; it lasts a day, or 30 days with "Keep me
signed in".

- **Roles.** A *user* can analyze mail, scan the inbox, see analytics and send
  corrections. An *admin* can also manage accounts, see API keys and retrain
  the model. The API enforces this, not the page.
- **Who can join.** Sign-up is closed by default: admins add people under
  Admin → Users. Start the API with `--open-signup` to let anyone who can
  reach it create a *user* account. Nobody can make themselves an admin.
- **Safeguards.** Five wrong passwords lock an email for 15 minutes.
  Suspending an account or setting a new password signs it out everywhere.
  The last active admin cannot be demoted, suspended or deleted.
- **API keys are separate.** n8n, the browser extension and scripts keep using
  `sk-spam-…` keys from `generate_key.py`; the site no longer needs one.
- **One inbox per account.** On their first visit the site asks each person
  to give access to their own Gmail, and scans their inbox once they do (or
  later, with **Connect Gmail** in the Inbox Scanner). Scans read only that
  Gmail. An
  account without one falls back to an n8n workflow copy set by an admin. Dashboard and Analytics figures are that
  account's own; admins see everyone's. Predictions logged before this existed
  show to admins only.

## Where things are kept

Everything the site remembers is in this browser's `localStorage`:

- `cyberastryx.settings` — API address
- `cyberastryx.history.<id>.<email>` — the last 500 analyses of one account,
  with subject lines. Each account on the browser has its own list. The API's
  own log deliberately stores no email text, so subjects can only come from
  here, and they never leave the browser. (History from before accounts
  existed, under `cyberastryx.history`, is no longer shown.)
- `cyberastryx.session` — your session token and account details. Signing
  out ends the session on the server too.

## Verdicts

The model outputs two labels, spam and not-spam. The site shows three verdicts,
using the same rule the n8n workflow applies before it labels anything as spam
(`src/lib/verdict.ts`):

- **Spam** — label is spam, confidence ≥ 85% and spam probability ≥ 99%
- **Suspicious** — label is spam, but below that bar
- **Safe** — label is not-spam

## Layout

```
src/
├── lib/
│   ├── api.ts        API client, inbox scan, error diagnosis
│   ├── settings.ts   connection settings and the signed-in session
│   ├── history.ts    local history, CSV export, formatting
│   ├── verdict.ts    the verdict rule and its colours
│   └── store.ts      localStorage-backed shared state
└── components/
    ├── shared/ui.tsx           cards, badges, loaders, the sample-data banner
    ├── landing/LandingPage.tsx
    ├── auth/AuthPage.tsx
    ├── user/UserDashboard.tsx
    └── admin/AdminDashboard.tsx
```
