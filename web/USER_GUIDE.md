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

1. **Sign in** with any name and email (see "Sign-in" below).
2. Open **Settings**, paste an API key from `python generate_key.py`, and click
   **Save & test**. The addresses default to the API on `127.0.0.1:8000` and
   the n8n webhook on `localhost:5678`.

`npm run build` type-checks and writes a static site to `dist/`, which any
static file server can host.

## What is live

| Screen | Where the data comes from |
|---|---|
| Dashboard, Analytics | `GET /v1/stats` — the API's prediction log |
| Analyze Email | `POST /v1/classify` (with `explain`), `/v1/check-link`, `/v1/check-image`; the Yes/No buttons call `POST /feedback` |
| Inbox Scanner | the n8n workflow's `cyberastryx-scan` webhook |
| Prediction History, Alerts, Profile | this browser's own history (see below) |
| Reports | CSV/JSON generated in the browser from the above |
| Admin → Dashboard, Predictions, Analytics, API Monitoring | `/v1/stats`, `/v1/keys`, `/health` |
| Admin → Dataset, ML Model | `/v1/model`, `/feedback/stats`, `/feedback/history`; Retrain calls `POST /feedback/retrain` |

## What is not

- **Sign-in.** There is no account backend. Any details are accepted, nothing
  is checked or sent anywhere, and the two-factor and password-reset screens
  are design previews. The name and email you type are kept in this browser so
  the dashboard can show them. Do not treat the admin console as protected:
  what actually guards the API is its API key.
- **Admin → Users, System Logs, Notifications** show invented sample rows and
  say so on the page. Nothing exists behind them yet.
- **Pricing** on the landing page is part of the design; there is no paid
  product.

## Where things are kept

Everything the site remembers is in this browser's `localStorage`:

- `cyberastryx.settings` — API address, API key, webhook address
- `cyberastryx.history` — the last 500 analyses, with subject lines. The API's
  own log deliberately stores no email text, so subjects can only come from
  here, and they never leave the browser.
- `cyberastryx.session` — the name and email from sign-in

## Verdicts

The model outputs two labels, spam and not-spam. The site shows three verdicts,
using the same rule the n8n workflow applies before it archives anything
(`src/lib/verdict.ts`):

- **Spam** — label is spam, confidence ≥ 85% and spam probability ≥ 99%
- **Suspicious** — label is spam, but below that bar
- **Safe** — label is not-spam

## Layout

```
src/
├── lib/
│   ├── api.ts        API client, inbox scan, error diagnosis
│   ├── settings.ts   connection settings and the demo session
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
