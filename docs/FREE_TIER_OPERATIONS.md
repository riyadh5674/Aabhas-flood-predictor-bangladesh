# Free-tier operations

**Status:** implemented, partially enabled  
**Last verified:** 2026-11-10  
**Scope:** keeping the public demo and live API current without paid infrastructure.

This document explains what runs automatically on free infrastructure, what still needs a human,
and the exact one-time setup. It is an operations guide for a **research prototype**; it is not
a claim that Aabhas is a fully operational government warning service.

> **Warning authority:** FFWC advisories always take precedence. External alert delivery is
> disabled (`notification.enabled = false`). No public warning is sent by this system.

---

## 1. What is live

| Surface | Host | Current behaviour |
| --- | --- | --- |
| Primary public website / PWA | **HF Static Space** | `riyadhuggy/aabhas-flood-outlook` serves a precomputed static snapshot. No cold start; updates only when snapshot is rebuilt and published. |
| Backup static website | **GitHub Pages** | Static snapshot mirror/fallback. |
| Live API + app | **Render free web service** | FastAPI + React, frozen D16. Sleeps after inactivity; first request ~60 s. |
| Model | frozen D16 | `models/final_v2/selected_model_v2.pkl` |
| Data refresh | **GitHub Actions** (opt-in) or Windows Task Scheduler | Implemented; scheduled workflow disabled until repository variables/secrets are set |

**No-FFWC-key closeout mode:** the system can be operated without `FFWC_INTERNAL_KEY`. In this mode,
FFWC observed-water-level automated catch-up is externally blocked and the app must surface
stale/degraded/missing-data states clearly; no fake forecasts.

---## 2. What runs automatically

### 2.1 HF Static Space - primary, always on

The primary public site is the Hugging Face Static Space `riyadhuggy/aabhas-flood-outlook`.
It serves static files only: the page stays up, but data changes only when the snapshot is
rebuilt and published with `scripts/deploy_static_space.py` (or the daily refresh/publish flow).

GitHub Pages remains a backup static mirror/fallback.

### 2.2 Render API — free, with cold starts

`render.yaml` defines a free Docker web service. Render injects `PORT`; the image contains the
frozen D16 model and a tracked 120-day feature slice, so the API works without secrets.

- Render free services **sleep after inactivity**. The first request can take ~60 s; subsequent
  requests are normal. `/health` is exempt from the app's rate limiter so Render probes work.
- The bundled slice does **not** update by itself. It is rebuilt with
  `scripts/build_demo_store.py --days 120` and shipped by redeploying.
- The API can optionally read the full HF feature dataset (`HF_FEATURE_DATASET` + `HF_TOKEN`)
  and discover new partitions with a 15-minute cache TTL. That is an override, not the default.

### 2.3 Daily refresh workflow — implemented but opt-in

`.github/workflows/refresh.yml`:

- schedule: **04:30 UTC = 10:30 Asia/Dhaka**, after FFWC publishes the previous day;
- also manual (`workflow_dispatch`) with an optional single `date` (otherwise a 30-day catch-up);
- runs `system/ops/refresh_and_publish.py --pull-raw --push-raw`;
- optionally POSTs a Render deploy hook and polls `/health`;
- opens or comments on a **“Daily data refresh failed”** issue on failure;
- **skipped until repository variable `AABHAS_REFRESH_ENABLED=true` is set**, so a fork without
  secrets stays green.

The active fallback today is the Windows Task Scheduler task described in `DEPLOYMENT.md`
(`daily_pipeline.py --catchup`). The GitHub Actions path exists for an always-on runner but is
not configured on this repository.

---

## 3. One-time setup for the daily refresh

Do this in **Settings → Secrets and variables → Actions**.

### 3.1 Repository secrets

| Secret | Required | Purpose |
| --- | --- | --- |
| `HF_TOKEN` | yes | read/write the private feature and raw datasets |
| `HF_FEATURE_DATASET` | yes | feature-store dataset, e.g. `username/aabhas-flood-features` |
| `HF_RAW_DATASET` | yes | raw-input mirror, e.g. `username/aabhas-flood-raw` |
| `RENDER_DEPLOY_HOOK` | optional | Render deploy hook URL; without it the workflow refreshes HF only |

### 3.2 Repository variables

| Variable | Required | Value |
| --- | --- | --- |
| `AABHAS_REFRESH_ENABLED` | yes, to enable the schedule | `true` |
| `AABHAS_HEALTH_URL` | optional | `https://aabhas-flood-predictor-xckw.onrender.com/health` |

### 3.3 Bootstrap the raw mirror once

From a machine that already has `data/raw`:

```powershell
$env:HF_TOKEN="hf_xxx"
$env:HF_RAW_DATASET="username/aabhas-flood-raw"
.\.venv\Scripts\python.exe system\ops\refresh_and_publish.py `
    --skip-pipeline --skip-features-upload --push-raw
```

Then trigger **Actions → Daily data refresh → Run workflow** manually once, with a known date
or blank for catch-up, and confirm the run succeeds and `/health` advances.

### 3.4 Enable the schedule

Set `AABHAS_REFRESH_ENABLED=true`. Until then, scheduled runs are skipped by design. Manual runs
still execute (the job condition allows `workflow_dispatch`).

---

## 4. Manual operations

### 4.1 Refresh data locally

```powershell
# full daily pipeline (source refresh -> features -> quality gate -> publish)
.\.venv\Scripts\python.exe system\ops\daily_pipeline.py
```

### 4.2 Rebuild the Render demo slice

```powershell
.\.venv\Scripts\python.exe scripts\build_demo_store.py --days 120
# commit the changed demo store, then redeploy the Render service
```

### 4.3 Rebuild and publish the static website

```powershell
# 1. snapshot from the local feature store
.\.venv\Scripts\python.exe system\deploy\build_static_snapshot.py

# 2. build for the GitHub Pages project sub-path
cd system\web
$env:VITE_AABHAS_STATIC_SNAPSHOT="true"
$env:AABHAS_BASE="/Aabhas-flood-predictor-bangladesh/"
$env:AABHAS_SOURCEMAP="false"
npm run build

# 3. publish dist/ to gh-pages
git -C ..\.. subtree push --prefix system\web\dist origin gh-pages
```

Alternatively run the **Publish static demo to GitHub Pages** workflow
(`.github/workflows/pages.yml`) from the Actions tab.

### 4.4 Verify a refresh

```powershell
# local quality gate
Get-Content system\data\processed\quality\<date>.json

# live API
curl https://aabhas-flood-predictor-xckw.onrender.com/health

# static snapshot
curl https://riyadh5674.github.io/Aabhas-flood-predictor-bangladesh/data/snapshot/health.json
```

Check that `latest_feature_date` advanced, `degraded` is false, and the source statuses are
`ok`. A stale date is a signal to rebuild the relevant surface, not to relabel old data as live.

---

## 5. Free-tier limits and honest constraints

| Constraint | Effect | Mitigation |
| --- | --- | --- |
| Render free sleep | ~60 s cold start; not suitable for latency-critical alerts | static GitHub Pages site for the public; keep API as a demo |
| Render free instance hours | one small always-on-ish service only | no separate worker; refresh runs in GitHub Actions or locally |
| GitHub Actions minutes | public repos are free; private repos have a monthly cap | daily run is short; `timeout-minutes: 120` is a ceiling, not typical use |
| HF dataset storage | free tier is sufficient for the partitioned store | large regenerable MI caches are not shipped |
| GitHub Pages | static only; no server-side API | precompute the snapshot; label freshness in the UI |
| No managed scheduler enabled | freshness depends on the local machine or the opt-in workflow | enable `refresh.yml` or keep Task Scheduler running |
| No secrets configured | `refresh.yml` skips scheduled runs | set the secrets/variables in §3 |
| Render demo slice is 120 days | live API is recent-current, not full history | rebuild the slice, or attach the full HF dataset |
| No external alert delivery | no public warning is sent | human review only; credentials remain disabled |

**Cost:** the public website and the Render demo are designed to run at **zero monthly cost**.
What is not free is the operational grade: managed always-on scheduling, guaranteed uptime,
external delivery, and named human duty cover.

---

## 6. Failure modes

| Symptom | Likely cause | Action |
| --- | --- | --- |
| `refresh.yml` scheduled run is skipped | `AABHAS_REFRESH_ENABLED` not set | set the variable to `true` |
| Refresh fails at “Validate refresh secrets” | missing `HF_TOKEN` / dataset names | add the secrets in §3 |
| Refresh fails in ingestion | FFWC/Open-Meteo/GloFAS outage, or a stale token | inspect the run log and the failure issue; retry with `--catchup` |
| `/health` shows `model_loaded: false` | missing model file in the image | check the Docker build and Render logs |
| `/health` shows `degraded: true` | a critical source is stale | check `sources` in `/health`; run the refresh |
| Static site shows old dates | snapshot not rebuilt/republished | run §4.3 |
| Render API shows an old date | bundled 120-day slice not rebuilt | run §4.2 and redeploy |
| First API request times out | free-tier cold start | retry after ~60 s |

---

## 7. Security and disclosure

- Never commit `HF_TOKEN`, SMTP passwords, webhook URLs or deploy hooks. Use GitHub secrets and
  Render environment variables.
- The public API is unauthenticated by design for the demo; it is rate-limited. Do not expose it
  as an operational warning endpoint without auth, monitoring and an agency agreement.
- The site and API must always show the research-prototype disclaimer. A stale snapshot must be
  labelled stale, never presented as a live forecast.
- The frozen test is closed. Operational refreshes must not re-open it or add test scores; see
  `reports/test_read_ledger.md`.

---

## 8. What remains for production (not free-tier)

1. Managed always-on scheduling with retries, locking and run summaries.
2. A named institutional partner, duty officer and external threshold sign-off
   (`docs/THRESHOLD_SIGN_OFF.md` §6.2).
3. Real SMTP/webhook delivery credentials and an escalation policy.
4. Paid always-on hosting (or an agency VM) with uptime monitoring.
5. A legal review of the public disclaimer and data licences.

Until those exist, the correct description is: **research prototype with free-tier public demos**,
not an operational flood-warning service.

---

*See also: `DEPLOYMENT.md`, `docs/THRESHOLD_SIGN_OFF.md`, `reports/test_read_ledger.md`,
`FLAWS.md` (O-01/O-02).*
