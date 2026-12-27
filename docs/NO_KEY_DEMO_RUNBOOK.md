# No-FFWC-Key Public Demo Runbook

**Status as of 2026-12-27:** polished public **research prototype / precomputed snapshot demo**.
It is **not real-time** and **not an official flood warning service**.

This runbook covers everything that can be completed, verified, and published **before**
`FFWC_INTERNAL_KEY` arrives. The frozen D16 model is unchanged; no forecasts are invented,
and the model is not retrained or re-tuned.

---

## 1. What the public demo shows

| Surface | URL | Status |
| --- | --- | --- |
| Primary — HF Static Space | https://huggingface.co/spaces/riyadhuggy/aabhas-flood-outlook | Live, precomputed D16 snapshot |
| Backup — GitHub Pages | https://riyadh5674.github.io/Aabhas-flood-predictor-bangladesh/ | Live, same snapshot and UI |
| API — Render | https://aabhas-flood-predictor-xckw.onrender.com/health | Live D16 inference on refreshed 120-day slice (2026-07-14 → 2026-11-10), but `/health` **degraded** because `glofas` source is stale without `FFWC_INTERNAL_KEY` |

The public snapshot contains **2,622 dates (2017-01-01 → 2026-11-10)**, **75 stations with
predictions on the latest date**, and **127 stations in the 90-day trend window**, scored by
the frozen **D16** artifact (`FULL_V2`, 110 features, LightGBM 24/48 h, XGBoost 72 h).

On 2026-12-27 that latest feature date is **47 days behind**, so the UI explicitly labels
the site as an archived precomputed snapshot (`Precomputed snapshot — not real-time`) and
tells visitors to follow FFWC and local authorities for current conditions. No synthetic
values are substituted when data is missing.

### What works in this mode
- Interactive map, division/district aggregation, station pages, 30-day trend charts.
- **Archived Season Replay** (90-day timeline scrubber with play/pause), **My Stations**
  local watchlist, **Data Provenance Inspector**, **Outlook Briefing** with printable
  one-pager, and regional 30-day risk sparklines.
- Frozen thresholds and all four risk bands (Low, Watch, High, Very high) at 24/48/72 h.
- Preparedness guidance, About/FAQ, Bengali interface option, offline service worker.
- Verified frozen evidence: `89/89` Python tests, `24/24` frontend tests, `13/13` frozen
  evidence checks. Frozen test PR-AUC `0.7708` vs persistence `0.6675`; ECE `0.0031`.

### What does *not* work yet
- **Authoritative automated FFWC observed-water-level catch-up** — blocked until
  `FFWC_INTERNAL_KEY` is provided.
- **Daily feature refresh** — the local daily pipeline failed on `2026-11-27..2026-12-26`
  (`Final matrix: 0 rows x 112 cols`, `Feature quality gate: empty feature frame`, exit 1).
  Source telemetry (`system/data/processed/source_status/2026-12-26.json`) is OK, but the
  feature store's newest partition remains `2026-11-10`.
- **Automated CI daily refresh** — `.github/workflows/refresh.yml` is opt-in/disabled until
  `AABHAS_REFRESH_ENABLED=true` and HF secrets are configured.
- **External alert delivery** — `notification.enabled = false`. `docs/THRESHOLD_SIGN_OFF.md`
  covers internal research prototype use only; external agency sign-off and delivery
  credentials are still required.

---

## 2. Rebuild and publish the static demo (no key required)

Run from the repository root in PowerShell. The local feature store already contains
`date=2026-11-10`; when new local partitions become available the same commands pick them up.

```powershell
# 1. Refresh snapshot metadata, 90-day trend files and replay.json (no re-scoring if no new dates)
.\.venv\Scripts\python.exe system\deploy\build_static_snapshot.py --trend-days 90 --incremental --rebuild-trends

# 2. Check snapshot honesty metadata
Get-Content system\web\public\data\snapshot\health.json -Raw
# Expected notice: "Precomputed model guidance from a static snapshot. Not real-time and not an official flood warning."

# 3. Typecheck, test and build the static frontend
cd system\web
$env:VITE_AABHAS_STATIC_SNAPSHOT = "true"
$env:AABHAS_SOURCEMAP = "false"
npm run typecheck
npm run test
npm run build
cd ..\..

# 4. Verify the published bundle matches, then upload changed files only
Get-Content system\web\dist\data\snapshot\health.json -Raw
.\.venv\Scripts\python.exe scripts\deploy_static_space.py --dry-run
.\.venv\Scripts\python.exe scripts\deploy_static_space.py --changed-only
```

`deploy_static_space.py` needs `HF_TOKEN` or a local `huggingface_hub` login. `index.html` is
uploaded last so the Space keeps serving the previous build until all data files are in place.

### GitHub Pages backup

```powershell
cd system\web
$env:VITE_AABHAS_STATIC_SNAPSHOT = "true"
$env:AABHAS_BASE = "/Aabhas-flood-predictor-bangladesh/"
$env:AABHAS_SOURCEMAP = "false"
npm run build
cd ..\..
# Publish system\web\dist to the gh-pages branch (see DEPLOYMENT.md § GitHub Pages)
git -C ..\.. subtree push --prefix system\web\dist origin gh-pages
```

Rebuild with `$env:AABHAS_BASE = "/"` afterwards if you want local `system\web\dist` to
match the HF Static Space root deployment.

### Render demo slice (optional)

The hosted API uses the bundled 120-day slice in `system/data/demo/model_ready`. To align it
with the snapshot latest date:

```powershell
.\.venv\Scripts\python.exe scripts\build_demo_store.py --days 120
```

Commit and push that slice only when you intend to trigger a Render redeploy. Even after
redeploy, the API will still report `status: degraded` and `latest_feature_age_days > 0`
until authoritative FFWC data catch-up works; do not remove that honesty signal.

---

## 3. Verification checklist

```powershell
.\.venv\Scripts\python.exe tests\run_tests.py
.\.venv\Scripts\python.exe scripts\freeze_results.py --check
cd system\web; npm run typecheck; npm run test; npm run build; cd ..\..
```

Then check the live surfaces:
- `https://riyadhuggy-aabhas-flood-outlook.static.hf.space/data/snapshot/health.json`
- `https://riyadh5674.github.io/Aabhas-flood-predictor-bangladesh/data/snapshot/health.json`
- `https://aabhas-flood-predictor-xckw.onrender.com/health`

Both static `health.json` files must report `status: "snapshot"`,
`latest_feature_date: "2026-11-10"` (or newer after a real refresh), and the static-snapshot
notice above. The built JS bundle must contain the `Precomputed snapshot — not real-time`
banner, and the map/data note must say `archived snapshot, not real-time or an official warning`.

---

## 4. What unlocks after `FFWC_INTERNAL_KEY` arrives

1. Provide `FFWC_INTERNAL_KEY` in the environment (and in the Render/CI secrets), never in
   source control; keep the static public bundle free of secrets.
2. Run authoritative FFWC observed-water-level catch-up and confirm the daily feature
   quality gate (`system/data/processed/quality/latest.json`) passes on current dates.
3. Rebuild the static snapshot from the new partitions and republish both static surfaces.
4. Re-check the freshness banner: with a current feature date it will stop showing the
   archived-snapshot/days-behind warning.
5. Enable the opt-in GitHub Actions daily refresh (`AABHAS_REFRESH_ENABLED=true`,
   `HF_TOKEN`, `HF_FEATURE_DATASET`, `HF_RAW_DATASET` secrets) once the pipeline is green.
6. Only for **official/national** use: agency threshold sign-off, duty-officer workflow,
   `notification.enabled = true` with delivery credentials, and SLA-backed hosting.

---

## 5. Rules to keep true at all times

- Never invent forecasts or replace a failed fetch with synthetic values.
- Never present the archived snapshot or a stale/degraded API as live official warnings.
- Keep the prototype disclaimer visible in the UI and in published metadata.
- Keep D16 frozen and `reports/test_read_ledger.md` closed; do not cite retracted D17/V4.
