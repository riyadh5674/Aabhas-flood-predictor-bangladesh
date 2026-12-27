# 5-Minute Demo Script

For investors, agencies, NGOs and reviewers. The goal is to show **one real decision**
being made with Aabhas — not to tour every screen.

**Primary static demo:** https://riyadhuggy-aabhas-flood-outlook.static.hf.space/
**HF Space page:** https://huggingface.co/spaces/riyadhuggy/aabhas-flood-outlook
**Backup static mirror:** https://riyadh5674.github.io/Aabhas-flood-predictor-bangladesh/
**Live API + app:** https://aabhas-flood-predictor-xckw.onrender.com
**Local fallback:** see §6.

---

## Before you start

- Open the live demo in a desktop browser at 1440 px width or wider.
- **Warm the live API first:** open
  <https://aabhas-flood-predictor-xckw.onrender.com/health> about a minute before the
  demo. Render's free tier sleeps after inactivity; the first request can take
  30–60 s. The HF Static Space and GitHub Pages mirror have no cold start if you need
  a guaranteed fallback.
- The **static demo** is an archived precomputed D16 snapshot through
  **2026-11-10** (2,622 dates; 75 stations on the latest date, 127 in the 90-day
  trend window). It is not real-time and not an official flood warning. Use the
  **Archived Season Replay** on the Map page to scrub real dates; 2026-09-11 is a
  high-risk day in the archived season.
- The hosted **Render API** ships a **120-day** feature slice
  (2026-07-14 → 2026-11-05). The latest date is post-monsoon and mostly low risk;
  for the high-risk walkthrough select **2026-09-11** in the date picker
  (10 stations above Low, peak probability ≈ 0.99). Its `/health` currently reports
  `degraded` because GloFAS is stale without `FFWC_INTERNAL_KEY`; say so plainly.
- Have the repository open in a second tab.
- Optional: open `reports/phase43_final_evaluation.md` for the evidence Q&A.
- Say this once, early: *"This is a research prototype and decision-support tool, not an
  official warning service. FFWC advisories take precedence."*

---

## Minute 1 — The question

> "In Bangladesh, a warning usually tells a district that it might flood. A family,
> a union council or an NGO needs a different answer: *what is the chance that **our
> station** crosses its danger level in the next 48 hours?* Aabhas answers that at
> station level, with a probability and an explicit uncertainty trade-off."

Show the **Overview** page.

Point out:
- the **archived snapshot banner** and the **Inspect data provenance** button — open it
  to show per-source dates, freshness SLA, frozen D16 model identity and raw `health.json`,
- the horizon switch **24 / 48 / 72 h** (keys `1 / 2 / 3`),
- the national risk summary, division cards, and **My stations** watchlist,
- **Outlook briefing** — a data-derived, printable one-pager with the disclaimer.

Talking point: *"The first thing on screen is not a prediction — it is how fresh the
data is. A stale forecast is never presented as a live one."*

## Minute 2 — From country to station

Click **Map**. Play or scrub the **Archived Season Replay** to show how risk moved
across 90 real dates, then select a division to see its 30-day regional risk trend.
Pin a station with the bookmark button. Then click a high-risk station (or open
**Stations** and pick one).

On the station page, show:
- the probability trend,
- the current band (Low / Moderate / High / Very high),
- the plain-language guidance,
- the TreeSHAP model drivers (available on the live API build only).

Talking point: *"The band is not arbitrary. The threshold comes from an explicit
10-to-1 cost: a missed flood is treated as ten times worse than a false alarm. That is
a policy choice, and it is visible in the product and the config."*

## Minute 3 — Why the number is credible

Open the **Model** page.

Show:
- horizon-specific thresholds and expected recall / precision,
- calibration evidence,
- the frozen model identity.

Then switch to the repository and show:

```powershell
.\.venv\Scripts\python.exe tests\run_tests.py          # 89/89
.\.venv\Scripts\python.exe scripts\freeze_results.py --check   # 13/13
```

Talking point: *"The test period was opened once. Every later analysis records zero
test reads. That is why the number is believable — and you can run the checks yourself."*

## Minute 4 — The operational workflow

On the **live API build** (Render or local full stack), open **Alerts**. On the
static snapshot this workflow is intentionally absent — no drafts or approvals are
fabricated without the inference API.

Show:
- how a band change becomes a **draft** alert,
- the **human approval** step,
- the **hash-chained audit log**.

Talking point: *"We deliberately do not auto-publish public warnings. A duty officer
reviews the draft, approves it, and the system records who approved what and when.
External delivery is disabled by configuration until a partner signs off on thresholds."*

Mention the failure story briefly:

> "In October a hard-coded date in three data fetchers silently degraded 42 of 110
> features for three weeks. We found it, documented it, and rebuilt the pipeline around
> a mandatory quality gate and per-source freshness telemetry. That incident is why the
> product shows freshness so prominently."

## Minute 5 — The ask

> "The model and public experience are complete and reproducible. What is missing is
> operational: an `FFWC_INTERNAL_KEY` to automate the daily observed-water-level
> catch-up, one institutional pilot, a managed deployment, and a named duty officer to
> approve alerts. We are looking for a pilot partner and US$150k–350k for a 12-month
> plan. The details are in `docs/PITCH.md`."

Close on the live link and the repository.

---

## 6. Local fallback

If the public demo is unavailable:

```powershell
# Full stack (API + web)
.\.venv\Scripts\python.exe -m system.api.run_api --port 8000
# in a second terminal:
cd system\web
npm run dev
# open http://localhost:5173

# Static snapshot only (no API)
cd system\web
$env:VITE_AABHAS_STATIC_SNAPSHOT="true"
npm run dev
```

Docker:

```bash
docker compose up --build
# web: http://localhost:5173
# api: http://localhost:8000/health
```

---

## 7. Likely questions

**"Is this an official warning service?"**
No. It is a decision-support prototype. The UI, README and API all state this. FFWC
remains the authority.

**"How do you know the model is not leaking?"**
The splits use a 7-day embargo and station-disjoint folds. Label-window columns are
banned as features and asserted absent in tests. The frozen-test history is disclosed in
`reports/test_read_ledger.md`: programme-level six exposures/two full model reads, with MI-6
as the valid headline. Any future read must be pre-registered and added to the ledger.

**"Why not deep learning?"**
We ran a fair DL rematch on identical features, budgets and seeds. It did not beat the
gradient-boosting model, so the DL queue was closed. The comparison is committed in
`reports/mi7_report.md`.

**"What happens when data is stale?"**
The quality gate fails the date, `/health` marks the source degraded, and the UI shows
an aging/stale banner. The pipeline does not silently serve an old forecast as current.

**"How does this become a business?"**
Pilot-funded deployments with agencies/NGOs, then API subscriptions and data licensing.
The honest answer today is that the model is validated and the revenue model is not yet.

**"What is the biggest risk?"**
Institutional trust, not model accuracy. That is why the product is built around human
approval, auditability and freshness rather than automatic public alerts.

---

## 8. Reset / troubleshooting

- **Page shows an old date:** the static demo ships an archived snapshot through
  2026-11-10; check the freshness banner and provenance inspector. Rebuild with
  `python system/deploy/build_static_snapshot.py --trend-days 90` and redeploy
  (see `docs/NO_KEY_DEMO_RUNBOOK.md`).
- **Map does not load:** reload once; the service worker caches the boundary files.
  Hard-refresh (`Ctrl+Shift+R`) clears a stale shell.
- **Local API port in use:** set `AABHAS_API=http://127.0.0.1:<port>` before
  `npm run dev`, or start `python -m system.api.run_api --port <port>` separately.
- **No `.venv`:** create it with `py -3.13 -m venv .venv` and install
  `requirements.txt`.
