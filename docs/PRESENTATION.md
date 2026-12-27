# Aabhas — Presentation Guide

**Station-level probabilistic flood outlook for Bangladesh**

> Use this as the script and handout for a 5–10 minute presentation.
> Every number below is traceable to the repository. The live public demo is a
> **research prototype**, not an official warning service.

**Live public site:** https://riyadhuggy-aabhas-flood-outlook.static.hf.space/
**HF Space page:** https://huggingface.co/spaces/riyadhuggy/aabhas-flood-outlook
**Source code:** https://github.com/riyadh5674/Aabhas-flood-predictor-bangladesh
**Backup static mirror:** https://riyadh5674.github.io/Aabhas-flood-predictor-bangladesh/

---

## 0. The 30-second version

> “Aabhas answers one question at one place: **what is the chance that this river
> station crosses its danger level in the next 24, 48 or 72 hours?**
> It uses open hydrological data, a frozen machine-learning model, and an explicit
> 10-to-1 cost rule — a missed flood is treated as ten times worse than a false alarm.
> The output is a calibrated probability, a risk band, and plain-language guidance.
> It is a decision-support prototype; FFWC remains the official authority.”

If you only remember five things:

1. **Problem:** warnings are usually district-level and deterministic; people need station-level probability.
2. **Product:** map + station pages + alerts + model transparency + API/PWA.
3. **Model:** frozen **D16** — LightGBM for 24/48 h, XGBoost for 72 h, 110 features.
4. **Proof:** frozen-test PR-AUC **0.7708** vs **0.6675** persistence; beats persistence on **21/21** test points.
5. **Honesty:** it is not an official warning service; stale data is shown as stale; public alert delivery is disabled by design.

---

## 1. The term “SPP/Dev”

> **Terminology note:** the repository does **not** use “SPP/Dev” as a formal acronym.
> In this guide it means the **software product/project development** side of the work:
> how the idea was scoped, built, tested, deployed and operated.
> If your course or team uses “SPP/Dev” for a specific template, keep the heading and
> map the same content into that template.

### What “SPP” covers here

| SPP activity | What was actually done |
|---|---|
| Problem definition | Station-level flood probability in Bangladesh, 24/48/72 h ahead |
| Scope | 153 FFWC stations mapped; 133 stations in the modelling network |
| Requirements | Probability, risk band, freshness, explainability, human-approved alerts |
| Architecture | Data sources → ingestion → features → model → API/static snapshot → React PWA |
| Milestones | Research phases → model freeze → product build → public demo → operations |
| Risk register | Leakage, stale data, false alarms, overclaiming, single maintainer, liability |
| Governance | Frozen test ledger, threshold sign-off, approval-gated alerts |

### What “Dev” covers here

| Dev activity | What was actually done |
|---|---|
| Data engineering | Incremental ingestion from FFWC, ERA5-Land, GloFAS, NASA POWER, ESA WorldCover |
| Feature engineering | 110 `FULL_V2` features across weather, hydrology, geography, soil, discharge, network |
| Model development | 24 candidate models compared fairly; D16 selected and frozen |
| Backend | FastAPI inference service with `/health`, `/predict`, `/thresholds`, `/alerts` |
| Frontend | React 19 + TypeScript + Vite PWA, map, station pages, bilingual UI |
| Testing | 89 Python tests + 24 frontend tests + 13/13 frozen-evidence checks |
| Deployment | Static snapshot on Hugging Face, live API on Render, Docker option |
| Operations | Daily refresh, freshness checks, quality gate, degraded-state handling |

**One-line explanation for the audience:**

> “SPP/Dev here is not just ‘coding the website’. It is the full product discipline:
> define the decision, build the data and model pipeline, test it, ship it, and operate
> it honestly when data is late or missing.”

---

## 2. The problem

Bangladesh sits at the confluence of the **Ganges, Brahmaputra and Meghna**. Around
**173 million people** live in one of the most flood-exposed deltas on earth.

Today, a warning often says:

> “This district may flood.”

But a family, union council, school, clinic, NGO or logistics team needs:

> “What is the chance that **our station** crosses its danger level in the next
> **24 / 48 / 72 hours** — and how confident is that number?”

### The gap

| Today | Why it hurts |
|---|---|
| District-level warnings | A household cannot tell whether its own river gauge is at risk |
| Binary/deterministic forecasts | No way to express uncertainty or trade off misses vs false alarms |
| Short lead time | Evacuation, shelter opening and asset pre-positioning need 48–72 h |
| Fragmented data | Rain, upstream discharge, soil moisture and gauge levels live in different systems |
| Brittle trust | One silent data outage can degrade a forecast without anyone noticing |

**Speaker note:** “The question is not ‘will Bangladesh flood?’ It is ‘what should *this*
community do, based on *this* river gauge, in the next three days?’”

---

## 3. The product

**Aabhas** is a web application and API that returns:

> **P(flood at station X within 24 / 48 / 72 h), with a risk band and the drivers behind it.**

### Product surfaces

| Surface | What the user sees |
|---|---|
| **Overview** | National situation, horizon switch (24/48/72 h), freshness banner, top-risk stations |
| **Risk map** | Division/district shading + station markers, filterable by risk band |
| **Station directory** | All stations, sortable by probability/band, searchable |
| **Station detail** | Probability trend, current band, danger level, model drivers, plain-language action |
| **Alerts** | Model signals, draft → human approval → audit trail; no automatic public warning |
| **Model page** | Frozen model identity, thresholds, recall/precision/F1, calibration evidence |
| **About** | What the numbers mean and what they do not mean |
| **API / PWA** | Integration endpoints; installable, offline shell, English + Bengali |

### The user experience in one sentence

> “Open the map, pick your area, see your station’s probability and band, read what it
> means, and check how fresh the data is before acting.”

---

## 4. What is happening here? The end-to-end system

This is the “system story” slide. Walk left to right.

```
External data
   ↓
Ingestion (incremental, idempotent)
   ↓
Feature engineering (110 FULL_V2 features)
   ↓
Quality gate (freshness, nulls, schema, row count)
   ↓
Frozen D16 model (no retraining at runtime)
   ↓
Decision layer (probability → threshold → 4 risk bands)
   ↓
Delivery (FastAPI OR static snapshot → React PWA)
   ↓
Alert workflow (draft → human approval → audit)
```

### Step 1 — Data sources

| Source | What it provides | Why it matters |
|---|---|---|
| **FFWC** | Station water levels + danger levels | The local river state and the official danger threshold |
| **Open-Meteo ERA5-Land** | Rainfall, temperature, soil | Recent weather and wetness |
| **Copernicus GloFAS** | Transboundary river discharge | Upstream water coming from outside Bangladesh |
| **NASA POWER** | Soil moisture | How wet the catchment already is |
| **ESA WorldCover** | Land cover | Terrain/land-use context |
| **geoBoundaries** | Administrative boundaries | Map and district/division aggregation |

### Step 2 — Ingestion

- Fetchers are **incremental**: re-running a date should produce the same result.
- Raw data is cached; processed data is partitioned by date.
- Per-source freshness is written to `source_status/<date>.json`.

### Step 3 — Feature engineering

The model uses **110 features** (`FULL_V2`), grouped into:

| Group | Examples | What it captures |
|---|---|---|
| Hydrology | `wl_dist_to_danger`, `wl_pct_danger`, `wl_rise_1d` | How close the river is to danger and which way it is moving |
| Weather | `precip_mm`, seasonality | Recent rainfall and time of year |
| Rain history | `rain_1d`, `rain_7d`, `rain_30d` | Accumulated wetness |
| Geography | latitude, longitude, district frequency | Where the station is |
| Network | `nb3_*`, `nb5_*`, upstream features | Neighbouring/upstream stations |
| Soil wetness | `ps_wet_*` | Catchment saturation |
| GloFAS | `gf_up_ratio`, lagged discharge | Upstream flood wave |
| Memory/API | `api_07`, `api_09` | Antecedent precipitation index |
| Interactions | `ix_updis_x_wlrise` | Combined upstream + local signals |

### Step 4 — Quality gate

The gate checks:

- source freshness,
- null shares,
- schema and row count,
- required columns and feature completeness.

**Rule:** if the data is not good enough, the date fails the gate. The system shows
**stale/degraded/missing**, not a fake forecast.

### Step 5 — Model

- **D16** is frozen: `models/final_v2/selected_model_v2.pkl`
- SHA-256 is recorded in `system/config/model_config.json`.
- Runtime inference never retrains or reweights.
- Per-horizon family:
  - **24 h:** LightGBM
  - **48 h:** LightGBM
  - **72 h:** XGBoost

### Step 6 — Decision layer

The model outputs a probability. The system converts it into a **risk band**
using a threshold derived from an explicit cost rule:

```
cost = 10 × (missed flood) + 1 × (false alarm)
```

So a missed flood is treated as **ten times worse** than a false alarm. That is a
**policy choice**, not a hidden default.

Four bands:

| Band | Meaning | Example action |
|---|---|---|
| **Low** | Routine awareness | Keep up with local conditions |
| **Moderate / Watch** | Conditions may need attention | Check official updates |
| **High** | Take the signal seriously | Review household/community plan |
| **Very high** | Prepare to act | Follow official instructions |

### Step 7 — Delivery

Two modes, same frozen model:

1. **Live API mode** — FastAPI serves predictions and metadata; React app calls it.
2. **Static snapshot mode** — precomputed predictions + trends are served as JSON;
   no server, no cold start, works on Hugging Face / GitHub Pages.

The current public site uses **static snapshot mode** because it is always on and
does not need an FFWC API key.

### Step 8 — Alerts and governance

- A band change can create a **draft** alert.
- A human duty officer must **approve** it.
- The system records **who approved what and when** in an audit trail.
- External delivery is **disabled by configuration** until a partner signs off on
  thresholds and operating procedures.

**Speaker note:** “We deliberately did not automate public warnings. Trust is the
hard part, not the model.”

---

## 5. The model and the results

### 5.1 What D16 is

| Property | Value |
|---|---|
| Name | **D16** |
| Family | Per-horizon gradient boosting |
| Features | **FULL_V2, 110 columns** |
| Target | `P(flood at station within horizon)` |
| Frozen artefact | `models/final_v2/selected_model_v2.pkl` |
| Config | `system/config/model_config.json` |
| Seed | `20261008` |

### 5.2 Headline results

| Evidence | Result |
|---|---:|
| Validation PR-AUC (`val_2022`, horizon mean) | **0.9574** |
| Validation by horizon (24/48/72 h) | **0.9708 / 0.9565 / 0.9450** |
| Frozen-test PR-AUC (2023–2026, horizon mean) | **0.7708** |
| Persistence baseline (D7) on the same test | **0.6675** |
| Test points where D16 beats persistence | **21 / 21** |
| Test PR-AUC by horizon (24/48/72 h) | **0.8362 / 0.7690 / 0.7071** |
| Out-of-fold calibration error (ECE) | **0.0031** |
| Spatial robustness points vs persistence | **63 / 63** |
| Automated tests | **89 Python + 24 frontend** |
| Frozen-evidence checks | **13 / 13** |
| Dataset | **200,665 station-days**, **133 stations**; **2,622 feature dates**, **153 stations** mapped |

### 5.3 Operational results at the chosen thresholds

| Horizon | Recall | Precision | False-alarm rate | Missed flood rows (D16 / D7) |
|---|---:|---:|---:|---:|
| 24 h | **0.918** | 0.549 | 0.451 | **234 / 474** |
| 48 h | **0.903** | 0.388 | 0.612 | **342 / 762** |
| 72 h | **0.856** | 0.351 | 0.649 | **602 / 1,242** |

Pooled across horizons:

- D16 misses **1,178** flood rows; D7 misses **2,478** → **−52.5%**.
- Event recall on the frozen test: **0.929 / 0.966 / 0.966** (D16) vs
  **0.861 / 0.913 / 0.891** (D7).

**How to explain the trade-off:**

> “At a 10-to-1 cost ratio, the system is deliberately tuned to catch floods. That
> means high recall, but also many false alarms. Precision of 0.35–0.55 is the
> expected price of not missing events. This is a policy choice the user can see.”

### 5.4 Risk bands

The deployed bands are derived from the cost-optimal warning threshold, not arbitrary
percentiles. The **very-high** band is especially informative:

| Horizon | Very-high band starts at | Observed flood rate in that band | Lift vs base rate |
|---|---:|---:|---:|
| 24 h | 0.434 | **90.1%** | **17.7×** |
| 48 h | 0.530 | **90.0%** | **15.2×** |
| 72 h | 0.552 | **90.0%** | **13.7×** |

**Plain-language version:** “When the model puts a station in the top band, about
9 out of 10 validation rows in that band were floods. Most days are in the low band,
where the flood rate is below 0.2%.”

### 5.5 Why the model is credible

| Check | What it protects against |
|---|---|
| **7-day embargo** between train/validation/test | Temporal leakage |
| **Station-disjoint spatial folds** | Memorising station identity |
| **Banned label-window features** | Using the answer as an input |
| **Frozen test ledger** | Repeated “peeking” at the test set |
| **Cost-derived thresholds** | Hidden policy choices |
| **Calibration (ECE 0.0031)** | Probabilities that look confident but are wrong |
| **Robustness slices** | A good average hiding a bad subgroup |
| **Ablation** | Claiming a feature helps when it does not |

### 5.6 Explainability

Using exact TreeSHAP on D16 validation rows:

| Driver group | Share of 24 h attribution |
|---|---:|
| **Hydrology** (water level vs danger) | **64.0%** |
| Geography | 8.4% |
| Station network | 6.1% |
| Weather | 4.7% |
| GloFAS discharge | 4.6% |
| Interactions | 4.1% |
| Soil wetness | 4.1% |
| Water-level memory/API | 2.4% |
| Rain history | 1.5% |

Top feature: **`wl_dist_to_danger`** — how far the river is from its danger level.
No label-window/leakage columns appear in the top-20 at any horizon.

**Speaker note:** “The model is not a black box that learned the calendar. It learned
that the river’s distance from danger, and whether it is rising, are the dominant
signals. That is physically sensible.”

### 5.7 What the ablation shows

Holding the learner fixed and changing only the input:

| Added information | Mean PR-AUC gain |
|---|---:|
| Rainfall history | +0.0101 |
| Geography | +0.3131 |
| **Hydrology** | **+0.4702** |
| Station network | +0.0009 |

**Takeaway:** hydrology is the main signal. Geography matters. Rainfall history helps
a little. The network adds almost nothing once local hydrology is present.

### 5.8 Why not deep learning?

A fair comparison used identical features, budgets, seeds and metric code.

- The best deep model did **not** beat the gradient-boosting model.
- Deep models missed the persistence floor by **0.10–0.14** on the hardest spatial fold.
- The deep-learning queue was closed; **D16 remains champion**.

**Speaker note:** “We did not avoid deep learning because it is hard. We tested it
fairly, and it lost. That is a result, not an opinion.”

---

## 6. The live demo — what to show and say

### Before you start

- Open: **https://riyadhuggy-aabhas-flood-outlook.static.hf.space/**
- If the welcome card appears, click **Explore Aabhas** or **Skip introduction**.
- Say this once, early:
  > “This is a research prototype and decision-support tool, not an official warning
  > service. FFWC advisories take precedence.”

### Minute 1 — Overview

Show:

- the horizon switch **24 / 48 / 72 h**,
- the **freshness banner**,
- national summary and top-risk stations.

Say:

> “The first thing on screen is not a prediction — it is how fresh the data is.
> A stale forecast is never presented as a live one.”

### Minute 2 — Map → station

Click **Risk map**, then a station. Or open **Stations** and pick one.

Show:

- probability trend,
- current band,
- danger level and record high,
- recommended action.

Say:

> “The band is not arbitrary. The threshold comes from an explicit 10-to-1 cost.
> That is a policy choice, and it is visible in the product and the config.”

### Minute 3 — Model page

Show:

- frozen model identity,
- horizon-specific thresholds,
- recall / precision / F1,
- calibration evidence.

Say:

> “The model page exists so a duty officer can sanity-check the number before acting.”

### Minute 4 — Alerts

Show:

- model signals,
- draft → approval workflow,
- audit trail.

Say:

> “We deliberately do not auto-publish public warnings. A human reviews the draft,
> approves it, and the system records who approved what and when.”

### Minute 5 — Close

Say:

> “The model and system are complete and reproducible. What is missing is operational:
> one institutional pilot, a managed deployment, and a named duty officer.
> The next step is a pilot, not more code.”

### Current live snapshot (as of 2 December 2026)

| Item | Value |
|---|---|
| Status | `snapshot` |
| Model | **D16** |
| Latest feature date | **2026-11-24** |
| Snapshot window | **30 dates**, 2026-10-26 → 2026-11-24 |
| Stations in master list | **153** |
| Stations with a fresh outlook on latest date | **47** |
| Stations with trend history | **127** |
| Degraded flag | **false** |
| Data sources | GloFAS, NASA POWER soil, ERA5-Land all `ok` |

**Important honesty note:** the public snapshot is about **8 days old** on
2 December 2026. The UI shows this as a stale outlook. Without an FFWC API key,
authoritative observed-water-level catch-up is externally blocked; the system does
not invent fresh forecasts.

**Demo tip:** the public static snapshot is post-monsoon and mostly low risk. If you
need an elevated-risk screen, use the Render API demo (warm it first) and select
**2026-09-11**, or present the frozen test/event results instead of forcing a high band.

---

## 7. Keywords — plain-language glossary

| Keyword | What it means in this project |
|---|---|
| **Aabhas** | The product name; a station-level flood outlook for Bangladesh |
| **SPP/Dev** | Here: software product/project development — planning, building, testing, deploying, operating |
| **FFWC** | Flood Forecasting and Warning Centre — Bangladesh’s official flood warning authority |
| **Station / gauge** | A river measurement point with a water level and a danger level |
| **Danger level** | The water level at which flooding becomes a concern at that station |
| **Horizon** | How far ahead the forecast looks: 24, 48 or 72 hours |
| **Lead time** | The warning time gained before a possible flood |
| **Probability** | A number from 0 to 1 expressing chance, not certainty |
| **Calibration** | Whether a predicted 30% chance really happens about 30% of the time |
| **ECE** | Expected Calibration Error — average gap between predicted probability and observed frequency; lower is better (D16: 0.0031) |
| **PR-AUC** | Precision–Recall Area Under Curve — the main score for rare-event detection; higher is better |
| **Precision** | Of the alerts raised, how many were real floods |
| **Recall** | Of the real floods, how many were caught |
| **F1** | A combined precision/recall score |
| **False positive (FP)** | A false alarm — predicted flood, no flood |
| **False negative (FN)** | A missed flood — no alert, flood happened |
| **Persistence baseline (D7)** | “Tomorrow looks like today” benchmark; a real, strong baseline |
| **D16** | The frozen model used in production: LightGBM 24/48 h, XGBoost 72 h, 110 features |
| **D17** | A retracted hybrid; must not be cited or deployed |
| **LightGBM / XGBoost** | Gradient-boosting tree models; strong on tabular data |
| **Feature** | An input variable, e.g. rainfall, water level, distance to danger |
| **FULL_V2** | The 110-feature set used by D16 |
| **Label** | The answer the model learns: did the station flood within the horizon? |
| **Leakage** | Accidentally using information from the future or the answer |
| **Embargo** | A gap between train/validation/test to prevent leakage |
| **Station-disjoint CV** | Testing on stations the model never saw during training |
| **Threshold** | The probability cut-off that turns a number into an alert |
| **Risk band** | Low / Moderate / High / Very high grouping |
| **Cost ratio 10:1** | One missed flood is treated as ten times worse than one false alarm |
| **TreeSHAP** | A method that explains how much each feature pushed a prediction |
| **Snapshot** | Precomputed predictions/trends served as static files, no live API |
| **Degraded / stale** | Data is late, incomplete or failed a quality check; shown honestly |
| **PWA** | Progressive Web App — installable, offline-capable web app |
| **FastAPI** | The Python backend serving live predictions |
| **React** | The frontend library used for the web app |
| **Alert workflow** | Draft → human approval → audit trail; no automatic public warning |
| **Audit trail** | A tamper-evident record of who approved or changed what |

---

## 8. Limitations and honest claims

Put this slide up before anyone asks. It builds credibility.

| Limitation | What it means | How it is handled |
|---|---|---|
| **Not an official warning service** | Aabhas is decision support; FFWC is the authority | Stated in the UI, README, API and presentation |
| **No FFWC API key** | Authoritative observed-water-level catch-up is blocked | Static snapshot still works; stale state is shown honestly |
| **Public snapshot can be stale** | Current demo is about 8 days old on 2 Dec 2026 | Freshness banner; no fake “live” label |
| **False alarms are by design** | 10:1 cost favors recall over precision | Precision/FAR reported openly; policy is visible |
| **Test scores are lower than validation** | 0.77 vs 0.96; 0.99 is not reachable with this data | Label ceiling and year difficulty documented |
| **Extreme rainfall is hardest** | Model advantage over persistence shrinks | Reported in robustness analysis (28/63 extreme points) |
| **Unseen stations at 24 h** | Model ties persistence | Documented as a specific limit, not hidden |
| **Alerts are not externally delivered** | Delivery disabled until governance/credentials | Human approval and audit trail exist; pilot is the next step |
| **Single maintainer** | Bus factor is a real risk | Documentation, tests and reproducibility treated as first-class |
| **No revenue yet** | Research-complete, pre-revenue prototype | Honest in the pitch; next milestone is an institutional pilot |

**One sentence to memorize:**

> “The model is validated and the product works; the missing piece is operational
> trust — a pilot partner, a duty officer, and signed-off thresholds.”

---

## 9. Likely questions and short answers

**“Is this an official warning service?”**
No. It is a research prototype and decision-support tool. FFWC advisories always
take precedence.

**“How do you know the model is not leaking?”**
7-day embargo, station-disjoint folds, banned label-window features, leakage audits,
and a frozen-test ledger. The valid headline is the MI-6 read.

**“Why is the test score lower than validation?”**
The test years have lower flood base rates and more near-threshold label noise.
A uniform 0.99 is not reachable; the honest ceiling is model-and-year dependent.

**“Why not deep learning?”**
We ran a fair comparison with identical features, budgets and seeds. Deep learning
did not beat gradient boosting, so the DL queue was closed.

**“What happens when data is stale?”**
The quality gate fails the date, `/health` marks the source degraded, and the UI shows
an aging/stale banner. The system never silently serves an old forecast as current.

**“How do you decide the alert threshold?”**
A 10:1 cost rule: one missed flood costs ten times a false alarm. Thresholds are
derived on validation data only, then frozen. The policy is visible in the config.

**“What is the biggest risk?”**
Institutional trust, not model accuracy. That is why the product is built around
human approval, auditability and freshness rather than automatic public alerts.

**“How does this become sustainable?”**
Pilot-funded deployments with agencies/NGOs, then API subscriptions and data
licensing. Today the model is validated; the revenue model is not yet.

**“What is ‘SPP/Dev’?”**
In this presentation, it means the software product/project development work:
planning, data engineering, model development, frontend/backend, testing, deployment
and operations. The repository itself does not use the acronym.

---

## 10. Suggested presentation flow

### 5-minute version

| Time | Slide/section | Message |
|---:|---|---|
| 0:00 | 0. 30-second version | What Aabhas is |
| 0:30 | 2. Problem | Station-level gap |
| 1:15 | 3. Product | Map + station + alerts |
| 2:00 | 4. System | Data → model → UI |
| 2:45 | 5. Results | 0.7708 vs 0.6675; 21/21 |
| 3:45 | 6. Live demo | Show one station |
| 4:30 | 8. Limitations | Honest close |

### 10-minute version

Add:

- **1. SPP/Dev** — planning and engineering discipline.
- **5.5–5.8** — credibility, explainability, ablation, why not DL.
- **9. Q&A** — likely questions.
- **8. Limitations** — put it up before the audience asks.

### Closing line

> “Aabhas is a validated, reproducible, station-level flood outlook. It is not trying
> to replace FFWC. It is trying to give a community, an NGO or a duty officer a clearer
> answer — and to be honest when the data cannot support one.”

---

## 11. One-page cheat sheet

| Question | Answer |
|---|---|
| What is it? | Station-level probabilistic flood outlook for Bangladesh |
| Horizons? | 24, 48, 72 hours |
| Who is it for? | Families, union councils, NGOs, agencies, logistics, insurers |
| Model? | D16 — LightGBM 24/48 h, XGBoost 72 h, 110 features |
| Main score? | PR-AUC: **0.7708** test vs **0.6675** persistence |
| Beats baseline? | **21/21** test points |
| Recall? | **0.918 / 0.903 / 0.856** at 24/48/72 h |
| Missed floods? | **1,178** vs **2,478** for persistence (**−52.5%**) |
| Calibration? | ECE **0.0031** |
| Explainability? | TreeSHAP; hydrology is **64%** of 24 h attribution |
| Data? | 153 stations mapped; 133 in modelling network; 2,622 feature dates |
| Tests? | **89 Python + 24 frontend**, frozen checks **13/13** |
| Live status? | Static snapshot, D16, latest **2026-11-24**, 47 station outlooks, 127 trends, `degraded=false` |
| Is it official? | **No** — research prototype; FFWC is the authority |
| Biggest caveat? | Stale snapshot without FFWC key; false alarms by design; no external alert delivery yet |

---

*Prepared for presentation use. For the full scientific case, see
`reports/phase43_final_evaluation.md`; for the product pitch, see `docs/PITCH.md`;
for the demo script, see `docs/DEMO.md`.*
