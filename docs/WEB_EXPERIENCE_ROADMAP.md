# Aabhas Web Experience Roadmap — Pre-Key Public Demo

**Audience:** citizens, NGOs, FFWC/agency reviewers, academic evaluators, investors.
**Constraint:** no `FFWC_INTERNAL_KEY`, D16 frozen, precomputed static snapshot through
`2026-11-10`, never present archived data as live or official.

## Research: what the current site already does well

- Coherent dark-first / full-light design system (`system/web/src/index.css`, ~52 KB),
  brand tokens (`#102A43` navy, `#087E8B` teal, `#22C7B8` aqua), four risk bands.
- React 19 + TypeScript + Vite, TanStack Query, lazy routes, PWA offline shell,
  Bengali/English switcher, command palette (`⌘K`), keyboard shortcuts, reduced-motion CSS.
- Interactive SVG choropleth with division/district levels, pan/zoom, band filtering,
  station markers, pulse rings on elevated regions, region/station drill-down.
- Station detail with probability gauge, 30-day trend, sparkline, and TreeSHAP drivers
  on the Render API.
- Safety-critical honesty surfaces: `DataFreshnessBanner`, `StatusPill`, `health.json`
  notice, frozen `health` / `degraded` handling, no invented forecasts.

## Research: gaps versus a world-class public data product

| # | Gap | Why it matters | Fix |
|---|---|---|---|
| 1 | Motion is scattered (ad-hoc CSS + per-component `useReducedMotion`); hero has no entrance choreography; date/horizon changes jump abruptly; skeletons are plain | First impression decides perceived craft; abrupt data changes feel unfinished | Unified motion system: root `MotionConfig`, shared easing/duration tokens, staged hero reveal, animated map wash-in, animated KPI readouts, smooth date/horizon transitions, refined skeletons |
| 2 | Static snapshot looks static | Reviewers cannot feel the product's dynamics without live data | **Archived Season Replay**: real 90-day timeline scrubber with play/pause, animated map + live counts + spark strip; explicitly labelled archived |
| 3 | No personal relevance | A citizen wants *their* stations, not a national tour | **My Stations watchlist**: pin from map/table/detail, localStorage, watchlist strip on Overview with band/probability/trend |
| 4 | Freshness is only a warning banner | The project's best differentiator (data honesty) deserves to be inspectable and demonstrable | **Data Provenance Inspector** drawer: per-source last dates/lags/SLA, model identity, snapshot timestamp, raw `health.json` link |
| 5 | No generated summary or take-home artefact | Agency/NGO reviewers need a briefing they can print/share | **Outlook Briefing**: data-derived plain-language summary + printable one-page brief with disclaimer |
| 6 | Map side panel is a static list | Selected region deserves context over time | Regional 30-day risk sparkline + band breakdown + smooth animated focus on selection + touch/keyboard accessibility |
| 7 | Dialogs lack focus trap/restore; status changes aren't announced; mobile polish uneven | Accessibility and perceived quality | Focus trap + restoration for palette/welcome/inspector, `aria-live` status announcements, better mobile and error states |
| 8 | Docs & live surfaces not aligned | Claiming finished work requires updating every surface | Update docs, run full test suite, publish HF Space + GitHub Pages, commit/push scoped source changes to GitHub, verify live URLs |

## Ordered to-do list

- [x] **0. Research & roadmap** — audit frontend, dependencies, motion, data contracts, docs
- [x] **1. Motion & design-system elevation** — motion tokens, root `MotionConfig`, staged hero, animated map/cards/transitions, refined skeletons
- [x] **2. Archived Season Replay** — 90-day `replay.json` summary, timeline scrubber + play/pause, animated bars and map updates
- [x] **3. My Stations watchlist** — persisted pins, overview watchlist, pin actions on map/table/detail
- [x] **4. Data Provenance Inspector** — accessible drawer with freshness, upstream sources, frozen model identity, raw health link
- [x] **5. Outlook Briefing & print sheet** — data-derived narrative, copy summary, printable one-page brief with disclaimer
- [x] **6. Map region intelligence & accessibility** — 30-day regional sparkline + band breakdown, focus trap/restore, aria-live announcements, map keyboard zoom & focus tooltips
- [x] **7. Verification** — frontend typecheck + 24/24 tests + build, Python 89/89 tests, `freeze_results.py --check` 13/13
- [x] **8. Publish everywhere** — HF Static Space, GitHub Pages, Render demo slice if needed, scoped GitHub commit/push, live URL verification, docs alignment

## Non-negotiables

- Never substitute synthetic data for a failed real fetch, and never call archived
  data "live" or "official".
- Keep the prototype disclaimer and snapshot age visible on every surface.
- D16 stays frozen; no model retraining or threshold changes.

## Published verification (2026-12-27)

| Surface | Verified |
| --- | --- |
| HF Static Space | `https://riyadhuggy-aabhas-flood-outlook.static.hf.space/` HTTP 200; `health.json` and `replay.json` HTTP 200; new UI chunks present |
| GitHub Pages | `https://riyadh5674.github.io/Aabhas-flood-predictor-bangladesh/` HTTP 200; `health.json` and `replay.json` HTTP 200; new UI chunks present |
| Render API + app | `/health` HTTP 200 (`D16`, 120 dates through `2026-11-10`, `degraded: true` due to stale GloFAS); `/predict/all?date=2026-09-11&horizon=48h` returns live inference with a fresh `computed_at`; rebuilt web assets served |
| GitHub source | `main` at `1c5cc9a` (scoped source, docs and refreshed 120-day demo slice); `gh-pages` at `be75e791` |
| Checks | `npm run typecheck`, `24/24` frontend tests, static build, `89/89` Python tests, `freeze_results.py --check` `13/13` |
