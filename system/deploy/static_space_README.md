---
title: Aabhas - Flood Outlook
emoji: "🌊"
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Station-level 24/48/72-hour flood outlook for Bangladesh
---

# Aabhas - Flood Outlook

A clear, local flood outlook for Bangladesh. Explore station-level flood risk
and practical guidance for the next 24, 48 and 72 hours.

This static build uses **precomputed forecasts** from the frozen D16 model
(LightGBM 24h/48h, XGBoost 72h). The snapshot metadata in `data/snapshot/health.json`
is the source of truth for latest feature date, station coverage, and degraded state.

- **Not real-time and not an official flood warning.**
- **FFWC advisories and local authority instructions always take precedence.**
- The app shows freshness/degraded/missing-data states; it does not invent forecasts.
- **No FFWC API key mode:** without `FFWC_INTERNAL_KEY`, authoritative automated FFWC
  observed-water-level catch-up is externally blocked and the site must be treated as a
  degraded research prototype snapshot until refreshed with complete inputs.

Built with React + Vite. Model and inference code live in the source repository.
