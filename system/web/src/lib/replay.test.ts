import { describe, expect, it } from "vitest";
import { replayIndex, replayPeakBand, replayStep, type ReplayDay } from "./replay";

const DAYS: ReplayDay[] = [
  { date: "2026-01-01", "48h": { reporting: 10, elevated: 0, max_probability: 0.01, worst_band: "low" } },
  { date: "2026-01-02", "48h": { reporting: 10, elevated: 4, max_probability: 0.55, worst_band: "high" } },
  { date: "2026-01-03", "48h": { reporting: 10, elevated: 8, max_probability: 0.92, worst_band: "very_high" } },
];

describe("season replay helpers", () => {
  it("finds exact and nearest earlier dates", () => {
    expect(replayIndex(DAYS, "2026-01-02")).toBe(1);
    expect(replayIndex(DAYS, "2025-12-31")).toBe(-1);
    expect(replayIndex([], "2026-01-02")).toBe(-1);
  });

  it("steps through the window without leaving its bounds", () => {
    expect(replayStep(DAYS, "2026-01-01", 1)).toBe("2026-01-02");
    expect(replayStep(DAYS, "2026-01-01", -5)).toBe("2026-01-01");
    expect(replayStep(DAYS, "2026-01-03", 5)).toBe("2026-01-03");
    expect(replayStep(DAYS, "2025-01-01", 1)).toBe("2026-01-03");
  });

  it("tracks the peak band up to a given index", () => {
    expect(replayPeakBand(DAYS, "48h", 0)).toBe("low");
    expect(replayPeakBand(DAYS, "48h", 1)).toBe("high");
    expect(replayPeakBand(DAYS, "48h", 2)).toBe("very_high");
    expect(replayPeakBand(DAYS, "24h", 2)).toBe("unknown");
  });
});
