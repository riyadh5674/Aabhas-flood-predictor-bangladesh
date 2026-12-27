/**
 * Shared motion language for Aabhas.
 *
 * Everything uses the same three curves and a small duration scale so the
 * product feels engineered rather than assembled. All animations respect the
 * user's reduced-motion setting (root MotionConfig + CSS media query).
 */
export const EASE = {
  expo: [0.16, 1, 0.3, 1] as const,
  smooth: [0.4, 0, 0.2, 1] as const,
  spring: [0.34, 1.56, 0.64, 1] as const,
};

export const DURATION = {
  instant: 0.14,
  fast: 0.24,
  base: 0.42,
  slow: 0.72,
} as const;

/** Entrance stagger between sibling elements, in seconds. */
export const stagger = (index: number, step = 0.06, base = 0.04) => base + index * step;

/** Spring configuration for physical, tactile controls. */
export const SNAP_SPRING = { type: "spring" as const, stiffness: 460, damping: 36, mass: 0.9 };
