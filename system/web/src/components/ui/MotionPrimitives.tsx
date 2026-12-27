import { AnimatePresence, motion, useReducedMotion } from "motion/react";
import { DURATION, EASE, stagger } from "@/lib/motion";
import { cn } from "@/lib/cn";

/** Staged container for a group of entrance elements. */
export function Stagger({
  children,
  className,
  step = 0.06,
  as = "div",
  ariaLabel,
}: {
  children: React.ReactNode;
  className?: string;
  step?: number;
  as?: "div" | "section";
  ariaLabel?: string;
}) {
  const reduce = useReducedMotion();
  if (reduce) {
    const Plain = as;
    return <Plain className={className} aria-label={ariaLabel}>{children}</Plain>;
  }
  const MotionTag = as === "section" ? motion.section : motion.div;
  return (
    <MotionTag
      className={className}
      aria-label={ariaLabel}
      initial="hidden"
      animate="visible"
      variants={{ visible: { transition: { staggerChildren: step, delayChildren: 0.04 } } }}
    >
      {children}
    </MotionTag>
  );
}

/** Child of <Stagger>. Can also be used standalone with `delay`. */
export function StaggerItem({
  children,
  className,
  delay = 0,
  y = 14,
}: {
  children: React.ReactNode;
  className?: string;
  delay?: number;
  y?: number;
}) {
  const reduce = useReducedMotion();
  if (reduce) return <div className={className}>{children}</div>;
  return (
    <motion.div
      className={className}
      variants={{
        hidden: { opacity: 0, y },
        visible: { opacity: 1, y: 0, transition: { duration: DURATION.slow, ease: EASE.expo } },
      }}
      initial={delay ? { opacity: 0, y } : undefined}
      animate={delay ? { opacity: 1, y: 0 } : undefined}
      transition={{ duration: DURATION.slow, ease: EASE.expo, delay }}
    >
      {children}
    </motion.div>
  );
}

/**
 * Crossfades a value whenever its key changes — used for date/horizon-driven
 * readouts so data updates feel continuous instead of snapping.
 */
export function SwapValue({
  valueKey,
  children,
  className,
}: {
  valueKey: string;
  children: React.ReactNode;
  className?: string;
}) {
  const reduce = useReducedMotion();
  if (reduce) return <span className={className}>{children}</span>;
  return (
    <AnimatePresence mode="wait" initial={false}>
      <motion.span
        key={valueKey}
        className={cn("inline-flex", className)}
        initial={{ opacity: 0, y: 6, filter: "blur(3px)" }}
        animate={{ opacity: 1, y: 0, filter: "blur(0px)" }}
        exit={{ opacity: 0, y: -5, filter: "blur(2px)" }}
        transition={{ duration: DURATION.fast, ease: EASE.expo }}
      >
        {children}
      </motion.span>
    </AnimatePresence>
  );
}

/** Shimmering skeleton block for cards and data views. */
export function Skeleton({
  className,
  lines = 3,
}: {
  className?: string;
  lines?: number;
}) {
  return (
    <div className={cn("space-y-2.5", className)} aria-hidden="true">
      {Array.from({ length: lines }, (_, index) => (
        <div
          key={index}
          className="skel h-3"
          style={{ width: `${[92, 74, 58, 84, 68][index % 5]}%`, "--shimmer-delay": `${stagger(index, 0.08)}s` } as React.CSSProperties}
        />
      ))}
    </div>
  );
}
