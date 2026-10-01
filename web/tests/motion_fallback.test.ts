// Motion must never hide content: the fallback timers of every entrance (motion/fallback.ts).
import { test, mock } from "node:test";
import assert from "node:assert/strict";
import {
  ENTRANCE_START_OPACITY,
  MAX_HIDDEN_ENTRANCE_MS,
  MAX_STAGGER_DELAY_MS,
  MOTION_FALLBACK_SLACK_MS,
  clampEntranceMs,
  createDoneLatch,
  entranceFallbackMs,
  revealInitialPhase,
  revealWatchdogPhase,
  staggerDelayMs,
} from "../src/motion/fallback.ts";

test("fallback fires at delay + duration + slack, and tolerates junk input", () => {
  assert.equal(MOTION_FALLBACK_SLACK_MS, 150);
  assert.equal(entranceFallbackMs(320), 470);
  assert.equal(entranceFallbackMs(320, 240), 710);
  assert.equal(entranceFallbackMs(160, 0, 150), 310);
  assert.equal(entranceFallbackMs(Number.NaN, -5), 150);
  assert.equal(entranceFallbackMs(Number.POSITIVE_INFINITY), 150);
});

test("entrances that start near-invisible are short, and staggers are capped", () => {
  assert.ok(ENTRANCE_START_OPACITY > 0 && ENTRANCE_START_OPACITY <= 0.001);
  assert.equal(clampEntranceMs(420), MAX_HIDDEN_ENTRANCE_MS);
  assert.equal(clampEntranceMs(160), 160);
  assert.equal(staggerDelayMs(0, 60), 0);
  assert.equal(staggerDelayMs(2, 60), 120);
  assert.equal(staggerDelayMs(6, 60), MAX_STAGGER_DELAY_MS);
  assert.equal(staggerDelayMs(-3, 60), 0);
  // The last card of a 7-card grid is fully shown well within a second.
  assert.ok(entranceFallbackMs(clampEntranceMs(420), staggerDelayMs(6, 60)) <= 710);
});

test("the latch forces the end state on its timer when no animation event ever arrives", (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  let calls = 0;
  const latch = createDoneLatch(entranceFallbackMs(320), () => {
    calls += 1;
  });
  t.mock.timers.tick(469);
  assert.equal(calls, 0);
  assert.equal(latch.done, false);
  t.mock.timers.tick(1);
  assert.equal(calls, 1);
  assert.equal(latch.done, true);
  latch.complete(); // a late animationend changes nothing
  t.mock.timers.tick(10_000);
  assert.equal(calls, 1);
});

test("the latch finishes once when the animation ends first, and its timer is cleared", (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  let calls = 0;
  const latch = createDoneLatch(470, () => {
    calls += 1;
  });
  t.mock.timers.tick(330);
  latch.complete();
  assert.equal(calls, 1);
  t.mock.timers.tick(1000);
  assert.equal(calls, 1);
});

test("a cancelled latch (unmounted element) never calls back", (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const onDone = mock.fn();
  const latch = createDoneLatch(470, onDone);
  latch.cancel();
  latch.complete();
  t.mock.timers.tick(1000);
  assert.equal(onDone.mock.callCount(), 0);
  assert.equal(latch.done, false);
});

test("the latch accepts an injected timer API", () => {
  const scheduled: { cb: () => void; ms: number }[] = [];
  const cleared: unknown[] = [];
  let done = 0;
  createDoneLatch(310, () => (done += 1), {
    setTimeout: (cb, ms) => {
      scheduled.push({ cb, ms });
      return scheduled.length;
    },
    clearTimeout: (h) => cleared.push(h),
  });
  assert.equal(scheduled.length, 1);
  assert.equal(scheduled[0]?.ms, 310);
  scheduled[0]?.cb();
  assert.equal(done, 1);
});

test("scroll reveals never hide a header that can be read", () => {
  const opts = { reduced: false, pageHidden: false };
  // On screen or above it at mount: static (visible, no animation).
  assert.equal(revealInitialPhase({ top: 100, bottom: 140 }, 800, opts), "static");
  assert.equal(revealInitialPhase({ top: -500, bottom: -460 }, 800, opts), "static");
  assert.equal(revealInitialPhase({ top: 799, bottom: 839 }, 800, opts), "static");
  // Entirely below the fold: may wait hidden off screen.
  assert.equal(revealInitialPhase({ top: 800, bottom: 840 }, 800, opts), "armed");
  // Reduced motion, hidden page (e.g. a background pane) or an unknown viewport: static.
  assert.equal(revealInitialPhase({ top: 2000, bottom: 2040 }, 800, { reduced: true, pageHidden: false }), "static");
  assert.equal(revealInitialPhase({ top: 2000, bottom: 2040 }, 800, { reduced: false, pageHidden: true }), "static");
  assert.equal(revealInitialPhase({ top: 2000, bottom: 2040 }, 0, opts), "static");
});

test("the reveal watchdog plays headers that came on screen and shows those scrolled past", () => {
  assert.equal(revealWatchdogPhase({ top: 300, bottom: 340 }, 800), "play");
  assert.equal(revealWatchdogPhase({ top: -100, bottom: -60 }, 800), "done");
  assert.equal(revealWatchdogPhase({ top: 1200, bottom: 1240 }, 800), "armed");
  assert.equal(revealWatchdogPhase({ top: 1200, bottom: 1240 }, 0), "done");
});
