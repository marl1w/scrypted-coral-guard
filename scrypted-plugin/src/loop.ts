// Stall accounting of this process's event loop. On a CPU-starved box (2026-12-13: stalls of 0.5-6 s tracked the VM's CPU
// pressure, r 0.92, the main thread waiting for a CPU most of the time) the loop runs late: a request timer then fires late
// and a frame waits while its bytes are already old. stalledMs() is the total time the loop was late so far, so a deadline
// or a frame's age can leave out the part this process itself was not running. A healthy loop accrues nothing (a tick late
// by less than STALL_TICK_LAG_MS is not counted), so every use of it behaves as before when the loop keeps up.

const TICK_MS = 50;
/** a tick later than this counts its whole lateness as a stall; shorter delays are ordinary timer jitter and busy turns. */
export const STALL_TICK_LAG_MS = 50;

let last = 0;
let total = 0;
let ticker: ReturnType<typeof setInterval> | undefined;

function tick() {
    const now = performance.now();
    const lag = now - last - TICK_MS;
    if (lag > STALL_TICK_LAG_MS)
        total += lag;
    last = now;
}

/**
 * Total ms the event loop was stalled since the first call (the ticker starts then), including a stall still in progress
 * (an overdue tick that has not run yet). Never decreases.
 */
export function stalledMs(now = performance.now()): number {
    if (!ticker) {
        last = now;
        ticker = setInterval(tick, TICK_MS);
        ticker.unref?.();
    }
    const lag = now - last - TICK_MS;
    return total + (lag > STALL_TICK_LAG_MS ? lag : 0);
}

/** Lateness caused by stalls, counted for the periodic stall log line (main.ts). */
export interface StallCounts {
    /** frames dropped because they went stale while the loop was stalled (never posted). */
    staleFrames: number;
    /** requests whose deadline was extended by the stall time of this process. */
    extended: number;
    /** frame timeouts during which the loop was stalled: skipped frames, not verifier failures. */
    stalledTimeouts: number;
}

let counts: StallCounts = { staleFrames: 0, extended: 0, stalledTimeouts: 0 };

export function countStall(kind: keyof StallCounts) {
    counts[kind]++;
}

/** The counts since the last call, then zero. */
export function takeStallCounts(): StallCounts {
    const c = counts;
    counts = { staleFrames: 0, extended: 0, stalledTimeouts: 0 };
    return c;
}
