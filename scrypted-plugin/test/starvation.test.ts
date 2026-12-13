// CPU starvation of the plugin's process (2026-12-13): ffmpeg children at lower priority, and a stalled event loop is not a
// verifier failure (stale frames dropped, request deadlines leave out the stall time, stall timeouts are skipped frames).
import test, { afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { ctl, idleReply, J, loadProvider, make, releaseAll, sleep } from './harness';
import { VerifierClient, VerifierError } from '../src/client';
import { stalledMs, takeStallCounts } from '../src/loop';
import { lowerPriority } from '../src/util';
import { idle } from './mock-server';

afterEach(() => releaseAll());

const busy = (ms: number) => { const until = Date.now() + ms; while (Date.now() < until) { /* event-loop stall */ } };
const motion = () => ctl.state.motionDetected;

async function eventually(cond: () => boolean, ms = 3000, what = 'condition') {
    const t0 = Date.now();
    while (!cond()) {
        if (Date.now() - t0 > ms) assert.fail(`timeout waiting for ${what}`);
        await sleep(10);
    }
}

// ---- lower priority of the ffmpeg children ----------------------------------------------------

test('lowerPriority sets the nice value of the child; 0 leaves it; a refusal is logged once and never throws', () => {
    const os = require('os');
    const orig = os.setPriority;
    const calls: [number, number][] = [];
    const logs: string[] = [];
    try {
        os.setPriority = (pid: number, n: number) => { calls.push([pid, n]); };
        assert.equal(lowerPriority(1234, 10), true);
        assert.deepEqual(calls, [[1234, 10]]);
        assert.equal(lowerPriority(1234, 0), false, '0 = off');
        assert.equal(lowerPriority(undefined, 10), false, 'no pid (spawn failed)');
        assert.equal(lowerPriority(1234, 40), true);
        assert.deepEqual(calls[1], [1234, 19], 'clamped to the nice range');
        os.setPriority = () => { const e: any = new Error('operation not permitted'); e.code = 'EPERM'; throw e; };
        assert.equal(lowerPriority(1, 10, m => logs.push(m)), false);
        os.setPriority = () => { const e: any = new Error('no such process'); e.code = 'ESRCH'; throw e; };
        assert.equal(lowerPriority(2, 10, m => logs.push(m)), false);
        assert.equal(logs.length, 1, 'logged once per process');
        assert.match(logs[0], /EPERM/);
    }
    finally { os.setPriority = orig; }
});

// ---- the event loop's stall accounting --------------------------------------------------------

test('stalledMs grows by a stall of the loop and never decreases', async () => {
    const s0 = stalledMs();
    await sleep(60);                 // the ticker runs
    const s1 = stalledMs();
    busy(300);
    const during = stalledMs();      // the overdue tick has not run yet: the stall in progress counts
    await sleep(80);
    const s2 = stalledMs();
    assert.ok(s1 >= s0);
    assert.ok(during - s1 >= 150, `stall in progress counted (${during - s1} ms)`);
    assert.ok(s2 >= during, 'monotonic once the tick ran');
});

// ---- request deadline vs loop lag -------------------------------------------------------------

/** a service in ANOTHER process (it answers while this one is blocked), replying after delayMs. */
async function remoteService(delayMs: number) {
    const { spawn } = require('child_process') as typeof import('child_process');
    const srv = spawn(process.execPath, ['-e', `require('http').createServer((q, s) => { q.resume(); q.on('end', () => setTimeout(() => { s.setHeader('Content-Type', 'application/json'); s.end(process.argv[1]); }, ${delayMs})); }).listen(0, '127.0.0.1', function () { console.log(this.address().port); });`, JSON.stringify(idle)]);
    const port = await new Promise<number>(r => srv.stdout!.once('data', d => r(Number(String(d).trim()))));
    return { url: `http://127.0.0.1:${port}`, stop: () => srv.kill() };
}

test('a stall of this process before the request goes out does not eat the frame deadline (the timer fires on time, the reply is still read)', async () => {
    const s = await remoteService(60);
    try {
        const c = new VerifierClient(() => ({ baseUrl: s.url, timeoutMs: 2000, frameTimeoutMs: 200 }));
        await c.health().catch(() => undefined);
        takeStallCounts();
        const p = c.frame('cam', J, Date.now());
        // the loop is blocked for 180 ms before the request is even written: it reaches the service at ~180 ms and the reply at
        // ~240 ms, after the 200 ms deadline, whose timer fires ON TIME (no late-timer grace). Without the stall credit: a timeout.
        busy(180);
        const reply = await p;
        assert.deepEqual(reply, idle);
        assert.ok(takeStallCounts().extended >= 1, 'counted as a deadline extended by a stall');
    }
    finally { s.stop(); }
});

test('healthy loop: a slow service still times out at the frame timeout, not marked as a stall', async () => {
    const s = await remoteService(600);
    try {
        const c = new VerifierClient(() => ({ baseUrl: s.url, timeoutMs: 2000, frameTimeoutMs: 150 }));
        const t0 = Date.now();
        const e: any = await c.frame('cam', J, Date.now()).catch(x => x);
        const took = Date.now() - t0;
        assert.ok(e instanceof VerifierError && e.timeout, String(e));
        assert.equal(e.stalled, false);
        assert.match(e.message, /^timeout after 150 ms$/);
        assert.ok(took >= 140 && took < 400, `aborted at the deadline (${took} ms)`);
    }
    finally { s.stop(); }
});

// ---- stale frames -----------------------------------------------------------------------------

test('staleFrame: only a live frame older than staleFrameMs whose wait included a stall', () => {
    loadProvider(); // the stubbed SDK first
    const { staleFrame } = require('../src/mixin') as typeof import('../src/mixin');
    const f = { jpeg: J, t: 0, at: 10_000, stall: 500 };
    assert.equal(staleFrame(f, 12_000, 600), true, 'old and stalled');
    assert.equal(staleFrame(f, 12_000, 500), false, 'old, no stall: a healthy loop never drops (slow reset)');
    assert.equal(staleFrame(f, 10_900, 900), false, 'stalled but young');
    assert.equal(staleFrame({ jpeg: J, t: 0 }, 99_000, 99_000), false, 'pre-roll / snapshot frames carry no arrival');
});

/** a scan in burst with one frame in flight; returns the stream. */
async function burstWithOneInFlight() {
    const h = make({ settings: { mode: 'Gate' }, fast: true });
    h.raw(true);
    await eventually(() => ctl.starts.length === 1);
    const s = ctl.starts[0];
    s.o.onFrame(J, Date.now());
    await eventually(() => h.calls.frame.length === 1);
    return { h, s };
}

test('a burst frame that went stale during a stall is dropped, not posted', async () => {
    const { h, s } = await burstWithOneInFlight();
    takeStallCounts();
    s.o.onFrame(J, Date.now() - 2000);   // its bytes arrived 2 s ago: waits as the burst's next frame
    busy(200);                           // the loop stalls while it waits
    h.calls.frame[0].d.res(idleReply);
    await sleep(100);
    assert.equal(h.calls.frame.length, 1, 'the stale frame is not posted');
    assert.equal(takeStallCounts().staleFrames, 1);
    assert.equal(h.mixin['episode'].degraded, undefined);
    s.o.onFrame(J, Date.now());          // the next live frame goes
    await eventually(() => h.calls.frame.length === 2, 3000, 'next frame posted');
});

test('healthy loop: the same old frame is posted as before (no stall while it waited)', async () => {
    const { h, s } = await burstWithOneInFlight();
    takeStallCounts();
    s.o.onFrame(J, Date.now() - 2000);
    h.calls.frame[0].d.res(idleReply);
    await eventually(() => h.calls.frame.length === 2, 3000, 'posted');
    assert.equal(takeStallCounts().staleFrames, 0);
});

// ---- timeouts during a stall ------------------------------------------------------------------

test('timeouts during a stall are skipped frames, not verifier failures; a long run of them still fails open', async () => {
    const h = make({ settings: { mode: 'Gate' } });
    h.raw(true);
    await eventually(() => ctl.starts.length === 1);
    const stalledTimeout = () => { const e = new VerifierError('timeout after 1500 ms (event loop stalled)', undefined, true); e.stalled = true; return e; };
    takeStallCounts();
    for (let i = 0; i < 3; i++) {
        ctl.starts[0].o.onFrame(J, Date.now() + i);
        await eventually(() => h.calls.frame.length === i + 1, 3000, `frame ${i + 1} posted`);
        h.calls.frame[i].d.rej(stalledTimeout());
        await sleep(30);
        assert.equal(h.mixin['episode'].degraded, undefined, `${i + 1} stalled timeouts: not degraded`);
        assert.equal(motion(), false, `${i + 1} stalled timeouts: motion not passed through`);
    }
    assert.equal(takeStallCounts().stalledTimeouts, 3);
    for (let i = 3; i < 5; i++) {
        ctl.starts[0].o.onFrame(J, Date.now() + i);
        await eventually(() => h.calls.frame.length === i + 1, 3000, `frame ${i + 1} posted`);
        h.calls.frame[i].d.rej(stalledTimeout());
    }
    await eventually(() => motion() === true, 3000, 'a service that keeps timing out still fails open');
});

// ---- the periodic stall line ------------------------------------------------------------------

test('stall log line: silent on a healthy minute, counts stall-caused lateness apart from failures', () => {
    loadProvider();
    const { stallLogLine } = require('../src/main') as typeof import('../src/main');
    const zero = { staleFrames: 0, extended: 0, stalledTimeouts: 0 };
    assert.equal(stallLogLine(120, 30, 5, 0, zero), undefined);
    const l = stallLogLine(2400, 900, 40, 5100, { staleFrames: 3, extended: 7, stalledTimeouts: 1 })!;
    assert.match(l, /stalled up to 2400 ms/);
    assert.match(l, /5100 ms stalled in all/);
    assert.match(l, /3 stale frames dropped, 7 requests given the stall time, 1 timeouts during a stall/);
    assert.ok(stallLogLine(100, 10, 1, 0, { ...zero, extended: 1 }), 'lateness alone is logged');
});
