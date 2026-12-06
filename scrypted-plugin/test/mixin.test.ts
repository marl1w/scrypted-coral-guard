import test, { afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { confirmedReply, ctl, holdingReply, idleReply, J, loadProvider, make, releaseAll, sleep } from './harness';

afterEach(() => releaseAll());
import { MockServer } from './mock-server';
import { VerifierClient } from '../src/client';

const last = (h: ReturnType<typeof make>) => ctl.starts[ctl.starts.length - 1];
const motion = () => ctl.state.motionDetected;
const frame = (s: any, t = Date.now()) => s.o.onFrame(J, t);

async function eventually(cond: () => boolean, ms = 3000, what = 'condition') {
    const t0 = Date.now();
    while (!cond()) {
        if (Date.now() - t0 > ms) assert.fail(`timeout waiting for ${what}`);
        await sleep(10);
    }
}

// ---- H1 ---------------------------------------------------------------------------------------

test('H1: Gate with a hanging stream fails open instead of vetoing (raw passes through)', async () => {
    const h = make({ settings: { mode: 'Gate', confirmTimeoutS: 1 }, hangStart: true });
    h.raw(true);
    assert.equal(motion(), false); // gated while waiting
    await eventually(() => motion() === true, 3000, 'pass-through');
    assert.ok(ctl.logs.some(l => /unavailable/.test(l[1])));
    h.raw(false);
    assert.equal(motion(), false);
    await h.mixin.release();
});

// ---- H2 ---------------------------------------------------------------------------------------

test('H2/t1: toggling the mode while a /frame request is in flight does not wedge frame posting', async () => {
    const h = make({ settings: { mode: 'Gate' } });
    h.raw(true);
    await eventually(() => ctl.starts.length === 1);
    const s1 = ctl.starts[0];
    frame(s1);
    await eventually(() => h.calls.frame.length === 1);
    await h.mixin.putMixinSetting('mode', 'Off');
    await h.mixin.putMixinSetting('mode', 'Gate');
    await eventually(() => ctl.starts.length === 2);
    assert.equal(s1.stopped, true);
    const s2 = ctl.starts[1];
    for (let i = 0; i < 3; i++) frame(s2);
    await eventually(() => h.calls.frame.length === 2, 3000, 'new generation posts while the old request hangs');
    h.calls.frame[1].d.res(idleReply);
    await eventually(() => h.calls.frame.length === 3, 3000, 'burst continues in order');
    h.calls.frame[0].d.res(confirmedReply); // the old request completes late: must be ignored
    await sleep(30);
    assert.ok(!ctl.logs.some(l => /episode:.*confirmed \+\d/.test(l[1])), 'the late reply confirmed nothing');
    await h.mixin.release();
});

test('H2/t7: editing a setting while confirmed and a request is in flight keeps frames flowing and motion not stuck', async () => {
    const h = make({ settings: { mode: 'Gate', maxHoldS: 2, preRollS: 4 } });
    h.raw(true);
    await eventually(() => ctl.starts.length === 1);
    let s = ctl.starts[0];
    frame(s);
    await eventually(() => h.calls.frame.length === 1);
    h.calls.frame[0].d.res(confirmedReply);
    await eventually(() => motion() === true);
    await sleep(1100);
    frame(s, Date.now() + 5000);
    await eventually(() => h.calls.frame.length === 2);
    h.raw(false);
    (h.mixin as any).stopSource(); // what a frame-setting edit used to do: restart the frame process
    (h.mixin as any).syncSource(true);
    await eventually(() => ctl.starts.length === 2);
    s = last(h);
    for (let i = 0; i < 3; i++) frame(s);
    await eventually(() => h.calls.frame.length === 3, 3000, 'posting after the edit');
    for (let i = 0; i < 10; i++) { // answer the whole burst
        await sleep(10);
        h.calls.frame.slice(2).forEach(c => c.d.res(holdingReply));
    }
    const n0 = h.calls.frame.length;
    await sleep(1100);
    frame(s, Date.now() + 9000);
    await eventually(() => h.calls.frame.length > n0, 3000, 'live frames after the edit');
    h.calls.frame[1].d.res(holdingReply); // old, late
    await eventually(() => motion() === false, 5000, 'max hold release');
    await h.mixin.release();
});

test('H2: veto then retrigger within the request time posts the new episode\'s frames', async () => {
    const h = make({ settings: { mode: 'Gate', confirmTimeoutS: 2, frameProcess: 'Keep warm' } });
    await eventually(() => ctl.starts.length === 1);
    const s = ctl.starts[0];
    h.raw(true);
    frame(s);
    await eventually(() => h.calls.frame.length === 1);
    h.calls.frame[0].d.res(idleReply); // a verdict, so the timeout is a veto and not a failure
    await sleep(500);
    frame(s, Date.now() + 100); // request in flight when the veto fires
    await eventually(() => h.calls.frame.length === 2);
    await eventually(() => ctl.logs.some(l => /VETOED/.test(l[1])), 3000, 'veto');
    h.raw(false);
    h.raw(true); // retrigger within the old request's lifetime
    frame(s, Date.now() + 200);
    await eventually(() => h.calls.frame.length === 3, 3000, 'new episode frame posted');
    h.calls.frame[1].d.res(confirmedReply); // L9: the old episode's reply must not confirm the new one
    await sleep(30);
    assert.equal(motion(), false);
    await h.mixin.release();
});

// ---- H3 ---------------------------------------------------------------------------------------

test('H3: a skipped frame (429/stale -> null) is not an outage', async () => {
    const h = make({ settings: { mode: 'Gate' }, client: {
        frame: async () => null, reset: async () => ({}), health: async () => ({ ok: true }), check: async () => ({ ok: true }), config: async () => ({}),
    } });
    h.raw(true);
    await eventually(() => ctl.starts.length === 1);
    frame(ctl.starts[0]);
    await sleep(50);
    assert.ok(!ctl.logs.some(l => /unavailable/.test(l[1])));
    assert.equal(motion(), false);
    await h.mixin.release();
});

test('H3/t4: wrong token does not cause a degrade/recover loop with an ffmpeg start per second', async () => {
    const m = new MockServer();
    await m.start();
    m.script.token = 'secret'; // health needs no token, everything else does
    const client = new VerifierClient(() => ({ baseUrl: m.url, token: 'WRONG', timeoutMs: 1000, frameTimeoutMs: 500 }));
    const h = make({ settings: { mode: 'Gate' }, client });
    h.raw(true);
    const t0 = Date.now();
    while (Date.now() - t0 < 3600) {
        const s = ctl.starts[ctl.starts.length - 1];
        if (s && !s.stopped) frame(s);
        await sleep(100);
    }
    const rec = ctl.logs.filter(l => /recovered/.test(l[1])).length;
    const deg = ctl.logs.filter(l => /unavailable/.test(l[1])).length;
    assert.equal(rec, 0, 'a wrong token must not look recovered (authenticated probe)');
    assert.equal(deg, 1);
    assert.ok(ctl.starts.length <= 2, `ffmpeg starts ${ctl.starts.length}`);
    assert.equal(motion(), true); // raw passes through
    await h.mixin.release();
    await m.stop();
});

test('H3: frames the service keeps rejecting (400) back off instead of looping at 1 Hz', async () => {
    const m = new MockServer();
    await m.start();
    m.script.frames = [400];
    const client = new VerifierClient(() => ({ baseUrl: m.url, timeoutMs: 1000, frameTimeoutMs: 500 }));
    const h = make({ settings: { mode: 'Gate' }, client });
    h.raw(true);
    const t0 = Date.now();
    while (Date.now() - t0 < 4600) {
        const s = ctl.starts[ctl.starts.length - 1];
        if (s && !s.stopped) frame(s);
        await sleep(100);
    }
    assert.ok(ctl.starts.length <= 3, `ffmpeg starts ${ctl.starts.length} (backoff 1 s, 2 s, 4 s)`);
    await h.mixin.release();
    await m.stop();
});

// ---- M1 / M3 / M5 -----------------------------------------------------------------------------

test('startup is transparent: a persisted motionDetected=true is neither replayed, nor republished, nor scanned (Gate and Shadow)', async () => {
    for (const mode of ['Gate', 'Shadow']) {
        const h = make({ settings: { mode, frameProcess: 'Keep warm' }, initial: true });
        await eventually(() => ctl.starts.length === 1);
        frame(ctl.starts[0]);
        await sleep(150);
        assert.equal(ctl.writes.length, 0, `${mode}: no motionDetected write at startup`);
        assert.equal(h.calls.reset.length, 0, `${mode}: no scan at startup`);
        await h.mixin.release();
        assert.equal(ctl.writes.length, 0, `${mode}: nor at release`);
    }
});

test('only a genuine rising edge after load emits: Gate publishes on confirmation, Shadow mirrors raw', async () => {
    let h = make({ settings: { mode: 'Shadow' }, initial: false });
    h.raw(true);
    assert.deepEqual(ctl.writes.map(w => w[1]), [true]);
    h.raw(false);
    assert.deepEqual(ctl.writes.map(w => w[1]), [true, false]);
    await h.mixin.release();
});

test('M3: frames wait for the reset (per-trigger burst)', async () => {
    const h = make({ settings: { mode: 'Gate' }, holdReset: true });
    h.raw(true);
    await eventually(() => ctl.starts.length === 1);
    frame(ctl.starts[0]);
    await sleep(60);
    assert.equal(h.calls.reset.length, 1);
    assert.equal(h.calls.frame.length, 0, 'no frame before the reset finished');
    h.calls.reset[0].d.res({});
    await eventually(() => h.calls.frame.length === 1);
    await h.mixin.release();
});

test('M3: frames wait for the reset (Keep warm ring hand-off)', async () => {
    const h = make({ settings: { mode: 'Gate', frameProcess: 'Keep warm' }, holdReset: true });
    await eventually(() => ctl.starts.length === 1);
    frame(ctl.starts[0], Date.now() - 1500);
    frame(ctl.starts[0], Date.now() - 500);
    h.raw(true);
    await sleep(60);
    assert.equal(h.calls.frame.length, 0);
    h.calls.reset[0].d.res({});
    await eventually(() => h.calls.frame.length === 1);
    await h.mixin.release();
});

test('M3: a failed reset fails open and no frame is posted', async () => {
    const h = make({ settings: { mode: 'Gate' }, client: {
        frame: async () => { throw new Error('should not be called'); }, reset: async () => { throw new Error('HTTP 500'); },
        health: async () => ({ ok: true }), check: async () => ({ ok: true }), config: async () => ({}),
    } });
    h.raw(true);
    await eventually(() => motion() === true, 1000, 'pass-through after reset failure');
    await h.mixin.release();
});

test('M5: not being the outermost MotionSensor mixin is detected, warned once and shown in the status', async () => {
    const h = make({ settings: { mode: 'Gate' }, persistWrites: false });
    h.raw(true); // gating publishes false; another mixin outside us shows true
    ctl.state.motionDetected = true;
    await eventually(() => ctl.logs.some(l => /NOT the outermost/.test(l[1])), 2000, 'warning');
    await sleep(700);
    assert.equal(ctl.logs.filter(l => /NOT the outermost/.test(l[1])).length, 1);
    const st = (await h.mixin.getMixinSettings()).find(s => s.key === 'mode');
    assert.match(String(st?.description), /outermost/);
    await h.mixin.release();
});

test('M5: no warning when the write is persisted', async () => {
    const h = make({ settings: { mode: 'Gate' } });
    h.raw(true);
    await sleep(500);
    assert.ok(!ctl.logs.some(l => /outermost/.test(l[1])));
    await h.mixin.release();
});

// ---- release / lifecycle (M22, M24 at mixin level) ---------------------------------------------

test('release: listener removed, ffmpeg stopped, late events inert, best-effort raw write', async () => {
    const h = make({ settings: { mode: 'Gate' } });
    h.raw(true);
    await eventually(() => ctl.starts.length === 1);
    await h.mixin.release();
    assert.equal(ctl.removed, 2); // motion and object-detector listeners
    assert.equal(ctl.starts[0].stopped, true);
    const writes = ctl.writes.length;
    h.raw(false);
    h.raw(true);
    await sleep(50);
    assert.equal(ctl.writes.length, writes);
    assert.equal(ctl.starts.length, 1);
    assert.equal(motion(), true); // released with raw on: raw value, not a forced false
});

test('per-trigger: the ffmpeg stops when the scan ends', async () => {
    const h = make({ settings: { mode: 'Gate', confirmTimeoutS: 1 } });
    h.raw(true);
    await eventually(() => ctl.starts.length === 1);
    frame(ctl.starts[0]);
    await eventually(() => h.calls.frame.length === 1);
    h.calls.frame[0].d.res(idleReply);
    await eventually(() => ctl.starts[0].stopped, 3000, 'stop after veto');
    await h.mixin.release();
});

// ---- M26 / M27: fail-open of the runtime ------------------------------------------------------

test('M27: a frame request error fails open (raw passes through)', async () => {
    const h = make({ settings: { mode: 'Gate' } });
    h.raw(true);
    await eventually(() => ctl.starts.length === 1);
    frame(ctl.starts[0]);
    await eventually(() => h.calls.frame.length === 1);
    h.calls.frame[0].d.rej(new Error('HTTP 503'));
    await eventually(() => motion() === true);
    await h.mixin.release();
});

test('one frame timeout is a skipped frame (no fail open); two in a row fail open (2026-11-20: ~660 fail-opens a day from process stalls)', async () => {
    const { VerifierError } = require('../src/client') as typeof import('../src/client');
    const h = make({ settings: { mode: 'Gate' } });
    h.raw(true);
    await eventually(() => ctl.starts.length === 1);
    frame(ctl.starts[0]);
    await eventually(() => h.calls.frame.length === 1);
    h.calls.frame[0].d.rej(new VerifierError('timeout after 1500 ms', undefined, true));
    await sleep(60);
    assert.equal(h.mixin['episode'].degraded, undefined, 'one timeout: not degraded');
    assert.equal(motion(), false, 'one timeout: motion not passed through');
    frame(ctl.starts[0], Date.now() + 5);
    await eventually(() => h.calls.frame.length === 2, 3000, 'the next frame is posted');
    h.calls.frame[1].d.res(idleReply);                                     // a success resets the count
    frame(ctl.starts[0], Date.now() + 10);
    await eventually(() => h.calls.frame.length === 3);
    h.calls.frame[2].d.rej(new VerifierError('timeout after 1500 ms', undefined, true));
    await sleep(60);
    assert.equal(h.mixin['episode'].degraded, undefined, 'a timeout after a success is again only a skip');
    frame(ctl.starts[0], Date.now() + 15);
    await eventually(() => h.calls.frame.length === 4);
    h.calls.frame[3].d.rej(new VerifierError('timeout after 1500 ms', undefined, true));
    await eventually(() => motion() === true, 3000, 'two timeouts in a row fail open');
    await h.mixin.release();
});

test('M26: a stream that never delivers frames fails open before the confirm timeout', async () => {
    const h = make({ settings: { mode: 'Gate', confirmTimeoutS: 4 } });
    h.raw(true);
    await eventually(() => ctl.starts.length === 1);
    await eventually(() => motion() === true, 4000, 'no-frames watchdog');
    assert.ok(ctl.logs.some(l => /no frames/.test(l[1])));
    await h.mixin.release();
});

test('frame source ended while scanning keeps the episode alive and restarts the source (no immediate fail-open)', async () => {
    const h = make({ settings: { mode: 'Gate' } });
    h.raw(true);
    await eventually(() => ctl.starts.length === 1);
    await sleep(20);
    ctl.starts[0].exit('ffmpeg exited 1');
    await eventually(() => ctl.starts.length === 2, 4000, 'source restarted');
    assert.equal(motion(), false, 'episode not aborted by the restart');
    assert.ok(!ctl.logs.some(l => /verifier unavailable/.test(String(l[1]))));
    await h.mixin.release();
});

test('a runtime VAAPI failure restarts in software at once and keeps the episode', async () => {
    (ctl as any).vaapi = true;
    try {
        const h = make({ settings: { mode: 'Gate', frameProcess: 'Keep warm', hwDecode: 'Auto' } });
        await eventually(() => ctl.starts.length === 1);
        frame(ctl.starts[0]);
        h.raw(true);
        ctl.starts[0].exit('hwaccel failed: ffmpeg exited 251; [hwdownload] Failed to download frame');
        await eventually(() => ctl.starts.length === 2, 3000, 'immediate software restart');
        assert.equal(ctl.starts[1].o.hwaccel, false);
        assert.ok(!ctl.logs.some(l => /verifier unavailable/.test(String(l[1]))));
        await h.mixin.release();
    }
    finally { (ctl as any).vaapi = false; }
});

// ---- L7 / L8 / L3 / L10 ------------------------------------------------------------------------

test('L7: the burst queue is bounded (contract burst of 10)', async () => {
    const h = make({ settings: { mode: 'Gate' } });
    h.raw(true);
    await eventually(() => ctl.starts.length === 1);
    const s = ctl.starts[0];
    for (let i = 0; i < 40; i++) frame(s, Date.now());
    let done = 0;
    for (let i = 0; i < 60; i++) {
        await sleep(5);
        while (done < h.calls.frame.length) h.calls.frame[done++].d.res(idleReply);
    }
    assert.ok(h.calls.frame.length <= 11, `posted ${h.calls.frame.length}`);
    await h.mixin.release();
});

test('L8: a prototype-key mode value is rejected and falls back to shadow', async () => {
    const h = make({ settings: { mode: '__proto__' } });
    h.raw(true);
    assert.equal(motion(), true); // shadow: pass-through
    const st = (await h.mixin.getMixinSettings()).find(s => s.key === 'mode');
    assert.equal(st?.description, 'Off, Shadow (measure only) or Gate.');
    assert.match(String((await h.mixin.getMixinSettings()).find(x => x.key === 'status')!.value), /<span>Shadow<\/span>/);
    await h.mixin.release();
});

test('verifier id is the name slug plus the Scrypted device id, so duplicates cannot collide', async () => {
    const h = make({});
    assert.equal(h.mixin.verifierId, 'cam_1_cam1');
    await h.mixin.release();
});

test('L10: a duplicate service camera id is warned about', async () => {
    const h = make({ dup: 'Other Cam' });
    assert.ok(ctl.logs.some(l => /is also used by camera Other Cam/.test(l[1])));
    await h.mixin.release();
});

test('L5: an invalid stream override fails open and never starts ffmpeg', async () => {
    const h = make({ settings: { mode: 'Gate', streamUrl: 'file:///etc/passwd' } });
    h.raw(true);
    await sleep(50);
    assert.equal(motion(), true);
    assert.ok(ctl.logs.some(l => /only rtsp/.test(l[1])));
    await h.mixin.release();
});

test('Keep warm: a dead ffmpeg is restarted with a NEW startFrames (new getVideoStream), never reusing the old one', async () => {
    const h = make({ settings: { mode: 'Gate', frameProcess: 'Keep warm' } });
    await eventually(() => ctl.starts.length === 1);
    ctl.starts[0].exit('ffmpeg exited 1: boom');
    await eventually(() => ctl.starts.length === 2, 6000, 'warm restart');
    assert.notEqual(ctl.starts[0], ctl.starts[1]);
    await h.mixin.release();
});

/** a warm camera whose GPU start failed: running in software, GPU probe pending */
async function gpuFailed(settings: Record<string, any> = {}) {
    const h = make({ settings: { mode: 'Gate', frameProcess: 'Keep warm', hwDecode: 'Auto', ...settings } });
    await eventually(() => ctl.starts.length === 1);
    assert.equal(ctl.starts[0].o.hwaccel, true);
    ctl.starts[0].exit('hwaccel failed: ffmpeg exited 1');
    await eventually(() => ctl.starts.length === 2, 3000, 'software restart');
    assert.equal(ctl.starts[1].o.hwaccel, false);
    frame(ctl.starts[1]); // the software process is healthy: a failed probe is a GPU verdict
    return { h, m: h.mixin as any, sw: ctl.starts[1] };
}
/** the probe wait is over now */
const probeDue = (m: any) => { m.hwRetryAt = 1; m.hwRetryDue(); };
const probes = () => ctl.starts.filter(s => s.o.hwFirstFrameMs);

test('Hardware decode: a hwaccel failure restarts in software and schedules a GPU probe (jittered around 5 min)', async () => {
    (ctl as any).vaapi = true;
    try {
        const { h, m } = await gpuFailed();
        assert.ok(ctl.logs.some(l => /decode GPU failed, falling back to CPU for this camera; GPU again in [4-6] min/.test(String(l[1]))));
        const left = m.hwRetryAt - Date.now();
        assert.ok(left > 0.8 * 5 * 60_000 - 1000 && left <= 1.2 * 5 * 60_000, `wait ${left}`);
        assert.ok(m.hwRetryTimer, 'probe timer armed');
        await h.mixin.release();
        assert.equal(m.hwRetryTimer._destroyed, true, 'release clears the probe timer');
    }
    finally { (ctl as any).vaapi = false; }
});

test('Hardware decode: a failed GPU probe leaves the software process running and backs off', async () => {
    (ctl as any).vaapi = true;
    try {
        const { h, m, sw } = await gpuFailed();
        const gen = m.srcGen;
        probeDue(m);
        await eventually(() => probes().length === 1, 3000, 'probe');
        const p = probes()[0];
        assert.equal(p.o.hwaccel, true);
        assert.equal(p.o.hwFirstFrameMs, 8000);
        assert.equal(h.plugin.hwSlotsUsed, 1, 'the probe holds a slot');
        p.exit('hwaccel failed: no frame within 8000 ms');
        await eventually(() => ctl.logs.some(l => /GPU probe failed, staying on CPU; GPU again in/.test(String(l[1]))), 3000, 'probe failure');
        assert.equal(sw.stopped, false, 'the software process is untouched');
        assert.equal(m.frames !== undefined, true);
        assert.equal(m.srcGen, gen, 'a probe never changes srcGen');
        assert.equal(ctl.starts.length, 3, 'no restart of the camera process');
        assert.equal(h.plugin.hwSlotsUsed, 0, 'the slot is released');
        assert.equal(m.hwProbeFails, 1);
        assert.equal(m.hwFallbacks, 2);
        assert.ok(m.hwDisabled);
        const left = m.hwRetryAt - Date.now();
        assert.ok(left > 0.8 * 10 * 60_000 - 1000 && left <= 1.2 * 10 * 60_000, `second wait ${left}`);
        await h.mixin.release();
    }
    finally { (ctl as any).vaapi = false; }
});

test('Hardware decode: a successful probe switches to GPU at once when idle; the status shows the GPU failure until then', async () => {
    (ctl as any).vaapi = true;
    try {
        const { h, m, sw } = await gpuFailed();
        frame(sw);
        assert.deepEqual([m.status.stream.decode, m.status.stream.gpuFailed, m.status.stream.gpuFallbacks], ['cpu', true, 1]);
        probeDue(m);
        await eventually(() => probes().length === 1);
        frame(probes()[0]);
        await eventually(() => ctl.starts.length === 4, 3000, 'switch to GPU');
        assert.equal(probes()[0].stopped, true, 'the probe is stopped');
        assert.equal(sw.stopped, true);
        assert.equal(ctl.starts[3].o.hwaccel, true);
        assert.equal(ctl.starts[3].o.hwFirstFrameMs, undefined, 'the camera process is a normal start');
        assert.equal(m.hwRetryAt, 0);
        assert.equal(m.hwProbeFails, 0);
        assert.equal(h.plugin.hwSlotsUsed, 1, 'one slot: the GPU process');
        await h.mixin.release();
        assert.equal(h.plugin.hwSlotsUsed, 0);
    }
    finally { (ctl as any).vaapi = false; }
});

test('Hardware decode: a probe due during a scan waits about a minute instead', async () => {
    (ctl as any).vaapi = true;
    try {
        const { h, m } = await gpuFailed();
        m.syncSource(true);
        probeDue(m);
        await sleep(30);
        assert.equal(probes().length, 0, 'no probe during a scan');
        const left = m.hwRetryAt - Date.now();
        assert.ok(left > 0.8 * 60_000 - 1000 && left <= 1.2 * 60_000, `re-armed ${left}`);
        await h.mixin.release();
    }
    finally { (ctl as any).vaapi = false; }
});

test('Hardware decode: a probe success during a scan keeps the GPU slot and switches after the scan and its quiet period', async () => {
    (ctl as any).vaapi = true;
    try {
        const { h, m, sw } = await gpuFailed({ maxHwCameras: 1 });
        probeDue(m);
        await eventually(() => probes().length === 1);
        m.syncSource(true); // a scan starts while the probe runs
        frame(probes()[0]);
        await eventually(() => m.hwRetryAt === 0, 3000, 'probe success');
        await sleep(30);
        assert.equal(sw.stopped, false, 'no switch during the scan');
        assert.equal(ctl.starts.length, 3);
        assert.equal(m.hwSwitchPending, true);
        assert.equal(h.plugin.hwSlotsUsed, 1, 'the slot is kept for the switch');
        assert.equal(h.plugin.acquireHw({ id: 'other' }, 1), false, 'another camera cannot take it');
        m.syncSource(false);
        assert.equal(sw.stopped, false, 'no switch right at the scan end');
        assert.ok(m.hwSwitchTimer, 'quiet timer armed from the scan end');
        assert.equal(h.plugin.hwSlotsUsed, 1);
        m.scanEndedAt = Date.now() - 40_000; m.loopStartedAt = Date.now() - 45_000;
        m.switchToHw();
        await eventually(() => ctl.starts.length === 4, 3000, 'switch after the quiet period');
        assert.equal(sw.stopped, true);
        assert.equal(ctl.starts[3].o.hwaccel, true, 'the kept slot goes to the GPU process');
        assert.equal(h.plugin.hwSlotsUsed, 1);
        await h.mixin.release();
        assert.equal(h.plugin.hwSlotsUsed, 0);
    }
    finally { (ctl as any).vaapi = false; }
});

test('Hardware decode: an abandoned switch frees the kept slot; a GPU start after a probe that gets no slot probes again later', async () => {
    (ctl as any).vaapi = true;
    try {
        const { h, m } = await gpuFailed({ maxHwCameras: 1 });
        m.syncSource(true);
        m.syncSource(false); // recent scan: the switch will wait
        probeDue(m);
        await eventually(() => probes().length === 1);
        frame(probes()[0]);
        await eventually(() => m.hwRetryAt === 0);
        assert.ok(m.hwSwitchTimer);
        assert.equal(h.plugin.hwSlotsUsed, 1);
        m.stopSource(); // e.g. the mode is turned off
        assert.equal(m.hwSwitchTimer, undefined, 'switch dropped');
        assert.equal(h.plugin.hwSlotsUsed, 0, 'kept slot freed');
        // another camera takes the only slot; the next start wants the GPU (probation) and gets none
        h.plugin.hw.set('other', {});
        m.startSource();
        await eventually(() => last(h).o.hwaccel === false && !last(h).o.hwFirstFrameMs);
        assert.ok(m.hwDisabled, 'software until the next probe');
        const left = m.hwRetryAt - Date.now();
        assert.ok(left > 0.8 * 5 * 60_000 - 1000 && left <= 1.2 * 5 * 60_000, `probe re-armed ${left}`);
        h.plugin.hw.delete('other');
        await h.mixin.release();
    }
    finally { (ctl as any).vaapi = false; }
});

test('Hardware decode: a failed probe while the camera stream delivers no frames is not counted', async () => {
    (ctl as any).vaapi = true;
    try {
        const { h, m } = await gpuFailed();
        m.lastFrameAt = Date.now() - 60_000; // the camera's own stream is down too
        probeDue(m);
        await eventually(() => probes().length === 1);
        probes()[0].exit('ffmpeg exited 1: connection refused');
        await eventually(() => !m.hwProbe);
        assert.equal(m.hwProbeFails, 0, 'not a GPU failure');
        assert.equal(m.hwFallbacks, 1);
        assert.ok(ctl.logs.some(l => /GPU probe inconclusive/.test(String(l[1]))));
        const left = m.hwRetryAt - Date.now();
        assert.ok(left > 0.8 * 5 * 60_000 - 1000 && left <= 1.2 * 5 * 60_000, `same wait ${left}`);
        // the cap timer and a start failure are inconclusive as well
        m.streamUp = false;
        probeDue(m);
        await eventually(() => probes().length === 2);
        m.hwProbe.timer._onTimeout();
        assert.equal(m.hwProbeFails, 0);
        await h.mixin.release();
    }
    finally { (ctl as any).vaapi = false; }
});

test('Hardware decode: a probe success shortly after a scan waits for the quiet period', async () => {
    (ctl as any).vaapi = true;
    try {
        const { h, m, sw } = await gpuFailed();
        m.syncSource(true);
        m.syncSource(false);
        probeDue(m);
        await eventually(() => probes().length === 1);
        frame(probes()[0]);
        await eventually(() => m.hwRetryAt === 0);
        assert.equal(sw.stopped, false);
        assert.ok(m.hwSwitchTimer, 'switch timer armed');
        m.scanEndedAt = Date.now() - 40_000; m.loopStartedAt = Date.now() - 45_000;
        m.switchToHw();
        await eventually(() => ctl.starts.length === 4, 3000, 'switch after the quiet period');
        assert.equal(ctl.starts[3].o.hwaccel, true);
        await h.mixin.release();
    }
    finally { (ctl as any).vaapi = false; }
});

test('Hardware decode: no probe without a running stream (per trigger between scans, mode Off): the next start tries the GPU', async () => {
    (ctl as any).vaapi = true;
    try {
        const h = make({ settings: { mode: 'Gate', hwDecode: 'Auto' } });
        const m = h.mixin as any;
        m.syncSource(true);
        await eventually(() => ctl.starts.length === 1);
        ctl.starts[0].exit('hwaccel failed: ffmpeg exited 1');
        await eventually(() => ctl.starts.length === 2);
        assert.equal(ctl.starts[1].o.hwaccel, false);
        m.syncSource(false);
        assert.equal(m.frames, undefined, 'no process between triggers');
        probeDue(m);
        await sleep(30);
        assert.equal(ctl.starts.length, 2, 'no probe opens a stream');
        assert.equal(m.hwRetryAt, 0);
        assert.equal(m.hwOnProbation, true);
        assert.equal(h.plugin.hwSlotsUsed, 0);
        m.syncSource(true);
        await eventually(() => ctl.starts.length === 3);
        assert.equal(ctl.starts[2].o.hwaccel, true, 'the next start decodes on the GPU');
        ctl.starts[2].exit('hwaccel failed: ffmpeg exited 1');
        await eventually(() => ctl.starts.length === 4);
        assert.equal(m.hwProbeFails, 1, 'its failure counts toward the backoff');
        await h.mixin.release();

        const g = await gpuFailed();
        await g.h.mixin.putMixinSetting('mode', 'Off');
        const n = ctl.starts.length;
        probeDue(g.m);
        await sleep(30);
        assert.equal(ctl.starts.length, n, 'no probe while out of service');
        assert.equal(g.m.hwRetryAt, 0);
        await g.h.mixin.release();
    }
    finally { (ctl as any).vaapi = false; }
});

test('Hardware decode: per trigger, clean GPU run time adds up across processes; a GPU failure starts the sum over', async () => {
    (ctl as any).vaapi = true;
    try {
        const h = make({ settings: { mode: 'Gate', hwDecode: 'Auto' } });
        const m = h.mixin as any;
        m.hwOnProbation = true; m.hwProbeFails = 3;
        m.syncSource(true);
        await eventually(() => ctl.starts.length === 1);
        frame(ctl.starts[0]);
        assert.ok(m.hwCleanTimer);
        m.hwCleanSince -= 20 * 60_000; // this GPU process ran 20 min
        m.syncSource(false);
        assert.ok(Math.abs(m.hwCleanMs - 20 * 60_000) < 1000, `summed ${m.hwCleanMs}`);
        assert.equal(m.hwProbeFails, 3);
        m.syncSource(true);
        await eventually(() => ctl.starts.length === 2);
        frame(ctl.starts[1]);
        assert.ok(Math.abs(m.hwCleanTimer._idleTimeout - 10 * 60_000) < 1000, 'only the remaining 10 min');
        m.hwCleanTimer._onTimeout();
        assert.equal(m.hwProbeFails, 0, 'reset at 30 min in total');
        assert.equal(m.hwOnProbation, false);
        // a failure starts the sum over
        m.hwOnProbation = true; m.hwProbeFails = 1; m.hwCleanMs = 25 * 60_000;
        m.syncSource(false); m.syncSource(true);
        await eventually(() => ctl.starts.length === 3);
        frame(ctl.starts[2]);
        ctl.starts[2].exit('hwaccel failed: ffmpeg exited 1; Failed to transfer data to output frame');
        await eventually(() => m.hwProbeFails === 2);
        assert.equal(m.hwCleanMs, 0);
        await h.mixin.release();
    }
    finally { (ctl as any).vaapi = false; }
});

test('Hardware decode: the GPU retry jitter spreads short numeric camera ids over the window', () => {
    const { spreadJitter } = require('../src/mixin');
    const waits = ['27', '30', '31', '34'].map(id => 0.8 * 5 * 60_000 + spreadJitter(id, 0.4 * 5 * 60_000));
    assert.ok(Math.max(...waits) - Math.min(...waits) >= 60_000, `spread ${waits}`);
    assert.ok(waits.every(w => w >= 4 * 60_000 && w < 6 * 60_000));
    assert.equal(new Set(waits.map(w => Math.round(w / 1000))).size, 4, 'no two cameras in the same second');
});

test('Hardware decode: a probe timer that fires early waits the rest, and never restarts the process', async () => {
    (ctl as any).vaapi = true;
    try {
        const { h, m, sw } = await gpuFailed();
        m.hwRetryAt = Date.now() + 40; // the timer fired before the due time
        m.hwRetryDue();
        assert.equal(probes().length, 0, 'not yet');
        assert.ok(m.hwDisabled, 'still software');
        await eventually(() => probes().length === 1, 3000, 'probe after the remainder');
        assert.equal(sw.stopped, false);
        await h.mixin.release();
    }
    finally { (ctl as any).vaapi = false; }
});

test('Hardware decode: no probe when GPU decode is Off, or when the process already decodes on the GPU', async () => {
    (ctl as any).vaapi = true;
    try {
        const { h, m } = await gpuFailed();
        const { DEFAULTS } = require('../src/defaults') as typeof import('../src/defaults');
        (DEFAULTS as any).hwDecode = 'Off';
        probeDue(m);
        await sleep(30);
        assert.equal(probes().length, 0);
        assert.ok(m.hwRetryAt > Date.now(), 'looked at again later');
        await h.mixin.release();

        const k = make({ settings: { mode: 'Gate', frameProcess: 'Keep warm', hwDecode: 'Auto' } });
        await eventually(() => ctl.starts.length === 1);
        const km = k.mixin as any;
        assert.equal(km.srcHw, true);
        probeDue(km);
        await sleep(30);
        assert.equal(ctl.starts.length, 1, 'no probe and no restart');
        assert.equal(km.hwRetryAt, 0);
        await k.mixin.release();
    }
    finally { (ctl as any).vaapi = false; }
});

test('Hardware decode: a probe with every GPU slot taken is postponed, and slots stay balanced', async () => {
    (ctl as any).vaapi = true;
    try {
        const { h, m } = await gpuFailed({ maxHwCameras: 1 });
        h.plugin.hw.set('other', {});
        probeDue(m);
        await sleep(30);
        assert.equal(probes().length, 0);
        assert.ok(ctl.logs.some(l => /GPU probe postponed/.test(String(l[1]))));
        assert.ok(m.hwRetryAt > Date.now() + 0.8 * 5 * 60_000 - 1000, 'rescheduled');
        assert.equal(h.plugin.hwSlotsUsed, 1);
        h.plugin.hw.delete('other');
        probeDue(m);
        await eventually(() => probes().length === 1);
        assert.equal(h.plugin.hwSlotsUsed, 1);
        probes()[0].exit('ffmpeg exited 1: boom');
        await eventually(() => !m.hwProbe);
        assert.equal(h.plugin.hwSlotsUsed, 0);
        await h.mixin.release();
    }
    finally { (ctl as any).vaapi = false; }
});

/** probe due, the probe delivers a frame and the idle camera switches; returns the new GPU process */
async function probeSucceeds(m: any) {
    const n = ctl.starts.length;
    probeDue(m);
    await eventually(() => ctl.starts.length === n + 1, 3000, 'probe');
    frame(ctl.starts[n]);
    await eventually(() => ctl.starts.length === n + 2 && m.srcHw === true, 3000, 'switch to GPU');
    return ctl.starts[n + 1];
}

test('Hardware decode: 6 failed probes in a row stop the probes until restart, logged once', async () => {
    (ctl as any).vaapi = true;
    try {
        const g = await gpuFailed();
        for (let i = 1; i <= 6; i++) {
            probeDue(g.m);
            await eventually(() => probes().length === i);
            probes()[i - 1].exit('hwaccel failed: no frame');
            await eventually(() => g.m.hwProbeFails === i);
        }
        assert.equal(g.m.hwRetryAt, Infinity);
        assert.equal(g.m.hwRetryTimer, undefined, 'no further probe');
        assert.equal(ctl.logs.filter(l => /GPU decode failed 6 times in a row/.test(String(l[1]))).length, 1);
        g.m.hwRetryDue();
        await sleep(30);
        assert.equal(probes().length, 6, 'given up');
        assert.ok(g.m.hwDisabled);
        await g.h.mixin.release();
    }
    finally { (ctl as any).vaapi = false; }
});

test('Hardware decode: a probe success keeps the backoff; only a GPU process running cleanly for 30 min resets it', async () => {
    (ctl as any).vaapi = true;
    try {
        const g = await gpuFailed();
        for (let i = 1; i <= 2; i++) {
            probeDue(g.m);
            await eventually(() => probes().length === i);
            probes()[i - 1].exit('hwaccel failed: no frame');
            await eventually(() => g.m.hwProbeFails === i);
        }
        let gpu = await probeSucceeds(g.m);
        assert.equal(g.m.hwProbeFails, 2, 'a probe success does not reset the backoff');
        assert.equal(g.m.hwCleanTimer, undefined, 'no clean-run timer before the first frame');
        frame(gpu);
        const t = g.m.hwCleanTimer;
        assert.ok(t && !t._destroyed, 'clean-run timer armed at the first GPU frame');
        g.m.stopSource(); // a stopped GPU process never counts as a clean run
        assert.equal(t._destroyed, true);
        g.m.startSource();
        await eventually(() => last(g.h).o.hwaccel === true && !last(g.h).stopped);
        gpu = last(g.h);
        frame(gpu);
        g.m.hwCleanTimer._onTimeout(); // 30 min later
        assert.equal(g.m.hwProbeFails, 0, 'reset by the clean run');
        assert.equal(g.m.hwOnProbation, false);
        assert.ok(ctl.logs.some(l => /GPU decode ran cleanly for 30 min/.test(String(l[1]))));
        // a later GPU failure starts over at 5 min
        gpu.exit('hwaccel failed: ffmpeg exited 1');
        await eventually(() => g.m.srcHw === false && g.m.hwDisabled, 3000, 'software again');
        assert.equal(g.m.hwProbeFails, 0);
        assert.ok(g.m.hwRetryAt - Date.now() <= 1.2 * 5 * 60_000);
        await g.h.mixin.release();
        assert.equal(g.m.hwCleanTimer?._destroyed ?? true, true, 'release clears the clean-run timer');
    }
    finally { (ctl as any).vaapi = false; }
});

test('Hardware decode: a GPU that passes probes but fails in use backs off 5, 10, 20 min... and gives up after 6', async () => {
    (ctl as any).vaapi = true;
    try {
        const g = await gpuFailed();
        for (let i = 1; i <= 6; i++) {
            const gpu = await probeSucceeds(g.m);
            frame(gpu);
            gpu.exit('hwaccel failed: ffmpeg exited 1; Failed to transfer data to output frame');
            await eventually(() => g.m.hwProbeFails === i && g.m.srcHw === false, 3000, `runtime failure ${i}`);
            await eventually(() => last(g.h).o.hwaccel === false, 3000, 'software restart');
            if (i < 6) {
                const left = g.m.hwRetryAt - Date.now();
                const want = Math.min(60, 5 * 2 ** i) * 60_000;
                assert.ok(left > 0.8 * want - 1000 && left <= 1.2 * want, `wait ${i}: ${left}`);
            }
        }
        assert.equal(g.m.hwRetryAt, Infinity);
        assert.equal(g.m.hwRetryTimer, undefined);
        assert.equal(ctl.logs.filter(l => /decode GPU failed again after a successful probe/.test(String(l[1]))).length, 5);
        assert.equal(ctl.logs.filter(l => /GPU decode failed 6 times in a row/.test(String(l[1]))).length, 1);
        assert.equal(g.m.hwFallbacks, 7);
        assert.equal(g.h.plugin.hwSlotsUsed, 0);
        await g.h.mixin.release();
    }
    finally { (ctl as any).vaapi = false; }
});

test('Hardware decode: release() during a probe stops it, frees its slot and ignores its late result', async () => {
    (ctl as any).vaapi = true;
    try {
        const { h, m, sw } = await gpuFailed();
        probeDue(m);
        await eventually(() => probes().length === 1);
        const p = probes()[0];
        assert.equal(h.plugin.hwSlotsUsed, 1);
        await h.mixin.release();
        assert.equal(p.stopped, true);
        assert.equal(sw.stopped, true);
        assert.equal(m.hwProbe, undefined);
        assert.equal(h.plugin.hwSlotsUsed, 0);
        const n = ctl.starts.length;
        frame(p);
        p.exit('hwaccel failed: late');
        await sleep(30);
        assert.equal(ctl.starts.length, n, 'nothing restarts');
        assert.equal(m.hwProbeFails, 0);
    }
    finally { (ctl as any).vaapi = false; }
});

test('Hardware decode: the GPU retry waits 5 min, doubling per failure, at most 1 h', () => {
    const { hwRetryMs } = require('../src/mixin');
    assert.deepEqual([0, 1, 2, 3, 4, 9].map(n => hwRetryMs(n) / 60_000), [5, 10, 20, 40, 60, 60]);
});

test('settings: Refresh and Status on top, then Mode with a short description (no repeated summary)', async () => {
    const h = make({ settings: { mode: 'Gate' } });
    const st = await h.mixin.getMixinSettings();
    assert.deepEqual(st.map(x => x.key), ['refresh', 'status', 'mode', 'detect', 'stream', 'zoomOut', 'animalStart', 'animalKeep', 'minPerson', 'minVehicle', 'minAnimal', 'maxPerson', 'singleMinHeight', 'shapeHold', 'shapeThreshold', 'coveredHold', 'parkingSpots', 'forgetSpots', 'lookalikes', 'forgetLookalikes', 'tamper', 'zoneNames']);
    assert.equal(st[1].type, 'html');
    assert.equal(st[1].readonly, true);
    assert.ok(!st.some(x => x.group), 'one group only (the mixin default)');
    assert.match(String(st[1].value), /Episodes/);
    assert.equal(st[2].description, 'Off, Shadow (measure only) or Gate.');
    await h.mixin.release();
});

test('status panel: a person reply shows analysing/person confirmed and is throttled to the settings page', async () => {
    const h = make({ settings: { mode: 'Gate' } });
    h.raw(true);
    await eventually(() => ctl.starts.length === 1);
    frame(ctl.starts[0]);
    await eventually(() => h.calls.frame.length === 1);
    h.calls.frame[0].d.res({ ...confirmedReply, detections: [{ cls: 'person', score: 0.9, box: [0.1, 0.1, 0.4, 0.8] }], total_ms: 12 });
    await sleep(30);
    const html = String((await h.mixin.getMixinSettings()).find(x => x.key === 'status')!.value);
    assert.match(html, /Detected<\/div><div>person 0\.90/);
    assert.match(html, /Motion ON/);
    await h.mixin.release();
});

const flat = () => new Uint8Array(128 * 72);
const smallBlob = () => { const g = new Uint8Array(128 * 72); for (let y = 20; y < 26; y++) for (let x = 40; x < 46; x++) g[y * 128 + x] = 200; return g; };
const blobFrame = () => { const g = new Uint8Array(128 * 72); for (let y = 20; y < 40; y++) for (let x = 40; x < 60; x++) g[y * 128 + x] = 200; return g; };

test('Shadow: a pixel-gate hit runs the same verified unflagged episode as Gate; wouldPublish ON, motion never written', async () => {
    const h = make({ settings: { mode: 'Shadow', frameProcess: 'Keep warm', gate: { warmupFrames: 0 } as any } });
    await eventually(() => ctl.starts.length === 1);
    const s = ctl.starts[0];
    frame(s);
    s.o.gray.onGray(flat());
    s.o.gray.onGray(flat());
    await sleep(30);
    assert.equal(h.calls.frame.length, 0);
    s.o.gray.onGray(blobFrame());
    await eventually(() => h.calls.frame.length === 1);
    assert.equal(h.calls.frame[0].a[3], true, 'prio=low');
    h.calls.frame[0].d.res(confirmedReply);
    await eventually(() => ctl.logs.some(l => /person seen but camera did not trigger: would raise motion \(Shadow\)/.test(String(l[1]))));
    assert.equal(ctl.writes.length, 0, 'Shadow never publishes the unflagged raise');
    assert.equal(h.mixin['episode'].wouldPublish, true, 'but it would (same decision as Gate)');
    assert.match(String((await h.mixin.getMixinSettings()).find(x => x.key === 'status')!.value), /Would publish ON/);
    await h.mixin.release();
});

test('Gate: a pixel change alone never raises motion; it only asks the service (synthetic episode, vetoed on a person-less verdict)', async () => {
    const h = make({ settings: { mode: 'Gate', frameProcess: 'Keep warm', confirmTimeoutS: 1, gate: { warmupFrames: 0 } as any } });
    await eventually(() => ctl.starts.length === 1);
    const s = ctl.starts[0];
    frame(s);
    s.o.gray.onGray(flat());
    s.o.gray.onGray(blobFrame());
    await eventually(() => h.calls.frame.length === 1);
    assert.equal(h.calls.frame[0].a[3], true, 'low priority while no camera episode');
    h.calls.frame[0].d.res(idleReply);
    await sleep(1300);
    assert.equal(ctl.writes.filter(w => w[1] === true).length, 0);
    assert.equal(motion(), false);
    assert.ok(!ctl.logs.some(l => /raised motion/.test(String(l[1]))));
    // a person-less synthetic scan leaves no trace in the history, and a cooldown blocks an immediate re-scan on a small opening
    assert.ok(!/Unflagged/.test(String((await h.mixin.getMixinSettings()).find(x => x.key === 'status')!.value).replace(/Unflagged persons/g, '')));
    s.o.gray.onGray(flat());
    s.o.gray.onGray(smallBlob());
    await sleep(50);
    assert.equal(h.calls.reset.length, 1, 'cooldown after a person-less scan');
    await h.mixin.release();
});

test('Gate: a big gate opening skips the cooldown and samples at the burst rate; a small one does not', async () => {
    const h = make({ fast: true, settings: { mode: 'Gate', frameProcess: 'Keep warm', confirmTimeoutS: 1, gate: { warmupFrames: 0 } as any } });
    await eventually(() => ctl.starts.length === 1);
    const s = ctl.starts[0];
    frame(s);
    s.o.gray.onGray(flat());
    s.o.gray.onGray(smallBlob()); // 8x8 px after dilation: below gateBurstBlob
    await eventually(() => h.calls.frame.length === 1);
    const answered = new Set<any>();
    const answer = setInterval(() => { for (const c of h.calls.frame) if (!answered.has(c)) { answered.add(c); c.d.res(idleReply); } }, 20);
    await eventually(() => !h.mixin['episode'].scanning, 3000, 'vetoed: the cooldown starts');
    assert.equal(h.calls.reset.length, 1);
    s.o.gray.onGray(flat());
    s.o.gray.onGray(smallBlob());
    await sleep(50);
    assert.equal(h.calls.reset.length, 1, 'a small opening waits for the cooldown');
    const bursts = (s as any).burst.length;
    s.o.gray.onGray(flat());
    s.o.gray.onGray(blobFrame()); // 20x20 px: a big opening
    await eventually(() => h.calls.reset.length === 2, 2000, 'a new scan inside the cooldown');
    assert.equal((s as any).burst.slice(bursts).includes(true), true, 'burst rate on');
    clearInterval(answer);
    await h.mixin.release();
});

test('Gate: big gate openings are paid from a token bucket; an empty bucket keeps the cooldown', async () => {
    const h = make({ fast: true, settings: { mode: 'Gate', frameProcess: 'Keep warm', confirmTimeoutS: 1, gate: { warmupFrames: 0 } as any } });
    await eventually(() => ctl.starts.length === 1);
    const s = ctl.starts[0];
    frame(s);
    const m = h.mixin as any;
    const t0 = 1_000_000;
    m.gateTokens = 30_000; m.gateTokensAt = t0;
    assert.equal(m.gateBudget(t0 + 10_000), 30_000, 'capped at 30 s');
    m.gateTokens = 0;
    assert.equal(m.gateBudget(t0 + 14_000), 2_000, 'refilled at 0.5 ms per ms');
    s.o.gray.onGray(flat());
    s.o.gray.onGray(smallBlob());
    await eventually(() => h.calls.frame.length === 1);
    const answered = new Set<any>();
    const answer = setInterval(() => { for (const c of h.calls.frame) if (!answered.has(c)) { answered.add(c); c.d.res(idleReply); } }, 20);
    await eventually(() => !m.episode.scanning, 3000, 'vetoed');
    m.gateTokens = 0; m.gateTokensAt = Number.MAX_SAFE_INTEGER; // empty, no refill
    s.o.gray.onGray(flat());
    s.o.gray.onGray(blobFrame());
    await sleep(50);
    assert.equal(h.calls.reset.length, 1, 'no budget: the cooldown holds');
    clearInterval(answer);
    await h.mixin.release();
});

test('Gate: a confirmed person in an unflagged scan raises motion once, holds while present, releases when gone; camera raw mid-scan merges', async () => {
    const h = make({ settings: { mode: 'Gate', frameProcess: 'Keep warm', gate: { warmupFrames: 0 } as any } });
    await eventually(() => ctl.starts.length === 1);
    const s = ctl.starts[0];
    frame(s);
    s.o.gray.onGray(flat());
    s.o.gray.onGray(blobFrame());
    await eventually(() => h.calls.frame.length === 1);
    assert.equal(motion(), false);
    h.calls.frame[0].d.res(confirmedReply);
    await eventually(() => motion() === true);
    assert.ok(ctl.logs.some(l => /person seen but camera did not trigger: raised motion \(gate/.test(String(l[1]))));
    const trues = () => ctl.writes.filter(w => w[1] === true).length;
    assert.equal(trues(), 1);
    h.raw(true); // the camera catches up: merged into the same episode, no second motion edge
    await sleep(50);
    assert.equal(trues(), 1);
    assert.equal(motion(), true);
    h.raw(false);
    await sleep(50);
    assert.equal(motion(), true, 'still held by the service');
    frame(s, Date.now() + 10);
    await eventually(() => h.calls.frame.length === 2);
    assert.equal(h.calls.frame[1].a[3], false, 'normal priority once a camera episode owns it');
    h.calls.frame[1].d.res(idleReply); // the service says gone
    await eventually(() => motion() === false);
    assert.equal(trues(), 1);
    await h.mixin.release();
});

test('gate monitoring: not posted while a camera episode is active', async () => {
    const h = make({ settings: { mode: 'Shadow', frameProcess: 'Keep warm', gate: { warmupFrames: 0 } as any } });
    await eventually(() => ctl.starts.length === 1);
    const s = ctl.starts[0];
    frame(s);
    const flat = new Uint8Array(128 * 72), blob = new Uint8Array(128 * 72).fill(200);
    s.o.gray.onGray(flat);
    h.raw(true); // camera episode in progress
    await eventually(() => h.calls.frame.length === 1); // the episode's own pre-roll frame
    h.calls.frame[0].d.res(idleReply);
    await sleep(30);
    s.o.gray.onGray(blob);
    await sleep(30);
    assert.equal(h.calls.frame.length, 1, 'the gate path added no request');
    await h.mixin.release();
});

test('the warm stream request asks the rebroadcast for enough history to contain a sync frame', async () => {
    const h = make({ settings: { mode: 'Gate', frameProcess: 'Keep warm' } });
    await eventually(() => ctl.starts.length === 1);
    assert.ok(ctl.starts[0].o.prebufferMs >= 8000);
    await h.mixin.release();
});

test('panel: a 0.26 detection is a weak candidate, not a person; 0.9 is a person', async () => {
    const h = make({ settings: { mode: 'Gate' } });
    h.raw(true);
    await eventually(() => ctl.starts.length === 1);
    frame(ctl.starts[0]);
    await eventually(() => h.calls.frame.length === 1);
    h.calls.frame[0].d.res({ ...idleReply, detections: [{ cls: 'person', score: 0.26, box: [0.1, 0.1, 0.3, 0.5] }], total_ms: 33 });
    await sleep(30);
    const html = String((await h.mixin.getMixinSettings()).find(x => x.key === 'status')!.value);
    assert.match(html, /Detected<\/div><div style="opacity:\.7">nothing/);
    assert.match(html, /possible 0\.26/);
    await h.mixin.release();
});

test('an oversized snapshot is logged once with its size and the panel says so instead of showing nothing', async () => {
    const h = make({ settings: { mode: 'Gate' } });
    h.raw(true);
    await eventually(() => ctl.starts.length === 1);
    ctl.starts[0].o.onFrame(Buffer.alloc(130 * 1024), Date.now());
    await eventually(() => h.calls.frame.length === 1);
    h.calls.frame[0].d.res(idleReply);
    ctl.starts[0].o.onFrame(Buffer.alloc(130 * 1024), Date.now() + 1);
    await sleep(60);
    assert.equal(ctl.logs.filter(l => /too large for the panel thumbnail/.test(String(l[1]))).length, 1);
    assert.ok(ctl.logs.some(l => /130 KB/.test(String(l[1]))));
    assert.match(String((await h.mixin.getMixinSettings()).find(x => x.key === 'status')!.value), /Snapshot too large/);
    await h.mixin.release();
});

test('panel: the latest delivered frame is shown as a live frame before anything was analysed', async () => {
    const h = make({ settings: { mode: 'Shadow', frameProcess: 'Keep warm' } });
    await eventually(() => ctl.starts.length === 1);
    frame(ctl.starts[0]);
    const html = String((await h.mixin.getMixinSettings()).find(x => x.key === 'status')!.value);
    assert.ok(html.includes('<img'));
    assert.match(html, /live, not analysed/);
    await h.mixin.release();
});

const vehicleMoving = { person: { state: 'idle', confirmed: false, present: false }, vehicle: { moving: true }, detections: [{ cls: 'car', score: 0.9, box: [0.1, 0.1, 0.5, 0.5] }] };
const parkedReply = { person: { state: 'idle', confirmed: false, present: false }, vehicle: { moving: false, tracks: [{ id: 1, cls: 'car', parked: true, since_ms: 99999 }] } };

test('decisions: a moving vehicle confirms and holds in Gate; a parked one never does; the log says which group', async () => {
    const h = make({ settings: { mode: 'Gate' } });
    h.raw(true);
    await eventually(() => ctl.starts.length === 1);
    frame(ctl.starts[0]);
    await eventually(() => h.calls.frame.length === 1);
    h.calls.frame[0].d.res(parkedReply);
    await sleep(40);
    assert.equal(motion(), false);
    frame(ctl.starts[0], Date.now() + 5);
    await eventually(() => h.calls.frame.length === 2);
    h.calls.frame[1].d.res(vehicleMoving);
    await sleep(40);
    assert.equal(motion(), false, 'one vehicle frame never confirms');
    frame(ctl.starts[0], Date.now() + 10);
    await eventually(() => h.calls.frame.length === 3);
    h.calls.frame[2].d.res(vehicleMoving);
    await eventually(() => motion() === true);
    await h.mixin.release();
});

test('claim: the camera says people, only a person confirms; vehicle alone does not raise motion', async () => {
    const h = make({ settings: { mode: 'Gate' } });
    h.raw(true);
    h.claim('people');
    await eventually(() => ctl.starts.length === 1);
    frame(ctl.starts[0]);
    await eventually(() => h.calls.frame.length === 1);
    h.calls.frame[0].d.res(vehicleMoving);
    await sleep(40);
    assert.equal(motion(), false);
    frame(ctl.starts[0], Date.now() + 5);
    await eventually(() => h.calls.frame.length === 2);
    h.calls.frame[1].d.res(confirmedReply);
    await eventually(() => motion() === true);
    await h.mixin.release();
});

test('claim a package: not verifiable, logged and passed through (Gate raises motion at once, released with raw)', async () => {
    const h = make({ settings: { mode: 'Gate' } });
    h.raw(true);
    h.claim('package');
    await eventually(() => motion() === true);
    assert.ok(ctl.logs.some(l => /camera claims package: not verifiable, passing through/.test(String(l[1]))));
    h.raw(false);
    await eventually(() => motion() === false);
    await h.mixin.release();
});

test('Shadow judges claims like Gate (would pass an unverifiable claim through) while publishing raw', async () => {
    const h = make({ settings: { mode: 'Shadow' } });
    h.raw(true);
    h.claim('package');
    await sleep(40);
    assert.ok(ctl.logs.some(l => /not verifiable/.test(String(l[1]))));
    assert.equal(motion(), true);
    assert.equal(h.mixin['episode'].wouldPublish, true);
    await h.mixin.release();
});

test('unflagged monitoring raises motion for a moving vehicle in Gate (any group), parked never', async () => {
    const h = make({ settings: { mode: 'Gate', frameProcess: 'Keep warm', gate: { warmupFrames: 0 } as any } });
    await eventually(() => ctl.starts.length === 1);
    const s = ctl.starts[0];
    frame(s);
    s.o.gray.onGray(new Uint8Array(128 * 72));
    const b = new Uint8Array(128 * 72); for (let y = 20; y < 40; y++) for (let x = 40; x < 60; x++) b[y * 128 + x] = 200;
    s.o.gray.onGray(b);
    await eventually(() => h.calls.frame.length === 1);
    h.calls.frame[0].d.res(vehicleMoving);
    await sleep(40);
    assert.equal(motion(), false, 'a single frame never confirms');
    frame(s, Date.now() + 700);
    await eventually(() => h.calls.frame.length === 2);
    h.calls.frame[1].d.res(vehicleMoving);
    await eventually(() => motion() === true);
    assert.ok(ctl.logs.some(l => /vehicle seen but camera did not trigger: raised motion/.test(String(l[1]))));
    await h.mixin.release();
});

test('Detect setting: Person only ignores a sustained vehicle; the description names the enabled set; empty means all', async () => {
    const h = make({ settings: { mode: 'Gate', detect: ['Person'] } });
    h.raw(true);
    await eventually(() => ctl.starts.length === 1);
    for (let i = 0; i < 2; i++) {
        frame(ctl.starts[0], Date.now() + i * 5);
        await eventually(() => h.calls.frame.length === i + 1);
        h.calls.frame[i].d.res(vehicleMoving);
    }
    await sleep(60);
    assert.equal(motion(), false);
    const st = await h.mixin.getMixinSettings();
    assert.deepEqual(h.mixin['detectGroups'](), ['person']);
    await h.mixin.release();
    const all = make({ settings: { mode: 'Gate', detect: [] } });
    assert.ok(!/Detect:/.test(String((await all.mixin.getMixinSettings()).find(x => x.key === 'mode')?.description)));
    await all.mixin.release();
});

test('GPU slot lifecycle at the mixin: held while a hardware process runs, freed on fallback, a software start holds none', async () => {
    (ctl as any).vaapi = true;
    try {
        const h = make({ settings: { mode: 'Gate', frameProcess: 'Keep warm', hwDecode: 'Auto' } });
        await eventually(() => ctl.starts.length === 1);
        assert.equal(ctl.starts[0].o.hwaccel, true);
        assert.equal(h.plugin.hw.size, 1);
        assert.ok(ctl.logs.some(l => /GPU decode slots: 1\/64 used/.test(String(l[1]))));
        ctl.starts[0].exit('hwaccel failed: ffmpeg exited 1');
        await eventually(() => ctl.starts.length === 2, 3000);
        assert.equal(ctl.starts[1].o.hwaccel, false);
        assert.equal(h.plugin.hw.size, 0, 'the failed camera freed its slot and the software start holds none');
        await h.mixin.release();
    }
    finally { (ctl as any).vaapi = false; }
});

test('Detect change applies to the running episode without a restart, is logged and shown as Detecting', async () => {
    const h = make({ settings: { mode: 'Gate' } });
    h.raw(true);
    await eventually(() => ctl.starts.length === 1);
    frame(ctl.starts[0]);
    await eventually(() => h.calls.frame.length === 1);
    await h.mixin.putMixinSetting('detect', ['Animal']);
    assert.ok(ctl.logs.some(l => /Detect: animal$/.test(String(l[1]))));
    h.calls.frame[0].d.res(confirmedReply);
    await sleep(40);
    assert.equal(motion(), false, 'person is off now: it no longer confirms');
    assert.deepEqual(h.mixin['detectGroups'](), ['animal']);
    await h.mixin.putMixinSetting('detect', ['Person', 'Vehicle', 'Animal']);
    assert.deepEqual(h.mixin['detectGroups'](), ['person', 'vehicle', 'animal']);
    frame(ctl.starts[0], Date.now() + 5);
    await eventually(() => h.calls.frame.length === 2);
    h.calls.frame[1].d.res(confirmedReply);
    await eventually(() => motion() === true);
    await h.mixin.putMixinSetting('mode', 'Shadow');
    assert.ok(ctl.logs.some(l => /Mode: Shadow/.test(String(l[1]))));
    await h.mixin.release();
});

test('Detect value is parsed whatever the UI sends: array, comma string, JSON string, single string, junk, empty', async () => {
    for (const [v, want] of [[['Vehicle', 'Animal'], 'vehicle, animal'], ['Person,Vehicle', 'person, vehicle'], ['["Animal"]', 'animal'], ['animal', 'animal'], ['nonsense', 'person, vehicle, animal'], ['', 'person, vehicle, animal'], [[], 'person, vehicle, animal']] as [any, string][]) {
        const h = make({ settings: { mode: 'Gate', detect: v } });
        assert.equal(h.mixin['detectGroups']().join(', '), want, `${JSON.stringify(v)} -> ${want}`);
        await h.mixin.release();
    }
});

test('Settings notifications: none from frames, episodes, replies, timers or health; exactly one after the user\'s own save', async () => {
    const h = make({ settings: { mode: 'Gate' } });
    h.raw(true);
    await eventually(() => ctl.starts.length === 1);
    frame(ctl.starts[0]);
    await eventually(() => h.calls.frame.length === 1);
    h.calls.frame[0].d.res(confirmedReply);
    await eventually(() => motion() === true);
    h.mixin.onHealth(true, '');
    h.mixin.onHealth(false, 'down');
    h.mixin.onHealth(true, '');
    h.raw(false);
    await sleep(1300); // timers (tick) run
    assert.equal((ctl as any).notified, 0, 'nothing may re-render the page under the user\'s hands');
    const r = await h.mixin.putMixinSetting('detect', ['Person']);
    assert.equal((ctl as any).notified, 1, 'exactly one, right after the user\'s save');
    assert.equal(r, true, 'handled: the base class does not notify again');
    await h.mixin.release();
});

test('claim is a hint only: a person under a dog_cat claim still confirms; a bicycle claim is ignored', async () => {
    const h = make({ settings: { mode: 'Gate' } });
    h.raw(true);
    h.claim('dog_cat');
    await eventually(() => ctl.starts.length === 1);
    frame(ctl.starts[0]);
    await eventually(() => h.calls.frame.length === 1);
    h.calls.frame[0].d.res(confirmedReply);
    await eventually(() => motion() === true);
    await h.mixin.release();
    const b = make({ settings: { mode: 'Gate' } });
    b.raw(true);
    b.claim('bicycle');
    await sleep(40);
    assert.ok(!ctl.logs.some(l => /not verifiable/.test(String(l[1]))), 'a bicycle claim is not a claim');
    await b.mixin.release();
});

const blobG = () => { const g = new Uint8Array(128 * 72); for (let y = 20; y < 40; y++) for (let x = 40; x < 60; x++) g[y * 128 + x] = 200; return g; };

test('pixel-gate episode: degrade never publishes motion; after a veto the camera\'s own trigger starts a fresh episode in the same second', async () => {
    const h = make({ settings: { mode: 'Gate', frameProcess: 'Keep warm', confirmTimeoutS: 1, gate: { warmupFrames: 0 } as any } });
    await eventually(() => ctl.starts.length === 1);
    const s = ctl.starts[0];
    frame(s);
    s.o.gray.onGray(new Uint8Array(128 * 72));
    s.o.gray.onGray(blobG());
    await eventually(() => h.calls.frame.length === 1);
    h.mixin.onHealth(false, 'down');
    await sleep(40);
    assert.equal(ctl.writes.filter(w => w[1] === true).length, 0, 'degraded pass-through is the camera\'s raw only');
    h.mixin.onHealth(true, '');
    await sleep(40);
    const resets = h.calls.reset.length;
    h.raw(true);
    await eventually(() => h.calls.reset.length === resets + 1, 3000, 'camera trigger starts its own episode');
    await h.mixin.release();
});

test('a synthetic confirmation publishes true before any camera event, and the release publishes false; startup alone never writes', async () => {
    const h = make({ settings: { mode: 'Gate', frameProcess: 'Keep warm', gate: { warmupFrames: 0 } as any } });
    await eventually(() => ctl.starts.length === 1);
    assert.equal(ctl.writes.length, 0);
    const s = ctl.starts[0];
    frame(s);
    s.o.gray.onGray(new Uint8Array(128 * 72));
    s.o.gray.onGray(blobG());
    await eventually(() => h.calls.frame.length === 1);
    h.calls.frame[0].d.res(confirmedReply);
    await eventually(() => motion() === true);
    frame(s, Date.now() + 5);
    await eventually(() => h.calls.frame.length === 2);
    h.calls.frame[1].d.res(idleReply);
    await eventually(() => motion() === false);
    assert.deepEqual(ctl.writes.map(w => w[1]), [true, false]);
    await h.mixin.release();
});

test('a failing source restart is not respawned per event: the backoff timer owns the next spawn', async () => {
    const h = make({ settings: { mode: 'Gate' } });
    h.raw(true);
    await eventually(() => ctl.starts.length === 1);
    ctl.starts[0].exit('ffmpeg exited 1');
    await sleep(100);
    h.mixin.onHealth(true, '');
    h.mixin.applyConfig();
    await sleep(200);
    assert.equal(ctl.starts.length, 1, 'no spawn before the backoff delay');
    await eventually(() => ctl.starts.length === 2, 3000);
    await h.mixin.release();
});

test('a malformed reply field is a skipped frame, never an outage', async () => {
    const h = make({ settings: { mode: 'Gate' } });
    h.raw(true);
    await eventually(() => ctl.starts.length === 1);
    frame(ctl.starts[0]);
    await eventually(() => h.calls.frame.length === 1);
    h.calls.frame[0].d.res({ ...idleReply, detections: [{ cls: 'car', score: 0.9, box: null }], vehicle: { moving: true, tracks: [null] } });
    await sleep(60);
    assert.ok(!ctl.logs.some(l => /verifier unavailable/.test(String(l[1]))));
    await h.mixin.release();
});

test('release: a pixel-gate confirmation published before any camera event is released correctly', async () => {
    const h = make({ settings: { mode: 'Gate', frameProcess: 'Keep warm', gate: { warmupFrames: 0 } as any } });
    await eventually(() => ctl.starts.length === 1);
    const s = ctl.starts[0];
    frame(s);
    s.o.gray.onGray(new Uint8Array(128 * 72));
    s.o.gray.onGray(blobG());
    await eventually(() => h.calls.frame.length === 1);
    h.calls.frame[0].d.res(confirmedReply);
    await eventually(() => motion() === true);
    await h.mixin.release();
    assert.equal(motion(), false, 'our own true is not left behind');
});

// ---- heartbeat (continuous tracking) -------------------------------------------------------------

const hbP = (extra: object = {}) => ({ person: { state: 'idle', confirmed: false, present: false }, ...extra });
const personHold = { person: { state: 'holding', confirmed: true, present: true }, detections: [{ cls: 'person', score: 0.9, box: [0.1, 0.1, 0.4, 0.8] }] };
const carMoving = hbP({ vehicle: { moving: true }, detections: [{ cls: 'car', score: 0.9, box: [0.1, 0.1, 0.5, 0.5] }] });
const carParked = hbP({ vehicle: { moving: false, tracks: [{ id: 1, cls: 'car', parked: true, since_ms: 99999, box: [0.1, 0.1, 0.5, 0.5] }] }, detections: [{ cls: 'car', score: 0.9, box: [0.1, 0.1, 0.5, 0.5] }] });
const hb = (mode: string, extra: Record<string, any> = {}) => make({ settings: { mode, frameProcess: 'Keep warm', heartbeatMs: 1, ...extra } });

test('heartbeat: an idle camera posts the fresh frame at low priority with no reset and the panel shows the analysis', async () => {
    const h = hb('Shadow');
    await eventually(() => ctl.starts.length === 1);
    frame(ctl.starts[0]);
    await eventually(() => h.calls.frame.length === 1);
    assert.equal(h.calls.frame[0].a[3], true, 'prio=low');
    assert.equal(h.calls.reset.length, 0);
    h.calls.frame[0].d.res(hbP({ detections: [{ cls: 'person', score: 0.91, box: [0.1, 0.1, 0.4, 0.8] }], total_ms: 30 }));
    await sleep(40);
    assert.match(String((await h.mixin.getMixinSettings()).find(x => x.key === 'status')!.value), /0 s ago \u00b7 person 0\.91/);
    await h.mixin.release();
});

test('heartbeat Shadow: same verified unflagged episode as Gate (would raise, released by the tracker, counted), motion never touched', async () => {
    const h = hb('Shadow');
    await eventually(() => ctl.starts.length === 1);
    const st = ctl.starts[0];
    frame(st);
    await eventually(() => h.calls.frame.length === 1);
    h.calls.frame[0].d.res(personHold);
    await eventually(() => h.calls.frame.length === 2, 3000, 'the verified scan posts');
    h.calls.frame[1].d.res(personHold);
    await eventually(() => ctl.logs.some(l => /person seen but camera did not trigger: would raise motion \(Shadow\)/.test(String(l[1]))));
    assert.equal(h.mixin['episode'].wouldPublish, true);
    frame(st, Date.now() + 5);
    await eventually(() => h.calls.frame.length === 3);
    h.calls.frame[2].d.res(idleReply);
    await eventually(() => h.mixin['episode'].wouldPublish === false, 3000, 'released by the tracker');
    assert.equal(ctl.writes.length, 0);
    assert.match(String((await h.mixin.getMixinSettings()).find(x => x.key === 'status')!.value), /1 unflagged/);
    await h.mixin.release();
});

test('heartbeat Gate: a static person confirmed over the heartbeat raises motion once through the verified path (no reset), holds, releases when gone', async () => {
    const h = hb('Gate');
    await eventually(() => ctl.starts.length === 1);
    const s = ctl.starts[0];
    frame(s);
    await eventually(() => h.calls.frame.length === 1);
    h.calls.frame[0].d.res(personHold);
    await eventually(() => h.calls.frame.length === 2, 3000, 'the verified scan posts its first frame');
    assert.equal(h.calls.reset.length, 0, 'no reset: the session already tracks the subject');
    assert.equal(motion(), false, 'the heartbeat alone never raises motion');
    h.calls.frame[1].d.res(personHold);
    await eventually(() => motion() === true);
    frame(s, Date.now() + 5);
    await eventually(() => h.calls.frame.length === 3);
    h.calls.frame[2].d.res(personHold);
    await sleep(40);
    assert.equal(motion(), true);
    frame(s, Date.now() + 10);
    await eventually(() => h.calls.frame.length === 4);
    h.calls.frame[3].d.res(idleReply);
    await eventually(() => motion() === false);
    assert.equal(ctl.writes.filter(w => w[1] === true).length, 1);
    await h.mixin.release();
});

test('heartbeat: a person already reported, held still by the service (laundry took over the track), never opens a new episode; the next trigger resets', async () => {
    // 2026-11-20, a balcony camera: someone hung the laundry and left; the service kept her track on the drying rack (person 0.2-0.5,
    // stationary) and every heartbeat after an episode ended re-opened one at once (no reset): 10 notifications of an empty balcony in 54 min.
    const h = hb('Gate');
    await eventually(() => ctl.starts.length === 1);
    const s = ctl.starts[0];
    const walking = { person: { state: 'confirmed', confirmed: true, present: true, tracks_detail: [{ id: 3, box: [0.60, 0.02, 0.68, 0.36], stationary: false }] },
        detections: [{ cls: 'person', score: 0.77, box: [0.60, 0.02, 0.68, 0.36] }] };
    const rack = { person: { state: 'confirmed', confirmed: true, present: true, tracks_detail: [{ id: 3, box: [0.67, 0.16, 0.70, 0.32], stationary: true }] },
        detections: [{ cls: 'person', score: 0.42, box: [0.67, 0.16, 0.70, 0.32], second_look: 'not_found' }] };
    let n = 0;
    const answer = async (r: object) => { frame(s, Date.now() + n * 5); await eventually(() => h.calls.frame.length === n + 1); h.calls.frame[n++].d.res(r); await sleep(30); };
    await answer(walking);                       // heartbeat: a person -> verified scan
    await answer(walking);                       // the scan confirms her
    await eventually(() => motion() === true, 3000, 'the real person is announced');
    await answer(rack);                          // she has left; the episode still runs, the rack carries her track (12:46:17 - 12:47:16)
    await answer(idleReply);                     // the episode ends (max hold, a verifier timeout, ...)
    await eventually(() => motion() === false);
    h.mixin['synthCooldownUntil'] = 0;           // the 5 s re-open cooldown is over (the real re-opens came 4-9 s later)
    for (let i = 0; i < 3; i++) await answer(rack);   // heartbeats: only the reported track, still, on the rack
    // the 13:20 frame: the laundry blown wider (right side 0.705 -> 0.720) and the service calls the track not stationary: still nothing
    await answer({ person: { state: 'confirmed', confirmed: true, present: true, tracks_detail: [{ id: 3, box: [0.671, 0.159, 0.720, 0.32], stationary: false }] },
        detections: [{ cls: 'person', score: 0.41, box: [0.671, 0.159, 0.720, 0.32], second_look: 'not_found' }] });
    assert.equal(h.mixin['episode'].scanning, false, 'no new episode for the same still subject');
    assert.equal(ctl.writes.filter(w => w[1] === true).length, 1, 'announced once');
    const resets = h.calls.reset.length;
    h.raw(true);                                 // the wind moves the laundry: the camera triggers
    await eventually(() => h.calls.reset.length === resets + 1, 2000, 'the session is reset: the rack must confirm afresh (it cannot)');
    await h.mixin.release();
});

test('heartbeat: a reported person that moves again, or a new track, still opens an episode', async () => {
    const h = hb('Gate');
    await eventually(() => ctl.starts.length === 1);
    const s = ctl.starts[0];
    const p = (id: number, stationary: boolean, dx = 0) => ({ person: { state: 'confirmed', confirmed: true, present: true, tracks_detail: [{ id, box: [0.1 + dx, 0.1, 0.4 + dx, 0.8], stationary }] },
        detections: [{ cls: 'person', score: 0.9, box: [0.1 + dx, 0.1, 0.4 + dx, 0.8] }] });
    let n = 0;
    const answer = async (r: object) => { frame(s, Date.now() + n * 5); await eventually(() => h.calls.frame.length === n + 1); h.calls.frame[n++].d.res(r); await sleep(30); };
    await answer(p(1, false)); await answer(p(1, false));
    await eventually(() => motion() === true);
    await answer(idleReply);
    await eventually(() => motion() === false);
    h.mixin['synthCooldownUntil'] = 0;
    await answer(p(1, true));
    assert.equal(h.mixin['episode'].scanning, false, 'still and reported: nothing');
    await answer(p(1, false, 0.02));
    assert.equal(h.mixin['episode'].scanning, false, 'a wobble below the move limit, whatever the stationary flag says: nothing');
    await answer(p(1, false, 0.15));
    assert.equal(h.mixin['episode'].scanning, true, 'the same person walking away from where she was reported opens a scan');
    await h.mixin.release();
    const k = hb('Gate');
    await eventually(() => ctl.starts.length === 1);   // make() resets the harness
    const s2 = ctl.starts[0];
    let m = 0;
    const ans2 = async (r: object) => { frame(s2, Date.now() + m * 5); await eventually(() => k.calls.frame.length === m + 1); k.calls.frame[m++].d.res(r); await sleep(30); };
    await ans2(p(1, false)); await ans2(p(1, false));
    await eventually(() => motion() === true);
    await ans2(idleReply);
    await eventually(() => motion() === false);
    k.mixin['synthCooldownUntil'] = 0;
    await ans2(p(2, true));
    assert.equal(k.mixin['episode'].scanning, true, 'a track never reported opens a scan even when still');
    await k.mixin.release();
});

test('heartbeat: a person the service only holds (no box in the frame, only known look-alikes) never opens an episode', async () => {
    const h = hb('Gate');
    await eventually(() => ctl.starts.length === 1);
    const s = ctl.starts[0];
    for (let i = 0; i < 3; i++) {
        frame(s, Date.now() + i * 5);
        await eventually(() => h.calls.frame.length === i + 1);
        const grill = [{ cls: 'person', score: 0.5, box: [0.2, 0.4, 0.3, 0.7], lookalike: 0.9 }, { cls: 'person', score: 0.5, box: [0.6, 0.2, 0.7, 0.4], lookalike_place: true }];
        h.calls.frame[i].d.res({ person: { state: 'holding', confirmed: true, present: true }, detections: i ? grill : [] });   // the grill / laundry the service left out is no person
        await sleep(20);
    }
    assert.equal(h.mixin['episode'].scanning, false, 'no verified scan started');
    assert.ok(!ctl.logs.some(l => /\(heartbeat\)/.test(String(l[1]))));
    assert.equal(motion(), false);
    await h.mixin.release();
});

test('heartbeat Gate: a parked vehicle never confirms; a moving one does after 2 consecutive replies', async () => {
    const h = hb('Gate');
    await eventually(() => ctl.starts.length === 1);
    const s = ctl.starts[0];
    for (let i = 0; i < 3; i++) {
        frame(s, Date.now() + i);
        await eventually(() => h.calls.frame.length === i + 1);
        h.calls.frame[i].d.res(carParked);
        await sleep(30);
    }
    assert.equal(ctl.writes.length, 0);
    assert.equal(h.calls.frame.length, 3, 'no scan was started');
    const n = h.calls.frame.length;
    frame(s, Date.now() + 10);
    await eventually(() => h.calls.frame.length === n + 1);
    h.calls.frame[n].d.res(carMoving);
    await sleep(30);
    frame(s, Date.now() + 20);
    await eventually(() => h.calls.frame.length === n + 2);
    h.calls.frame[n + 1].d.res(carMoving);
    await eventually(() => h.calls.frame.length === n + 3, 3000, 'second tick starts the verified scan');
    assert.equal(h.calls.reset.length, 0);
    await h.mixin.release();
});

test('heartbeat is skipped during an episode, when Off, with the kill switch, when degraded; stale replies are silent', async () => {
    const h = hb('Gate');
    await eventually(() => ctl.starts.length === 1);
    const s = ctl.starts[0];
    h.raw(true);
    await eventually(() => h.calls.reset.length === 1);
    h.calls.reset[0].d.res({});
    frame(s);
    await eventually(() => h.calls.frame.length === 1);
    assert.equal(h.calls.frame[0].a[3], false, 'a camera episode posts at normal priority, not as a heartbeat');
    await h.mixin.release();
    const off = hb('Off');
    await sleep(60);
    if (ctl.starts[0]) frame(ctl.starts[0]);
    await sleep(60);
    assert.equal(off.calls.frame.length, 0);
    await off.mixin.release();
    const k = hb('Shadow');
    k.plugin.config.killSwitch = true;
    await eventually(() => ctl.starts.length >= 1);
    frame(ctl.starts[0]);
    await sleep(60);
    assert.equal(k.calls.frame.length, 0, 'kill switch');
    await k.mixin.release();
    const d = hb('Shadow');
    await eventually(() => ctl.starts.length === 1);
    d.mixin.onHealth(false, 'down');
    frame(ctl.starts[0]);
    await sleep(60);
    assert.equal(d.calls.frame.length, 0, 'degraded');
    await d.mixin.release();
    const stale = make({ settings: { mode: 'Shadow', frameProcess: 'Keep warm', heartbeatMs: 1 }, client: {
        frame: async () => null, reset: async () => ({}), health: async () => ({ ok: true }), check: async () => ({ ok: true }), config: async () => ({}),
    } });
    await eventually(() => ctl.starts.length === 1);
    frame(ctl.starts[0]);
    await sleep(60);
    assert.ok(!ctl.logs.some(l => /verifier unavailable/.test(String(l[1]))));
    await stale.mixin.release();
});

test('heartbeat jitter spreads cameras by device id', () => {
    const { heartbeatJitter } = require('../src/mixin') as typeof import('../src/mixin');
    const vals = ['cam1', 'cam2', 'cam3', 'cam4', 'cam5'].map(id => heartbeatJitter(id, 1000));
    assert.ok(vals.every(v => v >= 0 && v < 1000));
    assert.ok(new Set(vals).size > 1);
});

test('heartbeat vehicle: ticks separated by a camera episode do not add up to a confirmation', async () => {
    const h = hb('Gate');
    await eventually(() => ctl.starts.length === 1);
    const s = ctl.starts[0];
    frame(s);
    await eventually(() => h.calls.frame.length === 1);
    h.calls.frame[0].d.res(carMoving);
    await sleep(30);
    h.raw(true);
    await sleep(30);
    h.raw(false);
    await sleep(30);
    const n = h.calls.frame.length;
    for (const f of h.calls.frame.slice(1)) f.d.res(idleReply);
    await eventually(() => !h.mixin['episode'].scanning, 8000, 'episode over');
    await sleep(30);
    const m = h.calls.frame.length;
    frame(s, Date.now() + 50);
    await eventually(() => h.calls.frame.length === m + 1);
    h.calls.frame[m].d.res(carMoving);
    await sleep(60);
    assert.equal(h.calls.frame.length, m + 1, 'one fresh tick alone starts no verified scan');
    assert.ok(n >= 1);
    await h.mixin.release();
});

test('heartbeat: a reply from before a camera episode is void after it', async () => {
    const h = hb('Shadow');
    await eventually(() => ctl.starts.length === 1);
    frame(ctl.starts[0]);
    await eventually(() => h.calls.frame.length === 1);
    h.raw(true);
    await eventually(() => h.calls.reset.length === 1);
    h.calls.reset[0].d.res({});
    h.raw(false);
    await eventually(() => !h.mixin['episode'].scanning && !h.mixin['scanActive'], 8000);
    h.calls.frame[0].d.res(personHold);
    await sleep(60);
    assert.ok(!ctl.logs.some(l => /\(heartbeat\)/.test(String(l[1]))), 'stale heartbeat reply ignored');
    await h.mixin.release();
});

test('heartbeat: once the subject is gone, the next camera episode resets the session again', async () => {
    const h = hb('Shadow');
    await eventually(() => ctl.starts.length === 1);
    const s = ctl.starts[0];
    frame(s);
    await eventually(() => h.calls.frame.length === 1);
    h.calls.frame[0].d.res(hbP({ animal: { present: true, confirmed: false } })); // present (tracked), not confirmed: no scan
    await sleep(30);
    frame(s, Date.now() + 5);
    await eventually(() => h.calls.frame.length === 2);
    h.calls.frame[1].d.res(hbP());
    await sleep(30);
    h.raw(true);
    await eventually(() => h.calls.reset.length === 1, 2000, 'reset not skipped for an absent subject');
    await h.mixin.release();
});

test('a codec-probe failure switches the camera to the long-probe default stream for good', async () => {
    const h = hb('Shadow');
    await eventually(() => ctl.starts.length === 1);
    assert.ok(!ctl.starts[0].o.longProbe);
    ctl.starts[0].exit('codec probe failed: ffmpeg exited 183; Could not find codec parameters');
    await eventually(() => ctl.starts.length === 2);
    assert.equal(ctl.starts[1].o.longProbe, true);
    assert.ok(ctl.logs.some(l => /longer probe/.test(String(l[1]))));
    await h.mixin.release();
});

test('Stream setting: default unchanged; choosing a stream restarts the source on it; no first frame falls back to the default (retried later)', async () => {
    const h = hb('Shadow');
    await eventually(() => ctl.starts.length === 1);
    assert.equal(ctl.starts[0].o.streamId, undefined, 'default: no id');
    (h.mixin as any).mixinDevice.getVideoStreamOptions = async () => [{ id: 'sub', name: 'sub' }];
    const st = (await h.mixin.getMixinSettings()).find(x => x.key === 'stream')!;
    assert.deepEqual(st.choices, ['Default (already open stream)', 'sub']);
    assert.equal(st.value, 'Default (already open stream)');
    await h.mixin.putMixinSetting('stream', 'sub');
    await eventually(() => ctl.starts.length === 2, 2000, 'restarted at once');
    assert.equal(ctl.starts[0].stopped, true);
    assert.equal(ctl.starts[1].o.streamId, 'sub');
    assert.equal((await h.mixin.getMixinSettings()).find(x => x.key === 'stream')!.value, 'sub');
    ctl.starts[1].exit('codec probe failed: ffmpeg exited 183');
    await eventually(() => ctl.starts.length === 3);
    assert.equal(ctl.starts[2].o.streamId, undefined);
    assert.ok(ctl.logs.some(l => /stream sub failed, using the default stream; retrying it in 60 s/.test(String(l[1]))));
    await h.mixin.release();
});

test('fallback is temporary: the chosen stream is retried, used again as soon as it delivers, and every switch clears the service session', async () => {
    const h = hb('Shadow');
    await eventually(() => ctl.starts.length === 1);
    (h.mixin as any).mixinDevice.getVideoStreamOptions = async () => [{ id: 'view', name: 'View' }];
    (h.mixin as any).streamRetryDelays = [30, 60, 90];
    await h.mixin.getMixinSettings();                                               // builds the label -> id map
    await h.mixin.putMixinSetting('stream', 'View');
    await eventually(() => ctl.starts.length === 2);
    assert.equal(ctl.starts[1].o.streamId, 'view');
    const resets = h.calls.reset.length;
    ctl.starts[1].exit('codec probe failed: ffmpeg exited 183');                     // the View stream is down (a restart)
    await eventually(() => ctl.starts.length === 3);
    assert.equal(ctl.starts[2].o.streamId, undefined, 'default stream meanwhile');
    assert.equal(h.calls.reset.length, resets + 1, 'switching view clears what the other view tracked');
    frame(ctl.starts[2]);
    await eventually(() => ctl.starts.length === 4, 2000, 'retried');
    assert.equal(ctl.starts[2].stopped, true);
    assert.equal(ctl.starts[3].o.streamId, 'view');
    ctl.starts[3].exit('codec probe failed: ffmpeg exited 183');                     // still down: back to the default, next retry later
    await eventually(() => ctl.starts.length === 5);
    assert.equal(ctl.starts[4].o.streamId, undefined);
    assert.ok(ctl.logs.some(l => /retrying it in 0 s/.test(String(l[1]))), 'second delay');
    await eventually(() => ctl.starts.length === 6, 2000, 'retried again');
    assert.equal(ctl.starts[5].o.streamId, 'view');
    const before = h.calls.reset.length;
    frame(ctl.starts[5]);                                                           // it delivers: used again, for good
    assert.ok(ctl.logs.some(l => /stream view.* is back, using it again/i.test(String(l[1]))));
    assert.equal(h.calls.reset.length, before + 1);
    assert.equal((h.mixin as any).streamRetries, 0);
    assert.equal((h.mixin as any).streamRetryTimer, undefined);
    await new Promise(r => setTimeout(r, 150));
    assert.equal(ctl.starts.length, 6, 'no more retries');
    await h.mixin.release();
});

test('a fallback retry never interrupts an episode: it waits until the camera is idle', async () => {
    const h = hb('Shadow');
    await eventually(() => ctl.starts.length === 1);
    (h.mixin as any).streamRetryDelays = [20];
    (h.mixin as any).streamFallback = true;
    (h.mixin as any).scanActive = true;
    (h.mixin as any).retryStream();
    assert.equal((h.mixin as any).streamFallback, true, 'still on the default stream');
    assert.ok((h.mixin as any).streamRetryTimer, 'postponed');
    (h.mixin as any).scanActive = false;
    await h.mixin.release();
    assert.equal((h.mixin as any).streamRetryTimer, undefined, 'release clears it');
});

test('Stream setting: an unknown stored id uses the default with a one-time warning', async () => {
    const h = hb('Shadow');
    await eventually(() => ctl.starts.length === 1);
    (h.mixin as any).storageSettings.values; // stored directly
    await (h.mixin as any).storageSettings.putSetting('stream', 'gone');
    ctl.starts[0].o.onStream({ name: 'default', explicit: false, unknown: true });
    ctl.starts[0].o.onStream({ name: 'default', explicit: false, unknown: true });
    assert.equal(ctl.logs.filter(l => /not among the camera's streams, using the default stream/.test(String(l[1]))).length, 1);
    assert.equal((h.mixin as any).chosenStream(), undefined);
    await h.mixin.release();
});

test('minimum sizes: camera settings in % are posted as frame fractions; empty or invalid = off (warned)', async () => {
    const posted: any[] = [];
    const h = make({ settings: { mode: 'Shadow' }, client: {
        frame: async () => null, reset: async () => ({}), health: async () => ({ ok: true }), check: async () => ({ ok: true }),
        config: async (_id: string, cfg: any) => { posted.push(cfg); return {}; },
    } });
    await eventually(() => posted.length >= 1);
    assert.deepEqual([posted[0].min_area_person, posted[0].min_area_vehicle, posted[0].min_area_animal], [0, 0, 0], 'all off by default');
    await h.mixin.putMixinSetting('minVehicle', '1');
    await eventually(() => posted.some(c => c.min_area_vehicle === 0.01));
    await h.mixin.putMixinSetting('minPerson', 'x');
    await eventually(() => ctl.logs.some(l => /Minimum person size: not a number/.test(String(l[1]))));
    assert.equal(posted[posted.length - 1].min_area_person, 0);
    await h.mixin.putMixinSetting('minVehicle', '2,5%');
    await eventually(() => posted.some(c => c.min_area_vehicle === 0.025));
    await h.mixin.release();
});

test('maximum person size and one-frame minimum height: defaults 85 % / 25 % posted as fractions; set, off and invalid values', async () => {
    const posted: any[] = [];
    const h = make({ settings: { mode: 'Shadow' }, client: {
        frame: async () => null, reset: async () => ({}), health: async () => ({ ok: true }), check: async () => ({ ok: true }),
        config: async (_id: string, cfg: any) => { posted.push(cfg); return {}; },
    } });
    await eventually(() => posted.length >= 1);
    assert.deepEqual([posted[0].max_area_person, posted[0].single_min_h], [0.85, 0.25], 'defaults when empty');
    await h.mixin.putMixinSetting('maxPerson', '70');
    await eventually(() => posted.some(c => c.max_area_person === 0.7));
    await h.mixin.putMixinSetting('singleMinHeight', '0');
    await eventually(() => posted.some(c => c.single_min_h === 0));
    await h.mixin.putMixinSetting('maxPerson', '2');
    await eventually(() => ctl.logs.some(l => /Maximum person size: not a number/.test(String(l[1]))));
    assert.equal(posted[posted.length - 1].max_area_person, 0.85, 'below 5 % falls back to the default');
    await h.mixin.release();
});

test('vehicle shape hold: on by default; switch, match and covered hold are posted; invalid values fall back to the service default (warned)', async () => {
    const posted: any[] = [];
    const h = make({ settings: { mode: 'Shadow' }, client: {
        frame: async () => null, reset: async () => ({}), health: async () => ({ ok: true }), check: async () => ({ ok: true }),
        config: async (_id: string, cfg: any) => { posted.push(cfg); return {}; },
    } });
    await eventually(() => posted.length >= 1);
    assert.equal(posted[0].shape_hold, true);
    assert.ok(!('shape_thr' in posted[0]) && !('occlusion_hold_s' in posted[0]), 'service defaults unless set');
    await h.mixin.putMixinSetting('shapeThreshold', '0,7');
    await eventually(() => posted.some(c => c.shape_thr === 0.7));
    await h.mixin.putMixinSetting('coveredHold', '90');
    await eventually(() => posted.some(c => c.occlusion_hold_s === 90));
    await h.mixin.putMixinSetting('shapeThreshold', '2');
    await eventually(() => ctl.logs.some(l => /Vehicle shape match: out of range/.test(String(l[1]))));
    assert.ok(!('shape_thr' in posted[posted.length - 1]));
    await h.mixin.putMixinSetting('shapeHold', 'false');
    await eventually(() => posted[posted.length - 1].shape_hold === false);
    await h.mixin.release();
});

test('parking spots: learnt by default, the switch is posted, the button asks the service to forget them', async () => {
    const posted: any[] = [];
    const forgot: string[] = [];
    const h = make({ settings: { mode: 'Shadow' }, client: {
        frame: async () => null, reset: async () => ({}), health: async () => ({ ok: true }), check: async () => ({ ok: true }),
        config: async (_id: string, cfg: any) => { posted.push(cfg); return {}; },
        forgetSpots: async (id: string) => { forgot.push(id); return { forgotten: true }; },
    } });
    await eventually(() => posted.length >= 1);
    assert.equal(posted[0].parking_spots, true);
    await h.mixin.putMixinSetting('parkingSpots', false);
    await eventually(() => posted[posted.length - 1].parking_spots === false);
    await h.mixin.putMixinSetting('forgetSpots', undefined as any);
    await eventually(() => ctl.logs.some(l => /Parking spots forgotten/.test(String(l[1]))));
    assert.equal(forgot.length, 1);
    await h.mixin.release();
});

test('look-alikes: used by default, the switch is posted, the button asks the service to forget them', async () => {
    const posted: any[] = [];
    const forgot: string[] = [];
    const h = make({ settings: { mode: 'Shadow' }, client: {
        frame: async () => null, reset: async () => ({}), health: async () => ({ ok: true }), check: async () => ({ ok: true }),
        config: async (_id: string, cfg: any) => { posted.push(cfg); return {}; },
        forgetLookalikes: async (id: string) => { forgot.push(id); return { forgotten: false }; },
    } });
    await eventually(() => posted.length >= 1);
    assert.equal(posted[0].lookalikes, true);
    await h.mixin.putMixinSetting('lookalikes', 'false');
    await eventually(() => posted[posted.length - 1].lookalikes === false);
    await h.mixin.putMixinSetting('forgetLookalikes', undefined as any);
    await eventually(() => ctl.logs.some(l => /No look-alikes to forget/.test(String(l[1]))));
    assert.equal(forgot.length, 1);
    await h.mixin.release();
});

test('the Detect setting is posted to the service: a camera that never sees cars never gets car boxes', async () => {
    const posted: any[] = [];
    const h = make({ settings: { mode: 'Gate', detect: ['Person', 'Animal'] }, client: {
        frame: async () => null, reset: async () => ({}), health: async () => ({ ok: true }), check: async () => ({ ok: true }),
        config: async (_id: string, cfg: any) => { posted.push(cfg); return {}; },
    } });
    await eventually(() => posted.length >= 1);
    assert.deepEqual([posted[0].detect_person, posted[0].detect_vehicle, posted[0].detect_animal], [true, false, true]);
    await h.mixin.release();
});

test('thresholds are posted to the service at start; an old service rejecting the new keys gets the person keys only', async () => {
    const posted: any[] = [];
    const h = make({ settings: { mode: 'Shadow' }, client: {
        frame: async () => null, reset: async () => ({}), health: async () => ({ ok: true }), check: async () => ({ ok: true }),
        config: async (_id: string, cfg: any) => { posted.push(cfg); if ('vehicle_thr' in cfg) { const e: any = new Error('bad'); e.status = 400; throw e; } return {}; },
    } });
    await eventually(() => posted.length === 2);
    assert.deepEqual(posted[0], { start_thr: 0.65, cont_thr: 0.2, vehicle_thr: 0.4, animal_start_thr: 0.6, animal_cont_thr: 0.3, min_area_person: 0, min_area_vehicle: 0, min_area_animal: 0, max_area_person: 0.85, single_min_h: 0.25, shape_hold: true, parking_spots: true, lookalikes: true, detect_person: true, detect_vehicle: true, detect_animal: true, zoom_out: 0, second_look: true, fast_confirm: false, name: 'Cam 1' });
    assert.deepEqual(posted[1], { start_thr: 0.65, cont_thr: 0.2 });
    assert.ok(!ctl.logs.some(l => /tracker config not applied/.test(String(l[1]))));
    // the fallback is said out loud, with the service's reason: the camera runs on defaults for everything else
    assert.ok(ctl.logs.some(l => /tracker config rejected by the service \(bad\): only the person thresholds are applied/.test(l.map(String).join(' '))));
    await h.mixin.release();
});

test('per-camera animal thresholds: empty = plugin-wide, valid overrides are posted, invalid ones are ignored with a warning', async () => {
    const posted: any[] = [];
    const h = make({ settings: { mode: 'Shadow' }, client: {
        frame: async () => null, reset: async () => ({}), health: async () => ({ ok: true }), check: async () => ({ ok: true }),
        config: async (_id: string, cfg: any) => { posted.push(cfg); return {}; },
    } });
    await eventually(() => posted.length === 1);
    assert.equal(posted[0].animal_start_thr, 0.6); assert.equal(posted[0].animal_cont_thr, 0.3);
    const st = await h.mixin.getMixinSettings();
    assert.ok(st.some(x => x.key === 'animalStart' && x.title === 'Animal start threshold'));
    assert.ok(st.some(x => x.key === 'animalKeep' && x.title === 'Animal keep threshold'));
    await h.mixin.putMixinSetting('animalStart', '0.35');
    await eventually(() => posted.length === 2);
    assert.equal(posted[1].animal_start_thr, 0.35); assert.equal(posted[1].animal_cont_thr, 0.3);
    assert.equal(posted[1].start_thr, 0.65);
    await h.mixin.putMixinSetting('animalKeep', '0.25');
    await eventually(() => posted.length === 3);
    assert.equal(posted[2].animal_start_thr, 0.35); assert.equal(posted[2].animal_cont_thr, 0.25);
    await h.mixin.putMixinSetting('animalKeep', '0.5'); // keep > start: both overrides ignored
    await eventually(() => posted.length === 4);
    assert.equal(posted[3].animal_start_thr, 0.6); assert.equal(posted[3].animal_cont_thr, 0.3);
    assert.ok(ctl.logs.some(l => /need 0.05 <= keep <= start <= 0.95/.test(String(l[1]))));
    await h.mixin.putMixinSetting('animalKeep', '');
    await h.mixin.putMixinSetting('animalStart', '');
    await eventually(() => posted.length === 6);
    assert.equal(posted[5].animal_start_thr, 0.6); assert.equal(posted[5].animal_cont_thr, 0.3);
    await h.mixin.release();
});

test('applyAnimalOverride: bounds 0.05 <= keep <= start <= 0.95', () => {
    const { applyAnimalOverride, DEFAULT_THRESHOLDS: D } = require('../src/thresholds') as typeof import('../src/thresholds');
    assert.equal(applyAnimalOverride(D, '', undefined).t, D);
    assert.equal(applyAnimalOverride(D, '0.4', '').t.animalConfirm, 0.4);
    assert.ok(applyAnimalOverride(D, '0.96', '0.3').invalid);
    assert.ok(applyAnimalOverride(D, '0.4', '0.04').invalid);
    assert.ok(applyAnimalOverride(D, '0.2', '').invalid, 'start below the plugin-wide keep 0.3');
    assert.ok(applyAnimalOverride(D, 'x', '').invalid);
    assert.deepEqual(applyAnimalOverride(D, '0.05', '0.05').t.animalDetect, 0.05);
});

// ---- sensorless cameras (no MotionSensor of their own) ------------------------------------------

test('sensorless: no motion listener, false written once at start, panel and overview say so; normal cameras write nothing at start', async () => {
    const n = make({ settings: { mode: 'Gate' } });
    await sleep(20);
    assert.equal(ctl.writes.length, 0, 'normal camera: startup transparent');
    await n.mixin.release();
    const h = make({ settings: { mode: 'Gate' }, sensorless: true });
    await sleep(20);
    assert.equal(ctl.listeners, 1, 'only the ObjectDetector listener');
    assert.deepEqual(ctl.writes.map(w => w[1]), [false]);
    assert.match(String((await h.mixin.getMixinSettings()).find(x => x.key === 'status')!.value), /sensorless/);
    assert.match(h.mixin.overviewRow().name, /\(sensorless\)/);
    await h.mixin.release();
});

test('sensorless Shadow: a confirmed heartbeat person makes wouldPublish true, motion is never written true', async () => {
    const h = make({ settings: { mode: 'Shadow', frameProcess: 'Keep warm', heartbeatMs: 1 }, sensorless: true });
    await eventually(() => ctl.starts.length === 1);
    frame(ctl.starts[0]);
    await eventually(() => h.calls.frame.length === 1);
    h.calls.frame[0].d.res(personHold);
    await eventually(() => h.calls.frame.length === 2, 3000);
    h.calls.frame[1].d.res(personHold);
    await eventually(() => h.mixin['episode'].wouldPublish === true, 3000, 'would publish');
    assert.ok(!ctl.writes.some(w => w[1] === true));
    await h.mixin.release();
});

test('sensorless Gate: a confirmed heartbeat person raises motion through the verified path and releases when gone', async () => {
    const h = make({ settings: { mode: 'Gate', frameProcess: 'Keep warm', heartbeatMs: 1 }, sensorless: true });
    await eventually(() => ctl.starts.length === 1);
    const s = ctl.starts[0];
    frame(s);
    await eventually(() => h.calls.frame.length === 1);
    h.calls.frame[0].d.res(personHold);
    await eventually(() => h.calls.frame.length === 2, 3000);
    h.calls.frame[1].d.res(personHold);
    await eventually(() => motion() === true);
    frame(s, Date.now() + 10);
    await eventually(() => h.calls.frame.length === 3);
    h.calls.frame[2].d.res(idleReply);
    await eventually(() => motion() === false);
    assert.equal(ctl.writes.filter(w => w[1] === true).length, 1);
    assert.ok(!ctl.logs.some(l => /NOT the outermost/.test(String(l[1]))));
    await h.mixin.release();
});

test('sensorless: failing open keeps motion false (nothing to pass through)', async () => {
    const h = make({ settings: { mode: 'Gate' }, sensorless: true });
    await sleep(20);
    h.mixin.onHealth(false, 'down');
    await sleep(20);
    assert.ok(!ctl.writes.some(w => w[1] === true));
    await h.mixin.release();
});

test('Zoom-out: Off by default, a choice is stored as a share, re-posts the config at once, shown on the panel', async () => {
    const posted: any[] = [];
    const h = make({ settings: { mode: 'Shadow' }, client: {
        frame: async () => null, reset: async () => ({}), health: async () => ({ ok: true }), check: async () => ({ ok: true }),
        config: async (_id: string, cfg: any) => { posted.push(cfg); return {}; },
    } });
    await eventually(() => posted.length === 1);
    assert.equal(posted[0].zoom_out, 0);
    let st = await h.mixin.getMixinSettings();
    const z = st.find(x => x.key === 'zoomOut')!;
    assert.deepEqual(z.choices, ['Off', '20 %', '35 %', '50 %']); assert.equal(z.value, 'Off');
    assert.ok(!/zoom-out/i.test(String(st.find(x => x.key === 'status')!.value)));
    await h.mixin.putMixinSetting('zoomOut', '35 %');
    await eventually(() => posted.length === 2);
    assert.equal(posted[1].zoom_out, 0.35);
    assert.equal((h.mixin as any).storageSettings.values.zoomOut, '0.35');
    st = await h.mixin.getMixinSettings();
    assert.equal(st.find(x => x.key === 'zoomOut')!.value, '35 %');
    assert.match(String(st.find(x => x.key === 'status')!.value), /zoom-out 35 %/);
    await h.mixin.release();
});

// ---- exclusion zones -------------------------------------------------------------------------

const personIn = { person: { state: 'confirmed', confirmed: true, present: true }, detections: [{ cls: 'person', score: 0.9, box: [0.1, 0.1, 0.3, 0.6] }] };

test('zones: add by name, draw with the clippath editor, stored as JSON; settings show the editor', async () => {
    const h = make({ settings: { mode: 'Gate' } });
    await h.mixin.putMixinSetting('zoneNames', ['Street']);
    await h.mixin.putMixinSetting('zone:Street', JSON.stringify([[0, 0], [0.5, 0], [0.5, 1], [0, 1]]));
    assert.deepEqual(JSON.parse((h.mixin as any).storage.getItem('zones')), [{ name: 'Street', points: [[0, 0], [0.5, 0], [0.5, 1], [0, 1]] }]);
    const st = await h.mixin.getMixinSettings();
    const ed = st.find(x => x.key === 'zone:Street')!;
    assert.equal(ed.type, 'clippath'); assert.equal(ed.subgroup, 'Zones');
    assert.deepEqual(st.find(x => x.key === 'zoneNames')!.value, ['Street']);
    await h.mixin.putMixinSetting('zoneNames', []);
    assert.deepEqual(JSON.parse((h.mixin as any).storage.getItem('zones')), []);
    await h.mixin.putMixinSetting('zones', 'not json');
    assert.ok(ctl.logs.some(l => l[0] === 'warn' && /not valid JSON/.test(String(l[1]))));
    await h.mixin.release();
});

test('zones: a confirmed person inside an exclusion zone never raises motion in Gate; the panel shows it masked', async () => {
    const h = make({ settings: { mode: 'Gate' } });
    await h.mixin.putMixinSetting('zones', JSON.stringify([{ name: 'Street', points: [[0, 0], [0.5, 0], [0.5, 1], [0, 1]] }]));
    h.raw(true);
    await eventually(() => ctl.starts.length === 1);
    const s = ctl.starts[0];
    for (let i = 0; i < 3; i++) {
        frame(s, Date.now() + i * 10);
        await eventually(() => h.calls.frame.length === i + 1);
        h.calls.frame[i].d.res(personIn);
        await sleep(30);
    }
    assert.equal(motion(), false, 'masked person never confirms');
    const html = String((await h.mixin.getMixinSettings()).find(x => x.key === 'status')!.value);
    assert.match(html, /person 0\.90 \(masked\)/);
    assert.match(html, /<polygon points="0,0 50,0 50,100 0,100" fill="currentColor" fill-opacity="\.25"[^>]*stroke-dasharray="2 2"/);
    await h.mixin.release();
});

test('camera settings tabs: Overview (Status only) first, then Setup (Mode, Detect, Stream, Zoom-out), then Zones', async () => {
    const h = make({ settings: { mode: 'Shadow' } });
    await h.mixin.putMixinSetting('zoneNames', ['Street']);
    const st = await h.mixin.getMixinSettings();
    assert.ok(st.every(x => !!x.subgroup), 'no ungrouped setting');
    assert.deepEqual([...new Set(st.map(x => x.subgroup))], ['Overview', 'Setup', 'Zones'], 'exactly three tabs');
    assert.equal(st.find(x => x.key === 'zone:Street')!.title, 'Edit zone: Street');
    assert.deepEqual(st.map(x => [x.key, x.subgroup]), [
        ['refresh', 'Overview'], ['status', 'Overview'], ['mode', 'Setup'], ['detect', 'Setup'], ['stream', 'Setup'], ['zoomOut', 'Setup'], ['animalStart', 'Setup'], ['animalKeep', 'Setup'], ['minPerson', 'Setup'], ['minVehicle', 'Setup'], ['minAnimal', 'Setup'], ['maxPerson', 'Setup'], ['singleMinHeight', 'Setup'], ['shapeHold', 'Setup'], ['shapeThreshold', 'Setup'], ['coveredHold', 'Setup'], ['parkingSpots', 'Setup'], ['forgetSpots', 'Setup'], ['lookalikes', 'Setup'], ['forgetLookalikes', 'Setup'], ['tamper', 'Setup'],
        ['zoneNames', 'Zones'], ['zone:Street', 'Zones'],
    ]);
    await h.mixin.release();
});

test('GPU decode: on by default for every camera (cap 64, default VA driver, no LIBVA_DRIVER_NAME); a fallback or a failed start releases the slot at once', async () => {
    const { DEFAULTS } = require('../src/defaults') as typeof import('../src/defaults');
    (ctl as any).vaapi = true;
    try {
        const src = require('fs').readFileSync(require('path').join(__dirname, '..', '..', 'src', 'defaults.ts'), 'utf8');
        assert.match(src, /hwDecode: 'Auto'/); assert.match(src, /maxHwCameras: 64,/); assert.match(src, /vaDriver: '',/);
        const h = make({ settings: { mode: 'Gate', frameProcess: 'Keep warm', hwDecode: 'Auto' } });
        assert.equal(DEFAULTS.maxHwCameras, 64); assert.equal(DEFAULTS.vaDriver, '');
        await eventually(() => ctl.starts.length === 1);
        assert.equal(ctl.starts[0].o.hwaccel, true); assert.equal(ctl.starts[0].o.vaDriver, undefined, 'LIBVA_DRIVER_NAME left unset');
        assert.equal(h.plugin.hwSlotsUsed, 1);
        ctl.starts[0].exit('hwaccel failed: ffmpeg exited 1; Failed to transfer data to output frame');
        await eventually(() => ctl.starts.length === 2);
        assert.equal(ctl.starts[1].o.hwaccel, false);
        assert.equal(h.plugin.hwSlotsUsed, 0, 'software fallback holds no slot');
        await h.mixin.release();
        (ctl as any).failStart = true;
        const k = make({ settings: { mode: 'Gate', frameProcess: 'Keep warm', hwDecode: 'Auto', maxHwCameras: 64 } });
        await eventually(() => ctl.starts.length >= 1);
        await sleep(30);
        assert.equal(k.plugin.hwSlotsUsed, 0, 'a failed start holds no slot');
        await k.mixin.release();
    }
    finally { (ctl as any).vaapi = false; (ctl as any).failStart = false; }
});

test('a GPU start that exits 0 before any frame falls back to software on the next start and never loops on the GPU', async () => {
    (ctl as any).vaapi = true;
    try {
        const h = make({ settings: { mode: 'Gate', frameProcess: 'Keep warm', hwDecode: 'Auto' } });
        await eventually(() => ctl.starts.length === 1);
        assert.equal(ctl.starts[0].o.hwaccel, true);
        ctl.starts[0].exit('hwaccel failed: ffmpeg exited 0; Failed to read image from surface');
        await eventually(() => ctl.starts.length === 2);
        assert.equal(ctl.starts[1].o.hwaccel, false);
        ctl.starts[1].exit('ffmpeg exited 1: x');
        await eventually(() => ctl.starts.length === 3, 4000);
        assert.equal(ctl.starts[2].o.hwaccel, false, 'stays in software');
        await h.mixin.release();
    }
    finally { (ctl as any).vaapi = false; }
});

// ---- continuous analysis and the redesigned panel ------------------------------------------------

async function closedEpisode(h: any) {
    const s = ctl.starts[0];
    h.raw(true);
    await eventually(() => h.calls.reset.length >= 1 || h.calls.frame.length >= 1);
    frame(s, Date.now() + 1);
    await eventually(() => h.calls.frame.some((f: any) => f.a[3] === false));
    let i = h.calls.frame.findIndex((f: any) => f.a[3] === false);
    h.calls.frame[i].d.res(confirmedReply);
    await eventually(() => motion() === true);
    frame(s, Date.now() + 2);
    await eventually(() => h.calls.frame.length > i + 1);
    h.calls.frame[h.calls.frame.length - 1].d.res(idleReply);
    await eventually(() => motion() === false, 3000, 'released while raw stays on (closed)');
    assert.equal(h.mixin['episode'].scanning, false);
}

test('heartbeat keeps analysing while camera raw motion stays on after a release (closed), at low priority, and re-opens on a person', async () => {
    const h = make({ settings: { mode: 'Gate', frameProcess: 'Keep warm', heartbeatMs: 1 } });
    await eventually(() => ctl.starts.length === 1);
    await closedEpisode(h);
    const n = h.calls.frame.length;
    frame(ctl.starts[0], Date.now() + 10);
    await eventually(() => h.calls.frame.length === n + 1, 3000, 'heartbeat posts while raw is on');
    assert.equal(h.calls.frame[n].a[3], true, 'low priority');
    h.calls.frame[n].d.res(personHold);
    await eventually(() => h.calls.frame.length === n + 2, 3000, 'a new verified scan starts');
    h.calls.frame[n + 1].d.res(personHold);
    await eventually(() => motion() === true, 3000, 're-opened');
    await h.mixin.release();
});

test('one request in flight per camera: an episode frame waits for an in-flight heartbeat', async () => {
    const h = make({ settings: { mode: 'Gate', frameProcess: 'Keep warm', heartbeatMs: 1 } });
    await eventually(() => ctl.starts.length === 1);
    const s = ctl.starts[0];
    frame(s);
    await eventually(() => h.calls.frame.length === 1);
    h.raw(true);
    await sleep(60);
    assert.equal(h.calls.frame.length, 1, 'no second request while the heartbeat is in flight');
    h.calls.frame[0].d.res(hbP());
    await eventually(() => h.calls.frame.length === 2, 3000, 'the episode frame goes once the heartbeat answered');
    assert.equal(h.calls.frame[1].a[3], false);
    await h.mixin.release();
});

test('panel: Now card (Gate: motion and reason; Shadow: published and would-publish), Detected now vs Tracked, dashed tracked box', async () => {
    const h = make({ settings: { mode: 'Shadow', frameProcess: 'Keep warm', heartbeatMs: 1 } });
    await eventually(() => ctl.starts.length === 1);
    frame(ctl.starts[0]);
    await eventually(() => h.calls.frame.length === 1);
    h.calls.frame[0].d.res(personHold);
    await sleep(40);
    frame(ctl.starts[0], Date.now() + 5);
    await eventually(() => h.calls.frame.length === 2);
    const now = Date.now();
    h.calls.frame[1].d.res({ person: { state: 'holding', confirmed: true, present: true, since_ms: now - 60000, last_seen_ms: now - 3000 }, detections: [{ cls: 'car', score: 0.7, box: [0.6, 0.6, 0.9, 0.9] }], vehicle: { moving: false, tracks: [{ id: 1, cls: 'car', parked: true, state: 'parked', since_ms: now - 3600000, box: [0.6, 0.6, 0.9, 0.9] }] } });
    await sleep(40);
    const html = String((await h.mixin.getMixinSettings()).find(x => x.key === 'status')!.value);
    assert.match(html, />Now</);
    assert.match(html, /Motion OFF/);
    assert.match(html, /Would publish ON \u00b7 Person tracked \u00b7 since \d\d:\d\d:\d\d \u00b7 3 s/);
    assert.match(html, /Detected<\/div><div>car 0\.70 parked/);
    assert.match(html, /Tracked<\/div><div>person \u00b7 held \u00b7 3 s/);
    assert.match(html, /car \u00b7 parked \u00b7 since/);
    assert.ok(!/what Home|drives motion|press Refresh/.test(html), 'no explanatory sentences');
    assert.match(html, /border:2px dashed currentColor[^>]*><span[^>]*>person tracked \(3 s\)/, 'tracked-but-not-detected person at its last box');
    await h.mixin.release();
    const g = make({ settings: { mode: 'Gate' } });
    const gh = String((await g.mixin.getMixinSettings()).find(x => x.key === 'status')!.value);
    assert.match(gh, /Motion OFF<\/div><div[^>]*>Nothing tracked/);
    await g.mixin.release();
});

// ---- episode journal ------------------------------------------------------------------------------

test('journal: a camera episode posts start, confirmed update and end with one id, in Shadow as in Gate; never affects motion', async () => {
    for (const mode of ['Gate', 'Shadow']) {
        const h = make({ settings: { mode } });
        h.raw(true);
        await eventually(() => ctl.starts.length === 1);
        const s = ctl.starts[0];
        frame(s);
        await eventually(() => h.calls.frame.length === 1);
        h.calls.frame[0].d.res(confirmedReply);
        await eventually(() => h.calls.episodes.some((e: any) => e.action === 'update'));
        h.raw(false);
        frame(s, Date.now() + 5);
        await eventually(() => h.calls.frame.length === 2);
        h.calls.frame[1].d.res(idleReply);
        await eventually(() => h.calls.episodes.some((e: any) => e.action === 'end'));
        const ev = h.calls.episodes;
        assert.deepEqual(ev.map((e: any) => e.action), ['start', 'update', 'end'], mode);
        assert.equal(new Set(ev.map((e: any) => e.id)).size, 1);
        assert.match(ev[0].id, /^[0-9a-f-]{36}$/);
        assert.equal(ev[0].kind, 'camera'); assert.equal(ev[0].mode, mode.toLowerCase());
        assert.equal(ev[1].outcome, 'confirmed'); assert.match(ev[1].timeline_event.text, /^confirmed person/);
        assert.equal(ev[2].outcome, 'released'); assert.deepEqual(ev[2].groups, ['person']);
        await h.mixin.release();
        await releaseAll();
        ctl.starts = [];
    }
});

test('journal: a refused call (404 unknown episode) is tolerated silently and never switches the journal off; a vetoed episode ends vetoed', async () => {
    (ctl as any).journal404 = true;
    try {
        const h = make({ settings: { mode: 'Gate', confirmTimeoutS: 1 } });
        h.raw(true);
        await eventually(() => h.calls.episodes.length === 1);
        await sleep(30);
        h.raw(false);
        await sleep(1500);
        assert.ok(h.calls.episodes.some(e => e.action === 'end'), 'the episode end is still sent after a refused start');
        assert.ok(!ctl.logs.some(l => l[0] === 'warn' && /episodes|journal/.test(String(l[1]))));
        (ctl as any).journal404 = false;
        const before = h.calls.episodes.length;
        h.raw(true);
        await eventually(() => h.calls.episodes.slice(before).some(e => e.action === 'start'), 2000, 'the next episode is journalled');
        h.raw(false);
        await h.mixin.release();
    } finally { (ctl as any).journal404 = false; }
    const v = make({ settings: { mode: 'Gate', confirmTimeoutS: 1 } });
    v.raw(true);
    await eventually(() => ctl.starts.length >= 1);
    frame(ctl.starts[ctl.starts.length - 1]);
    await eventually(() => v.calls.frame.length === 1);
    v.calls.frame[0].d.res(idleReply);
    for (let i = 0; i < 20 && !v.calls.episodes.some((e: any) => e.action === 'end'); i++) {
        frame(ctl.starts[ctl.starts.length - 1], Date.now() + i); // keep frames flowing: a veto, not a dead stream
        await sleep(100);
        for (const f of v.calls.frame) f.d.res(idleReply);
    }
    await eventually(() => v.calls.episodes.some((e: any) => e.action === 'end'), 4000);
    assert.equal(v.calls.episodes.find((e: any) => e.action === 'end').outcome, 'vetoed');
    await v.mixin.release();
});

test('camera Refresh button: top of the Overview tab; a press sends exactly one Settings refresh and stores nothing', async () => {
    const h = make({ settings: { mode: 'Shadow' } });
    const st = await h.mixin.getMixinSettings();
    assert.deepEqual([st[0].key, st[0].type, st[0].subgroup], ['refresh', 'button', 'Overview']);
    const before = JSON.stringify((h.mixin as any).store);
    const n0 = (ctl as any).notified || 0;
    await h.mixin.putMixinSetting('refresh', undefined as any);
    assert.equal(((ctl as any).notified || 0) - n0, 1);
    assert.equal(JSON.stringify((h.mixin as any).store), before, 'no storage writes');
    assert.match(String((await h.mixin.getMixinSettings())[1].value), /Updated \d\d:\d\d:\d\d/);
    await h.mixin.release();
});

test('service 0.3.0 fields: tracked person boxes from tracks_detail, hold remaining shown; older replies keep the fallback', async () => {
    const h = make({ settings: { mode: 'Gate' } });
    h.raw(true);
    await eventually(() => ctl.starts.length === 1);
    frame(ctl.starts[0]);
    await eventually(() => h.calls.frame.length === 1);
    const t = Date.now();
    h.calls.frame[0].d.res({ t, person: { state: 'holding', confirmed: true, present: true, since_ms: t - 20000, last_seen_ms: t - 2000, tracks: 1, hold_until_ms: t + 6000,
        tracks_detail: [{ id: 4, box: [0.2, 0.2, 0.4, 0.9], score: 0.8, last_seen_ms: t - 2000, since_ms: t - 20000, stationary: false }] }, detections: [] });
    await sleep(40);
    const html = String((await h.mixin.getMixinSettings()).find(x => x.key === 'status')!.value);
    assert.match(html, /Tracked<\/div><div>person · held · 6 s left/);
    assert.match(html, /left:20%;top:20%;width:20%;height:70%;border:2px dashed currentColor/, 'box from tracks_detail');
    await h.mixin.release();
});

test('journal: an unflagged scan is journalled only when it confirms (start back-dated to its trigger); one that finds nothing is never journalled', async () => {
    const h = make({ settings: { mode: 'Gate', frameProcess: 'Keep warm', heartbeatMs: 1, confirmTimeoutS: 1 } });
    await eventually(() => ctl.starts.length === 1);
    const s = ctl.starts[0];
    frame(s);
    await eventually(() => h.calls.frame.length === 1);
    const t0 = Date.now();
    h.calls.frame[0].d.res(personHold);
    await eventually(() => h.calls.frame.length === 2, 3000, 'unflagged scan posts');
    await sleep(50);
    assert.equal(h.calls.episodes.length, 0, 'not journalled before it confirms');
    h.calls.frame[1].d.res(personHold);
    await eventually(() => h.calls.episodes.length === 2);
    const [st, up] = h.calls.episodes;
    assert.deepEqual([st.action, st.kind, up.action, up.outcome], ['start', 'unflagged', 'update', 'confirmed']);
    assert.ok(st.t_ms >= t0 && st.t_ms <= up.t_ms, 'start back-dated to the trigger');
    await h.mixin.release();
    const v = make({ settings: { mode: 'Gate', frameProcess: 'Keep warm', heartbeatMs: 1, confirmTimeoutS: 1 } });
    await eventually(() => ctl.starts.length >= 1);
    const sv = ctl.starts[ctl.starts.length - 1];
    frame(sv);
    await eventually(() => v.calls.frame.length === 1);
    v.calls.frame[0].d.res(personHold);
    for (let i = 0; i < 25 && !v.mixin['episode'].scanning; i++) await sleep(20);
    for (let i = 0; i < 20 && v.mixin['episode'].scanning; i++) {
        frame(sv, Date.now() + i);
        await sleep(100);
        for (const f of v.calls.frame) f.d.res(idleReply);
    }
    await sleep(100);
    assert.equal(v.calls.episodes.length, 0, 'a vetoed unflagged scan is never journalled');
    await v.mixin.release();
});

test('release closes an open journal episode as aborted (plugin restart); config carries the camera name', async () => {
    const h = make({ settings: { mode: 'Gate' } });
    h.raw(true);
    await eventually(() => h.calls.episodes.length === 1);
    await h.mixin.release();
    const end = h.calls.episodes[h.calls.episodes.length - 1];
    assert.deepEqual([end.action, end.outcome, end.note], ['end', 'aborted', 'plugin restart']);
    assert.equal(end.id, h.calls.episodes[0].id);
    const n = h.calls.episodes.length;
    const q = make({ settings: { mode: 'Gate' } });
    await q.mixin.release();
    assert.equal(q.calls.episodes.length, 0, 'nothing open: nothing sent');
    assert.equal(n, 2);
});

test('posting rate: 2 fps while verifying, 1 fps once confirmed (holding), back to every frame at a max-hold re-pend; no heartbeat during the episode', async () => {
    const h = make({ settings: { mode: 'Gate', frameProcess: 'Keep warm', heartbeatMs: 1, maxHoldS: 2, holdIntervalMs: 1000 } });
    await eventually(() => ctl.starts.length === 1);
    const s = ctl.starts[0];
    h.raw(true);
    await eventually(() => h.mixin['episode'].scanning === true);
    const feed = async (n: number, reply: any) => {
        const before = h.calls.frame.length;
        for (let i = 0; i < n; i++) {
            frame(s, Date.now());
            await sleep(250);
            for (const f of h.calls.frame) f.d.res(reply);
            await sleep(10);
        }
        return h.calls.frame.length - before;
    };
    const pending = await feed(4, idleReply);
    assert.ok(pending >= 3, `verifying: every frame posted (${pending})`);
    await feed(1, confirmedReply);
    await eventually(() => motion() === true);
    const holding = await feed(6, confirmedReply);
    assert.ok(holding >= 1 && holding <= 3, `holding: about 1 fps (${holding} of 6 frames at ~4 fps)`);
    assert.ok(h.calls.frame.every((f: any) => f.a[3] === false), 'no low-priority heartbeat during the episode');
    await eventually(() => !h.mixin['episode'].confirmedGroups, 4000, 'max hold re-pends');
    const repend = await feed(4, idleReply);
    assert.ok(repend >= 3, `re-pend: back to every frame (${repend})`);
    await h.mixin.release();
});

test('defaults: 2 fps while verifying, 1 fps once confirmed', () => {
    const src = require('fs').readFileSync(require('path').join(__dirname, '..', '..', 'src', 'defaults.ts'), 'utf8');
    assert.match(src, /frameIntervalMs: 500,/); assert.match(src, /holdIntervalMs: 1000,/);
});

// ---- Triggers (plugin-wide) ---------------------------------------------------------------------

test('Triggers: default all; Camera motion starts on any raw edge', async () => {
    const h = make({ settings: { mode: 'Gate' } });
    h.raw(true);
    assert.equal(h.mixin['episode'].scanning, true);
    await h.mixin.release();
});

test('Triggers: Camera AI only ignores raw-only edges, starts when a claim arrives within 1.5 s, or with a claim just before', async () => {
    const h = make({ settings: { mode: 'Gate' } });
    h.plugin.triggers = ['Camera AI', 'Paced'];
    h.raw(true);
    assert.equal(h.mixin['episode'].scanning, false, 'held back, waiting for a claim');
    await sleep(300);
    h.claim('person');
    assert.equal(h.mixin['episode'].scanning, true, 'a claim within the window triggers');
    h.raw(false);
    await h.mixin.release();
    const n = make({ settings: { mode: 'Gate' } });
    n.plugin.triggers = ['Camera AI'];
    n.raw(true);
    await sleep(1600);
    n.claim('person');
    assert.equal(n.mixin['episode'].scanning, false, 'a claim after the window does not trigger');
    n.raw(false);
    n.claim('car');
    n.raw(true);
    assert.equal(n.mixin['episode'].scanning, true, 'a claim just before the edge triggers at once');
    await n.mixin.release();
});

test('Triggers: Shadow with Camera AI only still publishes raw for an ignored edge', async () => {
    const h = make({ settings: { mode: 'Shadow' } });
    h.plugin.triggers = ['Camera AI'];
    h.raw(true);
    await sleep(20);
    assert.equal(motion(), true, 'Shadow publishes raw');
    assert.equal(h.mixin['episode'].scanning, false);
    h.raw(false);
    await sleep(20);
    assert.equal(motion(), false);
    await h.mixin.release();
});

test('Triggers: a camera without ObjectDetector treats Camera AI as Camera motion (logged once)', async () => {
    const h = make({ settings: { mode: 'Gate' }, interfaces: ['VideoCamera', 'MotionSensor', 'Camera'] });
    h.plugin.triggers = ['Camera AI'];
    h.raw(true);
    assert.equal(h.mixin['episode'].scanning, true);
    h.raw(false); h.raw(true);
    assert.equal(ctl.logs.filter(l => /Camera AI acts as Camera motion/.test(String(l[1]))).length, 1);
    await h.mixin.release();
});

test('Triggers: Paced only: camera edges and claims start nothing; Paced off: no heartbeat', async () => {
    const h = make({ settings: { mode: 'Gate' } });
    h.plugin.triggers = ['Paced'];
    h.raw(true); h.claim('person');
    assert.equal(h.mixin['episode'].scanning, false);
    await h.mixin.release();
    const k = make({ settings: { mode: 'Gate', frameProcess: 'Keep warm', heartbeatMs: 1 } });
    k.plugin.triggers = ['Camera motion'];
    await eventually(() => ctl.starts.length >= 1);
    frame(ctl.starts[ctl.starts.length - 1]);
    await sleep(80);
    assert.equal(k.calls.frame.length, 0, 'no heartbeat without Paced');
    await k.mixin.release();
});

test('Triggers setting: Detection group, all by default, empty or junk means all', async () => {
    const P = loadProvider();
    const p: any = new P('n');
    clearInterval(p.healthTimer);
    const st = await p.getSettings();
    const t = st.find((x: any) => x.key === 'triggers');
    assert.equal(t.group, 'Detection');
    assert.deepEqual(p.triggers, ['Camera motion', 'Camera AI', 'Paced']);
    p.storageSettings = { values: { triggers: [] } }; assert.equal(p.triggers.length, 3);
    p.storageSettings = { values: { triggers: 'junk' } }; assert.equal(p.triggers.length, 3);
    p.storageSettings = { values: { triggers: ['Camera AI'] } }; assert.deepEqual(p.triggers, ['Camera AI']);
});

test('outermost check reads the device\'s current mixin list when available (last = outermost)', async () => {
    const h = make({ settings: { mode: 'Gate' } });
    const sdkStub = require('./harness').sdkStub;
    const orig = sdkStub.systemManager.getDeviceById;
    try {
        h.plugin.id = 'prov1';
        sdkStub.systemManager.getDeviceById = (id: string) => ({ ...orig(id), mixins: ['a', 'b', 'prov1'] });
        h.mixin['verifyPublished']();
        assert.equal(h.mixin['notOutermost'], false);
        sdkStub.systemManager.getDeviceById = (id: string) => ({ ...orig(id), mixins: ['prov1', 'z'] });
        h.mixin['verifyPublished']();
        assert.equal(h.mixin['notOutermost'], true);
        assert.ok(ctl.logs.some(l => /NOT the outermost/.test(String(l[1]))));
    } finally { sdkStub.systemManager.getDeviceById = orig; }
    await h.mixin.release();
});

/** every journalled id: exactly one start first, exactly one end last, updates in between */
function assertPaired(evs: any[], what: string) {
    const ids = [...new Set(evs.map(e => e.id))];
    for (const id of ids) {
        const seq = evs.filter(e => e.id === id).map(e => e.action);
        assert.equal(seq[0], 'start', `${what}: ${id} starts first (${seq})`);
        assert.equal(seq.filter(a => a === 'start').length, 1, `${what}: one start`);
        assert.equal(seq.filter(a => a === 'end').length, 1, `${what}: one end (${seq})`);
        assert.equal(seq[seq.length - 1], 'end', `${what}: end last`);
    }
    return ids.length;
}

test('journal pairing: a slow start never lets its update or end overtake it; unflagged confirm -> start, update, end in order', async () => {
    (ctl as any).journalDelay = 80;
    try {
        const h = make({ settings: { mode: 'Gate', frameProcess: 'Keep warm', heartbeatMs: 1 } });
        await eventually(() => ctl.starts.length === 1);
        const s = ctl.starts[0];
        frame(s);
        await eventually(() => h.calls.frame.length === 1);
        h.calls.frame[0].d.res(personHold);
        await eventually(() => h.calls.frame.length === 2, 3000);
        h.calls.frame[1].d.res(personHold);
        await eventually(() => motion() === true);
        frame(s, Date.now() + 5);
        await eventually(() => h.calls.frame.length === 3);
        h.calls.frame[2].d.res(idleReply);
        await eventually(() => h.calls.episodes.some((e: any) => e.action === 'end'), 3000);
        assert.deepEqual(h.calls.episodes.map((e: any) => e.action), ['start', 'update', 'end']);
        assertPaired(h.calls.episodes, 'unflagged');
        await h.mixin.release();
    } finally { (ctl as any).journalDelay = 0; }
});

test('journal pairing: mode change mid-episode, instance release mid-episode and a camera episode after a closed one each end exactly once', async () => {
    const h = make({ settings: { mode: 'Gate' } });
    h.raw(true);
    await eventually(() => h.calls.episodes.length === 1);
    await h.mixin.putMixinSetting('mode', 'Off');          // aborts the running episode
    await sleep(30);
    await h.mixin.putMixinSetting('mode', 'Gate');         // resumes: raw still on -> a new episode
    await sleep(30);
    h.raw(false);
    await h.mixin.release();                                // ends whatever is still open
    await sleep(50);
    assert.ok(assertPaired(h.calls.episodes, 'mode change + release') >= 1);
});

// ---- occupancy and still release (0.3.19) -----------------------------------------------------------

const stillPerson = (...ids: [number, boolean][]) => ({ person: { state: 'confirmed', confirmed: true, present: true, tracks_detail: ids.map(([id, stationary]) => ({ id, stationary })) } });

test('occupancy: Gate holds occupied for a still person, releases motion (journal + panel), re-raises on a new subject, ends together', async () => {
    const h = make({ settings: { mode: 'Gate' } });
    h.plugin.stillReleaseS = 0.2;
    h.mixin.applyConfig();
    h.raw(true);
    await eventually(() => ctl.starts.length === 1);
    const s = ctl.starts[0];
    frame(s);
    await eventually(() => h.calls.frame.length === 1);
    h.calls.frame[0].d.res(stillPerson([1, true]));
    await eventually(() => motion() === true && ctl.state.occupied === true, 3000, 'motion + occupancy on');
    await eventually(() => motion() === false, 3000, 'still release');
    assert.equal(ctl.state.occupied, true, 'occupancy stays on');
    assert.ok(ctl.logs.some(l => /motion released \(still\)/.test(String(l[1]))));
    await eventually(() => h.calls.episodes.some((e: any) => /motion released \(still\)/.test(e.timeline_event?.text ?? '')), 3000, 'journal still entry');
    const html = String((await h.mixin.getMixinSettings()).find(x => x.key === 'status')!.value);
    assert.match(html, /Occupancy: on \(person[^)]*\) · Motion: off \(released after 0 s still\)/);
    const offAt = Date.now();
    frame(s, Date.now() + 5);
    await eventually(() => h.calls.frame.length === 2);
    h.calls.frame[1].d.res(stillPerson([1, true], [2, false]));
    await eventually(() => motion() === true, 4000, 're-raise');
    const lastOff = ctl.writes.filter(w => w[1] === false).pop()!;
    assert.ok(Date.now() - lastOff[0] >= 1900 || Date.now() - offAt >= 1900, 'off gap before the re-raise');
    await eventually(() => h.calls.episodes.some((e: any) => /motion re-raised \(new subject\)/.test(e.timeline_event?.text ?? '')), 3000, 'journal re-raise');
    h.raw(false);
    frame(s, Date.now() + 10);
    await eventually(() => h.calls.frame.length === 3, 3000);
    h.calls.frame[2].d.res(idleReply);
    await eventually(() => motion() === false && ctl.state.occupied === false, 3000, 'both off at once');
    await eventually(() => h.calls.episodes.some((e: any) => e.action === 'end'));
    const end = h.calls.episodes.find((e: any) => e.action === 'end');
    assert.ok(end.motion, 'end carries the occupancy/motion fields');
    assert.ok(end.motion.still_releases >= 1);
    assert.ok(end.motion.reraises >= 1);
    assert.ok(end.motion.occupied_s >= end.motion.motion_s);
    await h.mixin.release();
});

test('occupancy: Shadow mirrors raw motion; fail open follows raw; Off passes raw', async () => {
    for (const mode of ['Shadow', 'Off']) {
        const h = make({ settings: { mode } });
        h.raw(true);
        await sleep(20);
        assert.equal(ctl.state.occupied, true, mode);
        h.raw(false);
        await sleep(20);
        assert.equal(ctl.state.occupied, false, mode);
        await h.mixin.release();
    }
    const g = make({ settings: { mode: 'Gate' } });
    g.raw(true);
    await sleep(20);
    assert.notEqual(ctl.state.occupied, true, 'Gate: not occupied before a confirmation');
    g.mixin.onHealth(false, 'down');
    await eventually(() => ctl.state.occupied === true && motion() === true, 3000, 'fail open');
    g.raw(false);
    await eventually(() => ctl.state.occupied === false && motion() === false, 3000);
    await g.mixin.release();
});

test('occupancy: sensorless camera writes occupied false at start and raises it with a verified heartbeat person', async () => {
    const h = make({ settings: { mode: 'Gate', frameProcess: 'Keep warm', heartbeatMs: 1 }, sensorless: true });
    assert.deepEqual(ctl.occWrites!.map(w => w[1]), [false]);
    await eventually(() => ctl.starts.length === 1);
    frame(ctl.starts[0]);
    await eventually(() => h.calls.frame.length === 1);
    h.calls.frame[0].d.res(personHold);
    await eventually(() => h.calls.frame.length === 2, 3000);
    h.calls.frame[1].d.res(personHold);
    await eventually(() => ctl.state.occupied === true && motion() === true);
    await h.mixin.release();
    assert.equal(ctl.state.occupied, false, 'released mixin clears its occupancy');
});

test('journal: an episode a restart cut is closed at the next start (released when it had confirmed), and a normal end clears the record', async () => {
    const at = Date.now() - 60_000;
    const h = make({ settings: { mode: 'Gate' }, store: { journalOpenEpisode: JSON.stringify({ id: 'left-open-01', kind: 'camera', confirmed: true, at }) } });
    await eventually(() => h.calls.episodes.some((e: any) => e.id === 'left-open-01'), 2000, 'leftover closed');
    const e = h.calls.episodes.find((x: any) => x.id === 'left-open-01');
    assert.equal(e.action, 'end'); assert.equal(e.outcome, 'released'); assert.equal(e.t_ms, at);
    assert.match(e.timeline_event.text, /plugin restarted during the episode/);
    await eventually(() => (h.mixin as any).storage.getItem('journalOpenEpisode') === null, 2000, 'record cleared');
    await h.mixin.release();
});

test('journal: the open episode is recorded while it runs and the record is cleared once its end reached the service', async () => {
    const h = make({ settings: { mode: 'Gate' } });
    (h.mixin as any).jId = 'run-ep-0001'; (h.mixin as any).jKind = 'camera';
    (h.mixin as any).journal('start', {});
    assert.equal(JSON.parse((h.mixin as any).storage.getItem('journalOpenEpisode')).id, 'run-ep-0001');
    (h.mixin as any).jConfirmed = true;
    (h.mixin as any).journal('update', { outcome: 'confirmed' });
    assert.equal(JSON.parse((h.mixin as any).storage.getItem('journalOpenEpisode')).confirmed, true);
    (h.mixin as any).journal('end', { outcome: 'released' });
    await eventually(() => (h.mixin as any).storage.getItem('journalOpenEpisode') === null, 2000, 'cleared after the end');
    (h.mixin as any).jId = undefined;
    await h.mixin.release();
});

test('presence: a camera trigger reset never turns a presence sensor off by itself', async () => {
    const h = make({ settings: { mode: 'Gate' }, holdReset: true });
    const m: any = h.mixin;
    const on = () => h.plugin.presence.get(`${m.id}:person`);
    m.publishPresence({ person: true, vehicle: false, animal: false });
    assert.equal(on(), true);
    h.raw(true);
    await eventually(() => h.calls.reset.length === 1);
    assert.ok(m.presenceResetAt > 0, 'the episode reset is remembered');
    m.publishPresence({ person: false, vehicle: false, animal: false });  // first reply of the fresh session
    assert.equal(on(), true, 'kept while the fresh session confirms');
    m.presenceResetAt -= 5000;
    m.publishPresence({ person: false, vehicle: false, animal: false });
    assert.equal(on(), false, 'after the grace the model decides');
    h.calls.reset[0].d.res({});
    await h.mixin.release();
});

const texture = () => { let s = 7; const g = new Uint8Array(128 * 72); for (let i = 0; i < g.length; i++) { s = (s * 1664525 + 1013904223) >>> 0; g[i] = 40 + ((((i % 128) >> 2) * 37 + ((i >> 9) * 53) + (s >>> 28) * 8) % 160); } return g; };
const fastTamper = { ...(require('../src/defaults') as typeof import('../src/defaults')).DEFAULTS.tamper, sampleMs: 0, onMs: 0, offMs: 0, settleMs: 0, acceptMs: 0 };

test('tamper: a covered camera turns its Tamper sensor on (logged with the reason, shown in the Status) and off again', async () => {
    const h = make({ settings: { mode: 'Shadow', frameProcess: 'Keep warm', gate: { warmupFrames: 0 } as any, tamper: fastTamper } });
    const sensor: boolean[] = [];
    h.plugin.ensureTamper = () => { };
    h.plugin.setTamper = (_id: string, on: boolean) => sensor.push(on);
    await eventually(() => ctl.starts.length === 1);
    const s = ctl.starts[0];
    for (let i = 0; i < 4; i++) s.o.gray.onGray(texture());
    assert.deepEqual(sensor, []);
    for (let i = 0; i < 3; i++) s.o.gray.onGray(flat());
    assert.deepEqual(sensor, [true]);
    assert.ok(ctl.logs.some(l => l[0] === 'warn' && /^Tamper ON: covered \(mean/.test(l[1])), JSON.stringify(ctl.logs.filter(l => /Tamper/.test(l[1]))));
    const html = String((await h.mixin.getMixinSettings()).find(x => x.key === 'status')!.value);
    assert.match(html, /Tamper: covered/);
    assert.match(html, /ON · covered · since/);
    assert.ok(JSON.parse(h.mixin.storage.getItem('tamperRef')!).on, 'the reference and the state are saved for a restart');
    for (let i = 0; i < 3; i++) s.o.gray.onGray(texture());
    assert.deepEqual(sensor, [true, false]);
    assert.ok(ctl.logs.some(l => /^Tamper OFF \(was covered\)/.test(l[1])));
    assert.match(String((await h.mixin.getMixinSettings()).find(x => x.key === 'status')!.value), /Tamper<\/div><div><span style="color:#2f9e5b">OK/);
    await h.mixin.release();
});

test('tamper: the per-camera setting turns it off (sensor removed, nothing checked) and on again', async () => {
    const h = make({ settings: { mode: 'Shadow', frameProcess: 'Keep warm', gate: { warmupFrames: 0 } as any, tamper: fastTamper } });
    const ensured: boolean[] = [], sensor: boolean[] = [];
    h.plugin.ensureTamper = (_id: string, _n: string, on: boolean) => ensured.push(on);
    h.plugin.setTamper = (_id: string, on: boolean) => sensor.push(on);
    await eventually(() => ctl.starts.length === 1);
    const s = ctl.starts[0];
    for (let i = 0; i < 4; i++) s.o.gray.onGray(texture());
    for (let i = 0; i < 3; i++) s.o.gray.onGray(flat());
    assert.deepEqual(sensor, [true]);
    await h.mixin.putMixinSetting('tamper', 'false');
    assert.equal(ensured[ensured.length - 1], false, 'the Tamper sensor is removed');
    assert.deepEqual(sensor, [true, false]);
    for (let i = 0; i < 5; i++) s.o.gray.onGray(flat());
    assert.deepEqual(sensor, [true, false], 'not checked while off');
    assert.match(String((await h.mixin.getMixinSettings()).find(x => x.key === 'status')!.value), /off \(disabled for this camera\)/);
    await h.mixin.putMixinSetting('tamper', 'true');
    assert.equal(ensured[ensured.length - 1], true);
    await h.mixin.release();
});

test('tamper: the references saved before a restart are restored, so a camera covered across the restart stays on (since kept)', async () => {
    const g = () => new Array(32 * 18).fill(0).map((_, i) => (i * 7) % 13);
    const snap = { v: 2, profiles: { 'default|any': { ref: { mean: 120, std: 40, edge: 50, sharp: 1.25, grad: g() }, anchor: { sharp: 1.25, grad: g() } } }, on: true, reason: 'covered', sinceWall: 1_700_000_000_000 };
    const h = make({ settings: { mode: 'Shadow', frameProcess: 'Keep warm', gate: { warmupFrames: 0 } as any, tamper: fastTamper }, store: { tamperRef: JSON.stringify(snap) } });
    assert.equal(h.mixin['tamper'].state.on, true);
    assert.equal(h.mixin['tamper'].state.reason, 'covered');
    assert.equal(h.mixin['tamper'].state.learning, false);
    assert.equal(h.mixin['tamperSinceWall'], 1_700_000_000_000);
    assert.ok(ctl.logs.some(l => /Tamper: still on after a restart \(covered\)/.test(l[1])));
    await h.mixin.release();
});

test('tamper: a stream change keeps one reference per stream and never re-learns while on; frames of the replaced stream are ignored', async () => {
    const h = make({ settings: { mode: 'Shadow', frameProcess: 'Keep warm', gate: { warmupFrames: 0 } as any, tamper: fastTamper } });
    const sensor: boolean[] = [];
    h.plugin.ensureTamper = () => { };
    h.plugin.setTamper = (_id: string, on: boolean) => sensor.push(on);
    await eventually(() => ctl.starts.length === 1);
    const s0 = ctl.starts[0];
    for (let i = 0; i < 4; i++) s0.o.gray.onGray(texture());
    for (let i = 0; i < 3; i++) s0.o.gray.onGray(flat());
    assert.deepEqual(sensor, [true]);
    assert.equal(h.mixin['tamper'].state.profile, 'default|any');
    h.mixin['streamLabels'].set('Sub', 'sub');
    await h.mixin.putMixinSetting('stream', 'Sub');
    await eventually(() => ctl.starts.length === 2);
    assert.equal(h.mixin['tamper'].state.profile, 'sub|any');
    assert.equal(h.mixin['tamper'].state.on, true, 'still on: nothing re-learnt while tampered');
    for (let i = 0; i < 6; i++) s0.o.gray.onGray(texture());                // late frames of the old stream
    assert.equal(h.mixin['tamper'].state.learning, true, 'not learnt from the old stream');
    assert.deepEqual(sensor, [true]);
    await h.mixin.release();
});

test('tamper: with a Night mode sibling (BinarySensor, -nightmode) day and night keep separate references', async () => {
    const sm = (require('./harness') as typeof import('./harness')).sdkStub.systemManager;
    let nightCb: (s: any, d: any, v: any) => void = () => { };
    const night = { providerId: { value: 'cam1' }, nativeId: { value: '7-nightmode' }, interfaces: { value: ['BinarySensor'] }, name: { value: 'Cam 1 Night mode' }, binaryState: { value: false } };
    sm.getSystemState = () => ({ cam1: { providerId: { value: 'nvr' } }, other: { providerId: { value: 'cam2' }, nativeId: { value: '9-nightmode' }, interfaces: { value: ['BinarySensor'] } }, nm: night });
    sm.listenDevice = (id: string, _e: any, cb: any) => { assert.equal(id, 'nm'); nightCb = cb; return { removeListener() { } }; };
    try {
        const h = make({ settings: { mode: 'Shadow', frameProcess: 'Keep warm', gate: { warmupFrames: 0 } as any, tamper: fastTamper } });
        const sensor: boolean[] = [];
        h.plugin.ensureTamper = () => { };
        h.plugin.setTamper = (_id: string, on: boolean) => sensor.push(on);
        await eventually(() => ctl.starts.length === 1);
        assert.equal(h.mixin['tamper'].state.profile, 'default|day');
        const s0 = ctl.starts[0];
        for (let i = 0; i < 4; i++) s0.o.gray.onGray(texture());
        const day = h.mixin['tamper'].reference;
        nightCb(null, null, true);
        assert.equal(h.mixin['tamper'].state.profile, 'default|night');
        const ir = () => texture().map(v => 255 - v);                     // another picture entirely: learnt as the night reference
        for (let i = 0; i < 6; i++) s0.o.gray.onGray(ir());
        assert.deepEqual(sensor, [], 'the IR switch never alarms');
        assert.notDeepEqual(h.mixin['tamper'].reference, day);
        nightCb(null, null, null);                                          // unknown: the last known value stays
        assert.equal(h.mixin['tamper'].state.profile, 'default|night');
        nightCb(null, null, false);
        for (let i = 0; i < 6; i++) s0.o.gray.onGray(texture());
        assert.deepEqual(h.mixin['tamper'].reference, day, 'day kept its own reference');
        assert.deepEqual(sensor, []);
        assert.match(String((await h.mixin.getMixinSettings()).find(x => x.key === 'status')!.value), /day reference/);
        // the Night mode child disappears: re-validated at the next lookup, back to one reference set
        sm.getSystemState = () => ({ cam1: { providerId: { value: 'nvr' } } });
        h.mixin['findNightMode'](true);
        assert.equal(h.mixin['tamper'].state.profile, 'default|any');
        await h.mixin.release();
    }
    finally {
        delete sm.getSystemState;
        delete sm.listenDevice;
    }
});

test('Gate: a motion true left by an earlier instance is cleared once no camera event explains it for staleMotionMs', async () => {
    // Gate, persisted true, no camera event: cleared after the stale time (on the 1 s tick), and only once
    let h = make({ settings: { mode: 'Gate', staleMotionMs: 300 }, initial: true });
    await sleep(150);
    assert.equal(ctl.writes.length, 0, 'startup itself stays transparent');
    await eventually(() => ctl.writes.length === 1, 3000, 'stale true cleared');
    assert.ok(ctl.logs.some((l: any) => String(l).includes('left on by an earlier instance')), 'logged');
    assert.equal(ctl.writes[0][1], false);
    assert.equal(ctl.state.motionDetected, false);
    await sleep(1200);
    assert.equal(ctl.writes.length, 1, 'once');
    await h.mixin.release();

    // a camera event before the stale time: the normal path owns the value from then on, this rule never fires
    h = make({ settings: { mode: 'Gate', staleMotionMs: 300 }, initial: true });
    h.raw(true);
    await sleep(1300);
    assert.ok(!ctl.logs.some((l: any) => String(l).includes('left on by an earlier instance')), 'rule not applied after a camera event');
    await h.mixin.release();

    // Shadow mirrors the camera: never cleared by this rule
    h = make({ settings: { mode: 'Shadow', staleMotionMs: 300 }, initial: true });
    await sleep(1300);
    assert.equal(ctl.writes.length, 0, 'Shadow: untouched');
    await h.mixin.release();
});
