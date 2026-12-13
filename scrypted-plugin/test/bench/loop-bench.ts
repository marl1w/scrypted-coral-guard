// Event-loop benchmark: the real mixin, frame source (startFrames + JpegSplitter + gray pipe), pixel gate, tamper detector
// and HTTP client, for CAMERAS cameras in Keep-warm Gate mode with heartbeats, fed by fake ffmpeg processes (JPEG at
// FAKE_FPS + 1 fps gray) and a fake verifier in another process. Raw motion episodes are triggered round-robin.
// Reports the event-loop delay (max, p99, mean; 10 ms resolution), garbage collections and the CPU time of this process. Run: npm run bench:loop  (env: CAMERAS, FAKE_FPS, JPEG_KB, BENCH_S, REPLY_MS, BALLAST_MB)
/* eslint-disable @typescript-eslint/no-explicit-any */
import child_process from 'child_process';
import fs from 'fs';
import os from 'os';
import path from 'path';
import { constants, monitorEventLoopDelay, PerformanceObserver } from 'perf_hooks';
import { ctl, loadFrames, make, sdkStub } from '../harness';

const CAMERAS = Number(process.env.CAMERAS || 14);
const BENCH_S = Number(process.env.BENCH_S || 60);

async function main() {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'cg-bench-'));
    const ffmpeg = path.join(dir, 'ffmpeg');
    fs.writeFileSync(ffmpeg, `#!/bin/sh\nexec "${process.execPath}" "${path.join(__dirname, 'fake-ffmpeg.js')}" "$@"\n`, { mode: 0o755 });
    const verifier = child_process.spawn(process.execPath, [path.join(__dirname, 'fake-verifier.js')], { stdio: ['ignore', 'pipe', 'inherit'] });
    const port = await new Promise<string>(r => verifier.stdout!.once('data', d => r(String(d).trim())));

    // BALLAST_MB: a live JS heap of this size (the Scrypted SDK, RPC proxies and plugin state of a real process), so full
    // garbage collections cost what they cost there
    const ballast: object[] = [];
    for (let i = 0; i < Number(process.env.BALLAST_MB || 0) * 1024 * 1024 / 64; i++) ballast.push({ a: i, b: String(i), c: [i] });
    loadFrames(); // real frames.ts (not the harness stub): real ffmpeg pipes and splitting
    sdkStub.mediaManager.getFFmpegPath = async () => ffmpeg;
    sdkStub.systemManager.getSystemState = () => ({});
    const { VerifierClient } = require('../../src/client') as typeof import('../../src/client');
    const client: any = new VerifierClient(() => ({ baseUrl: `http://127.0.0.1:${port}`, token: 't', timeoutMs: 2000, frameTimeoutMs: 1500 }));

    let posted = 0, replied = 0;
    const cams: any[] = [];
    for (let i = 0; i < CAMERAS; i++) {
        // one service camera id per camera (the harness gives every mixin the same device id)
        const c: any = { frame: (cam: string, ...a: any[]) => { posted++; return client.frame(`${cam}_${i}`, ...a).then((r: any) => { replied++; return r; }); }, reset: (cam: string, ...a: any[]) => client.reset(`${cam}_${i}`, ...a),
            health: () => client.health(), check: () => client.check(), config: (cam: string, cfg: any) => client.config(`${cam}_${i}`, cfg), episodeEvent: async () => ({}) };
        const h = make({ settings: { mode: 'Gate', frameProcess: 'Keep warm', heartbeatMs: 2000, holdIntervalMs: 1000, streamUrl: 'rtsp://bench.invalid/stream', confirmTimeoutS: 6 }, client: c });
        cams.push(h);
    }
    ctl.logs = [];
    await new Promise(r => setTimeout(r, 5000)); // streams up, the ballast promoted

    // raw motion: every 5 s one camera starts an 8 s episode (about 2 at a time)
    let next = 0;
    const raw = setInterval(() => {
        const m = cams[next++ % cams.length].mixin;
        m.onCameraRaw(true);
        setTimeout(() => m.onCameraRaw(false), 8000);
    }, 5000);

    const eld = monitorEventLoopDelay({ resolution: 10 });
    eld.enable();
    // garbage collections: count and longest pause (a full mark-compact blocks the loop)
    const gc = { minor: 0, major: 0, maxMs: 0, totalMs: 0 };
    const obs = new PerformanceObserver(list => {
        for (const e of list.getEntries()) {
            const kind = (e as any).detail?.kind ?? (e as any).kind;
            if (kind === constants.NODE_PERFORMANCE_GC_MAJOR) gc.major++; else gc.minor++;
            gc.maxMs = Math.max(gc.maxMs, e.duration); gc.totalMs += e.duration;
        }
    });
    obs.observe({ entryTypes: ['gc'] });
    const cpu0 = process.cpuUsage();
    posted = 0; replied = 0;
    const t0 = performance.now();
    await new Promise(r => setTimeout(r, BENCH_S * 1000));
    const wall = performance.now() - t0;
    const cpu = process.cpuUsage(cpu0);
    clearInterval(raw); eld.disable(); obs.disconnect();
    const posts = ctl.logs.length;
    const res = {
        cameras: CAMERAS, seconds: Math.round(wall / 1000),
        eldMaxMs: +(eld.max / 1e6).toFixed(1), eldP99Ms: +(eld.percentile(99) / 1e6).toFixed(1), eldMeanMs: +(eld.mean / 1e6).toFixed(2),
        gcMajor: gc.major, gcMinor: gc.minor, gcMaxMs: +gc.maxMs.toFixed(1), gcTotalMs: Math.round(gc.totalMs),
        cpuPct: +(100 * (cpu.user + cpu.system) / 1000 / wall).toFixed(1),
        posted, replied, logLines: posts, heapMB: Math.round(process.memoryUsage().heapUsed / 1048576), ballast: ballast.length,
    };
    console.log(JSON.stringify(res));
    if (process.env.BENCH_LOGS) for (const l of ctl.logs.slice(-40)) console.log(l[0], l[1]);
    for (const h of cams) await h.mixin.release().catch(() => { });
    verifier.kill();
    fs.rmSync(dir, { recursive: true, force: true });
    setTimeout(() => process.exit(0), 200);
}

main().catch(e => { console.error(e); process.exit(1); });
