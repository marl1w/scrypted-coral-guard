// Stand-in for the Coral verifier in the event-loop benchmark, in its own process so its work never shows up in the
// plugin's loop: replies to /frame after REPLY_MS (+ jitter) with a realistic body (detections, tracks); everything
// else gets {ok:true}. Prints its port on stdout.
import http from 'http';
import type { AddressInfo } from 'net';

const delay = Number(process.env.REPLY_MS || 80);
let n = 0;
const det = (cls: string, group: string, s: number) => ({ cls, group, score: s, box: [0.1 + Math.random() * 0.3, 0.2, 0.5, 0.9] });
const server = http.createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on('data', c => chunks.push(c));
    req.on('end', () => {
        const url = req.url || '';
        let body: object = { ok: true, version: 'bench' };
        if (url.includes('/frame')) {
            const k = n++ % 20;
            const person = k < 12 ? { state: 'idle', confirmed: false, present: false }
                : { state: k < 15 ? 'candidate' : 'confirmed', confirmed: k >= 15, present: k >= 15,
                    tracks_detail: [{ id: 1, box: [0.3, 0.2, 0.45, 0.9], score: 0.8, last_seen_ms: 0, since_ms: 0, stationary: false }] };
            body = {
                person,
                vehicle: { moving: false, tracks: [{ id: 3, cls: 'car', state: 'parked', box: [0.6, 0.5, 0.9, 0.8], since_ms: 0 }] },
                animal: { present: false },
                detections: [det('person', 'person', k < 12 ? 0.3 : 0.8), det('car', 'vehicle', 0.85), det('chair', 'other', 0.4)],
                coral_ms: 9, infer_ms: 12, queue_ms: 3, total_ms: 30,
            };
        }
        setTimeout(() => { res.writeHead(200, { 'content-type': 'application/json' }); res.end(JSON.stringify(body)); }, delay + Math.random() * 40);
    });
});
server.keepAliveTimeout = 15000; // like the real service (IDLE_S)
server.listen(0, '127.0.0.1', () => process.stdout.write(`${(server.address() as AddressInfo).port}\n`));
