// Dropped connections (0.3.68): a request whose connection closes before any reply byte is sent once more on a fresh connection,
// inside its own deadline; anything after reply bytes is not retried.
import test from 'node:test';
import assert from 'node:assert/strict';
import http from 'http';
import type { Socket } from 'net';
import { KEEP_ALIVE_MS, VerifierClient } from '../src/client';
import { idle } from './mock-server';

type Act = 'ok' | 'drop' | 'partial' | 'ok-close' | 409;
interface Seen { path: string; socket: number; reused: boolean }

/** A server that answers each request by the next scripted act (the last repeats); 'drop' closes the socket without a byte. */
async function server(acts: Act[], opts: { dropAfterMs?: number } = {}) {
    const seen: Seen[] = [];
    const ids = new WeakMap<Socket, number>();
    const used = new WeakSet<Socket>();
    let n = 0;
    const s = http.createServer((req, res) => {
        req.resume();
        req.on('end', () => {
            const sock = req.socket;
            if (!ids.has(sock)) ids.set(sock, ++n);
            seen.push({ path: req.url || '', socket: ids.get(sock)!, reused: used.has(sock) });
            used.add(sock);
            const act = acts.length > 1 ? acts.shift()! : acts[0];
            if (act === 'drop')
                return void setTimeout(() => sock.destroy(), opts.dropAfterMs ?? 0);
            if (act === 'partial') {        // headers and part of the body, then the connection dies
                res.writeHead(200, { 'content-type': 'application/json', 'content-length': '500' });
                res.write('{"person":');
                return void setTimeout(() => sock.destroy(), 20);
            }
            const body = act === 409 ? '{"error":"already ended"}' : JSON.stringify(req.url === '/v1/health' ? { ok: true } : idle);
            res.writeHead(act === 409 ? 409 : 200, { 'content-type': 'application/json' });
            res.end(body);
            if (act === 'ok-close')       // the service's idle cut: the keep-alive socket is closed after the reply
                setTimeout(() => sock.destroy(), 20);
        });
    });
    await new Promise<void>(r => s.listen(0, '127.0.0.1', r));
    const url = `http://127.0.0.1:${(s.address() as any).port}`;
    return { seen, url, close: () => new Promise<void>(r => { s.closeAllConnections(); s.close(() => r()); }) };
}

const jpeg = Buffer.from([0xff, 0xd8, 0xff, 0xd9]);
/** undici hands a socket back to its pool a tick after the reply ends */
const settle = () => new Promise(r => setTimeout(r, 30));

test('requests share one keep-alive connection, kept less than the service idle cut (15 s)', async () => {
    const srv = await server(['ok']);
    const c = new VerifierClient(() => ({ baseUrl: srv.url, timeoutMs: 1000 }));
    try {
        await c.health();
        await settle();
        await c.frame('cam', jpeg, 1);
        assert.deepEqual(srv.seen.map(x => x.socket), [1, 1]);
        assert.ok(KEEP_ALIVE_MS < 15_000 - 2_000);
    }
    finally { await srv.close(); }
});

test('a connection dropped before any reply byte is retried once on a fresh connection (frame, health, reset)', async () => {
    const srv = await server(['ok', 'drop', 'ok', 'drop', 'ok', 'drop', 'ok']);
    const lines: string[] = [];
    const c = new VerifierClient(() => ({ baseUrl: srv.url, timeoutMs: 1000, frameTimeoutMs: 800 }), m => lines.push(m));
    try {
        await c.health();                                      // socket 1, now idle in the pool
        await settle();
        const r = await c.frame('cam', jpeg, 1);               // goes out on socket 1, which the service closes: retried
        assert.equal(r!.person.state, 'idle');
        await c.health();
        await c.reset('cam');
        assert.equal(srv.seen.length, 7);
        assert.equal(srv.seen[1].socket, 1);
        assert.ok(srv.seen[1].reused);
        assert.ok(srv.seen[2].socket > 1 && !srv.seen[2].reused, 'the retry opens a new connection');
        assert.deepEqual(srv.seen.map(x => x.path.split('?')[0]), ['/v1/health', '/v1/cameras/cam/frame', '/v1/cameras/cam/frame', '/v1/health', '/v1/health', '/v1/cameras/cam/reset', '/v1/cameras/cam/reset']);
        assert.deepEqual(lines, []);                           // counted, not logged per event
        c.flushRetryLog();
        assert.equal(lines.length, 1);
        assert.match(lines[0], /3x .*frame 1, health 1, reset 1.* 3 recovered/);
        c.flushRetryLog();
        assert.equal(lines.length, 1);                         // nothing new: no line
    }
    finally { await srv.close(); }
});

test('a keep-alive socket the service closed during a stall of this process: the request still succeeds (closed socket seen or retried)', async () => {
    const srv = await server(['ok-close', 'ok']);
    const c = new VerifierClient(() => ({ baseUrl: srv.url, timeoutMs: 1000, frameTimeoutMs: 800 }));
    try {
        await c.health();
        await settle();                                        // socket 1 is in the pool; the service closes it 20 ms later
        const until = Date.now() + 150;
        while (Date.now() < until) { /* event-loop stall: the close is not seen before the next request goes out */ }
        const r = await c.frame('cam', jpeg, 1);
        assert.equal(r!.person.state, 'idle');
        assert.equal(srv.seen.at(-1)!.reused, false);
    }
    finally { await srv.close(); }
});

test('only one retry: a second drop is the usual failure (fail open), marked retried', async () => {
    const srv = await server(['drop']);
    const c = new VerifierClient(() => ({ baseUrl: srv.url, timeoutMs: 1000 }));
    try {
        await assert.rejects(c.frame('cam', jpeg, 1), (e: any) => /network error/.test(e.message) && e.retried === true && !e.timeout);
        assert.equal(srv.seen.length, 2);
    }
    finally { await srv.close(); }
});

test('a failure after reply bytes is not retried', async () => {
    const srv = await server(['partial']);
    const c = new VerifierClient(() => ({ baseUrl: srv.url, timeoutMs: 1000 }));
    try {
        await assert.rejects(c.frame('cam', jpeg, 1), (e: any) => e.retried === false);
        assert.equal(srv.seen.length, 1);
    }
    finally { await srv.close(); }
});

test('a retry that does not fit in what is left of the deadline is skipped: the deadline never grows', async () => {
    const srv = await server(['drop'], { dropAfterMs: 320 });     // 400 ms frame deadline, the drop comes after 320 ms
    const c = new VerifierClient(() => ({ baseUrl: srv.url, timeoutMs: 1000, frameTimeoutMs: 400 }));
    try {
        const t0 = Date.now();
        await assert.rejects(c.frame('cam', jpeg, 1), (e: any) => /network error/.test(e.message) && e.retried === false);
        assert.ok(Date.now() - t0 < 450);
        assert.equal(srv.seen.length, 1);
    }
    finally { await srv.close(); }
});

test('connection refused: one retry, then a network error, within the deadline', async () => {
    const srv = await server(['ok']);
    await srv.close();                                         // nothing listens on that port any more
    const c = new VerifierClient(() => ({ baseUrl: srv.url, timeoutMs: 300 }));
    await assert.rejects(c.health(), (e: any) => /network error/.test(e.message) && e.retried === true);
});

test('episode end: a 409 after a retry means the first copy arrived (ended); without a retry 409 is still an error', async () => {
    const srv = await server(['drop', 409]);
    const c = new VerifierClient(() => ({ baseUrl: srv.url, timeoutMs: 1000 }));
    const end = { id: 'ep_000001', action: 'end' as const, t_ms: 1, mode: 'gate', kind: 'camera' as const, outcome: 'released' as const };
    try {
        assert.deepEqual(await c.episodeEvent('cam', end), { id: 'ep_000001', status: 'closed' });
        await assert.rejects(c.episodeEvent('cam', end), (e: any) => e.status === 409);
        await assert.rejects(c.episodeEvent('cam', { ...end, action: 'update' }), (e: any) => e.status === 409);
    }
    finally { await srv.close(); }
});
