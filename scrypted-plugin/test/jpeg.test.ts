import test from 'node:test';
import assert from 'node:assert/strict';
import { JpegSplitter, qualityToQscale } from '../src/jpeg';

const jpg = (n: number) => Buffer.from([0xff, 0xd8, n, n, 0xff, 0x00, 0xff, 0xd9]);
const split = (chunks: Buffer[]) => { const s = new JpegSplitter(); const out: Buffer[] = []; for (const c of chunks) s.push(c, f => out.push(f)); return out; };

test('splits concatenated JPEGs, also across chunk boundaries', () => {
    const all = Buffer.concat([jpg(1), jpg(2), jpg(3)]);
    assert.deepEqual(split([all.subarray(0, 4), all.subarray(4, 11), all.subarray(11)]), [jpg(1), jpg(2), jpg(3)]);
});

test('every split point of a two-frame stream gives the same frames (marker halves)', () => {
    const all = Buffer.concat([jpg(1), jpg(2)]);
    for (let i = 1; i < all.length; i++)
        assert.deepEqual(split([all.subarray(0, i), all.subarray(i)]), [jpg(1), jpg(2)], `split at ${i}`);
});

test('byte-by-byte feed works', () => {
    const all = Buffer.concat([jpg(1), jpg(2), jpg(3)]);
    assert.deepEqual(split([...all].map(b => Buffer.from([b]))), [jpg(1), jpg(2), jpg(3)]);
});

test('ignores garbage before SOI and holds a partial frame', () => {
    const s = new JpegSplitter();
    const out: Buffer[] = [];
    s.push(Buffer.from([0, 1, 2, 0xff, 0xd8, 9]), f => out.push(f));
    assert.equal(out.length, 0);
    s.push(Buffer.from([0xff, 0xd9]), f => out.push(f));
    assert.deepEqual(out, [Buffer.from([0xff, 0xd8, 9, 0xff, 0xd9])]);
});

test('handed-out frames stay valid after the accumulator is reused; large frames grow it', () => {
    const big = Buffer.concat([Buffer.from([0xff, 0xd8]), Buffer.alloc(600000, 7), Buffer.from([0xff, 0xd9])]);
    const out = split([big, jpg(1), big]);
    assert.equal(out.length, 3);
    assert.ok(out[0].equals(big) && out[2].equals(big) && out[1].equals(jpg(1)));
});

/** the previous splitter (a JS loop over every byte), kept as the reference the faster one must match exactly */
class ByteLoopSplitter {
    private acc = Buffer.allocUnsafe(1 << 10);
    private len = 0;
    private scanned = 0;
    private start = -1;
    push(chunk: Buffer, onFrame: (jpeg: Buffer) => void) {
        if (this.len + chunk.length > this.acc.length) {
            const next = Buffer.allocUnsafe(Math.max(this.acc.length * 2, this.len + chunk.length));
            this.acc.copy(next, 0, 0, this.len);
            this.acc = next;
        }
        chunk.copy(this.acc, this.len);
        this.len += chunk.length;
        const a = this.acc;
        let i = this.scanned;
        for (; i < this.len - 1; i++) {
            if (a[i] !== 0xff) continue;
            const m = a[i + 1];
            if (this.start < 0) { if (m === 0xd8) { this.start = i; i++; } }
            else if (m === 0xd9) { onFrame(Buffer.from(a.subarray(this.start, i + 2))); this.start = -1; i++; }
        }
        this.scanned = i;
        const keepFrom = this.start >= 0 ? this.start : Math.max(0, this.len - 1);
        if (keepFrom > 0) {
            a.copy(a, 0, keepFrom, this.len);
            this.len -= keepFrom;
            this.scanned -= keepFrom;
            if (this.start >= 0) this.start = 0;
        }
        if (this.scanned < 0) this.scanned = 0;
    }
}

test('same frames as the byte-loop splitter on random marker-rich streams and random chunkings', () => {
    let seed = 12345;
    const rnd = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed / 0x80000000; };
    // bytes drawn mostly from the marker alphabet, so SOI/EOI halves, FF FF runs and stray markers are frequent
    const alphabet = [0xff, 0xff, 0xff, 0xd8, 0xd9, 0x00, 0x12, 0xc0];
    for (let run = 0; run < 300; run++) {
        const n = 1 + Math.floor(rnd() * 400);
        const stream = Buffer.from(Array.from({ length: n }, () => alphabet[Math.floor(rnd() * alphabet.length)]));
        const chunks: Buffer[] = [];
        for (let o = 0; o < n;) { const k = 1 + Math.floor(rnd() * 12); chunks.push(stream.subarray(o, o + k)); o += k; }
        const want: Buffer[] = [], got: Buffer[] = [];
        const ref = new ByteLoopSplitter(), s = new JpegSplitter();
        for (const c of chunks) { ref.push(c, f => want.push(f)); s.push(c, f => got.push(f)); }
        assert.deepEqual(got, want, `run ${run}`);
    }
});

test('a handed-out frame is a copy: changing the chunks afterwards does not change it', () => {
    const a = Buffer.from([0xff, 0xd8, 1, 2]), b = Buffer.from([3, 0xff, 0xd9]);
    const out = split([a, b]);
    a.fill(0); b.fill(0);
    assert.deepEqual(out, [Buffer.from([0xff, 0xd8, 1, 2, 3, 0xff, 0xd9])]);
});

test('quality to qscale: 85 -> 6, bounds', () => {
    assert.equal(qualityToQscale(85), 6);
    assert.equal(qualityToQscale(100), 2);
    assert.equal(qualityToQscale(1), 31);
});
