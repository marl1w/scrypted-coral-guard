// Stand-in for ffmpeg in the event-loop benchmark: `-version` prints a version line; otherwise it writes synthetic JPEG
// frames (valid SOI/SOF/EOI, random entropy without 0xFF bytes, ~JPEG_KB each) to stdout at FAKE_FPS and, when the
// arguments map a second output to pipe:3, 128x72 gray frames at 1 fps to fd 3, with a moving blob now and then so
// the pixel gate opens. Writes in pipe-sized pieces like a real pipe delivers them.
import fs from 'fs';

const args = process.argv.slice(2);
if (args.includes('-version')) {
    process.stdout.write('ffmpeg version 6.1-bench Copyright (c) the FFmpeg developers\n');
    process.exit(0);
}
const fps = Number(process.env.FAKE_FPS || 12);
const kb = Number(process.env.JPEG_KB || 80);
const gray = args.includes('pipe:3');

function jpeg(w: number, h: number, bytes: number): Buffer {
    const b = Buffer.alloc(bytes);
    for (let i = 0; i < bytes; i++) b[i] = (Math.random() * 255) | 0; // never 0xFF: no false markers in the entropy data
    b[0] = 0xff; b[1] = 0xd8;
    // SOF0: FF C0, length 17, precision 8, height, width
    b[2] = 0xff; b[3] = 0xc0; b.writeUInt16BE(17, 4); b[6] = 8; b.writeUInt16BE(h, 7); b.writeUInt16BE(w, 9);
    b[bytes - 2] = 0xff; b[bytes - 1] = 0xd9;
    return b;
}
// a few different frames, so sizes vary like a real stream
const frames = [0.8, 1, 1.2, 0.9].map(f => jpeg(960, 540, Math.round(kb * 1024 * f)));
let n = 0;
const out = process.stdout;
out.on('error', () => process.exit(0));
setInterval(() => {
    const f = frames[n++ % frames.length];
    for (let o = 0; o < f.length; o += 65536) out.write(f.subarray(o, o + 65536));
}, 1000 / fps);

if (gray) {
    const W = 128, H = 72;
    const g = fs.createWriteStream('', { fd: 3 });
    g.on('error', () => process.exit(0));
    let k = 0;
    setInterval(() => {
        const f = Buffer.alloc(W * H);
        for (let i = 0; i < f.length; i++) f[i] = 90 + ((i * 7 + (i >> 7) * 13) % 60); // textured static scene
        if (k % 10 >= 6) { // a blob walks through the picture for 4 s out of 10
            const x0 = 10 + (k % 10) * 12, y0 = 20;
            for (let y = y0; y < y0 + 20; y++) for (let x = x0; x < x0 + 12; x++) f[y * W + x] = 230;
        }
        k++;
        g.write(f);
    }, 1000);
}
