// Incremental splitter for a concatenated MJPEG stream (ffmpeg image2pipe output).
// Markers are found with Buffer.indexOf (native memmem) instead of a JS loop over every byte: the byte loop was the
// largest single cost of the plugin's event loop (about 40 % of its CPU with 14 warm cameras). The open frame is kept
// as references to the incoming chunks (the stream never reuses them) and copied once, into the buffer handed out,
// instead of being copied into an accumulator first and out of it again.

const MAX_ACC = 8 << 20;
const SOI = Buffer.from([0xff, 0xd8]);
const EOI = Buffer.from([0xff, 0xd9]);

export class JpegSplitter {
    /** pieces of the open frame (the first starts at its SOI); empty while no frame is open */
    private parts: Buffer[] = [];
    private partsLen = 0;
    private open = false;
    /** the previous chunk ended in 0xFF that no marker consumed: the next chunk's first byte may complete a marker */
    private lastFF = false;

    push(chunk: Buffer, onFrame: (jpeg: Buffer) => void) {
        if (this.partsLen + chunk.length > MAX_ACC) {
            // runaway or garbage stream: drop what is buffered and resynchronise on the next SOI.
            this.drop();
            this.lastFF = false;
            if (chunk.length > MAX_ACC)
                return;
        }
        const len = chunk.length;
        if (!len)
            return;
        let pos = 0;
        let from = 0; // where the open frame's bytes start in this chunk
        if (this.lastFF) {
            // a marker split across two chunks
            if (!this.open && chunk[0] === 0xd8) {
                this.open = true;
                this.parts = [SOI.subarray(0, 1)];
                this.partsLen = 1;
                pos = 1;
            }
            else if (this.open && chunk[0] === 0xd9) {
                this.emit(chunk.subarray(0, 1), onFrame);
                pos = 1;
            }
        }
        for (; ;) {
            if (!this.open) {
                const j = chunk.indexOf(SOI, pos);
                if (j < 0)
                    break;
                this.open = true;
                from = j;
                pos = j + 2;
            }
            else {
                const j = chunk.indexOf(EOI, pos);
                if (j < 0)
                    break;
                this.emit(chunk.subarray(from, j + 2), onFrame);
                pos = j + 2;
            }
        }
        if (this.open && from < len) {
            this.parts.push(chunk.subarray(from));
            this.partsLen += len - from;
        }
        this.lastFF = pos < len && chunk[len - 1] === 0xff;
    }

    private emit(last: Buffer, onFrame: (jpeg: Buffer) => void) {
        const parts = this.parts;
        parts.push(last);
        const frame = Buffer.concat(parts, this.partsLen + last.length); // a copy the caller owns (the request is async)
        this.drop();
        onFrame(frame);
    }

    private drop() {
        this.parts = [];
        this.partsLen = 0;
        this.open = false;
    }
}

/** Width and height of a JPEG from its SOF marker, or undefined. */
export function jpegDimensions(b: Buffer): { w: number; h: number } | undefined {
    try {
        let i = 2;
        while (i + 9 < b.length) {
            if (b[i] !== 0xff) { i++; continue; }
            const m = b[i + 1];
            if (m >= 0xc0 && m <= 0xcf && m !== 0xc4 && m !== 0xc8 && m !== 0xcc)
                return { h: b.readUInt16BE(i + 5), w: b.readUInt16BE(i + 7) };
            i += 2 + b.readUInt16BE(i + 2);
        }
    }
    catch (e) { /* fall through */ }
    return undefined;
}

/** JPEG quality 1..100 to ffmpeg mjpeg -q:v (2 best .. 31 worst). 85 -> 6. */
export function qualityToQscale(quality: number): number {
    const q = Math.min(100, Math.max(1, quality || 85));
    return Math.max(2, Math.min(31, Math.round(31 - q * 0.29)));
}
