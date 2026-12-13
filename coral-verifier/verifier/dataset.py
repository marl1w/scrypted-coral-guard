"""Training-dataset store (0.3.69, off unless the add-on option dataset_enabled is true): labelled frames in YOLO format under dataset_root.

Layout: images/<id>.jpg (the JPEG bytes exactly as received), labels/<id>.txt (YOLO: `class cx cy w h`, normalised, the 17 classes of the
model; an empty file = nothing to find), data.yaml (class names), manifest.jsonl. <id> = the first 20 hex digits of the image's sha256, so the
same image is the same frame wherever it came from (uploads are idempotent).

Manifest: an append-only JSON-lines event log, one line per add / update / delete / evict, folded into memory at start. Chosen over SQLite:
the store lives on /share (a host folder other tools and backups read), a torn last line after a power cut costs that one line and never the
file, every change stays readable and diffable, and the whole thing travels as one plain file inside an export tar. The live set is at most a
few hundred thousand rows, which an in-memory index serves faster than a query. When dead lines outnumber live ones it is rewritten once at start.

Auto-capture never asks the Coral anything and never touches the disk on the frame path: offer() keeps a few references in memory per camera
under a small lock and queues the writes to one worker thread (bounded queue, dropped and counted when full). Per camera and UTC day it keeps:
the best frame of each confirmed-person visit plus a couple more (person_per_day in total), frames whose person/animal box the verifier left
out as a scene object, a look-alike or a frozen object (negatives for those boxes, negative_per_day), and a few frames with nothing in them,
split day / night (0.3.70: night = the sun more than 6 degrees below the horizon at the frame's time, when the location is set, or a strictly
monochrome frame, the infrared look; see light_of). Labels of captured frames are the verifier's own boxes (label_source verifier for
confirmed-person frames, model otherwise); a relabel through the API makes a frame `human`, and human frames are never evicted.

Size cap: max_bytes (dataset_max_gb). Above it the store evicts, empty frames first, then negatives, then person frames, oldest first in each,
never a human-labelled one. When only human frames are left, new frames are refused (counted) instead."""
import hashlib, io, json, logging, os, queue, re, tarfile, threading, time
import cv2
import numpy as np
from defaults import DATASET as DS
from yolo_edgetpu import LABELS17
import sun

log = logging.getLogger("dataset")
ID_RE = re.compile(r"^[0-9a-f]{20}$")
CAM_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,64}$")
SOURCES = ("verifier", "journal", "nvr", "upload")
KINDS = ("person", "negative", "scene_object", "empty")
LABEL_SOURCES = ("model", "verifier", "human")
SPLITS = ("train", "val", "test")
EVICT_ORDER = {"empty": 0, "negative": 1, "scene_object": 1, "person": 2}
CLS = {n: i for i, n in enumerate(LABELS17)}
DROP_MARKS = ("scene", "lookalike", "lookalike_place", "frozen")             # boxes the verifier left out as a known non-person
LIGHT_RULE = 2                                                              # day/night rule version (0.3.70: sun + strict monochrome)
NOT_AN_OBJECT = ("lookalike", "lookalike_place", "frozen", "scene", "too_big")   # never written as a label


class DatasetError(ValueError):
    pass


def day_of(ms):
    return time.strftime("%Y-%m-%d", time.gmtime(ms / 1000.0))


def split_of(sha):
    """Deterministic split from the content hash: the same image lands in the same split on every machine."""
    return "val" if int(sha[:8], 16) % 1000 < int(DS["val_share"] * 1000) else "train"


def yolo_lines(dets):
    """Detections ({cls, score, box [x0,y0,x1,y1]}) -> YOLO label lines. Only boxes the verifier stands behind: at the per-group label floor,
    never one it left out as a non-object (second look rejected, look-alike, frozen, scene object, too big). A too-small person, a driver or a
    car on a camera that does not track cars are still real objects and stay."""
    out = []
    for d in dets or ():
        c, b = d.get("cls"), d.get("box")
        if c not in CLS or not isinstance(b, (list, tuple)) or len(b) != 4 or d.get("weak") or d.get("second_look") == "rejected":
            continue
        if any(d.get(k) for k in NOT_AN_OBJECT) or d.get("lookalike") is not None:
            continue
        g = d.get("group") or ("person" if c == "person" else None)
        if float(d.get("score", 0)) < DS["label_min"].get(g, DS["label_min"]["other"]):
            continue
        x0, y0, x1, y1 = (min(1.0, max(0.0, float(v))) for v in b)
        if x1 <= x0 or y1 <= y0:
            continue
        out.append((CLS[c], (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0))
    return out


def fmt_labels(lines):
    return "".join("%d %.6f %.6f %.6f %.6f\n" % (c, cx, cy, w, h) for c, cx, cy, w, h in lines)


def parse_labels(text):
    """YOLO label text (or a list of [class index or name, cx, cy, w, h]) -> validated lines; DatasetError when anything is off."""
    rows = []
    items = text if isinstance(text, list) else [l.split() for l in str(text).splitlines() if l.strip()]
    if len(items) > DS["max_boxes"]:
        raise DatasetError("too many boxes")
    for it in items:
        if not isinstance(it, (list, tuple)) or len(it) != 5:
            raise DatasetError("a label is class cx cy w h")
        c = it[0]
        if isinstance(c, str) and c in CLS:
            c = CLS[c]
        try:
            c = int(c)
            cx, cy, w, h = (float(v) for v in it[1:])
        except (TypeError, ValueError):
            raise DatasetError("a label is class cx cy w h")
        if isinstance(it[0], bool) or not 0 <= c < len(LABELS17):
            raise DatasetError(f"class must be 0..{len(LABELS17) - 1}")
        if not all(0.0 <= v <= 1.0 for v in (cx, cy, w, h)) or w <= 0 or h <= 0:
            raise DatasetError("label coordinates must be in 0..1")
        rows.append((c, cx, cy, w, h))
    return rows


def is_jpeg(data):
    return isinstance(data, (bytes, bytearray)) and len(data) > 4 and data[:2] == b"\xff\xd8"


def mono_share(jpeg):
    """Share of the pixels of a 1/8-size decode whose channels agree to within ir_pixel_diff levels (max(|R-G|, |G-B|)), or None when it
    does not decode. An infrared frame is grey by construction: R = G = B up to JPEG rounding, so nearly every pixel agrees. Grey winter
    daylight has a low mean colour too, but a small, consistent tint on most pixels (sky, grass, walls), which this measure sees and a mean
    saturation does not (0.3.69 called 6 of 12 midday frames night)."""
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_REDUCED_COLOR_8)
    if img is None:
        return None
    f = img.astype(np.int16)
    d = np.maximum(np.abs(f[..., 2] - f[..., 1]), np.abs(f[..., 1] - f[..., 0]))
    return float((d <= DS["ir_pixel_diff"]).mean())


def sun_is_down(t_ms, location):
    """True when the sun is below civil twilight (night_sun_deg) at t_ms seen from location (lat, lon); None without a location."""
    if not location:
        return None
    return sun.elevation(t_ms, location[0], location[1]) < DS["night_sun_deg"]


def light_of(jpeg, t_ms=None, location=None):
    """day | night, or None when the image does not decode. Night when it is dark (the sun below civil twilight at the frame's time, only
    with a location) OR the frame is strictly monochrome (infrared: at least ir_share of the pixels grey to within ir_pixel_diff)."""
    share = mono_share(jpeg)
    if share is None:
        return None
    if t_ms is not None and sun_is_down(t_ms, location):
        return "night"
    return "night" if share >= DS["ir_share"] else "day"


class Dataset:
    def __init__(self, root, max_bytes, enabled=False, clock=None, start=True, location=None):
        self.root, self.max_bytes = root, int(max_bytes)
        self.location = (float(location[0]), float(location[1])) if location else None     # (lat, lon) for day / night, or None
        self.clock = clock or (lambda: time.time() * 1000.0)
        self.enabled = bool(enabled)
        self.reason = None if enabled else "disabled"
        self.lock = threading.RLock()                 # the store: rows, files, manifest
        self._cap = threading.Lock()                  # the frame path's bookkeeping only (never held around disk work)
        self.rows, self.gone = {}, set()              # id -> row; ids deleted by a human (never added back)
        self.bytes = 0
        self.daily = {}                               # (camera, day, bucket) -> frames captured
        self.visits, self.last_neg, self.last_empty = {}, {}, {}
        self.counters = {"captured": 0, "dropped": 0, "skipped_full": 0, "duplicates": 0, "evicted": 0}
        self._q = queue.Queue(maxsize=DS["queue_max"])
        self._mf, self._worker = None, None
        if not self.enabled:
            return
        try:
            for d in ("images", "labels", "tmp"):
                os.makedirs(os.path.join(root, d), exist_ok=True)
            self._load()
            self._write_yaml()
            for n in os.listdir(os.path.join(root, "tmp")):              # leftovers of an interrupted upload
                try:
                    os.remove(os.path.join(root, "tmp", n))
                except OSError:
                    pass
        except OSError as e:
            log.error("dataset disabled, cannot use %s: %s", root, e)
            self.enabled, self.reason = False, "storage unavailable"
            return
        if start:
            self._worker = threading.Thread(target=self._run, name="dataset", daemon=True)
            self._worker.start()
            self._post(self._evict_locked, 0)
            self._post(self._retag_light)

    # ---------------- persistence ----------------
    def _path(self, *p):
        return os.path.join(self.root, *p)

    def _write_yaml(self):
        y = "# Coral verifier dataset (YOLO). Train on images/ with the split in manifest.jsonl.\npath: .\ntrain: images\nval: images\nnames:\n" + \
            "".join(f"  {i}: {n}\n" for i, n in enumerate(LABELS17))
        p = self._path("data.yaml")
        try:
            with open(p) as f:
                if f.read() == y:
                    return
        except OSError:
            pass
        with open(p + ".tmp", "w") as f:
            f.write(y)
        os.replace(p + ".tmp", p)

    def _load(self):
        p, lines, dead = self._path("manifest.jsonl"), 0, 0
        try:
            f = open(p, "rb")
        except FileNotFoundError:
            f = None
        if f is not None:
            with f:
                for raw in f:
                    lines += 1
                    try:
                        ev = json.loads(raw)
                        op, rid = ev.pop("op"), ev["id"]
                    except (ValueError, KeyError, TypeError, AttributeError):
                        dead += 1                                             # a torn or damaged line costs only itself
                        continue
                    if op == "add":
                        self.rows[rid] = ev
                        self.gone.discard(rid)
                    elif op == "update" and rid in self.rows:
                        self.rows[rid].update(ev)
                    elif op in ("delete", "evict"):
                        self.rows.pop(rid, None)
                        if op == "delete":
                            self.gone.add(rid)
        self.bytes = sum(int(r.get("bytes") or 0) for r in self.rows.values())
        for r in self.rows.values():
            if r.get("source") == "verifier":
                b = self._bucket(r["kind"], r.get("light"))
                k = (r["camera"], day_of(r.get("added_ms") or 0), b)
                self.daily[k] = self.daily.get(k, 0) + 1
        if lines - len(self.rows) - len(self.gone) > max(DS["compact_dead"], len(self.rows)):
            self._compact()
        self._mf = open(p, "ab")

    def _compact(self):
        p = self._path("manifest.jsonl")
        with open(p + ".tmp", "wb") as f:
            for r in self.rows.values():
                f.write(json.dumps({"op": "add", **r}, separators=(",", ":")).encode() + b"\n")
            for rid in self.gone:
                f.write(json.dumps({"op": "delete", "id": rid}, separators=(",", ":")).encode() + b"\n")
        os.replace(p + ".tmp", p)
        log.info("dataset manifest compacted: %d frames", len(self.rows))

    def _append(self, ev):
        self._mf.write(json.dumps(ev, separators=(",", ":")).encode() + b"\n")
        self._mf.flush()

    @staticmethod
    def _atomic(path, data):
        with open(path + ".tmp", "wb") as f:
            f.write(data)
        os.replace(path + ".tmp", path)

    # ---------------- worker ----------------
    def _run(self):
        while True:
            try:
                item = self._q.get(timeout=DS["visit_idle_s"] / 2)
            except queue.Empty:
                item = False
            if item is None:
                return
            try:
                if item:
                    item[0](*item[1])
                self._expire_visits()
            except Exception:
                log.exception("dataset work failed")
            finally:
                if item is not False:
                    self._q.task_done()

    def _post(self, fn, *args):
        try:
            self._q.put_nowait((fn, args))
            return True
        except queue.Full:
            self.counters["dropped"] += 1
            return False

    def drain(self):
        """Waits until the queued work is done (tests)."""
        self._expire_visits()
        self._q.join()

    def stop(self):
        if self._worker is not None:
            self._q.put(None)
            self._worker.join(timeout=5)
            self._worker = None
        with self.lock:
            if self._mf is not None:
                self._mf.close()
                self._mf = None

    # ---------------- store ----------------
    def _evict_locked(self, need):
        with self.lock:
            return self._evict(need)

    def _evict(self, need):
        """Makes room for `need` more bytes: empty frames first, then negatives, then person frames, oldest first; never a human label.
        Returns False when that is not possible."""
        if self.bytes + need <= self.max_bytes:
            return True
        low = self.max_bytes * (1.0 - DS["evict_headroom"])                 # down to a low-water mark: one sort per batch, not per frame
        cands = sorted((r for r in self.rows.values() if r.get("label_source") != "human"),
                       key=lambda r: (EVICT_ORDER.get(r.get("kind"), 0), r.get("ts") or 0))
        for r in cands:
            if self.bytes + need <= low:
                break
            self._remove(r["id"], "evict")
            self.counters["evicted"] += 1
        return self.bytes + need <= self.max_bytes

    def _remove(self, rid, op):
        r = self.rows.pop(rid, None)
        if r is None:
            return False
        for p in (self._path("images", rid + ".jpg"), self._path("labels", rid + ".txt")):
            try:
                os.remove(p)
            except FileNotFoundError:
                pass
        self.bytes -= int(r.get("bytes") or 0)
        ev = {"op": op, "id": rid, "sha256": r.get("sha256"), "t_ms": int(self.clock())}
        if op == "delete":
            self.gone.add(rid)
            ev["by"] = "human"
        self._append(ev)
        return True

    def add(self, jpeg, meta, lines):
        """Stores one frame. meta: camera, ts, source, kind, label_source, optional split, notes, light, dropped. Returns (status, id):
        status added | duplicate | updated (a human label replaced a non-human one) | deleted (a human deleted it before) | full."""
        sha = hashlib.sha256(jpeg).hexdigest()
        rid = sha[:20]
        txt = fmt_labels(lines).encode()
        with self.lock:
            if rid in self.gone:
                return "deleted", rid
            old = self.rows.get(rid)
            if old is not None:
                if meta.get("label_source") == "human" and old.get("label_source") != "human":
                    return self._relabel(rid, lines, {k: meta[k] for k in ("kind", "split", "notes") if meta.get(k) is not None}), rid
                self.counters["duplicates"] += 1
                return "duplicate", rid
            size = len(jpeg) + len(txt)
            if not self._evict(size):
                self.counters["skipped_full"] += 1
                return "full", rid
            now = int(self.clock())
            row = {"id": rid, "sha256": sha, "camera": meta.get("camera") or "unknown", "ts": int(meta.get("ts") or now),
                   "source": meta["source"], "kind": meta["kind"], "label_source": meta["label_source"],
                   "split": meta.get("split") or split_of(sha), "notes": meta.get("notes") or "", "boxes": len(lines),
                   "bytes": size, "added_ms": now, "updated_ms": now}
            for k in ("light", "dropped"):
                if meta.get(k):
                    row[k] = meta[k]
            self._atomic(self._path("images", rid + ".jpg"), jpeg)
            self._atomic(self._path("labels", rid + ".txt"), txt)
            self.rows[rid] = row
            self.bytes += size
            self._append({"op": "add", **row})
            return "added", rid

    def _relabel(self, rid, lines, fields):
        r = self.rows[rid]
        upd = {"label_source": "human", "updated_ms": int(self.clock()), **fields}
        if lines is not None:
            txt = fmt_labels(lines).encode()
            self._atomic(self._path("labels", rid + ".txt"), txt)
            size = int(r.get("bytes") or 0) - self._label_size(r) + len(txt)
            self.bytes += size - int(r.get("bytes") or 0)
            upd.update(boxes=len(lines), bytes=size)
        r.update(upd)
        self._append({"op": "update", "id": rid, **upd})
        return "updated"

    def _label_size(self, r):
        try:
            return os.path.getsize(self._path("labels", r["id"] + ".txt"))
        except OSError:
            return 0

    def relabel(self, rid, body):
        """POST /v1/dataset/{id}: {labels?: YOLO text or [[class, cx, cy, w, h], ...], kind?, split?, notes?}. Always makes the frame human.
        -> (status, json)."""
        if not isinstance(body, dict):
            return 400, {"error": "JSON object expected"}
        try:
            lines = None if body.get("labels") is None else parse_labels(body["labels"])
            fields = {}
            if body.get("kind") is not None:
                if body["kind"] not in KINDS:
                    raise DatasetError("kind must be " + "|".join(KINDS))
                fields["kind"] = body["kind"]
            if body.get("split") is not None:
                if body["split"] not in SPLITS:
                    raise DatasetError("split must be " + "|".join(SPLITS))
                fields["split"] = body["split"]
            if body.get("notes") is not None:
                if not isinstance(body["notes"], str) or len(body["notes"]) > 500:
                    raise DatasetError("notes must be a string of at most 500 characters")
                fields["notes"] = body["notes"]
        except DatasetError as e:
            return 400, {"error": str(e)}
        with self.lock:
            if rid not in self.rows:
                return 404, {"error": "unknown frame"}
            self._relabel(rid, lines, fields)
            return 200, self.get(rid)

    def delete(self, rid):
        with self.lock:
            if not self._remove(rid, "delete"):
                return 404, {"error": "unknown frame"}
            return 200, {"id": rid, "deleted": True}

    def get(self, rid):
        with self.lock:
            r = self.rows.get(rid)
            if r is None:
                return None
            r = dict(r)
        try:
            with open(self._path("labels", rid + ".txt")) as f:
                r["labels"] = [[int(p[0])] + [float(v) for v in p[1:]] for p in (l.split() for l in f) if len(p) == 5]
        except (OSError, ValueError):
            r["labels"] = None
        return r

    def image(self, rid):
        with self.lock:
            if rid not in self.rows:
                return None
            try:
                with open(self._path("images", rid + ".jpg"), "rb") as f:
                    return f.read()
            except OSError:
                return None

    # ---------------- queries ----------------
    @staticmethod
    def check_filters(f):
        if f.get("kind") not in (None, *KINDS):
            raise DatasetError("kind must be " + "|".join(KINDS))
        if f.get("split") not in (None, *SPLITS):
            raise DatasetError("split must be " + "|".join(SPLITS))
        if f.get("label_source") not in (None, *LABEL_SOURCES):
            raise DatasetError("label_source must be " + "|".join(LABEL_SOURCES))
        if f.get("source") not in (None, *SOURCES):
            raise DatasetError("source must be " + "|".join(SOURCES))

    def select(self, since=None, kind=None, split=None, camera=None, label_source=None, source=None):
        """Rows matching the filters, oldest first. `since` (epoch ms) is on updated_ms: an export since the last one also brings relabels."""
        with self.lock:
            rows = [dict(r) for r in self.rows.values()]
        rows = [r for r in rows if (since is None or r.get("updated_ms", 0) >= since) and (not kind or r["kind"] == kind)
                and (not split or r["split"] == split) and (not camera or r["camera"] == camera)
                and (not label_source or r["label_source"] == label_source) and (not source or r["source"] == source)]
        rows.sort(key=lambda r: (r.get("ts") or 0, r["id"]))
        return rows

    def stats(self):
        with self.lock:
            rows = list(self.rows.values())
            out = {"enabled": self.enabled, "frames": len(rows), "bytes": self.bytes, "max_bytes": self.max_bytes,
                   "over_cap": self.bytes > self.max_bytes, "queue": self._q.qsize(), **self.counters,
                   "day_night": "sun+infrared" if self.location else "infrared"}
        if not self.enabled:
            out["reason"] = self.reason
            return out
        for key in ("kind", "label_source", "split", "source", "camera"):
            agg = {}
            for r in rows:
                agg[r.get(key)] = agg.get(r.get(key), 0) + 1
            out["by_" + key] = agg
        out["by_light"] = {}                                                       # 0.4.0: empty frames only carry a light tag
        for r in rows:
            if r.get("light"):
                out["by_light"][r["light"]] = out["by_light"].get(r["light"], 0) + 1
        today = day_of(self.clock())
        with self._cap:
            out["today"] = {f"{c}/{b}": n for (c, d, b), n in self.daily.items() if d == today}
        return out

    def export(self, rows, fileobj):
        """Streams an uncompressed tar to fileobj: data.yaml, images/<id>.jpg + labels/<id>.txt per row, then manifest.jsonl with the rows
        actually written (a frame evicted meanwhile is left out). Returns the number of frames written."""
        n, done = 0, []
        with tarfile.open(fileobj=fileobj, mode="w|", format=tarfile.PAX_FORMAT) as tar:
            def put(name, data, mtime):
                ti = tarfile.TarInfo(name)
                ti.size, ti.mtime, ti.mode = len(data), int(mtime), 0o644
                tar.addfile(ti, io.BytesIO(data))
            try:
                with open(self._path("data.yaml"), "rb") as f:
                    put("data.yaml", f.read(), time.time())
            except OSError:
                pass
            for r in rows:
                try:
                    with open(self._path("images", r["id"] + ".jpg"), "rb") as f:
                        img = f.read()
                    with open(self._path("labels", r["id"] + ".txt"), "rb") as f:
                        lab = f.read()
                except OSError:
                    continue
                mt = (r.get("ts") or 0) / 1000.0
                put(f"images/{r['id']}.jpg", img, mt)
                put(f"labels/{r['id']}.txt", lab, mt)
                done.append(r)
                n += 1
            put("manifest.jsonl", b"".join(json.dumps(r, separators=(",", ":")).encode() + b"\n" for r in done), time.time())
        return n

    def upload(self, path):
        """Imports a tar (plain or gzip) laid out as an export: images/<name>.jpg, labels/<name>.txt, optional manifest.jsonl with one row per
        image (`id` or `file` = <name>, or `sha256`). Idempotent by sha256. Returns the report."""
        rep = {"added": 0, "duplicates": 0, "updated": 0, "deleted": 0, "rejected": 0, "full": 0, "errors": []}

        def err(name, msg):
            rep["rejected"] += 1
            if len(rep["errors"]) < 50:
                rep["errors"].append({"file": name[:100], "error": msg})
        try:
            tar = tarfile.open(path, "r:*")
        except (tarfile.TarError, OSError, EOFError):
            raise DatasetError("body is not a tar archive")
        with tar:
            images, labels, rows, count = {}, {}, {}, 0
            for m in tar:
                count += 1
                if count > DS["upload_max_members"]:
                    raise DatasetError("too many files in the archive")
                if not m.isfile():
                    continue
                name = m.name.lstrip("./")
                base = os.path.basename(name)
                stem, ext = os.path.splitext(base)
                if base == "manifest.jsonl":
                    if m.size > DS["manifest_max_bytes"]:
                        raise DatasetError("manifest.jsonl too large")
                    for raw in tar.extractfile(m).read().splitlines():
                        try:
                            row = json.loads(raw)
                        except ValueError:
                            continue
                        if isinstance(row, dict):
                            for k in ("id", "file", "sha256"):
                                if isinstance(row.get(k), str):
                                    rows[os.path.splitext(os.path.basename(row[k]))[0]] = row
                elif ext.lower() in (".jpg", ".jpeg"):
                    if m.size > DS["item_max_bytes"]:
                        err(name, "image too large")
                        continue
                    images[stem] = (name, m)
                elif ext == ".txt" and m.size <= 256 * 1024:
                    labels[stem] = tar.extractfile(m).read().decode("utf-8", "replace")
            # tar is a stream: images are read again by member (random access on the file)
            for stem, (name, m) in images.items():
                data = tar.extractfile(m).read()
                if not is_jpeg(data):
                    err(name, "not a JPEG")
                    continue
                sha = hashlib.sha256(data).hexdigest()
                row = rows.get(stem) or rows.get(sha) or rows.get(sha[:20]) or {}
                try:
                    src = labels.get(stem) if stem in labels else row.get("labels")
                    lines = parse_labels(src) if src is not None else []
                    meta = self._upload_meta(row, lines)
                except DatasetError as e:
                    err(name, str(e))
                    continue
                st, _ = self.add(data, meta, lines)
                rep[{"added": "added", "duplicate": "duplicates", "updated": "updated", "deleted": "deleted", "full": "full"}[st]] += 1
        return rep

    @staticmethod
    def _upload_meta(row, lines):
        g = lambda k, d=None: row.get(k) if row.get(k) is not None else d
        cam = g("camera", "upload")
        if not isinstance(cam, str) or not CAM_RE.match(cam):
            raise DatasetError("bad camera name")
        kind = g("kind", "person" if any(c == 0 for c, *_ in lines) else ("empty" if not lines else "negative"))
        meta = {"camera": cam, "source": g("source", "upload"), "kind": kind, "label_source": g("label_source", "model"),
                "split": g("split"), "notes": g("notes", "")}
        ts = g("ts")
        if ts is not None and (isinstance(ts, bool) or not isinstance(ts, (int, float)) or not 0 <= ts < 1e14):
            raise DatasetError("ts must be epoch ms")
        meta["ts"] = ts
        for k, allowed in (("source", SOURCES), ("kind", KINDS), ("label_source", LABEL_SOURCES)):
            if meta[k] not in allowed:
                raise DatasetError(f"{k} must be " + "|".join(allowed))
        if meta["split"] is not None and meta["split"] not in SPLITS:
            raise DatasetError("split must be " + "|".join(SPLITS))
        if not isinstance(meta["notes"], str) or len(meta["notes"]) > 500:
            raise DatasetError("notes must be a string of at most 500 characters")
        return meta

    # ---------------- auto-capture (frame path: memory only, no disk, no Coral) ----------------
    @staticmethod
    def _bucket(kind, light=None):
        return "empty_" + (light or "day") if kind == "empty" else ("negative" if kind in ("negative", "scene_object") else kind)

    def _room(self, cam, bucket, n=1):
        """How many frames of this bucket the camera may still capture today (bookkeeping under self._cap)."""
        cap = DS["empty_per_day"][bucket[6:]] if bucket.startswith("empty_") else DS[bucket + "_per_day"]
        return max(0, min(n, cap - self.daily.get((cam, day_of(self.clock()), bucket), 0)))

    def _take(self, cam, bucket, n=1):
        k = (cam, day_of(self.clock()), bucket)
        self.daily[k] = self.daily.get(k, 0) + n

    @staticmethod
    def _person_score(dets):
        return max((float(d.get("score", 0)) for d in dets if d.get("cls") == "person" and d.get("second_look") != "rejected"
                    and not any(d.get(k) for k in NOT_AN_OBJECT) and d.get("lookalike") is None), default=0.0)

    def offer(self, cam, t_ms, jpeg, dets, person):
        """Called by the frame path for every answered frame. Cheap: a few comparisons under a small lock; the writes go to the worker."""
        if not self.enabled:
            return
        try:
            with self._cap:
                self._offer(cam, int(t_ms), jpeg, dets, bool((person or {}).get("present")))
        except Exception:
            log.exception("dataset capture failed")

    def _offer(self, cam, t, jpeg, dets, present):
        now = self.clock()
        v = self.visits.get(cam)
        if present:
            if v is None:
                v = self.visits[cam] = {"best": None, "extras": [], "wall": now}
            v["wall"] = now
            s = self._person_score(dets)
            if s >= DS["person_min_score"]:
                f = (s, t, jpeg, dets)
                if v["best"] is None or s > v["best"][0]:
                    v["best"] = f
                ex = v["extras"]
                if len(ex) <= DS["person_extra"] and (not ex or t - ex[-1][1] >= DS["person_extra_gap_s"] * 1000):
                    ex.append(f)
            return
        if v is not None:
            self._end_visit(cam)
        dropped = [d for d in dets or () if d.get("cls") in CLS and (d.get("group") in ("person", "animal") or d.get("cls") == "person")
                   and any(d.get(k) for k in DROP_MARKS) and float(d.get("score", 0)) >= DS["negative_min_score"]]
        if dropped:
            why = sorted({k for d in dropped for k in DROP_MARKS if d.get(k)})
            key = (cam, ",".join(why))
            if t - self.last_neg.get(key, -1e18) >= DS["negative_gap_s"] * 1000 and self._room(cam, "negative"):
                self.last_neg[key] = t
                kind = "scene_object" if "scene" in why else "negative"
                drop = [{"cls": d["cls"], "score": round(float(d.get("score", 0)), 3), "box": [round(float(x), 4) for x in d["box"]],
                         "why": next(k for k in DROP_MARKS if d.get(k))} for d in dropped]
                notes = "left out: " + ", ".join(f"{x['cls']} {x['score']} {x['why']}" for x in drop)
                if self._post(self._capture, jpeg, {"camera": cam, "ts": t, "source": "verifier", "kind": kind, "label_source": "model",
                                                    "notes": notes[:500], "dropped": drop}, yolo_lines(dets)):
                    self._take(cam, "negative")
            return
        if all(float(d.get("score", 0)) < DS["empty_max_score"] for d in dets or ()):
            if t - self.last_empty.get(cam, -1e18) >= DS["empty_gap_s"] * 1000 and (self._room(cam, "empty_day") or self._room(cam, "empty_night")):
                self.last_empty[cam] = t
                self._post(self._capture_empty, cam, t, jpeg)

    def _end_visit(self, cam):
        v = self.visits.pop(cam, None)
        if v is None or v["best"] is None:
            return
        best = v["best"]
        picks = [best] + [f for f in v["extras"] if abs(f[1] - best[1]) >= DS["person_extra_gap_s"] * 1000][:DS["person_extra"]]
        picks = picks[:self._room(cam, "person", len(picks))]
        for i, (s, t, jpeg, dets) in enumerate(picks):
            if self._post(self._capture, jpeg, {"camera": cam, "ts": t, "source": "verifier", "kind": "person", "label_source": "verifier",
                                                "notes": ("best" if i == 0 else "extra") + " frame of a confirmed visit, person %.2f" % s}, yolo_lines(dets)):
                self._take(cam, "person")

    def _expire_visits(self):
        """A camera that stopped sending frames ends its visit after visit_idle_s (worker)."""
        now = self.clock()
        with self._cap:
            for cam in [c for c, v in self.visits.items() if now - v["wall"] >= DS["visit_idle_s"] * 1000]:
                self._end_visit(cam)

    def _capture(self, jpeg, meta, lines):
        st, _ = self.add(jpeg, meta, lines)
        if st == "added":
            self.counters["captured"] += 1

    def _retag_light(self):
        """Worker, at start: re-sorts the stored empty frames into day / night with the current rule (light_of with this location) whenever
        the rule or the location changed since the last pass (marker file light.json). Fixes the tags of older versions and of a location
        set later; a changed tag is one manifest update line and moves the frame between the day and night counts of its day."""
        mark = {"rule": LIGHT_RULE, "location": list(self.location) if self.location else None}
        p = self._path("light.json")
        try:
            with open(p) as f:
                if json.load(f) == mark:
                    return
        except (OSError, ValueError):
            pass
        changed = 0
        with self.lock:
            rows = [r for r in self.rows.values() if r.get("kind") == "empty" and r.get("light")]
        for r in rows:
            try:
                with open(self._path("images", r["id"] + ".jpg"), "rb") as f:
                    light = light_of(f.read(), r.get("ts"), self.location)
            except OSError:
                continue
            if light is None or light == r.get("light"):
                continue
            with self.lock:
                if self.rows.get(r["id"]) is not r:
                    continue
                old = r["light"]
                upd = {"light": light, "updated_ms": int(self.clock())}
                r.update(upd)
                self._append({"op": "update", "id": r["id"], **upd})
            if r.get("source") == "verifier":
                day = day_of(r.get("added_ms") or 0)
                with self._cap:
                    ko, kn = (r["camera"], day, "empty_" + old), (r["camera"], day, "empty_" + light)
                    self.daily[ko] = max(0, self.daily.get(ko, 0) - 1)
                    self.daily[kn] = self.daily.get(kn, 0) + 1
            changed += 1
        self._atomic(p, json.dumps(mark).encode())
        log.info("dataset day/night tags checked: %d empty frames, %d changed", len(rows), changed)

    def _capture_empty(self, cam, t, jpeg):
        light = light_of(jpeg, t, self.location)
        if light is None:
            return
        with self._cap:
            if not self._room(cam, "empty_" + light):
                return
            self._take(cam, "empty_" + light)
        self._capture(jpeg, {"camera": cam, "ts": t, "source": "verifier", "kind": "empty", "label_source": "model", "light": light,
                             "notes": f"empty {light} sample"}, [])
