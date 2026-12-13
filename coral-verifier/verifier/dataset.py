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
the best frame of each confirmed-person visit plus more spread over the visit (person_per_day in total), frames whose person/animal box the
verifier left out as a scene object, a look-alike or a frozen object (negatives for those boxes, negative_per_day, spread over a run), a few
frames with nothing in them, split day / night (0.3.70: night = the sun more than 6 degrees below the horizon at the frame's time, when the
location is set, or a strictly monochrome frame, the infrared look; see light_of), and (0.5.0) candidates of a confirmed animal or moving
vehicle whose box has not moved for minutes (kind scene_object, reason static: the bag on the balcony scored as a cat all night). Labels of
captured frames are the verifier's own boxes (label_source verifier for confirmed-person frames, model otherwise); a relabel through the API
makes a frame `human` (and `edited`), and human frames are never evicted.

Validate answers (0.5.0, answer()): the journal's frames of an answered episode (best, first, last, snapshots) are stored with what the
answer says is there: no box for a class the answer says is absent, the model's boxes for the classes it says are present (label_source
human when every one of them has a box in the frame; otherwise kind needs_boxes, label_source model, to be drawn in the Dataset tab). The
rows carry `episode`; a changed answer updates them in place (the same image is the same row), a withdrawn one (label null) removes what it
added and restores a frame that was there before it. A frame a person edited in the Dataset tab is never touched by an answer again.

Size cap: max_bytes (dataset_max_gb). Above it the store evicts, empty frames first, then negatives, then person frames, oldest first in each,
never a human-labelled one. When only human frames are left, new frames are refused (counted) instead."""
import hashlib, io, json, logging, os, queue, re, tarfile, threading, time
import math
from collections import OrderedDict
import cv2
import numpy as np
from defaults import DATASET as DS, MOVE_DIAG_FRAC
from geom import iou, moved
from yolo_edgetpu import LABELS17
import sun

log = logging.getLogger("dataset")
ID_RE = re.compile(r"^[0-9a-f]{20}$")
CAM_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,64}$")
SOURCES = ("verifier", "journal", "nvr", "upload")
KINDS = ("person", "negative", "scene_object", "empty", "object", "needs_boxes")       # 0.5.0: object = animal / vehicle frames, needs_boxes = to draw
LABEL_SOURCES = ("model", "verifier", "human")
SPLITS = ("train", "val", "test")
EVICT_ORDER = {"empty": 0, "negative": 1, "scene_object": 1, "person": 2, "object": 2, "needs_boxes": 2}
REASONS = ("visit", "left_out", "empty", "static", "answer")                 # 0.5.0: why the store has a frame (row `reason`)
GROUPS = ("person", "vehicle", "animal")
VEHICLE_CLS = ("bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat")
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


def group_of(d):
    c = d.get("cls")
    return d.get("group") or ("person" if c == "person" else "vehicle" if c in VEHICLE_CLS else "animal")


def reason_of(r):
    """Why a row is in the store: its `reason` (0.5.0), else what an older captured row implies, else its source (upload, nvr)."""
    if r.get("reason"):
        return r["reason"]
    if r.get("source") == "verifier":
        return {"person": "visit", "empty": "empty"}.get(r.get("kind"), "left_out")
    return r.get("source") or "unknown"


def answer_plan(m):
    """What a Validate answer says the frames of episode m show, or None when there is no human answer (label null, or automatic).
    -> {label, truth, present: groups that are there, absent: groups that are not, unsure: the answer names something without saying
    what (an older plain label)}. A truth (the Validate answer) decides every group: the ones it names are there, the others are not. A plain
    label decides the episode's groups only: correct = there (a correct veto: no person or animal), false_alarm = not there, missed /
    wrong_class = something was there, class unknown."""
    label = m.get("label")
    if label is None or m.get("auto"):
        return None
    out = {"label": label, "truth": m.get("truth"), "unsure": False}
    truth = m.get("truth")
    if isinstance(truth, str) and truth:
        out["present"] = set() if truth == "empty" else set(truth.split("+")) & set(GROUPS)
        out["absent"] = set(GROUPS) - out["present"]
        return out
    groups = {g for g in (m.get("groups") or ()) if g in GROUPS}
    vetoed = m.get("outcome") == "vetoed" and m.get("kind") != "unflagged"
    if label == "correct":
        out["present"], out["absent"] = (set(), {"person", "animal"}) if vetoed else (groups, set())
    elif label == "false_alarm":
        out["present"], out["absent"] = set(), groups
    elif label == "missed":
        out["present"] = {g for g in (m.get("detect") or ()) if g in GROUPS} if vetoed else groups
        out["absent"], out["unsure"] = set(), not out["present"]
    else:                                                                       # wrong_class: the episode's groups were not it
        out["present"], out["absent"], out["unsure"] = set(), groups, True
    return out


def answer_frame(plan, dets):
    """One episode frame under an answer -> (kind, label_source, lines, dropped, missing groups). Boxes of absent groups are dropped (kept in
    `dropped` when they scored as a detection), the rest are the verifier's label boxes (yolo_lines). Human when every present group has a
    box and nothing unknown is left; otherwise needs_boxes / model."""
    dets = [d for d in dets or () if isinstance(d, dict)]
    absent = plan["absent"]
    keep = [d for d in dets if group_of(d) not in absent]
    lines = yolo_lines(keep)
    have = {("person" if c == 0 else "vehicle" if LABELS17[c] in VEHICLE_CLS else "animal") for c, *_ in lines}
    missing = sorted(plan["present"] - have)
    unknown = any(g not in plan["present"] for g in have)                      # a box the answer said nothing about (plain labels only)
    dropped = [{"cls": d["cls"], "score": round(float(d.get("score", 0)), 3), "box": [round(float(x), 4) for x in d["box"]], "why": "answer"}
               for d in dets if group_of(d) in absent and d.get("cls") in CLS and isinstance(d.get("box"), (list, tuple)) and len(d["box"]) == 4
               and float(d.get("score", 0)) >= DS["empty_max_score"]][:20]
    if missing or plan["unsure"]:
        return "needs_boxes", "model", lines, dropped, missing or ["?"]
    if "person" in plan["present"]:
        kind = "person"
    elif plan["present"]:
        kind = "object"
    else:
        kind = "negative" if dropped or any(float(d.get("score", 0)) >= DS["empty_max_score"] for d in dets) else "empty"
    return kind, "model" if unknown else "human", lines, dropped, []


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
        self.visits, self.neg_runs, self.last_empty, self.last_light, self.statics = {}, {}, {}, {}, {}
        self.counters = {"captured": 0, "dropped": 0, "skipped_full": 0, "duplicates": 0, "evicted": 0, "answers": 0, "withdrawn": 0}
        self.captured_by = {}                         # reason -> frames added since start (0.5.0)
        self.answers = OrderedDict()                  # episode id -> journal meta, waiting for the worker (0.5.0)
        self.answered = {}                            # episode id -> t_ms of the answer last applied (answers.json): a backfill skips them
        self.episode_frames = None                    # callable(episode id) -> [{name, role, t_ms, jpeg, dets}] or None (the server's journal)
        self._q = queue.Queue(maxsize=DS["queue_max"])
        self._mf, self._worker = None, None
        if not self.enabled:
            return
        try:
            for d in ("images", "labels", "tmp"):
                os.makedirs(os.path.join(root, d), exist_ok=True)
            self._load()
            self._load_answered()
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
                b = self._bucket(r["kind"], r.get("light"), r.get("reason"))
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

    def _load_answered(self):
        try:
            with open(self._path("answers.json")) as f:
                d = json.load(f)
            self.answered = {k: v for k, v in d.items() if isinstance(k, str)} if isinstance(d, dict) else {}
        except (OSError, ValueError):
            self.answered = {}

    def _save_answered(self):
        if len(self.answered) > 4 * DS["answers_max"]:                       # the newest answers only: the journal keeps two weeks anyway
            keep = sorted(self.answered.items(), key=lambda kv: kv[1] or 0)[-2 * DS["answers_max"]:]
            self.answered = dict(keep)
        self._atomic(self._path("answers.json"), json.dumps(self.answered, separators=(",", ":")).encode())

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
                self._process_answers()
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
        if self.answers:
            self._q.put((lambda: None, ()))                                  # wakes the worker, which applies the answers after it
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

    def _remove(self, rid, op, why=None):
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
        if why:
            ev["why"] = why
        self._append(ev)
        return True

    def add(self, jpeg, meta, lines):
        """Stores one frame. meta: camera, ts, source, kind, label_source, optional split, notes, light, dropped, reason, episode. Returns (status, id):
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
            for k in ("light", "dropped", "reason", "episode"):
                if meta.get(k):
                    row[k] = meta[k]
            self._atomic(self._path("images", rid + ".jpg"), jpeg)
            self._atomic(self._path("labels", rid + ".txt"), txt)
            self.rows[rid] = row
            self.bytes += size
            self._append({"op": "add", **row})
            return "added", rid

    def _relabel(self, rid, lines, fields):
        """A person's label (the Dataset tab, the API, a human upload row): human, and `edited` so that no Validate answer changes it again."""
        return self._set(rid, lines, {"label_source": "human", "edited": True, **fields})

    def _set(self, rid, lines, fields):
        """Updates one row (lines None = labels unchanged): one manifest update line."""
        r = self.rows[rid]
        upd = {"updated_ms": int(self.clock()), **fields}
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
                   "captured_by": dict(self.captured_by), "answers_waiting": len(self.answers),
                   "day_night": "sun+infrared" if self.location else "infrared"}
        if not self.enabled:
            out["reason"] = self.reason
            return out
        for key in ("kind", "label_source", "split", "source", "camera"):
            agg = {}
            for r in rows:
                agg[r.get(key)] = agg.get(r.get(key), 0) + 1
            out["by_" + key] = agg
        out["by_reason"] = {}                                                      # 0.5.0: why each frame is there (reason_of)
        for r in rows:
            k = reason_of(r)
            out["by_reason"][k] = out["by_reason"].get(k, 0) + 1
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
    def _bucket(kind, light=None, reason=None):
        if reason == "static":
            return "static"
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

    def offer(self, cam, t_ms, jpeg, dets, person, animal=None, vehicle=None):
        """Called by the frame path for every answered frame. Cheap: a few comparisons under a small lock; the writes go to the worker.
        person / animal / vehicle: the session snapshot's parts (animal and vehicle for the static candidates, 0.5.0)."""
        if not self.enabled:
            return
        try:
            with self._cap:
                self._static(cam, int(t_ms), jpeg, dets, animal, vehicle)
                self._offer(cam, int(t_ms), jpeg, dets, bool((person or {}).get("present")))
        except Exception:
            log.exception("dataset capture failed")

    def _offer(self, cam, t, jpeg, dets, present):
        now = self.clock()
        v = self.visits.get(cam)
        if present:
            if v is None:
                v = self.visits[cam] = {"best": None, "cands": [], "gap": DS["person_extra_gap_s"] * 1000, "t0": t, "t1": t, "wall": now}
            v["wall"], v["t1"] = now, t
            s = self._person_score(dets)
            if s >= DS["person_min_score"]:
                f = (s, t, jpeg, dets)
                if v["best"] is None or s > v["best"][0]:
                    v["best"] = f
                c = v["cands"]
                if not c or t - c[-1][1] >= v["gap"]:                     # candidates spread over the whole visit: when full, every
                    c.append(f)                                            # other one goes and the spacing doubles
                    if len(c) > DS["person_cand_max"]:
                        v["cands"], v["gap"] = c[::2], v["gap"] * 2
            return
        if v is not None:
            self._end_visit(cam)
        dropped = [d for d in dets or () if d.get("cls") in CLS and (d.get("group") in ("person", "animal") or d.get("cls") == "person")
                   and any(d.get(k) for k in DROP_MARKS) and float(d.get("score", 0)) >= DS["negative_min_score"]]
        if dropped:
            why = sorted({k for d in dropped for k in DROP_MARKS if d.get(k)})
            key = (cam, ",".join(why))
            run = self.neg_runs.get(key)
            if run is None or t - run["seen"] > DS["negative_run_idle_s"] * 1000 or t < run["seen"]:
                run = self.neg_runs[key] = {"n": 0, "last": None, "seen": t}      # a new run: its first frame is taken at once
            run["seen"] = t
            gap = min(DS["negative_gap_max_s"], DS["negative_gap_s"] * 2 ** max(0, run["n"] - 1)) * 1000
            if (run["last"] is None or t - run["last"] >= gap) and self._room(cam, "negative"):
                kind = "scene_object" if "scene" in why else "negative"
                drop = [{"cls": d["cls"], "score": round(float(d.get("score", 0)), 3), "box": [round(float(x), 4) for x in d["box"]],
                         "why": next(k for k in DROP_MARKS if d.get(k))} for d in dropped]
                notes = "left out: " + ", ".join(f"{x['cls']} {x['score']} {x['why']}" for x in drop)
                if self._post(self._capture, jpeg, {"camera": cam, "ts": t, "source": "verifier", "kind": kind, "label_source": "model",
                                                    "notes": notes[:500], "dropped": drop, "reason": "left_out"}, yolo_lines(dets)):
                    self._take(cam, "negative")
                    run["n"] += 1
                    run["last"] = t
            return
        if all(float(d.get("score", 0)) < DS["empty_max_score"] for d in dets or ()):
            if t - self.last_empty.get(cam, -1e18) >= DS["empty_gap_s"] * 1000 and (self._room(cam, "empty_day") or self._room(cam, "empty_night")):
                self.last_empty[cam] = t
                self._post(self._capture_empty, cam, t, jpeg)

    def _static(self, cam, t, jpeg, dets, animal, vehicle):
        """0.5.0: a confirmed animal, or a vehicle taken as moving, whose box has not moved for static_min_s is a candidate scene object
        (the black bag on the balcony scored as a cat for 40 minutes every night). A few frames per track, spread, kind scene_object, the
        box in `dropped` (why static) and out of the labels, label_source model: reviewable in the Dataset tab before anyone answers."""
        tracks = []
        if animal and animal.get("present"):
            tracks += [("animal", tr) for tr in animal.get("tracks") or ()]
        if vehicle:
            tracks += [("vehicle", tr) for tr in vehicle.get("tracks") or () if tr.get("state") == "moving"]
        st = self.statics.get(cam)
        if not tracks:
            if st:
                self.statics.pop(cam, None)
            return
        st = self.statics.setdefault(cam, {})
        seen, limit = set(), MOVE_DIAG_FRAC * math.sqrt(2.0)
        for g, tr in tracks:
            box = tr.get("box")
            if not isinstance(box, (list, tuple)) or len(box) != 4:
                continue
            key = (g, tr.get("id"))
            seen.add(key)
            s = st.get(key)
            if s is None or moved(s["box0"], box, limit) or t < s["t0"]:
                n, last = (s["n"], s["last"]) if s else (0, None)
                st[key] = {"t0": t, "box0": list(box), "n": n, "last": last}    # it moved: the clock starts again (a walking cat is not static)
                continue
            if t - s["t0"] < DS["static_min_s"] * 1000 or s["n"] >= DS["static_per_episode"]:
                continue
            if s["last"] is not None and t - s["last"] < DS["static_gap_s"] * 1000:
                continue
            if not self._room(cam, "static"):
                continue
            same = [d for d in dets or () if group_of(d) == g and isinstance(d.get("box"), (list, tuple)) and len(d["box"]) == 4]
            d = max(same, key=lambda d: iou(d["box"], box), default=None)
            if d is None or iou(d["box"], box) < 0.3:
                continue                                                      # held by the tracker, not seen in this frame: the next one
            mins = (t - s["t0"]) / 60000.0
            drop = [{"cls": d["cls"], "score": round(float(d.get("score", 0)), 3), "box": [round(float(x), 4) for x in d["box"]], "why": "static"}]
            notes = "static %s %.2f, same box for %.0f min (confirmed %s, candidate scene object)" % (d["cls"], float(d.get("score", 0)), mins, g)
            if self._post(self._capture, jpeg, {"camera": cam, "ts": t, "source": "verifier", "kind": "scene_object", "label_source": "model",
                                                "notes": notes, "dropped": drop, "reason": "static"}, yolo_lines([x for x in dets if x is not d])):
                self._take(cam, "static")
                s["n"] += 1
                s["last"] = t
        for key in [k for k in st if k not in seen]:
            del st[key]

    def _end_visit(self, cam):
        """The best frame of the visit plus person_extra more (one more per person_extra_every_s of visit, up to person_extra_max), evenly
        spread over the visit's candidates and at least person_extra_gap_s from the best."""
        v = self.visits.pop(cam, None)
        if v is None or v["best"] is None:
            return
        best = v["best"]
        n = min(DS["person_extra_max"], DS["person_extra"] + int((v["t1"] - v["t0"]) / 1000.0 // DS["person_extra_every_s"]))
        pool = [f for f in v["cands"] if f is not best and abs(f[1] - best[1]) >= DS["person_extra_gap_s"] * 1000]
        if n < len(pool):
            pool = [pool[round(i * (len(pool) - 1) / (n - 1))] for i in range(n)] if n > 1 else ([pool[len(pool) // 2]] if n else [])
        picks = [best] + pool
        picks = picks[:self._room(cam, "person", len(picks))]
        for i, (s, t, jpeg, dets) in enumerate(picks):
            if self._post(self._capture, jpeg, {"camera": cam, "ts": t, "source": "verifier", "kind": "person", "label_source": "verifier", "reason": "visit",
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
            self._count(meta.get("reason"))
        return st

    def _count(self, reason):
        self.counters["captured"] += 1
        self.captured_by[reason or "other"] = self.captured_by.get(reason or "other", 0) + 1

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
            last = self.last_light.get((cam, light))
            if not self._room(cam, "empty_" + light) or (last is not None and 0 <= t - last < DS["empty_spread_s"] * 1000):
                return                                                       # spread across the day and the night, not the first ones
            self.last_light[(cam, light)] = t
            self._take(cam, "empty_" + light)
        self._capture(jpeg, {"camera": cam, "ts": t, "source": "verifier", "kind": "empty", "label_source": "model", "light": light,
                             "notes": f"empty {light} sample", "reason": "empty"}, [])

    # ---------------- Validate answers (0.5.0) ----------------
    @staticmethod
    def answer_key(m):
        """The time of an episode's newest answer: what answers.json remembers, so a backfill skips the answers already applied."""
        labels = m.get("labels") or []
        return labels[-1].get("t_ms") if labels and isinstance(labels[-1], dict) else None

    def answer(self, meta):
        """A Validate answer was given, changed or withdrawn (journal on_label; the journal's worker holds its lock: never blocks here).
        The newest meta of each episode waits in memory for the dataset worker."""
        if not self.enabled or not isinstance(meta, dict) or not meta.get("id"):
            return
        with self._cap:
            self.answers.pop(meta["id"], None)
            self.answers[meta["id"]] = meta
            while len(self.answers) > DS["answers_max"]:
                self.answers.popitem(last=False)
                self.counters["dropped"] += 1
        self._post(lambda: None)                                              # wakes the worker (when the queue is full it comes anyway)

    def backfill_answers(self, metas):
        """Queues the human answers of the journal not applied yet (once per start): a new store, or answers given while it was off."""
        n = 0
        for m in metas:
            if self.enabled and m.get("label") is not None and not m.get("auto") and self.answered.get(m.get("id"), -1) != self.answer_key(m):
                self.answer(m)
                n += 1
        return n

    def _process_answers(self):
        """Worker: applies the waiting answers, oldest first."""
        done = False
        while True:
            with self._cap:
                if not self.answers:
                    break
                _, meta = self.answers.popitem(last=False)
            try:
                self._apply_answer(meta)
            except Exception:
                log.exception("dataset answer of %s failed", meta.get("id"))
            done = True
        if done:
            try:
                with self.lock:
                    self._save_answered()
            except OSError as e:
                log.error("dataset answers.json not written: %s", e)

    def _answer_frames(self, eid):
        """The episode's frames to store: best, first, last, then snapshots by time; one per answer_min_gap_s of frame time (the first in
        that order wins), at most answer_max_frames."""
        frames = self.episode_frames(eid) if self.episode_frames is not None else None
        if frames is None:
            return None
        order = {"best": 0, "first": 1, "last": 2}
        out = []
        for f in sorted(frames, key=lambda f: (order.get(f.get("role"), 3), f.get("t_ms") or 0)):
            if not is_jpeg(f.get("jpeg")):
                continue
            t = f.get("t_ms") or 0
            if any(abs(t - (o.get("t_ms") or 0)) < DS["answer_min_gap_s"] * 1000 for o in out):
                continue
            out.append(f)
            if len(out) >= DS["answer_max_frames"]:
                break
        return out

    def _apply_answer(self, m):
        eid, cam = m["id"], m.get("camera") or "unknown"
        plan = answer_plan(m)
        want = {}
        if plan is not None:
            frames = self._answer_frames(eid)
            if frames is None:                                                # the episode is gone from the journal: nothing to read
                self.answered[eid] = self.answer_key(m)
                return
            what = plan["truth"] or plan["label"]
            for f in frames:
                kind, src, lines, dropped, missing = answer_frame(plan, f.get("dets"))
                sha = hashlib.sha256(f["jpeg"]).hexdigest()
                notes = f"Validate: {what} ({plan['label']}), episode {eid}, {f.get('role') or 'frame'}"
                if kind == "needs_boxes":
                    notes = "needs_boxes: " + "+".join(missing) + " | " + notes
                want[sha[:20]] = (f["jpeg"], {"camera": cam, "ts": f.get("t_ms"), "source": "journal", "kind": kind, "label_source": src,
                                              "notes": notes[:500], "dropped": dropped, "reason": "answer", "episode": eid}, lines)
        added = changed = removed = 0
        with self.lock:
            for r in [r for r in self.rows.values() if r.get("episode") == eid]:
                if r["id"] in want or r.get("edited"):
                    continue
                removed += self._unanswer(r)
            for rid, (jpeg, meta, lines) in want.items():
                if rid in self.gone:
                    continue                                                  # a person deleted it: never back
                r = self.rows.get(rid)
                if r is None:
                    st, _ = self.add(jpeg, meta, lines)
                    if st == "added":
                        added += 1
                        self._count("answer")
                    continue
                if r.get("edited") or (r.get("episode") in (None, "") and r.get("label_source") == "human"):
                    continue                                                  # a person's own labels win over any answer
                fields = {k: meta[k] for k in ("kind", "label_source", "notes", "reason", "episode")}
                fields["dropped"] = meta["dropped"] or None
                if r.get("episode") in (None, ""):                            # a frame the store had before the answer: remembered, restored
                    fields["pre"] = {k: r.get(k) for k in ("kind", "label_source", "notes", "reason", "dropped")}
                    fields["pre"]["labels"] = self._labels_of(rid)
                if any(r.get(k) != v for k, v in fields.items() if k != "pre") or self._label_text(rid) != fmt_labels(lines):
                    self._set(rid, lines, fields)
                    changed += 1
        self.answered[eid] = self.answer_key(m)
        self.counters["answers"] += 1
        log.info("dataset: answer of %s (%s): %d added, %d updated, %d removed", eid, (plan or {}).get("truth") or (plan or {}).get("label"),
                 added, changed, removed)

    def _label_text(self, rid):
        try:
            with open(self._path("labels", rid + ".txt")) as f:
                return f.read()
        except OSError:
            return None

    def _labels_of(self, rid):
        try:
            with open(self._path("labels", rid + ".txt")) as f:
                return [[int(p[0])] + [float(v) for v in p[1:]] for p in (l.split() for l in f) if len(p) == 5]
        except (OSError, ValueError):
            return []

    def _unanswer(self, r):
        """Undoes what an answer did to one row: a frame the store had before goes back to what it was, one the answer added goes."""
        pre = r.get("pre")
        if isinstance(pre, dict):
            lines = [tuple(x) for x in pre.get("labels") or []]
            self._set(r["id"], lines, {**{k: pre.get(k) for k in ("kind", "label_source", "notes", "reason", "dropped")}, "episode": None, "pre": None})
            return 0
        self._remove(r["id"], "evict", "answer withdrawn")
        self.counters["withdrawn"] += 1
        return 1
