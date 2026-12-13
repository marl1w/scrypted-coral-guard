"""Per-camera session logic. PURE: no I/O, no clock reads (callers pass times), one lock in Registry.

Person: a streaming port of the ByteTrack-style tracker of the 1 fps reference simulation (run_tracker in tests/ref_tracker.py);
tests/ref_tracker.py is that function and tests/test_tracker_diff.py requires ZERO disagreements with it at 1 fps. The simulation counts in
integer ticks (1 tick = 1 s); here a "tick" is a whole second of FRAME time: gaps are rounded to whole seconds, and frames closer than
TICK_MERGE_MS to the first frame of the current tick belong to the SAME tick (their detections are merged, best score wins), so pre-roll bursts
and 4 fps senders cannot confirm on near-duplicate frames.
  - confirmation: >= confirm_n ticks with a box >= start_thr inside confirm_m seconds (tentative track lives while gap <= confirm_m - 1 s)
  - continuation: boxes >= cont_thr match confirmed tracks by centre distance (gate 1.5 box sides), greedy by distance
  - hold: a confirmed track is present while gap <= hold_s (still_hold_s for a stationary track), and, exactly like the reference simulation, a track can still
    be re-matched when the gap was <= hold + 1 s at the previous tick (the reference simulation's off-by-one)
  - stationary lock: IoU > 0.7 between the current box and the track's box still_s (default 3 s, as in the reference simulation) earlier, rolling
  - weak continuation: SERVICE-SIDE, no counterpart in the reference simulation: a box below start_thr continues a track only if its area is within
    CONT_MAX_AREA_RATIO of the track's box (a large weak look-alike next to a person who walked away must not take the track over)
  - max_hold_s: SERVICE-SIDE safety with no counterpart in the reference simulation: a track with no detection >= start_thr for that long ends (default 600 s)
  - fast confirm (per camera, off by default): FastConfirm below runs on every FRAME (not ticks); when it fires, the tick track under that box is confirmed at once
  - short sighting (with fast confirm): ShortSighting below, a person seen for about a second at weak scores with one strong frame (defaults.SHORT_SIGHTING)
Out-of-order `t` is clamped to the last seen t. Time of the state seen by GET (`snapshot(wall_now)`) advances with the server clock.
"""
import math, re, threading, time

import shape as SH
from geom import iou, inside, moved
import spots as SP
import lookalikes as LA
import scene as SC

from defaults import FROZEN as _FZ, TRACKER as _T, SPOTS as _SP, WEAK_VEHICLE_THR, DETECT_THR, ANIMAL as _A, PERSON_ANIMAL_OVERLAP, MOVE_REF_S, MOVE_DIAG_FRAC, PERSON_IN_VEHICLE, FAST_IOU, FAST_MIN_SPAN_MS, FAST_SINGLE_CLAIM, FAST_SINGLE_CLAIM_ANIMAL, FAST_B_THR, FAST_SINGLE_SECOND_LOOK, SHORT_SIGHTING as _SS, SECOND_LOOK as _SL
from dataclasses import dataclass, fields, asdict

VEHICLES = tuple(DETECT_THR["vehicle"])       # bicycle included: same tracking and parked logic as the motor vehicles
ANIMALS = tuple(DETECT_THR["animal"])
GATE = 1.5            # centre-distance gate (in units of the track's longest box side), from the reference simulation
# A WEAK box (cont_thr <= score < start_thr) continues a confirmed person track only when its area is within this factor of the track's box
# (service-side, no counterpart in the reference simulation). A real person changes little from one second to the next; a large weak
# look-alike next to where a person walked (an overexposed wall under the lights, scoring 0.2-0.45) is many times bigger and would
# otherwise take the track over and hold it for minutes.
CONT_MAX_AREA_RATIO = 4.0
MATCH_IOU_VEHICLE = 0.3
STILL_IOU = 0.7
PARKED_BREAK_IOU = 0.5
SPLIT_LEFT = 0.5         # a parked car has left its place when less than this share of its parked box lies inside the box that split from it
MAX_TRACK_DETS = 12
MAX_TRACKS = 32          # per tracker: bounds memory and the O(n*m) matching on pathological scenes (never reached by real ones)
TICK_MERGE_MS = 750
MERGE_IOU = 0.5
T_PAST_MS = 60_000    # accepted frame time window around the server clock: [now - 60 s, now + 5 s]
T_FUTURE_MS = 5_000
OVERRIDE_IDLE_S = 7 * 86400


class TooManyCameras(Exception):
    pass


MIN_AREA_KEYS = ("min_area_person", "min_area_vehicle", "min_area_animal")


def group_of(d):
    return d.get("group") or ("person" if d["cls"] == "person" else ("vehicle" if d["cls"] in VEHICLES or d["cls"] == "bicycle" else "animal"))


def not_detected(d, cfg):
    """True when the camera does not detect the detection's group (detect_<group> off)."""
    return not getattr(cfg, f"detect_{group_of(d)}", True)


def too_small(d, cfg):
    """True when the detection's box covers less of the frame than its group's minimum (min_area_<group>, 0 = off)."""
    m = getattr(cfg, f"min_area_{group_of(d)}", 0.0)
    if not m:
        return False
    x0, y0, x1, y1 = d["box"]
    return max(0.0, x1 - x0) * max(0.0, y1 - y0) < m


def too_big(d, cfg):
    """True when a person box covers more of the frame than max_area_person (something on the lens, not a person)."""
    if d.get("cls") != "person":
        return False
    x0, y0, x1, y1 = d["box"]
    return max(0.0, x1 - x0) * max(0.0, y1 - y0) > cfg.max_area_person


@dataclass
class Config:
    start_thr: float = _T["start_thr"]
    cont_thr: float = _T["cont_thr"]
    confirm_n: int = _T["confirm_n"]
    confirm_m: int = _T["confirm_m"]
    hold_s: float = _T["hold_s"]
    still_s: float = _T["still_s"]
    still_hold_s: float = _T["still_hold_s"]
    max_hold_s: float = _T["max_hold_s"]
    parked_after_s: float = _T["parked_after_s"]
    session_ttl_s: float = _T["session_ttl_s"]
    vehicle_thr: float = _T["vehicle_thr"]
    animal_start_thr: float = _T["animal_start_thr"]
    animal_cont_thr: float = _T["animal_cont_thr"]
    zoom_out: float = _T["zoom_out"]
    second_look: bool = _T["second_look"]
    name: str = _T["name"]
    fast_confirm: bool = _T["fast_confirm"]
    fast_n: int = _T["fast_n"]
    fast_window_ms: float = _T["fast_window_ms"]
    fast_move: float = _T["fast_move"]
    min_area_person: float = _T["min_area_person"]
    min_area_vehicle: float = _T["min_area_vehicle"]
    min_area_animal: float = _T["min_area_animal"]
    max_area_person: float = _T["max_area_person"]
    single_min_h: float = _T["single_min_h"]
    shape_hold: bool = _T["shape_hold"]
    shape_thr: float = _T["shape_thr"]
    shape_cover: float = _T["shape_cover"]
    occlusion_hold_s: float = _T["occlusion_hold_s"]
    parking_spots: bool = _T["parking_spots"]
    lookalikes: bool = _T["lookalikes"]
    scene_objects: bool = _T["scene_objects"]
    detect_person: bool = _T["detect_person"]
    detect_vehicle: bool = _T["detect_vehicle"]
    detect_animal: bool = _T["detect_animal"]

    def validate(self):
        for k, v in asdict(self).items():
            if not isinstance(v, str) and not math.isfinite(v):
                raise ValueError(f"{k} must be finite")
        if len(self.name) > 64:
            raise ValueError("name must be at most 64 characters")
        for k in ("start_thr", "cont_thr"):
            if not 0 < getattr(self, k) <= 1:
                raise ValueError(f"{k} must be in (0, 1]")
        if not 0 <= self.zoom_out <= 0.6:
            raise ValueError("zoom_out must be in [0, 0.6]")
        if not 0.1 <= self.vehicle_thr <= 0.95:
            raise ValueError("vehicle_thr must be in [0.1, 0.95]")
        for k in ("animal_start_thr", "animal_cont_thr"):
            if not 0.05 <= getattr(self, k) <= 0.95:
                raise ValueError(f"{k} must be in [0.05, 0.95]")
        if self.animal_cont_thr > self.animal_start_thr:
            raise ValueError("animal_cont_thr must be <= animal_start_thr")
        if self.cont_thr > self.start_thr:
            raise ValueError("cont_thr must be <= start_thr")
        if not 2 <= self.fast_n <= 10:
            raise ValueError("fast_n must be in [2, 10]")
        if not 100 <= self.fast_window_ms <= 5000:
            raise ValueError("fast_window_ms must be in [100, 5000]")
        if not 0 <= self.fast_move <= 5:
            raise ValueError("fast_move must be in [0, 5]")
        if not (1 <= self.confirm_n <= self.confirm_m <= 20):
            raise ValueError("need 1 <= confirm_n <= confirm_m <= 20")
        for k in ("hold_s", "still_s", "still_hold_s", "max_hold_s", "parked_after_s", "session_ttl_s"):
            if not 0 <= getattr(self, k) <= 86400:
                raise ValueError(f"{k} must be in [0, 86400]")
        if self.session_ttl_s <= 0:
            raise ValueError("session_ttl_s must be > 0")
        for k in MIN_AREA_KEYS:
            if not 0 <= getattr(self, k) <= 0.25:
                raise ValueError(f"{k} must be in [0, 0.25]")
        if not (self.detect_person or self.detect_vehicle or self.detect_animal):
            raise ValueError("at least one of detect_person, detect_vehicle, detect_animal must be true")
        if not 0.05 <= self.max_area_person <= 1:
            raise ValueError("max_area_person must be in [0.05, 1]")
        if not 0 <= self.single_min_h <= 1:
            raise ValueError("single_min_h must be in [0, 1]")
        if not 0.1 <= self.shape_thr <= 0.99:
            raise ValueError("shape_thr must be in [0.1, 0.99]")
        if not 0.01 <= self.shape_cover <= 0.9:
            raise ValueError("shape_cover must be in [0.01, 0.9]")
        if not 0 <= self.occlusion_hold_s <= 600:
            raise ValueError("occlusion_hold_s must be in [0, 600]")
        return self

    def updated(self, changes):
        """Returns a new validated Config with `changes` (dict) applied. Unknown keys / bad types raise ValueError."""
        known = {f.name: f.type for f in fields(self)}
        cur = asdict(self)
        for k, v in changes.items():
            if k not in known:
                raise ValueError(f"unknown config key {k!r}"[:80])
            if known[k] is str:
                if not isinstance(v, str):
                    raise ValueError(f"{k} must be a string")
                v = " ".join(re.sub(r"[<>\"'`&]", "", re.sub(r"[\x00-\x1f\x7f]", " ", v)).split())     # control characters -> space, markup characters removed, whitespace collapsed
                if len(v) > 64:
                    raise ValueError(f"{k} must be at most 64 characters")
                cur[k] = v
                continue
            if known[k] is bool:
                if not isinstance(v, bool):
                    raise ValueError(f"{k} must be true or false")
                cur[k] = v
                continue
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError(f"{k} must be a number")
            if not math.isfinite(v):
                raise ValueError(f"{k} must be finite")
            if known[k] is int:
                if int(v) != v:
                    raise ValueError(f"{k} must be an integer")
                v = int(v)
            else:
                v = float(v)
            cur[k] = v
        return Config(**cur).validate()

    def as_dict(self):
        return asdict(self)


def bound_t(t, now_ms):
    """Frame time sanity: -> (t_ms, clamped). Only finite t inside [now - 60 s, now + 5 s] is trusted; anything else becomes the server time."""
    try:
        ok = math.isfinite(t) and now_ms - T_PAST_MS <= t <= now_ms + T_FUTURE_MS
    except TypeError:
        ok = False
    return (int(t), False) if ok else (int(now_ms), True)


def secs(a_ms, b_ms):
    """Whole seconds between two frame times (rounded, so +-0.5 s sender jitter does not change a tick count)."""
    return math.floor((a_ms - b_ms) / 1000.0 + 0.5)


def _cd(tb, db):
    dx = (tb[0] + tb[2] - db[0] - db[2]) / 2; dy = (tb[1] + tb[3] - db[1] - db[3]) / 2
    n = max(tb[2] - tb[0], tb[3] - tb[1], 1e-3)
    return (dx * dx + dy * dy) ** 0.5 / n


def _area(b):
    return max(b[2] - b[0], 0.0) * max(b[3] - b[1], 0.0)


def greedy_cd(trk_boxes, det_boxes, gate=GATE, max_ratio=None):
    """Greedy centre-distance matching; with max_ratio, a pair whose box areas differ by more than that factor never matches."""
    pr = []
    for i, tb in enumerate(trk_boxes):
        for j, db in enumerate(det_boxes):
            if max_ratio is not None:
                a, b = _area(tb), _area(db)
                if a <= 0 or b <= 0 or max(a, b) > max_ratio * min(a, b):
                    continue
            v = _cd(tb, db)
            if v <= gate:
                pr.append((v, i, j))
    return _greedy(pr)


def greedy_iou(trk_boxes, det_boxes, thr):
    pr = []
    for i, tb in enumerate(trk_boxes):
        for j, db in enumerate(det_boxes):
            v = iou(tb, db)
            if v >= thr:
                pr.append((-v, i, j))
    return _greedy(pr)


def _greedy(pairs):
    pairs.sort(); ut, ud, res = set(), set(), []
    for _, i, j in pairs:
        if i in ut or j in ud:
            continue
        ut.add(i); ud.add(j); res.append((i, j))
    return res


def merge_dets(a, b):
    """Detections of two frames of the same tick, [(score, box)]: a b-detection overlapping an a-detection (IoU > 0.5) is the same object, best score wins."""
    out = list(a)
    for d in b:
        best, bi = MERGE_IOU, -1
        for k in range(len(a)):
            v = iou(d[1], out[k][1])
            if v > best:
                best, bi = v, k
        if bi < 0:
            out.append(d)
        elif d[0] > out[bi][0]:
            out[bi] = d
    return out


class _PTrack:
    __slots__ = ("id", "box", "last", "last_hi", "born", "hits", "conf", "hist", "still", "score")


class PersonTracker:
    def __init__(self, cfg):
        self.cfg = cfg
        self.tracks = []
        self.nid = 0
        self.last_seen = None
        self.first_conf = None

    @staticmethod
    def _clone(tr):
        c = _PTrack()
        for k in _PTrack.__slots__:
            setattr(c, k, getattr(tr, k))
        c.hist = list(tr.hist)                       # entries are immutable tuples
        return c

    def export(self):
        return [self._clone(t) for t in self.tracks], self.nid, self.last_seen, self.first_conf

    def restore(self, snap):
        tracks, self.nid, self.last_seen, self.first_conf = snap
        self.tracks = [self._clone(t) for t in tracks]

    def _hold(self, tr):
        c = self.cfg
        return c.still_hold_s if (c.still_hold_s and tr.still) else c.hold_s

    def _max_ok(self, tr, t, off):
        return secs(t, tr.last_hi) - off <= self.cfg.max_hold_s

    def step(self, t, t_latest, dets):
        """One tick. t: tick time (first frame of the tick, ms); t_latest: latest frame time of the tick; dets: [(score, (x0,y0,x1,y1))]."""
        c = self.cfg
        pool = []
        for tr in self.tracks:
            if tr.conf:
                if secs(t, tr.last) - 1 <= self._hold(tr) and self._max_ok(tr, t, 1):      # the reference simulation checks the gap at the PREVIOUS tick
                    pool.append(tr)
            elif secs(t, tr.born) <= c.confirm_m - 1:
                pool.append(tr)
        trks = self.tracks = pool
        dets = [d for d in dets if d[0] >= c.cont_thr]
        hi = [d for d in dets if d[0] >= c.start_thr]
        lo = [d for d in dets if d[0] < c.start_thr]
        matched, used_t, used_d = {}, set(), set()
        for i, j in greedy_cd([tr.box for tr in trks], [d[1] for d in hi]):
            matched[i] = (hi[j], True); used_t.add(i); used_d.add(j)
        rem = [i for i, tr in enumerate(trks) if i not in used_t and tr.conf]
        if rem and lo:
            for ii, j in greedy_cd([trks[i].box for i in rem], [d[1] for d in lo], max_ratio=CONT_MAX_AREA_RATIO):
                matched[rem[ii]] = (lo[j], False)
        for i, (d, is_hi) in matched.items():
            tr = trks[i]; box = d[1]
            tr.box = box; tr.last = t; tr.score = d[0]
            if is_hi:
                tr.last_hi = t
            tr.hist.append((t, box))
            tr.still = False
            for tt, bb in reversed(tr.hist[:-1]):
                if secs(t, tt) >= c.still_s:
                    tr.still = iou(box, bb) > STILL_IOU
                    break
            while len(tr.hist) >= 3 and secs(t, tr.hist[1][0]) >= c.still_s:                 # older entries can never be the reference again
                tr.hist.pop(0)
            if not tr.conf:
                tr.hits += 1
                if tr.hits >= c.confirm_n:
                    tr.conf = True
                    if self.first_conf is None:
                        self.first_conf = t
        for j, d in enumerate(hi):
            if j in used_d:
                continue
            tr = _PTrack(); tr.id = self.nid; self.nid += 1
            tr.box = d[1]; tr.last = t; tr.last_hi = t; tr.born = t; tr.hits = 1; tr.hist = [(t, d[1])]; tr.still = False; tr.score = d[0]
            tr.conf = c.confirm_n <= 1
            if tr.conf and self.first_conf is None:
                self.first_conf = t
            trks.append(tr)
        if len(trks) > MAX_TRACKS:
            trks.sort(key=lambda tr: (not tr.conf, -tr.last))
            del trks[MAX_TRACKS:]
        if any(tr.conf and tr.last == t for tr in trks):
            self.last_seen = t_latest

    def live(self, eff):
        return [tr for tr in self.tracks if tr.conf and secs(eff, tr.last) <= self._hold(tr) and self._max_ok(tr, eff, 0)]

    def state(self, eff):
        live = self.live(eff)
        if live:
            return "confirmed" if any(secs(eff, tr.last) == 0 for tr in live) else "holding"
        return "candidate" if any((not tr.conf) and secs(eff, tr.born) <= self.cfg.confirm_m - 1 for tr in self.tracks) else "idle"


class _FTrack:
    __slots__ = ("box", "last", "hist")


class FastConfirm:
    """Per-FRAME person tracks for the fast confirmation: greedy IoU (FAST_IOU) over detections >= start_thr, each track keeps its qualifying frames
    [(t, score, box)] of the last fast_window_ms. step() returns (how, n_frames, box) when a track has >= fast_n of them and either moved (centre shift
    between the first and the last >= fast_move x the box height: "fast_move") or the frame carries claim=person ("fast_claim"); otherwise None."""
    def __init__(self):
        self.tracks = []
        self.diag = None                                          # last frame: {"hi": strong person boxes, "n": best track's frames in the window, "moved": its shift}

    def step(self, t, dets, cfg, claim=None):
        win = cfg.fast_window_ms
        hi = [d for d in dets if d[0] >= cfg.start_thr]
        self.diag = {"hi": len(hi), "n": 1 if hi else 0, "moved": 0.0}
        trks = self.tracks = [tr for tr in self.tracks if t - tr.last <= win]
        used, best = set(), None
        for i, j in greedy_iou([tr.box for tr in trks], [d[1] for d in hi], FAST_IOU):
            tr, d = trks[i], hi[j]; used.add(j)
            tr.box = d[1]
            if t > tr.last:                                       # frames with the same (clamped) time count once
                tr.hist.append((t, d[0], d[1]))
            tr.last = t
            tr.hist = [h for h in tr.hist if t - h[0] <= win]
            b0, b1 = tr.hist[0][2], tr.hist[-1][2]
            h = max(b0[3] - b0[1], b1[3] - b1[1], 1e-3)
            # movement = centre shift or size change (walking towards/away from the camera), in box heights
            shift = math.hypot((b1[0] + b1[2] - b0[0] - b0[2]) / 2.0, (b1[1] + b1[3] - b0[1] - b0[3]) / 2.0) / h
            grow = abs((b1[3] - b1[1]) - (b0[3] - b0[1])) / h
            moved = max(shift, grow)
            if tr.hist[-1][0] - tr.hist[0][0] < FAST_MIN_SPAN_MS:
                if len(tr.hist) > self.diag["n"]:
                    self.diag["n"], self.diag["moved"] = len(tr.hist), round(moved, 3)
                continue
            if len(tr.hist) > self.diag["n"] or (len(tr.hist) == self.diag["n"] and moved > self.diag["moved"]):
                self.diag["n"], self.diag["moved"] = len(tr.hist), round(moved, 3)
            if len(tr.hist) < cfg.fast_n:
                continue
            how = "fast_move" if moved >= cfg.fast_move else ("fast_claim" if claim == "person" else None)
            if how and (best is None or len(tr.hist) > best[1]):
                best = (how, len(tr.hist), tr.box)
        for j, d in enumerate(hi):
            if j not in used:
                tr = _FTrack(); tr.box = d[1]; tr.last = t; tr.hist = [(t, d[0], d[1])]
                trks.append(tr)
        # camera AI says person + one strong Coral frame: confirm on that frame
        if best is None and claim == "person":
            top = max((d for d in hi if d[0] >= FAST_SINGLE_CLAIM), key=lambda d: d[0], default=None)
            if top is not None:
                best = ("fast_claim", 1, top[1])
        if len(trks) > MAX_TRACKS:
            trks.sort(key=lambda tr: -tr.last)
            del trks[MAX_TRACKS:]
        return best


class _VTrack:
    __slots__ = ("id", "cls", "box", "last", "born_t", "anchor", "stable_since", "parked", "hist", "moving", "ref", "covered_since", "split")


class VehicleTracker:
    def __init__(self, cfg):
        self.cfg = cfg
        self.tracks = []
        self.nid = 0
        self.shape_stats = {"held": 0, "covered": 0, "released": 0, "weak": 0, "spot_parked": 0}   # since the session started
        self.shape_ms = 0.0                                             # time of the last frame's shape checks (diagnostics only)
        self.spots = None                                               # the camera's spots.Spots (set by the Registry; kept across sessions)

    def _alive(self, tr, t):
        hold = self.cfg.max_hold_s if tr.parked else self.cfg.hold_s
        return t - tr.last <= hold * 1000.0

    def _spots(self):
        return self.spots if self.spots is not None and self.cfg.parking_spots else None

    def _parked_now(self, tr, t, gray):
        """A track just became parked: its place (and look) is learnt as a parking spot."""
        sp = self._spots()
        if sp is not None:
            sig = tr.ref if tr.ref is not None else (SH.signature(gray, tr.box) if gray is not None else None)
            sp.learn(tr.box, sig, t, f"{int(tr.born_t)}:{tr.id}")

    def step(self, t, dets, gray=None, others=(), weak=()):
        """dets: [(cls, score, box)]. gray: the frame reduced by shape.gray_small (None = no shape hold for this frame). others: boxes of
        every other detection of this frame (people, animals, weak vehicles), which can cover a vehicle. weak: (cls, score, box) of the
        weak vehicles (WEAK_VEHICLE_THR to vehicle_thr), which only keep a vehicle parked in a trusted spot.

        A parked track never takes a box that would end its parking (IoU with its parked box <= PARKED_BREAK_IOU, e.g. one box the detector
        drew over two parked cars): if a parked track with no box of its own overlaps a new box (or lies mostly inside it), the new box starts
        a SPLIT track tied to it, so one odd frame cannot make a parked car "moving". While tied, a split track is never moving, never parks
        and learns no spot or look. The tie ends when the parked track gets no box and less than SPLIT_LEFT of its parked box lies inside
        the split box (the car left its place, ~2 s later than before 0.3.42; a box over two cars always holds the car under it): the parked
        track ends, the split one goes on as that car. Both seen in one frame are two vehicles: the tie ends, the parked track stays."""
        c = self.cfg
        trks = self.tracks = [tr for tr in self.tracks if self._alive(tr, t)]
        used = set()
        matched = {}
        pairs = []
        for i, tr in enumerate(trks):
            for j, d in enumerate(dets):
                v = iou(tr.box, d[2])
                if v >= MATCH_IOU_VEHICLE and not (tr.parked and iou(d[2], tr.anchor) <= PARKED_BREAK_IOU):
                    pairs.append((-v, i, j))
        for i, j in _greedy(pairs):
            tr = trks[i]; d = dets[j]; used.add(j); matched[id(tr)] = j
            tr.cls, tr.box, tr.last = d[0], d[2], t
            tr.moving = self._moved(tr, t, d[2])
            # still: the box stays where it was (geom.moved: one side redrawn is not a move, 0.3.60); parked: plain IoU
            if (iou(d[2], tr.anchor) > PARKED_BREAK_IOU) if tr.parked else not moved(d[2], tr.anchor, MOVE_DIAG_FRAC * math.sqrt(2.0)):
                if not tr.parked and tr.split is None and (t - tr.stable_since) > c.parked_after_s * 1000.0:
                    tr.parked = True
                    self._parked_now(tr, t, gray)
            else:
                tr.anchor, tr.stable_since = d[2], t
        for j, d in enumerate(dets):
            if j in used:
                continue
            tr = _VTrack(); tr.id = self.nid; self.nid += 1
            tr.cls, tr.box, tr.anchor, tr.last, tr.born_t, tr.stable_since, tr.parked = d[0], d[2], d[2], t, t, t, False
            tr.hist, tr.moving = [(t, d[2])], False                     # a new track is "still" (unknown) until it actually moves or parks
            tr.ref, tr.covered_since = None, None
            tr.split = max((p for p in trks if p.parked and id(p) not in matched                 # a parked track with no box of its own that this
                            and (iou(p.box, d[2]) >= MATCH_IOU_VEHICLE or inside(p.box, d[2]) >= SPLIT_LEFT)),    # box overlaps or holds
                           key=lambda p: inside(p.box, d[2]), default=None)
            matched[id(tr)] = j
            spots = self._spots()
            if spots is not None and gray is not None and tr.split is None:
                sp = spots.at(d[2])
                if sp is not None and sp.matches(SH.signature(gray, d[2]), c.shape_thr):
                    tr.parked = True                                     # a known car back in its trusted spot: parked at once
                    tr.stable_since = t - c.parked_after_s * 1000.0
                    spots.seen(sp, t, f"{int(tr.born_t)}:{tr.id}")
                    self.shape_stats["spot_parked"] += 1
            trks.append(tr)
        for tr in [tr for tr in trks if tr.split is not None]:
            p, seen = tr.split, id(tr) in matched
            if seen and p in trks and id(p) not in matched and inside(p.anchor, tr.box) < SPLIT_LEFT:
                trks.remove(p)                                           # the parked car left its place: its track ends, this one is that car
            if p not in trks or (seen and id(p) in matched):
                tr.split = None                                          # gone, or both seen at once: two vehicles, an ordinary track
            else:
                tr.moving = False                                        # still tied to a parked car: a box over it never moves
        spots = self._spots()
        if spots is not None and weak:
            for tr in trks:
                if id(tr) in matched or tr.moving or not tr.parked or spots.at(tr.box) is None:
                    continue
                if any(iou(w[2], tr.box) >= _SP["weak_iou"] for w in weak):
                    tr.last = t                                          # a weak box at the same place of a trusted spot: still there
                    matched[id(tr)] = -1
                    self.shape_stats["weak"] += 1
        if gray is not None and c.shape_hold:
            t0 = time.perf_counter()
            self._shape(t, trks, dets, matched, gray, others)
            self.shape_ms = (time.perf_counter() - t0) * 1e3
            trks = self.tracks
        if len(trks) > MAX_TRACKS:
            trks.sort(key=lambda tr: (tr.parked, -tr.last))
            del trks[MAX_TRACKS:]

    def _shape(self, t, trks, dets, matched, gray, others):
        """Shape hold (see shape.py). A still or parked vehicle seen in this frame, with nothing in front of it, renews its look (edge
        signature). One that was missed is compared with that look: same outline -> counts as seen (it keeps living and can park); a
        different outline while another box covers it -> held up to occlusion_hold_s (waiting for it to be seen again, its look untouched);
        a different outline with nothing in front -> it is gone, dropped at once."""
        c = self.cfg
        vboxes = [d[2] for d in dets]
        keep = []
        for tr in trks:
            j = matched.get(id(tr))
            if tr.moving or tr.split is not None:                                           # a moving vehicle has no fixed look, a split box none of its own
                tr.ref = tr.covered_since = None
                keep.append(tr)
                continue
            if j is not None:
                front = list(others) + [b for k, b in enumerate(vboxes) if k != j]
                if not SH.covered(tr.box, front, c.shape_cover):
                    sig = SH.signature(gray, tr.box)
                    if sig is not None:
                        tr.ref = sig
                tr.covered_since = None
                keep.append(tr)
                continue
            if tr.ref is None:
                keep.append(tr)
                continue
            sig = SH.signature(gray, tr.box)
            if sig is not None and SH.similarity(sig, tr.ref) >= c.shape_thr:
                tr.last = t                                                                 # same car: as good as a detection
                tr.covered_since = None
                if not tr.parked and (t - tr.stable_since) > c.parked_after_s * 1000.0:
                    tr.parked = True
                    self._parked_now(tr, t, gray)
                self.shape_stats["held"] += 1
                keep.append(tr)
            elif SH.covered(tr.box, list(others) + vboxes, c.shape_cover):
                if tr.covered_since is None:
                    tr.covered_since = t
                if t - tr.covered_since <= c.occlusion_hold_s * 1000.0:
                    tr.last = t
                self.shape_stats["covered"] += 1
                keep.append(tr)
            else:
                self.shape_stats["released"] += 1                                         # the outline changed and nothing is in front: gone
        self.tracks = keep

    @staticmethod
    def _moved(tr, t, box):
        """Moving = against the box at least MOVE_REF_S earlier, two sides travelled more than MOVE_DIAG_FRAC of the normalised frame
        diagonal, or one inner side of a box cut by the frame border did (geom.moved)."""
        h = tr.hist
        h.append((t, box))
        while len(h) > 2 and t - h[1][0] >= MOVE_REF_S * 1000.0:
            del h[0]
        t0, b0 = h[0]
        if t - t0 < MOVE_REF_S * 1000.0:
            return False
        return moved(box, b0, MOVE_DIAG_FRAC * math.sqrt(2.0))

    def snapshot(self, eff):
        live = [tr for tr in self.tracks if self._alive(tr, eff)]
        st = lambda tr: "parked" if tr.parked else ("moving" if tr.moving else "still")
        hold = max((tr.last + (self.cfg.max_hold_s if tr.parked else self.cfg.hold_s) * 1000.0 for tr in live), default=None)
        return {"moving": any(st(tr) == "moving" for tr in live), "hold_until_ms": None if hold is None else int(hold),
                "shape": dict(self.shape_stats, ms=round(self.shape_ms, 3)),
                "spots": self.spots.summary() if self.spots is not None else {"spots": 0, "trusted": 0},
                "tracks": [{"id": tr.id, "cls": tr.cls, "state": st(tr), "parked": tr.parked, "since_ms": int(tr.born_t),
                            "box": [round(v, 4) for v in tr.box]} for tr in live]}


class AnimalTracker:
    """Animals, fully independent of the person state: a second PersonTracker (same tick logic, animal constants from defaults.ANIMAL) decides
    `confirmed`/`present`; simple greedy IoU tracks (no parked concept) provide ids, class and since_ms and live as long as the hold."""
    def __init__(self, base):
        self.cfg = self._acfg(base)
        self.pt = PersonTracker(self.cfg)
        self.tracks = []
        self.nid = 0
        self._tick_t = self._tick_snap = self._tick_dets = None

    @staticmethod
    def _acfg(base):
        return base.updated({**_A, "start_thr": base.animal_start_thr, "cont_thr": base.animal_cont_thr})

    def set_cfg(self, base):
        self.cfg = self.pt.cfg = self._acfg(base)

    def step(self, t, dets, claim=None):
        """dets: [(cls, score, box)] >= animal floor. claim="animal": the camera's own AI says dog/cat, so one frame >= FAST_SINGLE_CLAIM_ANIMAL
        confirms the animal track under that box at once (two independent sources agree)."""
        pd = [(d[1], d[2]) for d in dets]
        if self._tick_t is not None and t - self._tick_t < TICK_MERGE_MS:
            self.pt.restore(self._tick_snap)
            self._tick_dets = pd = merge_dets(self._tick_dets, pd)
        else:
            self._tick_t, self._tick_snap, self._tick_dets = t, self.pt.export(), pd
        self.pt.step(self._tick_t, t, pd)
        if claim == "animal":
            strong = [d for d in pd if d[0] >= FAST_SINGLE_CLAIM_ANIMAL]
            if strong:
                self._force(t, max(strong, key=lambda d: d[0]))
        hold = self.cfg.hold_s * 1000.0
        trks = self.tracks = [tr for tr in self.tracks if t - tr.last <= hold]
        used = set()
        for i, j in greedy_iou([tr.box for tr in trks], [d[2] for d in dets], MATCH_IOU_VEHICLE):
            tr = trks[i]; used.add(j)
            tr.cls, tr.box, tr.last = dets[j][0], dets[j][2], t
        for j, d in enumerate(dets):
            if j not in used:
                tr = _VTrack(); tr.id = self.nid; self.nid += 1
                tr.cls, tr.box, tr.last, tr.born_t = d[0], d[2], t, t
                trks.append(tr)
        if len(trks) > MAX_TRACKS:
            trks.sort(key=lambda tr: -tr.last)
            del trks[MAX_TRACKS:]

    def _force(self, t, det):
        """Confirms the animal tick track under det's box now (or creates it confirmed), like the person fast_claim."""
        p, tick = self.pt, self._tick_t
        score, box = det
        cands = [tr for tr in p.tracks if tr.last == tick and _cd(tr.box, box) <= GATE]
        if any(tr.conf for tr in cands):
            return
        if cands:
            min(cands, key=lambda tr: _cd(tr.box, box)).conf = True
        else:
            tr = _PTrack(); tr.id = p.nid; p.nid += 1
            tr.box = box; tr.last = tick; tr.last_hi = tick; tr.born = tick; tr.hits = 1
            tr.hist = [(tick, box)]; tr.still = False; tr.score = score; tr.conf = True
            p.tracks.append(tr)
        if p.first_conf is None:
            p.first_conf = tick
        p.last_seen = t

    def snapshot(self, eff):
        """eff: tick time advanced by the server clock (same clock as the person state; both trackers see the same frames)."""
        present = self.pt.state(eff) in ("confirmed", "holding")
        live = [tr for tr in self.tracks if eff - tr.last <= self.cfg.hold_s * 1000.0] if present else []
        ptl = self.pt.live(eff) if present else []
        hold = max((tr.last + self.pt._hold(tr) * 1000.0 for tr in ptl), default=None)
        return {"present": present, "confirmed": present, "hold_until_ms": None if hold is None else int(hold),
                "tracks": [{"id": tr.id, "cls": tr.cls, "since_ms": int(tr.born_t), "last_seen_ms": int(tr.last), "box": [round(v, 4) for v in tr.box]} for tr in live]}


def person_animal_overlap(detections, thr=PERSON_ANIMAL_OVERLAP):
    """Same object scored as person AND animal (IoU >= thr): the person takes max(person, animal) and is marked `boosted_by` (the animal class)
    with `first_score` (its own score, unless a second look already set it); the animal box is marked `same_object` = "person" and the animal
    tracker skips it. Returns a new list (new dicts only where changed); idempotent. An animal box overlapping no person changes nothing."""
    out = list(detections)
    persons = [i for i, d in enumerate(out) if d["cls"] == "person"]
    if not persons:
        return out
    for j, a in enumerate(detections):
        if a["cls"] not in ANIMALS or a.get("same_object"):
            continue
        best, bi = 0.0, None
        for i in persons:
            v = iou(out[i]["box"], a["box"])
            if v > best:
                best, bi = v, i
        if bi is None or best < thr:
            continue
        p = out[bi]
        if float(a["score"]) > float(p["score"]) and not p.get("boosted_by"):
            out[bi] = {**p, "score": float(a["score"]), "boosted_by": a["cls"], "first_score": p.get("first_score", p["score"])}
        out[j] = {**a, "same_object": "person"}
    return out


class ShortSighting:
    """Per-FRAME person tracks for the short sighting (defaults.SHORT_SIGHTING): greedy IoU (FAST_IOU) over the boxes >= lo and below max_area,
    each track keeps its frames [(t, score, box, sure)] of the last window_ms (sure: second look confirmed, or too large to be re-checked).
    step() returns the box of a track with >= n frames at least span_ms apart, one of them >= start_thr, that moved >= move (move_sure when a
    strong frame is sure), otherwise None; `moved` maps each box of this frame to its track's (spaced frames, movement) for the one-frame rule."""
    def __init__(self):
        self.tracks = []
        self.moved = {}

    def step(self, t, dets, cfg):
        win = _SS["window_ms"]
        cand = [d for d in dets if d[0] >= _SS["lo"] and _area(d[1]) < _SS["max_area"]]
        trks = self.tracks = [tr for tr in self.tracks if t - tr.last <= win]
        used, best, self.moved = set(), None, {}
        for i, j in greedy_iou([tr.box for tr in trks], [d[1] for d in cand], FAST_IOU):
            tr, d = trks[i], cand[j]; used.add(j)
            tr.box = d[1]
            if t > tr.last:                                       # frames with the same (clamped) time count once
                tr.hist.append((t, d[0], d[1], d[2]))
            tr.last = t
            tr.hist = [h for h in tr.hist if t - h[0] <= win]
            n, prev = 0, None
            for h in tr.hist:                                     # near-duplicate frames (a repeated video frame) count once
                if prev is None or h[0] - prev >= _SS["span_ms"]:
                    n, prev = n + 1, h[0]
            b0, b1 = tr.hist[0][2], tr.hist[-1][2]
            hh = max(b0[3] - b0[1], b1[3] - b1[1], 1e-3)
            shift = math.hypot((b1[0] + b1[2] - b0[0] - b0[2]) / 2.0, (b1[1] + b1[3] - b0[1] - b0[3]) / 2.0) / hh
            moved = max(shift, abs((b1[3] - b1[1]) - (b0[3] - b0[1])) / hh)
            self.moved[d[1]] = (n, moved)
            strong = [h for h in tr.hist if h[1] >= cfg.start_thr]
            if n < _SS["n"] or not strong:
                continue
            if moved >= (_SS["move_sure"] if any(h[3] for h in strong) else _SS["move"]) and (best is None or d[0] > best[0]):
                best = d
        for j, d in enumerate(cand):
            if j not in used:
                tr = _FTrack(); tr.box = d[1]; tr.last = t; tr.hist = [(t, d[0], d[1], d[2])]
                trks.append(tr)
                self.moved[d[1]] = (1, 0.0)
        if len(trks) > MAX_TRACKS:
            trks.sort(key=lambda tr: -tr.last)
            del trks[MAX_TRACKS:]
        return best


def _alive(d):
    """0.5.1: a person box with the one-frame rule's evidence (the second look confirmed it, strong, tall): never a frozen object."""
    return (d.get("second_look") == "confirmed" and float(d["score"]) >= _FZ["alive_score"]
            and d["box"][3] - d["box"][1] >= _FZ["alive_h"])


class Session:
    def __init__(self, cfg, wall_now=0.0):
        self.cfg = cfg
        self.person = PersonTracker(cfg)
        self.vehicle = VehicleTracker(cfg)
        self.animal = AnimalTracker(cfg)
        self.frames = 0
        self.lookalikes = None            # the camera's lookalikes.Lookalikes (set by the Registry; kept across sessions)
        self.lookalike_hits = 0
        self.scene = None                 # 0.3.67: the camera's scene.SceneObjects (set by the Registry; kept across sessions)
        self.scene_hits = 0
        self.frozen_ref = None            # 0.3.65: person boxes of the episode's first frame not yet seen moving (see _drop_frozen)
        self.frozen_hits = 0
        self.started_ms = None
        self.last_t = None
        self.wall = wall_now          # monotonic seconds when the last frame was RECEIVED (server clock), for TTL and GET-time expiry
        self._tick_t = None
        self._tick_snap = None
        self._tick_dets = None
        self.fast = FastConfirm()
        self.short = ShortSighting()
        self._force = None            # (tick time, box, how): a fast confirmation re-applied whenever that tick is re-stepped (same-tick merge)
        self.confirmed_by = None      # "fast_move" | "fast_claim" | "fast_b" | "single" | "short" | "ticks" for the current confirmation, None while not confirmed
        self.would_b = None           # rule B (live since 0.3.18; diagnostic): frame time at which its condition (camera-AI person + one non-still box >= FAST_B_THR) first held

    def _apply_force(self):
        """Confirm the tentative tick track under the fast-confirmed box (same tick only). Returns True when a track was confirmed now."""
        f = self._force
        if f is None or f[0] != self._tick_t:
            return False
        p = self.person
        cands = [tr for tr in p.tracks if tr.last == self._tick_t]
        if any(tr.conf for tr in cands if _cd(tr.box, f[1]) <= GATE):
            return False
        tent = sorted((_cd(tr.box, f[1]), k) for k, tr in enumerate(cands) if not tr.conf and _cd(tr.box, f[1]) <= GATE)
        if tent:
            tr = cands[tent[0][1]]
            tr.conf = True
        elif f[2] in ("fast_b", "short"):
            # rule B and the short sighting can fire on a box below start_thr, for which the tick tracker made no track: create it confirmed;
            # from now on it is kept alive like any confirmed track (matched down to cont_thr)
            tr = _PTrack(); tr.id = p.nid; p.nid += 1
            tr.box = f[1]; tr.last = self._tick_t; tr.last_hi = self._tick_t; tr.born = self._tick_t; tr.hits = 1
            tr.hist = [(self._tick_t, f[1])]; tr.still = False; tr.score = FAST_B_THR if f[2] == "fast_b" else _SS["lo"]; tr.conf = True
            p.tracks.append(tr)
        else:
            return False
        if p.first_conf is None:
            p.first_conf = self._tick_t
        p.last_seen = self.last_t
        return True

    def _drop_in_vehicle(self, t, detections):
        """Person boxes (almost) inside a moving vehicle track are its driver or passengers: marked in_vehicle and kept from the person tracker.
        A vehicle whose movement is not known yet (a young non-parked track, the first MOVE_REF_S + 1 s) counts too, so an arriving car's driver
        cannot confirm before the car is seen moving; inside a car that turns out still, the person counts from then on (a delay, never a loss)."""
        pending_ms = (MOVE_REF_S + 1.0) * 1000.0
        movers = [tr.box for tr in self.vehicle.tracks if self.vehicle._alive(tr, t) and not tr.parked
                  and (tr.moving or t - tr.born_t < pending_ms)]
        out = []
        for d in detections:
            if d["cls"] == "person":
                if movers and any(inside(d["box"], vb) >= PERSON_IN_VEHICLE for vb in movers):
                    d["in_vehicle"] = True
                    continue
                d.pop("in_vehicle", None)
            out.append(d)
        return out

    def _drop_lookalikes(self, t, detections, gray):
        """Person/animal boxes that match a known look-alike (lookalikes.py) are marked `lookalike` (the look match) and left out; at a known
        place without a look match they are marked `lookalike_place` and left out too, unless someone was seen arriving there."""
        la = self.lookalikes
        if la is None or not la.items or not self.cfg.lookalikes:
            return detections
        start = {"person": self.cfg.start_thr, "animal": self.cfg.animal_start_thr}
        at = []
        for d in detections:                                                  # arrivals first: someone walking in on this very frame counts
            g = "person" if d["cls"] == "person" else ("animal" if d["cls"] in ANIMALS else None)
            places = la.near(g, tuple(d["box"])) if g is not None else []
            m = la.match(g, tuple(d["box"]), gray) if places and gray is not None else None
            # a look-only entry (the sofa) is no place: walking past it is an arrival, but the sofa itself (its look matches) never is
            if g is not None and not la.places(places) and m is None and d["score"] >= start[g] and not d.get("second_look_doubt"):
                la.saw(t, g, d["box"])
            at.append((d, g, places, m))
        out = []
        for d, g, places, m in at:
            if places:
                if m is not None:
                    d["lookalike"] = round(m, 3)
                    self.lookalike_hits += 1
                    continue
                places = la.places(places, d, start[g])
                if places and not la.arrived(t, g, places):
                    d["lookalike_place"] = True
                    self.lookalike_hits += 1
                    continue
            out.append(d)
        return out

    def _drop_scene(self, t, detections, gray, claim=None):
        """0.3.67: person/animal boxes that are a learnt scene object (scene.py: same place, same look, never moved for an hour) are marked
        `scene` and left out; every frame also teaches the camera's scene (candidates, restarts, expiry). Needs the reduced gray frame."""
        sc = self.scene
        if sc is None or gray is None or not self.cfg.scene_objects:
            return detections
        idx, obs = [], []
        for k, d in enumerate(detections):
            g = "person" if d["cls"] == "person" else ("animal" if d["cls"] in ANIMALS else None)
            if g is None:
                continue
            box = tuple(d["box"])
            idx.append(k)
            obs.append((g, box, SH.signature(gray, box)))
        if not obs and claim not in ("person", "animal"):
            sc.expire(t)
            return detections
        hit = {idx[j] for j in sc.observe(t, obs, claim)}
        out = []
        for k, d in enumerate(detections):
            if k in hit:
                d["scene"] = True
                self.scene_hits += 1
                continue
            out.append(d)
        return out

    def _drop_frozen(self, detections, claim=None):
        """0.3.65: person boxes already present in the episode's first frame that never moved are still objects (defaults.FROZEN): marked
        `frozen` and left out. The first frame's boxes are the reference; one seen moved (overlap below iou, at least moved_iou) leaves it.
        A frame where the camera's own AI says person (claim=person) switches it off for the rest of the episode: the 23-24 Nov false alarms
        all started without one (heartbeat, pixel gate), and a camera that sees a person must never have it hidden as an object.
        0.5.1: a box that would confirm a person on its own (_alive) is never frozen and takes its reference with it: the first frame is its
        own reference, so before this anyone already in view was hidden on it, and someone seen only there was lost."""
        if not _FZ["enabled"]:
            return detections
        if self.frozen_ref is None:
            self.frozen_ref = [tuple(d["box"]) for d in detections if d["cls"] == "person" and d["score"] >= self.cfg.cont_thr and not _alive(d)]
        if claim == "person":
            self.frozen_ref = []
        out, ref = [], self.frozen_ref
        for d in detections:
            if d["cls"] == "person" and ref:
                b = tuple(d["box"])
                best = max(ref, key=lambda r: iou(r, b))
                o = iou(best, b)
                if o >= _FZ["iou"] and not _alive(d):
                    d["frozen"] = True
                    self.frozen_hits += 1
                    continue
                if o >= _FZ["moved_iou"]:
                    ref.remove(best)                                          # it moved, or is strong enough to be someone: an ordinary detection from now on
            out.append(d)
        return out

    def update(self, t_ms, detections, wall_now=None, claim=None, gray=None):
        """detections: [{"cls": str, "score": float, "box": [x0,y0,x1,y1]}]. gray: the frame from shape.gray_small (shape hold; None = off for
        this frame). Returns the effective (clamped) t."""
        t = int(t_ms)
        if self.last_t is not None and t < self.last_t:
            t = self.last_t
        if self.started_ms is None:
            self.started_ms = t
        self.last_t = t
        if wall_now is not None:
            self.wall = wall_now
        detections = person_animal_overlap(detections)
        detections = self._drop_in_vehicle(t, detections)
        detections = self._drop_lookalikes(t, detections, gray)
        detections = self._drop_scene(t, detections, gray, claim)
        detections = self._drop_frozen(detections, claim)
        pdets = [(float(d["score"]), tuple(d["box"])) for d in detections if d["cls"] == "person"]
        vdets = [(d["cls"], float(d["score"]), tuple(d["box"])) for d in detections if d["cls"] in VEHICLES and not d.get("weak") and d["score"] >= (DETECT_THR["vehicle"][d["cls"]] if d["cls"] == "bicycle" else self.cfg.vehicle_thr)]
        adets = [(d["cls"], float(d["score"]), tuple(d["box"])) for d in detections if d["cls"] in ANIMALS and not d.get("same_object") and d["score"] >= self.cfg.animal_cont_thr]
        pdets = sorted(pdets, key=lambda d: -d[0])[:MAX_TRACK_DETS]          # bound the O(n*m) matching on pathological frames
        vdets = sorted(vdets, key=lambda d: -d[1])[:MAX_TRACK_DETS]
        adets = sorted(adets, key=lambda d: -d[1])[:MAX_TRACK_DETS]
        if self._tick_t is not None and t - self._tick_t < TICK_MERGE_MS:     # same tick: redo it with the merged detections
            self.person.restore(self._tick_snap)
            self._tick_dets = pdets = merge_dets(self._tick_dets, pdets)
        else:
            self._tick_t = t
            self._tick_snap = self.person.export()
            self._tick_dets = pdets
        self.person.step(self._tick_t, t, pdets)
        if self.cfg.fast_confirm:
            raw = [(float(d["score"]), tuple(d["box"])) for d in detections if d["cls"] == "person"]
            hit = self.fast.step(t, sorted(raw, key=lambda d: -d[0])[:MAX_TRACK_DETS], self.cfg, claim)
            if hit and (self._force is None or self._force[0] != self._tick_t):
                self._force = (self._tick_t, hit[2], hit[0])
            self._apply_force()
            # rule B (live since 0.3.18): the camera's AI says person and Coral sees a person box >= FAST_B_THR that is not a
            # still object -> confirm on this frame
            if claim == "person":
                stills = [tr.box for tr in self.person.live(self._tick_t) if tr.still]
                cand = [d for d in raw if d[0] >= FAST_B_THR and all(iou(d[1], sb) <= 0.5 for sb in stills)]
                if cand:
                    if self.would_b is None:
                        self.would_b = t
                    if self._force is None or self._force[0] != self._tick_t:
                        self._force = (self._tick_t, max(cand, key=lambda d: d[0])[1], "fast_b")
                        self._apply_force()
            # short sighting (0.3.53): about a second in view, mostly weak boxes and one strong one, moving, not a still object
            sure = [(float(d["score"]), tuple(d["box"]), d.get("second_look") in ("confirmed", "size")) for d in detections
                    if d["cls"] == "person" and not d.get("second_look_doubt")]
            short = self.short.step(t, sorted(sure, key=lambda d: -d[0])[:MAX_TRACK_DETS], self.cfg)
            # one-frame person (0.3.35): a strong person box the second look confirmed, tall enough not to be a bird, not a still object;
            # 0.3.53: or one too large to be re-checked (second_look "size") below SHORT_SIGHTING max_area whose track has a second frame that moved
            if self.cfg.single_min_h > 0 and (self._force is None or self._force[0] != self._tick_t):
                stills = [tr.box for tr in self.person.live(self._tick_t) if tr.still]
                two = lambda b: self.short.moved.get(b, (0, 0.0))
                one = [(float(d["score"]), tuple(d["box"])) for d in detections if d["cls"] == "person"
                       and (d.get("second_look") == "confirmed" or (d.get("second_look") == "size" and _area(d["box"]) < _SS["max_area"]
                                                                    and two(tuple(d["box"]))[0] >= 2 and two(tuple(d["box"]))[1] >= _SS["move_sure"]))
                       and float(d["score"]) >= FAST_SINGLE_SECOND_LOOK and d["box"][3] - d["box"][1] >= self.cfg.single_min_h
                       and all(iou(tuple(d["box"]), sb) <= 0.5 for sb in stills)]
                if one:
                    self._force = (self._tick_t, max(one, key=lambda d: d[0])[1], "single")
                    self._apply_force()
            if short is not None and (self._force is None or self._force[0] != self._tick_t):
                stills = [tr.box for tr in self.person.live(self._tick_t) if tr.still]
                if all(iou(short[1], sb) <= 0.5 for sb in stills):
                    self._force = (self._tick_t, short[1], "short")
                    self._apply_force()
        live = bool(self.person.live(self._tick_t))
        if not live:
            self.confirmed_by = None
        elif self.confirmed_by is None:
            f = self._force
            self.confirmed_by = f[2] if f is not None and f[0] == self._tick_t else "ticks"
        vset = {id(d) for d in detections if d["cls"] in VEHICLES and not d.get("weak") and d["score"] >= (DETECT_THR["vehicle"][d["cls"]] if d["cls"] == "bicycle" else self.cfg.vehicle_thr)}
        others = [tuple(d["box"]) for d in detections if id(d) not in vset]       # people (also in a vehicle), animals, weak vehicles: anything in front
        weak = [(d["cls"], float(d["score"]), tuple(d["box"])) for d in detections
                if d["cls"] in VEHICLES and d["cls"] != "bicycle" and id(d) not in vset and d["score"] >= WEAK_VEHICLE_THR]
        self.vehicle.step(t, vdets, gray, others, weak[:MAX_TRACK_DETS])
        self.animal.step(t, adets, claim if self.cfg.fast_confirm else None)
        self.frames += 1
        return t

    def promotion_state(self, wall_now):
        """What the load shedding needs to know about a camera: is anything about to change status?"""
        if self.last_t is None:
            return {}
        eff = self._tick_t + max(0.0, wall_now - self.wall) * 1000.0
        sn = self.snapshot(wall_now)
        pending = any(not tr.parked and (self.last_t - tr.born_t) < (MOVE_REF_S + 1.0) * 1000.0 for tr in self.vehicle.tracks if self.vehicle._alive(tr, eff))
        return {"person_state": sn["person"]["state"], "animal_state": self.animal.pt.state(eff), "person_hold": sn["person"]["hold_until_ms"],
                "animal_hold": sn["animal"]["hold_until_ms"], "vehicle_pending": pending}

    def snapshot(self, wall_now=None):
        """State as of the last frame, advanced by the server time elapsed since it was received (hold and vehicle expiry never freeze)."""
        t = self.last_t
        if t is None:
            return empty_snapshot()
        eff = self._tick_t + (max(0.0, wall_now - self.wall) * 1000.0 if wall_now is not None else 0.0)     # tick time, like the reference simulation
        p = self.person
        live = p.live(eff)
        state = p.state(eff)
        present = state in ("confirmed", "holding")
        return {
            "t": t,
            "person": {"state": state, "confirmed": present, "present": present, "confirmed_by": self.confirmed_by if present else None,
                       "fast": self.fast.diag if self.cfg.fast_confirm else None,
                       "would_b_ms": self.would_b,
                       "since_ms": int(min(tr.born for tr in live)) if live else None,
                       "last_seen_ms": p.last_seen, "tracks": len(live),
                       "tracks_detail": [{"id": tr.id, "box": [round(v, 4) for v in tr.box], "score": round(float(tr.score), 3), "last_seen_ms": int(tr.last),
                                          "since_ms": int(tr.born), "stationary": bool(tr.still)} for tr in live],
                       "hold_until_ms": int(max(tr.last + p._hold(tr) * 1000.0 for tr in live)) if live else None},
            "vehicle": self.vehicle.snapshot(eff),
            "animal": self.animal.snapshot(eff),
            "session": {"frames": self.frames, "started_ms": self.started_ms, "lookalikes": self.lookalike_hits, "frozen": self.frozen_hits, "scene": self.scene_hits},
        }


def empty_snapshot():
    return {"t": None,
            "person": {"state": "idle", "confirmed": False, "present": False, "confirmed_by": None, "since_ms": None, "last_seen_ms": None, "tracks": 0, "tracks_detail": [],
                       "hold_until_ms": None},
            "vehicle": {"moving": False, "hold_until_ms": None, "tracks": []},
            "animal": {"present": False, "confirmed": False, "hold_until_ms": None, "tracks": []},
            "session": {"frames": 0, "started_ms": None}}


class Registry:
    """Sessions keyed by camera, per-camera config overrides (kept across reset/expiry), TTL sweep, bounded number of cameras. Thread-safe."""

    def __init__(self, defaults=None, max_cameras=64):
        self.defaults = defaults or Config()
        self.max_cameras = max_cameras
        self._sessions = {}
        self._sl = {}            # camera -> second-look cache entries (see secondlook.py)
        self._over = {}          # camera -> (dict of overrides, last touched wall)
        self._spots = {}         # camera -> spots.Spots: known parking spots, kept across sessions (saved by the server)
        self._looks = {}         # camera -> lookalikes.Lookalikes: known look-alikes, kept across sessions (saved by the server)
        self._scene = {}         # camera -> scene.SceneObjects: learnt scene objects, kept across sessions (saved by the server)
        self._next_sweep = 0.0
        self.lock = threading.RLock()

    def _live(self, camera, wall_now):
        s = self._sessions.get(camera)
        if s is not None and wall_now - s.wall > s.cfg.session_ttl_s:
            del self._sessions[camera]
            return None
        return s

    def sweep(self, wall_now):
        """Amortised O(1): the full scan runs at most once a second."""
        with self.lock:
            if wall_now < self._next_sweep:
                return
            self._next_sweep = wall_now + 1.0
            for cam in [c for c, s in self._sessions.items() if wall_now - s.wall > s.cfg.session_ttl_s]:
                del self._sessions[cam]
            for cam in [c for c in self._sl if c not in self._sessions]:
                del self._sl[cam]
            for cam in [c for c, (_, w) in self._over.items() if wall_now - w > OVERRIDE_IDLE_S and c not in self._sessions]:
                del self._over[cam]

    def _admit(self, camera, wall_now):
        if camera in self._sessions or camera in self._over:
            return
        if len(set(self._sessions) | set(self._over)) >= self.max_cameras:
            raise TooManyCameras(camera)

    def count_known(self):
        with self.lock:
            return len(set(self._sessions) | set(self._over))

    def config(self, camera):
        with self.lock:
            return self.defaults.updated(self._over.get(camera, ({}, 0))[0])

    def set_config(self, camera, changes, wall_now=0.0):
        with self.lock:
            self.sweep(wall_now); self._admit(camera, wall_now)
            merged = dict(self._over.get(camera, ({}, 0))[0]); merged.update(changes)
            cfg = self.defaults.updated(merged)       # validates
            self._over[camera] = (merged, wall_now)
            s = self._sessions.get(camera)
            if s is not None:                         # live session adopts the new config (trackers share the object)
                s.cfg = s.person.cfg = s.vehicle.cfg = cfg
                s.animal.set_cfg(cfg)
            return cfg

    def update(self, camera, t_ms, detections, wall_now, claim=None, gray=None):
        with self.lock:
            self.sweep(wall_now)
            s = self._live(camera, wall_now)
            # A frame keeps the camera's overrides alive: their idle clock is the camera's last activity, not the last
            # set_config. Before 0.3.66 it was the latter, and 7 days after the client last posted them the first frame
            # gap longer than the session ttl swept them, leaving the camera on defaults until the next post.
            over = self._over.get(camera)
            if over is not None:
                self._over[camera] = (over[0], wall_now)
            if s is None:
                self._admit(camera, wall_now)
                s = self._sessions[camera] = Session(self.config(camera), wall_now)
            if s.vehicle.spots is None:
                s.vehicle.spots = self._spots.setdefault(camera, SP.Spots())
            if s.lookalikes is None:
                s.lookalikes = self._looks.setdefault(camera, LA.Lookalikes())
            if s.scene is None:
                s.scene = self._scene.setdefault(camera, SC.SceneObjects())
            s.update(t_ms, detections, wall_now, claim, gray)
            return s.snapshot(wall_now)

    def known(self, camera, wall_now):
        with self.lock:
            self.sweep(wall_now)
            return self._live(camera, wall_now) is not None or camera in self._over

    def would_admit(self, camera, wall_now):
        with self.lock:
            self.sweep(wall_now)
            try:
                self._live(camera, wall_now); self._admit(camera, wall_now)
                return True
            except TooManyCameras:
                return False

    def peek(self, camera, wall_now):
        with self.lock:
            self.sweep(wall_now)
            s = self._live(camera, wall_now)
            return s.snapshot(wall_now) if s else empty_snapshot()

    def sl_context(self, camera, wall_now):
        """For the second look (worker thread): boxes of the live tracks per group and a copy of the camera's re-check cache."""
        with self.lock:
            s = self._live(camera, wall_now)
            tracks = {} if s is None else {"person": [tuple(t.box) for t in s.person.tracks], "vehicle": [tuple(t.box) for t in s.vehicle.tracks],
                                           "animal": [tuple(t.box) for t in s.animal.tracks],
                                           "person_conf": [tuple(t.box) for t in s.person.tracks if t.conf],            # confirmed tracks only
                                           "animal_conf": [tuple(t.box) for t in s.animal.tracks] if s.animal.pt.live(s.animal._tick_t or 0) else []}
            return {"tracks": tracks, "cache": list(self._sl.get(camera, [])), "promo": {} if s is None else s.promotion_state(wall_now)}

    def sl_store(self, camera, cache, wall_now):
        with self.lock:
            if cache:
                self._sl[camera] = cache[-16:]
            else:
                self._sl.pop(camera, None)

    def spots_describe(self, camera):
        with self.lock:
            sp = self._spots.get(camera)
            return [] if sp is None else sp.describe()

    def spots_forget(self, camera):
        with self.lock:
            sp = self._spots.get(camera)
            if sp is None or not sp.items:
                return False
            sp.items = []
            sp.dirty = True
            return True

    def spots_dirty(self):
        """{camera: exported spots} of the cameras whose spots changed since the last call (the server writes them)."""
        with self.lock:
            out = {}
            for cam, sp in self._spots.items():
                if sp.dirty:
                    out[cam] = sp.export()
                    sp.dirty = False
            return out

    def spots_restore(self, camera, data):
        with self.lock:
            sp = self._spots[camera] = SP.Spots.restore(data)
            s = self._sessions.get(camera)
            if s is not None:
                s.vehicle.spots = sp

    def lookalike_add(self, camera, eid, group, box, sig, look_only=False, model=None):
        with self.lock:
            return self._looks.setdefault(camera, LA.Lookalikes()).add(eid, group, box, sig, look_only, model)

    def lookalike_remove(self, camera, eid):
        with self.lock:
            la = self._looks.get(camera)
            return la is not None and la.remove(eid)

    def lookalike_known(self, camera, eid):
        with self.lock:
            la = self._looks.get(camera)
            return la is not None and la.known(eid)

    def lookalikes_describe(self, camera):
        with self.lock:
            la = self._looks.get(camera)
            return [] if la is None else la.describe()

    def lookalikes_forget(self, camera):
        with self.lock:
            la = self._looks.get(camera)
            if la is None or not la.items:
                return False
            la.items = []
            la.dirty = True
            return True

    def lookalikes_dirty(self):
        with self.lock:
            out = {}
            for cam, la in self._looks.items():
                if la.dirty:
                    out[cam] = la.export()
                    la.dirty = False
            return out

    def lookalikes_restore(self, camera, data):
        with self.lock:
            la = self._looks[camera] = LA.Lookalikes.restore(data)
            s = self._sessions.get(camera)
            if s is not None:
                s.lookalikes = la

    def scene_describe(self, camera):
        with self.lock:
            sc = self._scene.get(camera)
            return ([], []) if sc is None else (sc.describe(), sc.learning())

    def scene_forget(self, camera):
        with self.lock:
            sc = self._scene.get(camera)
            if sc is None or not (sc.items or sc.cands):
                return False
            sc.items, sc.cands, sc.dirty = [], [], True
            return True

    def scene_dirty(self):
        with self.lock:
            out = {}
            for cam, sc in self._scene.items():
                if sc.dirty:
                    out[cam] = sc.export()
                    sc.dirty = False
            return out

    def scene_restore(self, camera, data):
        with self.lock:
            sc = self._scene[camera] = SC.SceneObjects.restore(data)
            s = self._sessions.get(camera)
            if s is not None:
                s.scene = sc

    def reset(self, camera, wall_now=None, keep_vehicles=True):
        """Fresh episode: person, animal and fast-confirm state start over. Still and parked vehicle tracks are scene, not episode: with
        keep_vehicles they move to the new session (look, spot and parked state intact), so a camera trigger does not drop a parked car
        until the detector finds it again. keep_vehicles=False clears everything (the analysed view changed)."""
        with self.lock:
            self._sl.pop(camera, None)
            old = self._sessions.pop(camera, None)
            if old is None:
                return False
            if keep_vehicles and old.last_t is not None:
                eff = old._tick_t + (max(0.0, wall_now - old.wall) * 1000.0 if wall_now is not None else 0.0)
                kept = [tr for tr in old.vehicle.tracks if not tr.moving and old.vehicle._alive(tr, eff)]
                if kept:
                    s = self._sessions[camera] = Session(old.cfg, old.wall)
                    s.vehicle.tracks, s.vehicle.nid, s.vehicle.spots = kept, old.vehicle.nid, old.vehicle.spots
                    s.lookalikes = old.lookalikes
                    s.scene = old.scene
            return True

    def listing(self, wall_now):
        with self.lock:
            self.sweep(wall_now)
            out = []
            for cam in sorted(self._sessions):
                s = self._live(cam, wall_now)
                if s is None:
                    continue
                sn = s.snapshot(wall_now)
                out.append({"camera": cam, "t": sn["t"], "person_state": sn["person"]["state"], "present": sn["person"]["present"],
                            "vehicle_moving": sn["vehicle"]["moving"], "frames": s.frames, "age_s": round(wall_now - s.wall, 1)})
            return out

    def count(self, wall_now):
        with self.lock:
            self.sweep(wall_now)
            return sum(1 for c in list(self._sessions) if self._live(c, wall_now) is not None)
