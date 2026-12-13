"""Scene objects (0.3.67). PURE: no I/O, no clock reads (callers pass frame times); the server loads and saves the exported state.

A bag on a balcony scored as a cat, a garden gnome or a sofa scored as a person: the detector is sure, the object never moves, and every
heartbeat or pixel-gate episode confirmed it again (live 29 Nov - 13 Dec: 202 nightly "cat" episodes on one camera, a gnome every sunny
afternoon). The frozen rule (0.3.65) only sees one episode and only people; the look-alikes (0.3.31) need the user's labels. This learns
such objects by itself, from what the camera shows:

- A CANDIDATE is a person/animal box with its look (shape.signature). A later detection of the same group at the same place (IoU >= `iou`)
  with the same look (>= `thr`) is the same candidate seen again.
  (The look test, not the duration, is what keeps real people out: people at a doorway repeat its box, never its look.)
- Its clock RESTARTS whenever something at that place looks like a living thing doing what objects never do: a detection of the group that
  overlaps it but moved (`moved_iou` <= IoU < `iou`), a detection at its place with a different look (someone in front of it), or a frame
  where the camera's own AI says person (person group) / animal (animal group). Real people shift within minutes; a bin does not.
- A candidate seen unchanged for `learn_s` (15 min) (at least `min_hits` sightings, never more than `stale_s` apart) becomes a SCENE OBJECT. From then
  on a detection at its place with its look is marked `scene` and kept from the trackers, whatever its score: it never starts or confirms.
  A person in front of it changes the look, so the match fails and the person counts.
- A scene object keeps up to `max_looks` looks (day and IR, low sun): a new look of the same place becomes one when it too is seen unchanged
  for `learn_s`. Objects not seen for `forget_s` are forgotten (the bag was taken in), so nothing ever needs maintaining.

15 minutes, not an hour: only a NEW object's first appearance still alerts, and a person sitting still that long was already
announced when they arrived (arriving is moving); everything alive at the place restarts the clock whatever its length.

Measured on 14 days of live episodes (29 Nov - 13 Dec, 1633 confirmed person/animal episodes, best frames): the same place an hour or more
apart with look >= 0.85 caught the bag 197/200, the garden-side object 41/41 and the gnome, the bin and the fryer; real people at the same
doorway scored 0.72-0.78 at most (0 of 108 at >= 0.85).
"""
import shape as SH
from defaults import SCENE
from geom import iou

GROUPS = ("person", "animal")


def _area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


class _Cand:
    __slots__ = ("group", "box", "sig", "first_t", "last_t", "hits")


class SceneObjects:
    """The scene objects of one camera: items = [{"group", "box", "looks": [sig], "learnt_t", "last_t"}] plus in-memory candidates."""

    def __init__(self):
        self.items = []
        self.cands = []
        self.dirty = False

    # ---------------------------------------------------------------- matching

    def match(self, group, box, sig):
        """The scene object of `group` at `box` whose look matches `sig` (>= SCENE["thr"]), or None."""
        if sig is None:
            return None
        best, bs = None, SCENE["thr"]
        for e in self.items:
            if e["group"] != group or iou(box, e["box"]) < SCENE["iou"]:
                continue
            s = max(SH.similarity(sig, lk) for lk in e["looks"])
            if s >= bs:
                best, bs = e, s
        return best

    def observe(self, t, dets, claim=None):
        """One frame. dets: [(group, box, sig)] of the person/animal detections (sig None = too small to compare). Returns the indexes of
        the detections that are scene objects. Updates the candidates and learns new objects; never raises on odd input."""
        if not SCENE["enabled"]:
            return set()
        hits, seen_cands = set(), set()
        for i, (g, box, sig) in enumerate(dets):
            if g not in GROUPS:
                continue
            e = self.match(g, box, sig)
            if e is not None:
                hits.add(i)
                if t - e["last_t"] > 60_000:                       # saved about once a minute while it is seen, not every frame
                    self.dirty = True
                e["last_t"] = max(e["last_t"], t)
                continue
            if sig is None or _area(box) > SCENE["max_area"]:
                continue
            c = self._cand_at(g, box, sig)
            if c is None:
                if len(self.cands) >= SCENE["max_cands"]:
                    self.cands.sort(key=lambda c: c.last_t)
                    self.cands.pop(0)
                c = _Cand(); c.group, c.box, c.sig, c.first_t, c.last_t, c.hits = g, tuple(box), sig, t, t, 1
                self.cands.append(c)
            else:
                if t - c.last_t > SCENE["stale_s"] * 1000.0:
                    c.first_t, c.hits = t, 0                       # a gap too long: it starts over (it may have been moved and brought back)
                c.last_t, c.hits = t, c.hits + 1
            seen_cands.add(id(c))
        # restarts: anything alive at a candidate's place
        for c in self.cands:
            if claim is not None and claim == c.group:
                c.first_t, c.hits = t, 0
                continue
            if id(c) in seen_cands:
                continue
            for g, box, sig in dets:
                if g != c.group:
                    continue
                o = iou(box, c.box)
                if o >= SCENE["moved_iou"] and (o < SCENE["iou"] or sig is None or SH.similarity(sig, c.sig) < SCENE["thr"]):
                    c.first_t, c.hits = t, 0
                    break
        # learning and expiry
        for c in list(self.cands):
            if c.hits >= SCENE["min_hits"] and c.last_t - c.first_t >= SCENE["learn_s"] * 1000.0:
                self._learn(c)
                self.cands.remove(c)
            elif t - c.last_t > SCENE["stale_s"] * 1000.0:
                self.cands.remove(c)
        self.expire(t)
        return hits

    def _cand_at(self, group, box, sig):
        best, bs = None, SCENE["thr"]
        for c in self.cands:
            if c.group == group and iou(box, c.box) >= SCENE["iou"]:
                s = SH.similarity(sig, c.sig)
                if s >= bs:
                    best, bs = c, s
        return best

    def _learn(self, c):
        for e in self.items:
            if e["group"] == c.group and iou(c.box, e["box"]) >= SCENE["iou"]:
                e["looks"].append(c.sig)
                del e["looks"][:-SCENE["max_looks"]]
                e["last_t"] = max(e["last_t"], c.last_t)
                self.dirty = True
                return e
        if len(self.items) >= SCENE["max"]:
            self.items.sort(key=lambda e: e["last_t"])
            self.items.pop(0)
        e = {"group": c.group, "box": c.box, "looks": [c.sig], "learnt_t": c.last_t, "last_t": c.last_t}
        self.items.append(e)
        self.dirty = True
        return e

    def expire(self, t):
        lim = SCENE["forget_s"] * 1000.0
        n = len(self.items)
        self.items = [e for e in self.items if t - e["last_t"] <= lim]
        if len(self.items) != n:
            self.dirty = True

    # ---------------------------------------------------------------- state

    def describe(self):
        return [{"group": e["group"], "box": [round(v, 4) for v in e["box"]], "looks": len(e["looks"]), "learnt_ms": int(e["learnt_t"]),
                 "last_seen_ms": int(e["last_t"])} for e in self.items]

    def learning(self):
        return [{"group": c.group, "box": [round(v, 4) for v in c.box], "since_ms": int(c.first_t), "last_seen_ms": int(c.last_t), "hits": c.hits}
                for c in self.cands if c.hits]

    def export(self):
        return [{"group": e["group"], "box": [round(v, 4) for v in e["box"]], "looks": [SH.encode(lk) for lk in e["looks"]],
                 "learnt_t": int(e["learnt_t"]), "last_t": int(e["last_t"])} for e in self.items]

    @classmethod
    def restore(cls, data):
        out = cls()
        for d in data or []:
            try:
                box = tuple(float(v) for v in d["box"])
                looks = [lk for lk in (SH.decode(x) for x in d["looks"]) if lk.size == SH.SIG_W * SH.SIG_H]
                if d["group"] in GROUPS and len(box) == 4 and looks:
                    out.items.append({"group": d["group"], "box": box, "looks": looks[-SCENE["max_looks"]:],
                                      "learnt_t": float(d.get("learnt_t", d["last_t"])), "last_t": float(d["last_t"])})
            except (KeyError, TypeError, ValueError):
                continue
        del out.items[SCENE["max"]:]
        out.dirty = len(out.items) != len(data or [])
        return out
