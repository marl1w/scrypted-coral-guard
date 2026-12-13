"""0.3.69 training-dataset store (dataset.py): capture limits, eviction, uploads, export filters, auth, and nothing written when disabled;
0.3.70 day / night of empty frames (sun position, strict monochrome) and the re-sort of stored tags."""
import http.client, io, json, os, tarfile, tempfile
import cv2, numpy as np
import pytest
import dataset as DSM
from dataset import Dataset
from defaults import DATASET as DS
from boxlib import Box, BASE, NOW, TOKEN, jpeg, person_item

DAY = 86400_000


def img(seed, color=True, w=320, h=240):
    """A distinct JPEG per seed; color=False gives a grey (infrared-like) frame."""
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
    if not color:
        a[:] = a[..., :1]
    else:
        a[..., 0] //= 4                                                      # strongly coloured
    return cv2.imencode(".jpg", a)[1].tobytes()


def person(score=0.9, box=(0.4, 0.3, 0.5, 0.8), **marks):
    return {"cls": "person", "group": "person", "score": score, "box": list(box), **marks}


class Clock:
    def __init__(self, t=NOW):
        self.t = t

    def __call__(self):
        return self.t


def store(tmp_path, max_bytes=10 ** 9, clock=None):
    return Dataset(str(tmp_path / "ds"), max_bytes, True, clock=clock or Clock())


def files(root):
    out = []
    for d, _, fs in os.walk(root):
        out += [os.path.relpath(os.path.join(d, f), root) for f in fs]
    return sorted(out)


# ---------------- capture limits ----------------
def test_person_visit_keeps_best_plus_extras_and_daily_cap(tmp_path):
    c = Clock()
    ds = store(tmp_path, clock=c)
    try:
        seed = 0
        for visit in range(DS["person_per_day"]):                        # far more frames offered than the cap allows
            for k in range(8):
                seed += 1
                ds.offer("cam_a", BASE + visit * 60_000 + k * 1000, img(seed), [person(0.6 + k * 0.04)], {"present": True})
            ds.offer("cam_a", BASE + visit * 60_000 + 30_000, img(10_000 + visit), [], {"present": False})
            ds.drain()                                                      # the work queue is bounded: a test burst must not overflow it
        rows = ds.select(kind="person")
        assert len(rows) == DS["person_per_day"]                          # the daily cap, not 40 visits x 3
        first = [r for r in rows if r["ts"] < BASE + 60_000]
        assert len(first) == 1 + DS["person_extra"]
        assert max(first, key=lambda r: r["ts"])["notes"].startswith("best")       # the strongest frame (last, 0.88) is the best
        assert all(r["label_source"] == "verifier" and r["source"] == "verifier" for r in rows)
        with open(os.path.join(ds.root, "labels", rows[0]["id"] + ".txt")) as f:
            assert f.read().startswith("0 0.450000 0.550000 0.100000 0.500000")
        ds.offer("cam_a", BASE + DAY, img(99_999), [person()], {"present": True})   # still the same day on the server clock: nothing
        ds.offer("cam_a", BASE + DAY + 1, img(99_998), [], {"present": False})
        ds.drain()
        assert len(ds.select(kind="person")) == DS["person_per_day"]
        c.t += DAY                                                          # next day: room again
        ds.offer("cam_a", BASE + 2 * DAY, img(99_997), [person()], {"present": True})
        ds.offer("cam_a", BASE + 2 * DAY + 1, img(99_996), [], {"present": False})
        ds.drain()
        assert len(ds.select(kind="person")) == DS["person_per_day"] + 1
    finally:
        ds.stop()


def test_visit_ends_when_the_camera_goes_silent(tmp_path):
    c = Clock()
    ds = store(tmp_path, clock=c)
    try:
        ds.offer("cam_a", BASE, img(1), [person()], {"present": True})
        ds.drain()
        assert ds.select() == []
        c.t += DS["visit_idle_s"] * 1000 + 1
        ds.drain()
        assert len(ds.select(kind="person")) == 1
    finally:
        ds.stop()


def test_negatives_rate_limited_and_labelled_without_the_left_out_box(tmp_path):
    ds = store(tmp_path)
    try:
        car = {"cls": "car", "group": "vehicle", "score": 0.8, "box": [0.0, 0.5, 0.3, 0.9]}
        for k in range(200):                                                 # a frozen bin all night, 1 frame a minute
            ds.offer("cam_a", BASE + k * 60_000, img(k), [person(0.9, frozen=True), car], {"present": False})
        for k in range(200):
            ds.offer("cam_b", BASE + k * 60_000, img(1000 + k), [person(0.9, scene=True)], {"present": False})
        ds.offer("cam_c", BASE, img(5000), [person(0.2, lookalike=0.9)], {"present": False})     # too weak to teach anything
        ds.drain()
        a, b = ds.select(camera="cam_a"), ds.select(camera="cam_b")
        assert len(a) == DS["negative_per_day"] and all(r["kind"] == "negative" for r in a)    # 200 min / 10 min gap > cap
        assert len(b) == DS["negative_per_day"] and all(r["kind"] == "scene_object" for r in b)
        assert [r["kind"] for r in ds.select(camera="cam_c")] == ["empty"]          # a 0.2 box is nothing: an empty sample at most
        assert a[0]["dropped"][0]["why"] == "frozen" and a[0]["label_source"] == "model"
        with open(os.path.join(ds.root, "labels", a[0]["id"] + ".txt")) as f:
            assert f.read().split()[0] == "2"                                 # the car only, never the frozen box
    finally:
        ds.stop()


def test_empty_frames_sampled_per_day_and_light(tmp_path):
    ds = store(tmp_path)
    try:
        for k in range(48):                                                  # every 30 min for a day, day and night frames alternating by hour
            ds.offer("cam_a", BASE + k * 1_800_000, img(k, color=(k // 2) % 2 == 0), [], {"present": False})
        ds.drain()
        rows = ds.select(kind="empty")
        lights = sorted(r["light"] for r in rows)
        assert lights == ["day"] * DS["empty_per_day"]["day"] + ["night"] * DS["empty_per_day"]["night"]
        ds.offer("cam_a", BASE + 100 * 3_600_000, img(777), [{"cls": "car", "group": "vehicle", "score": 0.3, "box": [0, 0, .1, .1]}], {"present": False})
        ds.drain()
        assert len(ds.select(kind="empty")) == len(rows)                     # a box at 0.25+ is not empty
    finally:
        ds.stop()


# ---------------- day / night (0.3.70) ----------------
import datetime as _dt
import sun as SUN

LOC = (45.0, 9.0)                                                        # a generic place in the tests, nobody's home


def utc(*a):
    return int(_dt.datetime(*a, tzinfo=_dt.timezone.utc).timestamp() * 1000)


def grey_daylight(seed, quality=90, tint=(5, 0, -3)):
    """An overcast winter scene: grey, low contrast, per-pixel noise, and the small consistent tint (R, G, B levels) real daylight keeps."""
    rng = np.random.default_rng(seed)
    h, w = 480, 640
    base = np.linspace(80, 170, w)[None, :] + np.linspace(-20, 20, h)[:, None] + rng.normal(0, 8, (h, w))
    a = np.stack([base + tint[2], base + tint[1], base + tint[0]], -1) + rng.normal(0, 1.5, (h, w, 3))   # BGR
    return cv2.imencode(".jpg", a.clip(0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


def infrared(seed, quality=90):
    """An infrared frame: one grey channel copied to R, G and B (what the camera's encoder writes), any content."""
    rng = np.random.default_rng(seed)
    g = (np.linspace(30, 200, 640)[None, :] + rng.normal(0, 12, (480, 640))).clip(0, 255).astype(np.uint8)
    return cv2.imencode(".jpg", np.repeat(g[..., None], 3, -1), [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


def mean_chroma(jpeg):
    """The 0.3.69 measure (mean channel difference of the 1/8 decode; night below 6)."""
    f = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_REDUCED_COLOR_8).astype(np.int16)
    return (np.abs(f[..., 0] - f[..., 1]).mean() + np.abs(f[..., 1] - f[..., 2]).mean()) / 2.0


def test_grey_daylight_is_day_and_infrared_is_night_by_the_image_alone():
    for q in (75, 90, 95):
        for seed in range(3):
            day, ir = grey_daylight(seed, q), infrared(seed, q)
            assert mean_chroma(day) < 6.0                                  # 0.3.69 called this frame night
            assert DSM.mono_share(day) < 0.5 and DSM.light_of(day) == "day"
            assert DSM.mono_share(ir) >= 0.99 and DSM.light_of(ir) == "night"
    assert DSM.light_of(b"\xff\xd8 not a jpeg") is None


def test_sun_decides_when_the_location_is_set():
    noon, midnight = utc(2026, 12, 13, 11, 0), utc(2026, 12, 13, 22, 0)
    colour = img(5)
    assert DSM.light_of(grey_daylight(1), noon, LOC) == "day"
    assert DSM.light_of(colour, midnight, LOC) == "night"                 # dark: a colour night view with lights on is still night
    assert DSM.light_of(colour, midnight) == "day"                        # without a location only the image decides
    assert DSM.light_of(infrared(1), noon, LOC) == "night"                # infrared at noon (a dark corner): monochrome still wins
    dusk = SUN.sun_times(noon, *LOC, depression=6.0)[1]                   # civil dusk: night starts there, not at sunset
    assert DSM.light_of(colour, int(dusk - 120_000), LOC) == "day" and DSM.light_of(colour, int(dusk + 120_000), LOC) == "night"


def hm(ms):
    return _dt.datetime.fromtimestamp(ms / 1000, _dt.timezone.utc).strftime("%H:%M")


def near(ms, expect_hm, minutes=5):
    h, m = map(int, expect_hm.split(":"))
    ref = ms - ms % DAY + (h * 60 + m) * 60_000
    return abs(ms - ref) <= minutes * 60_000


def test_sun_times_match_the_almanac():
    # London (51.5074 N, 0.1278 W), almanac times in UTC: midsummer 03:43 / 20:21, midwinter 08:04 / 15:53
    for day, rise, set_ in ((utc(2026, 6, 21, 12), "03:43", "20:21"), (utc(2026, 12, 21, 12), "08:04", "15:53")):
        r, s_ = SUN.sun_times(day, 51.5074, -0.1278)
        assert near(r, rise) and near(s_, set_), (hm(r), hm(s_))
    # 45.0 N 9.0 E: the Milan almanac (05:34 / 21:15 CEST on 21 June) moved to this point, and 13 December
    r, s_ = SUN.sun_times(utc(2026, 6, 21, 12), *LOC)
    assert near(r, "03:37") and near(s_, "19:14"), (hm(r), hm(s_))
    r, s_ = SUN.sun_times(utc(2026, 12, 13, 12), *LOC)
    assert near(r, "06:53") and near(s_, "15:42"), (hm(r), hm(s_))
    for t in (r, s_):                                                     # self-consistent: the sun's centre 0.833 deg down at both
        assert abs(SUN.elevation(t, *LOC) + 0.833) < 0.05
    assert SUN.elevation(utc(2026, 12, 13, 11, 24), *LOC) > 20 and SUN.elevation(utc(2026, 12, 13, 23, 24), *LOC) < -60
    assert SUN.sun_times(utc(2026, 6, 21, 12), 78.2, 15.6) is None       # polar day: no sunrise
    assert SUN.elevation(utc(2026, 6, 21, 23), 78.2, 15.6) > 0           # ... and the sun is up at midnight


def test_stored_empty_tags_are_redone_once_at_start(tmp_path):
    noon = utc(2026, 12, 13, 11, 0)
    ds = Dataset(str(tmp_path / "ds"), 10 ** 9, True, clock=Clock(noon + 3_600_000), start=False)    # no worker: nothing re-sorted yet
    try:
        ids = []
        for k in range(3):                                                # what 0.3.69 wrote: grey midday frames tagged night
            st, rid = ds.add(grey_daylight(10 + k), {"camera": "cam_a", "ts": noon + k * 600_000, "source": "verifier", "kind": "empty",
                                                      "label_source": "model", "light": "night"}, [])
            ids.append(rid)
        st, ir_id = ds.add(infrared(20), {"camera": "cam_a", "ts": noon, "source": "verifier", "kind": "empty", "label_source": "model",
                                          "light": "night"}, [])
    finally:
        ds.stop()
    assert not os.path.exists(tmp_path / "ds" / "light.json")             # the state before 0.3.70: no marker
    mf = tmp_path / "ds" / "manifest.jsonl"
    before = mf.read_text().count("\n")
    for loc in (LOC, LOC):                                                # the second start with the same rule and place does nothing
        ds = Dataset(str(tmp_path / "ds"), 10 ** 9, True, clock=Clock(noon + 3_600_000), location=loc)
        try:
            ds.drain()
            assert [ds.get(i)["light"] for i in ids] == ["day"] * 3 and ds.get(ir_id)["light"] == "night"
            day = DSM.day_of(noon + 3_600_000)
            assert ds.daily[("cam_a", day, "empty_day")] == 3 and ds.daily[("cam_a", day, "empty_night")] == 1
            assert ds.stats()["day_night"] == "sun+infrared"
        finally:
            ds.stop()
        assert mf.read_text().count("\n") == before + 3                  # one update line per changed frame, once
    ds = Dataset(str(tmp_path / "ds"), 10 ** 9, True, clock=Clock(noon + 3_600_000))
    try:                                                                  # the replayed manifest keeps the fixed tags
        assert [ds.get(i)["light"] for i in ids] == ["day"] * 3
    finally:
        ds.stop()


# ---------------- eviction ----------------
def test_eviction_oldest_empties_first_never_human(tmp_path):
    one = len(img(0)) + 40
    ds = store(tmp_path, max_bytes=int(one * 6.5))
    try:
        ids = {}
        for k, (kind, src) in enumerate([("person", "human"), ("empty", "model"), ("empty", "human"), ("negative", "model"), ("person", "verifier"), ("empty", "model")]):
            st, ids[k] = ds.add(img(k), {"camera": "cam_a", "ts": BASE + k, "source": "upload", "kind": kind, "label_source": src}, [(0, .5, .5, .1, .1)] if kind == "person" else [])
            assert st == "added"
        st, new = ds.add(img(100), {"camera": "cam_a", "ts": BASE + 100, "source": "upload", "kind": "person", "label_source": "model"}, [])
        assert st == "added"
        assert ids[1] not in ds.rows                                         # the oldest non-human empty went first
        assert all(ids[k] in ds.rows for k in (0, 2, 3, 4, 5))
        for k in range(101, 120):                                            # keep pushing: everything non-human goes, humans stay
            ds.add(img(k), {"camera": "cam_a", "ts": BASE + k, "source": "upload", "kind": "person", "label_source": "human"}, [])
        assert ids[0] in ds.rows and ids[2] in ds.rows
        assert all(r["label_source"] == "human" for r in ds.rows.values())
        assert ds.bytes <= ds.max_bytes
        assert ds.counters["skipped_full"] > 0                               # full of human frames: new ones are refused, not humans evicted
        assert set(files(os.path.join(ds.root, "images"))) == {i + ".jpg" for i in ds.rows}
    finally:
        ds.stop()


def test_manifest_replays_after_restart_and_survives_a_torn_line(tmp_path):
    ds = store(tmp_path)
    _, a = ds.add(img(1), {"camera": "cam_a", "ts": BASE, "source": "nvr", "kind": "person", "label_source": "model"}, [(0, .5, .5, .2, .2)])
    _, b = ds.add(img(2), {"camera": "cam_a", "ts": BASE, "source": "nvr", "kind": "empty", "label_source": "model"}, [])
    ds.relabel(a, {"labels": "0 0.5 0.5 0.3 0.3\n"})
    ds.delete(b)
    ds.stop()
    with open(os.path.join(ds.root, "manifest.jsonl"), "ab") as f:
        f.write(b'{"op":"add","id":"tor')
    ds2 = store(tmp_path)
    try:
        assert list(ds2.rows) == [a] and ds2.rows[a]["label_source"] == "human"
        assert ds2.add(img(2), {"camera": "cam_a", "ts": BASE, "source": "nvr", "kind": "empty", "label_source": "model"}, [])[0] == "deleted"
        assert ds2.bytes == ds2.rows[a]["bytes"]
    finally:
        ds2.stop()


# ---------------- HTTP ----------------
def make_tar(items, manifest=True, gz=False):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz" if gz else "w") as t:
        def put(name, data):
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            t.addfile(ti, io.BytesIO(data))
        rows = []
        for name, data, labels, row in items:
            put(f"images/{name}.jpg", data)
            if labels is not None:
                put(f"labels/{name}.txt", labels.encode())
            rows.append({"file": name, **row})
        if manifest:
            put("manifest.jsonl", "".join(json.dumps(r) + "\n" for r in rows).encode())
    return buf.getvalue()


def raw(b, method, path, body=None, headers=None, auth=True):
    h = dict(headers or {})
    if auth:
        h["X-Verifier-Token"] = TOKEN
    c = http.client.HTTPConnection("127.0.0.1", b.port, timeout=30)
    c.request(method, path, body=body, headers=h)
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, data, r


@pytest.fixture
def dbox(tmp_path):
    b = Box({"dataset_enabled": True, "dataset_root": str(tmp_path / "ds")})
    yield b
    b.app.dataset.stop()
    b.close()


def test_disabled_by_default_writes_nothing(tmp_path):
    root = tmp_path / "ds"
    b = Box({"dataset_root": str(root), "fast_confirm": True}, items=[person_item()])
    try:
        assert b.app.dataset.enabled is False
        for k in range(6):
            assert b.frame("cam_a", BASE + k * 1000)[0] == 200
        b.now += 120_000
        b.app.dataset.drain()
        assert not root.exists()
        st, body = b.req("GET", "/v1/dataset")
        assert st == 200 and body["enabled"] is False and body["reason"] == "disabled" and body["items"] == []
        st, _, _ = raw(b, "POST", "/v1/dataset/upload", make_tar([("a", img(1), "", {})]), {"Content-Type": "application/x-tar"})
        assert st == 503
        assert not root.exists()
    finally:
        b.close()


def test_auth_required_on_every_dataset_route(dbox):
    for method, path in (("GET", "/v1/dataset"), ("GET", "/v1/dataset/export"), ("POST", "/v1/dataset/upload"),
                         ("POST", "/v1/dataset/" + "0" * 20), ("DELETE", "/v1/dataset/" + "0" * 20), ("GET", "/v1/dataset/" + "0" * 20 + ".jpg")):
        st, _, _ = raw(dbox, method, path, b"x" if method == "POST" else None, {"X-Ingress-Path": "/api/hassio_ingress/x"}, auth=False)
        assert st == 401, (method, path)
    assert raw(dbox, "DELETE", "/v1/cameras/cam_a/config")[0] == 405         # DELETE exists for dataset frames only


def test_upload_is_idempotent_by_sha256(dbox):
    a, b_, c = img(1), img(2), img(3)
    tar = make_tar([("a", a, "0 0.5 0.5 0.2 0.4\n", {"camera": "cam_a", "ts": BASE, "source": "nvr", "label_source": "human"}),
                    ("b", b_, "", {"source": "journal", "kind": "empty"}),
                    ("c", c, "9 0.5 0.5 2 0.4\n", {}),                         # bad coordinates: rejected, never stored
                    ("d", b"not a jpeg", "", {})])
    st, data, _ = raw(dbox, "POST", "/v1/dataset/upload", tar, {"Content-Type": "application/x-tar"})
    rep = json.loads(data)
    assert st == 200 and rep["added"] == 2 and rep["rejected"] == 2 and rep["duplicates"] == 0, rep
    st, data, _ = raw(dbox, "POST", "/v1/dataset/upload", tar, {"Content-Type": "application/x-tar"})
    rep = json.loads(data)
    assert rep["added"] == 0 and rep["duplicates"] == 2, rep
    st, body = dbox.req("GET", "/v1/dataset")
    assert body["frames"] == 2 and body["by_label_source"] == {"human": 1, "model": 1}
    # the same image renamed, gzipped, without a manifest: still a duplicate
    st, data, _ = raw(dbox, "POST", "/v1/dataset/upload", make_tar([("zz", a, "0 0.5 0.5 0.2 0.4\n", {})], manifest=False, gz=True))
    assert json.loads(data)["duplicates"] == 1
    # a human label replaces a model one, never the other way round
    tar2 = make_tar([("b", b_, "0 0.1 0.1 0.1 0.1\n", {"label_source": "human"})])
    assert json.loads(raw(dbox, "POST", "/v1/dataset/upload", tar2)[1])["updated"] == 1
    st, body = dbox.req("GET", "/v1/dataset")
    assert body["frames"] == 2 and body["by_label_source"] == {"human": 2}
    st, data, _ = raw(dbox, "POST", "/v1/dataset/upload", b"definitely not a tar")
    assert st == 400
    assert os.listdir(os.path.join(dbox.app.dataset.root, "tmp")) == []      # the streamed body never stays behind


def test_export_filters_and_round_trip(dbox, tmp_path):
    ds = dbox.app.dataset
    for k, (cam, kind, split) in enumerate([("cam_a", "person", "train"), ("cam_a", "empty", "train"), ("cam_b", "person", "val"), ("cam_b", "negative", "test")]):
        ds.add(img(k), {"camera": cam, "ts": BASE + k, "source": "nvr", "kind": kind, "label_source": "model", "split": split},
               [(0, .5, .5, .2, .2)] if kind == "person" else [])
        dbox.now += 1000

    def export(q=""):
        st, data, r = raw(dbox, "GET", "/v1/dataset/export" + q)
        assert st == 200 and r.getheader("Content-Type") == "application/x-tar"
        with tarfile.open(fileobj=io.BytesIO(data)) as t:
            names = t.getnames()
            man = [json.loads(l) for l in t.extractfile("manifest.jsonl").read().splitlines()]
        assert "data.yaml" in names
        assert sorted(n for n in names if n.startswith("images/")) == sorted(f"images/{r['id']}.jpg" for r in man)
        assert sorted(n for n in names if n.startswith("labels/")) == sorted(f"labels/{r['id']}.txt" for r in man)
        return man, data
    man, full = export()
    assert len(man) == 4
    assert [(r["camera"], r["kind"]) for r in export("?kind=person")[0]] == [("cam_a", "person"), ("cam_b", "person")]
    assert [r["kind"] for r in export("?camera=cam_b&split=test")[0]] == ["negative"]
    assert len(export(f"?since={NOW + 2000}")[0]) == 2                      # since = added or last changed
    assert raw(dbox, "GET", "/v1/dataset/export?kind=cat")[0] == 400
    # the export uploads into another store as the same frames
    other = Box({"dataset_enabled": True, "dataset_root": str(tmp_path / "other")})
    try:
        rep = json.loads(raw(other, "POST", "/v1/dataset/upload", full)[1])
        assert rep["added"] == 4
        assert {r["id"]: (r["kind"], r["split"], r["camera"]) for r in other.app.dataset.select()} == \
               {r["id"]: (r["kind"], r["split"], r["camera"]) for r in ds.select()}
    finally:
        other.app.dataset.stop()
        other.close()


def test_relabel_and_delete_one_frame(dbox):
    ds = dbox.app.dataset
    _, rid = ds.add(img(1), {"camera": "cam_a", "ts": BASE, "source": "verifier", "kind": "negative", "label_source": "model"}, [])
    st, _, _ = raw(dbox, "POST", f"/v1/dataset/{rid}", b'{"labels": [["person", 0.5, 0.5, 0.2, 0.6]], "kind": "person"}', {"Content-Type": "application/json"})
    assert st == 200
    st, r = dbox.req("GET", f"/v1/dataset/{rid}")
    assert r["label_source"] == "human" and r["kind"] == "person" and r["labels"] == [[0, 0.5, 0.5, 0.2, 0.6]]
    st, data, _ = raw(dbox, "GET", f"/v1/dataset/{rid}.jpg")
    assert st == 200 and data == img(1)
    assert raw(dbox, "POST", f"/v1/dataset/{rid}", b'{"labels": "0 1.5 0.5 0.2 0.6"}', {"Content-Type": "application/json"})[0] == 400
    assert raw(dbox, "DELETE", f"/v1/dataset/{rid}")[0] == 200
    assert raw(dbox, "DELETE", f"/v1/dataset/{rid}")[0] == 404
    assert not os.path.exists(os.path.join(ds.root, "images", rid + ".jpg"))
    rep = json.loads(raw(dbox, "POST", "/v1/dataset/upload", make_tar([("a", img(1), "", {})]))[1])
    assert rep["deleted"] == 1 and rep["added"] == 0                         # a deleted frame never comes back


def test_ingress_reaches_the_review_routes_only_and_never_sees_the_token(dbox):
    """0.4.0: the sidebar page (HA ingress, the Supervisor gateway + X-Ingress-Path) lists, views, relabels and deletes frames without the
    token; the bulk export/upload, the frame path and metrics stay token only; the same header from anywhere else is still 401."""
    ds = dbox.app.dataset
    _, rid = ds.add(img(1), {"camera": "cam_a", "ts": BASE, "source": "verifier", "kind": "negative", "label_source": "model"}, [])
    ing = {"X-Ingress-Path": "/api/hassio_ingress/x"}
    JS = {**ing, "Content-Type": "application/json"}
    assert raw(dbox, "GET", "/v1/dataset", None, ing, auth=False)[0] == 401                   # the gateway address is not ours yet
    dbox.app.ingress_ips = {"127.0.0.1"}
    seen = []
    for method, path, body, h in (("GET", "/v1/dataset?labels=1", None, ing), ("GET", f"/v1/dataset/{rid}", None, ing), ("GET", f"/v1/dataset/{rid}.jpg", None, ing),
                                  ("POST", f"/v1/dataset/{rid}", b'{"labels": [[0, 0.5, 0.5, 0.2, 0.4]], "kind": "person", "split": "test"}', JS)):
        st, data, _ = raw(dbox, method, path, body, h, auth=False)
        assert st == 200, (method, path, data)
        seen.append(data)
    st, r = dbox.req("GET", f"/v1/dataset/{rid}", headers=ing, auth=False)
    assert (r["label_source"], r["kind"], r["split"], r["labels"]) == ("human", "person", "test", [[0, 0.5, 0.5, 0.2, 0.4]])
    for method, path in (("GET", "/v1/dataset/export"), ("POST", "/v1/dataset/upload"), ("GET", "/v1/metrics"), ("POST", "/v1/cameras/cam_a/frame")):
        assert raw(dbox, method, path, b"x" if method == "POST" else None, ing, auth=False)[0] == 401, (method, path)
    assert raw(dbox, "GET", "/v1/dataset", None, None, auth=False)[0] == 401                  # no header: no exemption
    seen.append(raw(dbox, "GET", "/", None, ing, auth=False)[1])
    assert raw(dbox, "DELETE", f"/v1/dataset/{rid}", None, ing, auth=False)[0] == 200
    assert ds.get(rid) is None
    assert not any(TOKEN.encode() in d for d in seen)                                            # the page and the replies never carry it


def test_list_filters_order_light_and_labels(dbox):
    ds = dbox.app.dataset
    ids = []
    for k, (kind, light) in enumerate([("person", None), ("empty", "day"), ("empty", "night"), ("negative", None)]):
        meta = {"camera": "cam_a", "ts": BASE + k * 1000, "source": "verifier", "kind": kind, "label_source": "model"}
        if light:
            meta["light"] = light
        ids.append(ds.add(img(k), meta, [(0, .5, .5, .2, .2)] if kind == "person" else [])[1])
    st, r = dbox.req("GET", "/v1/dataset")
    assert [x["id"] for x in r["items"]] == ids and "labels" not in r["items"][0] and r["by_light"] == {"day": 1, "night": 1}
    st, r = dbox.req("GET", "/v1/dataset?order=newest&labels=1&limit=2")
    assert r["total"] == 4 and [x["id"] for x in r["items"]] == ids[::-1][:2] and r["items"][1]["labels"] == []
    assert dbox.req("GET", "/v1/dataset?labels=1")[1]["items"][0]["labels"] == [[0, 0.5, 0.5, 0.2, 0.2]]
    assert [x["id"] for x in dbox.req("GET", "/v1/dataset?light=night")[1]["items"]] == [ids[2]]
    assert [x["id"] for x in dbox.req("GET", f"/v1/dataset?from={BASE + 1000}&to={BASE + 2000}")[1]["items"]] == ids[1:3]
    for bad in ("light=dusk", "order=random", "from=nan", "to=abc"):
        assert dbox.req("GET", "/v1/dataset?" + bad)[0] == 400, bad


def test_confirmed_person_through_the_frame_path_is_captured():
    root = tempfile.mkdtemp(prefix="ds_")
    b = Box({"dataset_enabled": True, "dataset_root": root, "fast_confirm": True}, items=[person_item()])
    try:
        for k in range(6):
            assert b.frame("cam_a", BASE + k * 1000, data=img(k))[0] == 200
        b.now += 120_000
        b.app.dataset.drain()
        rows = b.app.dataset.select()
        assert rows and all(r["kind"] == "person" and r["camera"] == "cam_a" for r in rows)
        assert len(rows) <= 1 + DS["person_extra"]
        st, m = b.req("GET", "/v1/metrics")
        assert m["dataset"]["enabled"] is True and m["dataset"]["frames"] == len(rows)
    finally:
        b.app.dataset.stop()
        b.close()


def test_options_validation():
    import server as SV
    assert SV.parse_options({"token": "x"})["dataset_enabled"] is False
    assert SV.parse_options({"token": "x"})["dataset_root"] == "/share/coral-dataset"
    assert SV.parse_options({"token": "x"})["dataset_max_gb"] == 10.0
    assert SV.parse_options({"token": "x"})["dataset_location"] is None
    assert SV.parse_options({"token": "x", "dataset_latitude": 45.0, "dataset_longitude": "9.0"})["dataset_location"] == (45.0, 9.0)
    assert SV.parse_options({"token": "x", "dataset_latitude": "", "dataset_longitude": None})["dataset_location"] is None
    for bad in ({"dataset_root": "relative/path"}, {"dataset_root": "/share/../etc"}, {"dataset_max_gb": 0},
                {"dataset_latitude": 45.0}, {"dataset_longitude": 9.0}, {"dataset_latitude": 91, "dataset_longitude": 9},
                {"dataset_latitude": 45, "dataset_longitude": -181}, {"dataset_latitude": "north", "dataset_longitude": 9}):
        with pytest.raises(SV.OptionsError):
            SV.parse_options({"token": "x", **bad})
