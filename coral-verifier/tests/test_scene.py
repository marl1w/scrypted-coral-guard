"""0.3.67 scene objects: a person/animal box that stays put with the same look for an hour is learnt as part of the scene, without labels."""
import json

import scene as SC
import session as S
import shape as SH
from boxlib import Box, BASE as T0
from defaults import SCENE
from test_lookalikes import BOX, scene as frame

JS = {"Content-Type": "application/json"}

MIN = 60_000
STEP = 10_000                                   # one heartbeat-like frame every 10 s keeps the tests short
L = int(SCENE["learn_s"] // 60)                 # the learning time in minutes (15)


def sig(seed=0, **kw):
    return SH.signature(frame(seed=seed, **kw), BOX)


def feed(sc, minutes, start=T0, group="person", box=BOX, claim=None, every=STEP, **kw):
    """The same object seen every `every` ms for `minutes`. Returns the time after the last frame and the last frame's hits."""
    t, hits = start, set()
    while t < start + minutes * MIN:
        hits = sc.observe(t, [(group, box, SH.signature(frame(seed=t // 1000 % 97, **kw), box))], claim)
        t += every
    return t, hits


def test_an_object_that_stays_put_for_an_hour_becomes_part_of_the_scene():
    sc = SC.SceneObjects()
    t, hits = feed(sc, L - 1)
    assert not sc.items and not hits                                   # not before the hour
    t, hits = feed(sc, 3, start=t)
    assert len(sc.items) == 1 and sc.items[0]["group"] == "person" and hits == {0}


def test_a_learnt_object_never_starts_a_person_in_the_session():
    s = S.Session(S.Config())
    s.scene = SC.SceneObjects()
    t = T0
    while t < T0 + (L + 1) * MIN:
        s.update(t, [{"cls": "person", "score": 0.85, "box": list(BOX)}], gray=frame(seed=t // 1000 % 97))
        t += STEP
    s.person.tracks.clear()                                            # the hour before the object was known: the old behaviour (it confirmed)
    for k in range(8):
        d = {"cls": "person", "score": 0.9, "box": list(BOX)}
        s.update(t + k * 1000, [d], gray=frame(seed=k))
        assert d.get("scene")
    sn = s.snapshot()
    assert sn["person"]["state"] == "idle" and sn["session"]["scene"] >= 8


def test_a_person_in_front_of_a_learnt_object_still_counts():
    sc = SC.SceneObjects()
    t, _ = feed(sc, L + 2)
    assert sc.items
    hits = sc.observe(t, [("person", BOX, sig(seed=5, person_in_front=True))])
    assert hits == set()


def test_something_that_moves_at_its_place_restarts_the_clock():
    """A person who stands at a door for long stretches still shifts: a box at the place that moved (IoU 0.5-0.9) restarts the hour."""
    sc = SC.SceneObjects()
    t, _ = feed(sc, L * 2 // 3)
    shifted = (BOX[0] + 0.03, BOX[1], BOX[2] + 0.03, BOX[3])
    sc.observe(t, [("person", shifted, SH.signature(frame(seed=1), shifted))])
    t, hits = feed(sc, L * 2 // 3, start=t + STEP)
    assert not sc.items and not hits


def test_a_different_look_at_its_place_restarts_the_clock():
    sc = SC.SceneObjects()
    t, _ = feed(sc, L * 2 // 3)
    sc.observe(t, [("person", BOX, sig(seed=2, person_in_front=True))])
    t, _ = feed(sc, L * 2 // 3, start=t + STEP)
    assert not sc.items


def test_the_camera_ai_saying_person_restarts_the_clock():
    sc = SC.SceneObjects()
    t, _ = feed(sc, L * 2 // 3)
    sc.observe(t, [("person", BOX, sig(seed=3))], claim="person")
    t, _ = feed(sc, L * 2 // 3, start=t + STEP)
    assert not sc.items
    feed(sc, L // 2, start=t)                                              # learn_s unbroken since the claim: learnt
    assert sc.items


def test_a_claim_of_another_group_does_not_restart_it():
    sc = SC.SceneObjects()
    feed(sc, L + 2, claim="vehicle")
    assert sc.items


def test_a_long_gap_restarts_the_clock():
    sc = SC.SceneObjects()
    t, _ = feed(sc, L * 2 // 3)
    t, _ = feed(sc, L * 2 // 3, start=t + int(SCENE["stale_s"] * 1000) + MIN)
    assert not sc.items


def test_sparse_sightings_are_not_enough():
    sc = SC.SceneObjects()
    feed(sc, L + 5, every=2 * MIN)                                     # a sighting every 2 min: below min_hits
    assert not sc.items


def test_an_animal_object_is_learnt_too_and_only_matches_its_group():
    sc = SC.SceneObjects()
    t, hits = feed(sc, L + 2, group="animal")
    assert sc.items[0]["group"] == "animal" and hits == {0}
    assert sc.observe(t, [("person", BOX, sig(seed=4))]) == set()


def test_a_big_box_is_never_learnt():
    sc = SC.SceneObjects()
    feed(sc, L + 2, box=(0.0, 0.0, 0.8, 0.9))
    assert not sc.items


def test_an_object_not_seen_for_days_is_forgotten():
    sc = SC.SceneObjects()
    t, _ = feed(sc, L + 2)
    assert sc.items
    sc.observe(t + int(SCENE["forget_s"] * 1000) + MIN, [])
    assert not sc.items and sc.dirty


def test_a_second_look_of_the_same_place_is_added_to_the_object():
    sc = SC.SceneObjects()
    t, _ = feed(sc, L + 2)
    night = lambda seed: SH.signature(frame(seed=seed, person_in_front=True), BOX)    # another outline at the same place (low sun, IR)
    assert sc.observe(t, [("person", BOX, night(1))]) == set()
    t += STEP
    while t < T0 + (2 * L + 10) * MIN:
        sc.observe(t, [("person", BOX, night(t // 1000 % 97))])
        t += STEP
    assert len(sc.items) == 1 and len(sc.items[0]["looks"]) == 2
    assert sc.observe(t, [("person", BOX, night(3))]) == {0}


def test_export_and_restore_round_trip():
    sc = SC.SceneObjects()
    t, _ = feed(sc, L + 2)
    back = SC.SceneObjects.restore(json.loads(json.dumps(sc.export())))
    assert len(back.items) == 1 and not back.dirty
    assert back.observe(t, [("person", BOX, sig(seed=7))]) == {0}
    assert SC.SceneObjects.restore([{"group": "car", "box": [0, 0, 1, 1], "looks": [], "last_t": 0}, {"bad": 1}]).items == []


def test_server_learns_saves_lists_and_forgets_scene_objects():
    b = Box()
    sc = b.app.registry._scene.setdefault("garden", SC.SceneObjects())
    feed(sc, L + 2)
    b.app.save_scene()
    st, r = b.req("GET", "/v1/cameras/garden/scene")
    assert st == 200 and len(r["scene"]) == 1 and r["scene"][0]["group"] == "person" and r["learning"] == []
    b2 = Box(opts={"scene_root": b.app.scene_dir})                    # a restart reads it back
    st, r = b2.req("GET", "/v1/cameras/garden/scene")
    assert st == 200 and len(r["scene"]) == 1
    st, r = b2.req("POST", "/v1/cameras/garden/scene", b"{}", JS)
    assert st == 200 and r["forgotten"] is True
    st, r = b2.req("GET", "/v1/cameras/garden/scene")
    assert r["scene"] == []
