"""The review page's script is EXECUTED (node, fake DOM, stubbed fetch): Load more / empty messages for Events and Reviewed."""
import json, os, re, shutil, subprocess
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
UI = os.path.join(HERE, "..", "verifier", "ui.html")
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node not available")


@pytest.fixture(scope="module")
def run():
    p = subprocess.run(["node", os.path.join(HERE, "ui_harness.js"), UI], capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout)


def test_every_load_more_button_and_empty_message_starts_hidden(run):
    assert run["initial"] == {"more": True, "empty": True, "noReviewedTab": True}           # Reviewed is part of Events (Label filter)


@pytest.mark.parametrize("name", ["events"])
def test_load_more_follows_loaded_versus_total(run, name):
    s = run["scenarios"][name]
    assert s["empty"] == {"hidden": True, "emptyShown": True}                         # empty list: no button, ONE empty message
    assert s["firstPage"] == {"hidden": False, "emptyShown": False}                   # a full page with more to come: visible
    assert s["middlePage"]["hidden"] is False
    assert s["lastPage"]["hidden"] is True                                            # final (short) page: hidden
    assert s["exactlyOnePage"]["hidden"] is True                                      # loaded == total: hidden
    assert s["emptyThenMoreClicks"] == {"hidden": True, "emptyShown": True}           # clicking on an empty list changes nothing


def test_empty_list_never_adds_cards_to_the_grid(run):
    assert run["eventsGridChildren"] == 0


def test_hidden_attribute_cannot_be_overridden_by_a_display_rule():
    css = re.search(r"<style>(.*?)</style>", open(UI).read(), re.S).group(1)
    assert "[hidden]{display:none!important}" in css                                    # `.more{display:block}` used to keep the button visible although hidden
    assert ".more{display:block" in css or ".more{" in css                              # the rule that caused it is still there, so the override is what protects us


# ---------------- the Filter menu (executed) ----------------

def test_filter_menu_open_close_and_keyboard(run):
    m = run["menu"]
    assert m["initial"] == {"menuHidden": True, "expanded": "false", "stateHidden": True, "text": "Filter"}          # one outlined Filter button, no dot at the defaults
    assert m["open"]["menuHidden"] is False and m["open"]["expanded"] == "true" and m["open"]["focusOnChecked"] is True
    assert m["keyboard"] == {"down": True, "end": True, "wrapDown": True, "home": True, "wrapUp": True, "items": m["keyboard"]["items"]} and m["keyboard"]["items"] > 10
    assert m["escape"] == {"menuHidden": True, "focusOnButton": True} and m["tab"]["menuHidden"] is True and m["outside"]["menuHidden"] is True


def test_filter_menu_groups_per_tab_and_camera_names(run):
    m = run["menu"]
    assert m["groupsEvents"] == ["camera", "category", "outcome", "label", "period", "from", "to"]                 # Label only in Events
    assert m["groupsValidate"] == ["camera", "category", "outcome", "period", "from", "to"]
    assert m["groupsSummary"] == ["camera", "category", "period", "from", "to"]
    assert m["cameraOptions"] == [["", "All"], ["door_2", "Door"], ["garden_1", "Garden"]]                          # display names, sorted
    labels = m["open"]["labels"]
    for needle in ("person", "vehicle", "animal", "confirmed", "vetoed", "unflagged", "24 h", "7 days", "14 days", "All time"):
        assert needle in labels


def test_filter_choices_change_filters_requests_words_and_hash(run):
    m = run["menu"]
    c = m["camera"]
    assert c["filter"] == "garden_1" and c["menuHidden"] is True and c["request"] is True and c["hash"] == "#t=ev&f.camera=garden_1" and c["summary"] == "Garden" and c["chips"] == 1
    w = m["words"]
    assert w["summary"] == "Garden \u00b7 person \u00b7 7 days" and w["stateHidden"] is False and w["dotShown"] is True and w["requestHasAll"] is True
    assert w["chips"] == ["Garden", "person", "7 days"] and w["shared"] == w["summary"]                           # one chip each; Validate has the same filters
    assert w["hash"] == "#t=ev&f.camera=garden_1&f.category=person&f.period=7d"
    assert m["outcome"] == {"filter": "confirmed", "request": True}
    assert m["dates"] == {"filter": "2026-10-01", "summary": "01/10/2026 \u2013 \u2026"}                              # dates replace the period words (Italian order)
    assert m["summaryDefault"] == "" and m["summaryChoice"] == "14 days"


def test_filter_reset_restores_defaults(run):
    m = run["menu"]
    assert m["hasReset"] is True
    r = m["reset"]
    assert json.loads(r["filter"]) == {"camera": "", "category": "", "outcome": "", "label": "", "period": "all", "from": "", "to": ""}
    assert r["stateHidden"] is True and r["dotHidden"] is True and r["summary"] == "" and r["hash"] == "#t=ev"
    x = m["chipRemove"]                                                                                          # the x on a chip removes that filter alone
    assert json.loads(x["filter"])["camera"] == "" and json.loads(x["filter"])["category"] == "person" and x["chips"] == ["person"] and x["hash"] == "#t=ev&f.category=person"


def test_validate_request_follows_the_filters_and_events_shows_a_recap(run):
    m = run["menu"]
    assert m["validateRequest"] == "v1/journal/next?camera=door_2&group=vehicle"
    assert m["recap"] == ["9 events", "67% precision", "6 reviewed", "2 to review", "1 false alarms", "1 missed", "1 in progress"]


def test_filters_and_tab_persist_in_the_url_hash(run):
    h = run["hash"]                                                                                              # an old Reviewed link opens Events with its filters
    assert h["tab"] == "ev" and h["eventsShown"] is True and h["same"] is True
    assert h["ev"] == {"camera": "door_2", "category": "animal", "outcome": "", "label": "missed", "period": "all", "from": "2026-10-01", "to": ""}   # invalid values ignored
    assert h["summaryText"] == "Door \u00b7 animal \u00b7 missed \u00b7 01/10/2026 \u2013 \u2026" and h["request"] is True
    assert h["summaryOfSummaryTab"] == "Door \u00b7 animal \u00b7 01/10/2026 \u2013 \u2026"                     # Summary has no Label filter: not shown there


def test_old_selects_and_chip_row_are_gone():
    html = open(UI).read()
    for gone in ('id="fCam"', 'id="vCam"', 'id="rCam"', 'id="suCam"', 'id="fGo"', 'id="suPer"', 'class="chips"></span>'):
        assert gone not in html


def test_motion_helpers_occupied_vs_motion_and_still_timeline_rows():
    """0.3.19: the review page's occupancy/motion line and the still release / re-raise timeline highlight (older episodes: no line)."""
    src = open(UI).read()
    fns = "\n".join(re.search(r"^function %s\(.*$" % n, src, re.M).group(0) + ("\n" + re.search(r"^function motionText\(.*\n(.*)$", src, re.M).group(1) if n == "motionText" else "")
                    for n in ("fmtS", "motionText", "isMotionEv"))
    js = fns + """
console.log(JSON.stringify([motionText({motion:{occupied_s:300,motion_s:170,still_releases:2,reraises:1}}), motionText({}), motionText({motion:{occupied_s:42,motion_s:42,still_releases:0,reraises:0}}),
  isMotionEv("motion released (still) +61 s, occupancy stays on"), isMotionEv("motion re-raised (moving) +90 s"), isMotionEv("confirmed person")]))"""
    p = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, p.stderr
    out = json.loads(p.stdout)
    assert out[0] == "occupied 5 min · motion 2 min 50 s · 2 still releases · 1 re-raise"
    assert out[1] is None
    assert out[2] == "occupied 42 s · motion 42 s"
    assert out[3:] == [True, True, False]
    assert 'r.className="mot"' in src and 'kpi("Still releases"' in src


# ---------------- Validate navigation and Change (0.4.0, executed) ----------------

def test_validate_prev_next_keep_the_pending_choice_and_never_submit(run):
    v = run["validate"]
    assert v["first"]["id"] == "va-1" and v["first"]["nav"] == "1 / 2" and v["first"]["buttons"][-1].startswith("Confirm")
    assert v["next"]["id"] == "va-2" and v["next"]["nav"] == "2 / 2"
    assert v["back"] == {"id": "va-1", "sel": ["vehicle"], "posts": 0}               # the unconfirmed Vehicle is still chosen; nothing was sent
    assert v["backAgain"]["asked"] is True                                          # no history left: the previous entry of the walk
    assert v["allRequest"] == "v1/journal/next?labelled=true"                       # "Include validated"


def test_a_validated_entry_shows_its_verdict_and_change_starts_from_nothing(run):
    v = run["validate"]
    assert v["next"]["row"].startswith("Validated: person (correct)") and "Change" in v["next"]["row"] and v["next"]["hasConfirm"] is False
    assert v["change"] == {"sel": 0, "confirmDisabled": True, "emptyOn": False}


# ---------------- Dataset view (0.4.0, executed) ----------------

def test_dataset_grid_newest_first_with_boxes_and_stats(run):
    d = run["dataset"]["list"]
    assert d["shown"] is True and d["cards"] == 2 and d["more"] is True and d["empty"] is True
    assert d["request"] == "v1/dataset?order=newest&labels=1&limit=60&offset=0"
    assert d["boxLabels"] == ["person"] and d["dropped"] == [["person 0.60 · lookalike", "dashed"]]
    assert d["stats"][0].startswith("2frames") and any(s.startswith("Kind") for s in d["stats"])
    assert "1need boxes" in d["stats"][0]                                             # 0.5.0: frames to draw, reasons and captures by reason
    assert any(s.startswith("Reason") and "person visit 1" in s and "Validate answer 1" in s for s in d["stats"])
    assert any(s.startswith("Captured since start") for s in d["stats"])
    assert d["filters"] == ["SELECT"] * 6 + ["INPUT", "INPUT", "BUTTON"]


def test_dataset_detail_keys(run):
    d = run["dataset"]
    assert d["detail"]["on"] is True and "Confirm labels" in d["detail"]["text"] and "Delete frame (D)" in d["detail"]["text"]
    assert d["kindPost"] == ["v1/dataset/00000000000000000001"]                       # P: one relabel of this frame
    assert d["armed"] is True and d["disarmed"] is True                              # D asks first, Escape cancels
    assert d["confirm"]["calls"][0] == "v1/dataset/00000000000000000001" and d["confirm"]["cur"] == 1   # H confirms, then the next frame


def test_dataset_a_box_on_a_frame_that_needed_boxes_sets_its_kind(run):
    b = run["dataset"]["boxBody"]
    assert json.loads(b["needs"])["kind"] == "object" and json.loads(b["needsPerson"])["kind"] == "person"
    assert "kind" not in json.loads(b["plain"])
