"""0.3.68: the add-on option coral_max_clock picks the full-clock Edge TPU runtime at start (clock.sh, sourced by run.sh)."""
import json, os, subprocess

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
CLOCK = next((p for p in (os.path.join(HERE, "..", "clock.sh"), "/clock.sh") if os.path.exists(p)), None)


def run(tmp_path, options, lib=True, ld=""):
    if CLOCK is None:
        pytest.skip("clock.sh not available")
    opts = tmp_path / "options.json"
    if options is not None:
        opts.write_text(options if isinstance(options, str) else json.dumps(options))
    maxdir = tmp_path / "max"
    maxdir.mkdir(exist_ok=True)
    if lib:
        (maxdir / "libedgetpu.so.1.0").write_bytes(b"")
    env = {"PATH": os.environ["PATH"], "CORAL_OPTIONS": str(opts), "CORAL_MAX_DIR": str(maxdir), "LD_LIBRARY_PATH": ld}
    out = subprocess.run(["sh", "-c", f'. "{CLOCK}"; echo "$EDGETPU_CLOCK|$LD_LIBRARY_PATH"'], env=env, capture_output=True, text=True, check=True)
    clock, path = out.stdout.strip().split("|")
    return clock, path, str(maxdir)


def test_max_clock_on_puts_the_max_runtime_first(tmp_path):
    clock, path, maxdir = run(tmp_path, {"token": "x", "coral_max_clock": True}, ld="/other")
    assert clock == "max" and path == maxdir + ":/other"


@pytest.mark.parametrize("options", [{"token": "x"}, {"coral_max_clock": False}, {"coral_max_clock": "true"}, "not json", None])
def test_anything_but_an_explicit_true_keeps_the_standard_clock(tmp_path, options):
    clock, path, _ = run(tmp_path, options)
    assert clock == "std" and path == ""


def test_a_missing_max_runtime_keeps_the_standard_clock(tmp_path):
    clock, path, _ = run(tmp_path, {"coral_max_clock": True}, lib=False)
    assert clock == "std" and path == ""


def test_the_image_ships_the_max_runtime_and_run_sh_sources_the_switch():
    here = os.path.join(HERE, "..")
    if not os.path.exists(os.path.join(here, "Dockerfile")):
        pytest.skip("Dockerfile not available")
    docker = open(os.path.join(here, "Dockerfile")).read()
    assert "EDGETPU_MAX_SHA=63fd00989d29160fa9894e115156a9abe456e88751fc9be89d26e4696200441b" in docker and "COPY clock.sh /clock.sh" in docker
    assert ". /clock.sh" in open(os.path.join(here, "run.sh")).read()
