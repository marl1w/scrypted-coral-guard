# Coral Verifier

A small Home Assistant add-on that owns the Coral USB Edge TPU and runs YOLOv9-s int8 (512 input) as a sidecar service. A client (for example a Scrypted camera plugin, optionally Home Assistant) posts JPEG frames per camera; the service replies with detections and keeps a per-camera session (person confirmation, hold, stationary lock, parked/moving vehicles incl. bicycles, confirmed animals; detections carry a `group` person|vehicle|animal). It is never in the video path.

The HTTP contract is [API.md](API.md), the source of truth for endpoints, JSON shapes, status codes, contract rulings, rate and latency limits. Licences and attribution (dbro YOLOv9 weights, GPL-3.0 lineage) are in [NOTICE.md](NOTICE.md).

## Layout

`verifier/session.py` pure session logic (no I/O, unit tested, differential-tested against a reference tracker simulation), `verifier/coral.py` the Coral manager (bounded latest-wins queue, one worker thread, child-process supervision), `verifier/child.py` the child process that owns the Edge TPU interpreter, `verifier/detect.py` JPEG guard and decode, letterbox, tiling and merge, `verifier/yolo_edgetpu.py` the Edge TPU YOLOv9 decode, `verifier/server.py` the hardened stdlib HTTP server, `verifier/dataset.py` the optional training-dataset store (`verifier/sun.py` the sun's position for its day / night split), `verifier/fake_tpu.py` test-only fake (NOT in the runtime image). Tests are in `tests/`. The `.tflite` models are not in the repo: the Dockerfile fetches them from the `dbro/frigate-detector-edgetpu-yolo9` releases and verifies pinned sha256; the base image is pinned by digest.

## Options

The required three: `token` (REQUIRED, a password: with an empty one the service refuses to start, exit 2, reason in the log; clients send it as `X-Verifier-Token`), `port` (default 8750, host network; if you change it, update the `watchdog` URL in `config.yaml`) and `log_level` (default `info`). Everything else (model, thresholds, hold times, queue and safety limits) is a validated internal default in `verifier/defaults.py`; it is not user-tunable. Tracker values and the `second_look` switch (default on: borderline or brand-new detections are re-checked on a full-resolution crop inside the same request, at most 2 extra Coral passes per frame, see API.md) can be set per camera at runtime with `POST /v1/cameras/{camera}/config` (see API.md).

### Another model (optional)

`model_url`, `model_sha256` and `model_token` replace the built-in model (dbro's YOLOv9-s ReLU6 512, baked into the image) with another compiled 512 Edge TPU model of the same family (17 classes, same outputs), for example one fine-tuned on your own cameras. Left empty (the default), nothing changes and nothing is downloaded.

- `model_url`: an https URL of the `_edgetpu.tflite` file. For a file in a private GitHub repository use the API form, pinned to a commit: `https://api.github.com/repos/<owner>/<repo>/contents/<path/to/model_edgetpu.tflite>?ref=<commit>`.
- The model may use any square input size that is a multiple of 32 (for example 416): the verifier reads it from the file. It may have the usual 2 outputs or the 6 per-scale outputs (3 scales x boxes / classes) of a model that runs entirely on the Edge TPU.
- `model_sha256`: the file's sha256 (`shasum -a 256 <file>`). A file with any other hash is not used.
- `model_token`: only for a private repository, a GitHub fine-grained token limited to that repository with `Contents: read`. It is sent as a bearer token and never logged.

The file is downloaded once into the add-on's storage (`/data/models`) and reused on later starts without the network. Any problem (download, hash, not a TFLite file) means the built-in model runs, with the reason in the log and in `/v1/health` (`model.source`, `model.fallback`). If the Coral cannot run the model (the service gives up recovering it and exits), the model is marked as failed and the restart runs the built-in model; set another model, or delete `/data/models/<sha256>.tflite.failed`, to retry. A model that was never run on an Edge TPU can hang the USB stick until it is unplugged: try it by hand first.

### Training dataset (optional, off by default)

`dataset_enabled` (default false), `dataset_root` (default `/share/coral-dataset`) and `dataset_max_gb` (default 10) turn on a store of labelled frames for fine-tuning your own model, kept on Home Assistant rather than on a laptop: YOLO `images/` + `labels/` (the 17 classes of the model), `data.yaml` and an append-only `manifest.jsonl`. When on, the verifier fills it by itself, cheaply (no extra Coral pass, nothing written on the frame path): frames spread over each confirmed person's visit, frames where it left a box out as a scene object, look-alike or frozen object (negatives), empty day and night frames spread over the day, and (0.5.0) candidates of a confirmed animal or moving vehicle whose box has not moved for minutes (a bag scored as a cat all night). 0.5.0: every Validate answer also stores the episode's frames with what the answer says is there: a false alarm becomes human-labelled negatives, a confirmed person, animal or vehicle human-confirmed boxes, and a miss frames marked "needs boxes" to draw in the Dataset tab; changing or withdrawing the answer updates or removes them, never a frame you edited by hand. Earlier answers still in the journal are added once at start. Set `dataset_latitude` and `dataset_longitude` (optional, decimal degrees, both or neither) so night means the sun is below civil twilight at the frame's time; without them only strictly monochrome (infrared) frames count as night. Review and relabel them in the **Coral Guard** sidebar page, Dataset tab (filters, thumbnails with their boxes, kind / split / boxes / delete per frame, keyboard shortcuts), or through the API: frames you relabel become `human` and are never evicted; above the cap the oldest empty frames go first. The API (`GET /v1/dataset`, a streamed tar export filtered by date, kind, split or camera, an idempotent tar upload, relabel and delete of one frame) is in API.md, "Training dataset". Off, nothing is written and `/share` is not touched.

Size (0.5.0 caps, per camera and day: 120 person, 60 negative, 8 + 8 empty, 24 static; answers add up to 8 frames each). At about 50 KB per frame (the average of a store in use) that is at most about 11 MB per camera and day, so for 13 cameras about 145 MB a day if every camera filled every cap: the 10 GB default then holds about 70 days before the eviction starts (empty frames first, then negatives, never a frame you labelled). Real days are well below the caps on most cameras (the person cap is reached only by busy ones, the static and negative caps only by cameras with a recurring false alarm): at a third of the caps, about 50 MB a day, more than half a year.

Backups: `/share` is part of full Home Assistant backups, so the store is in them by default, up to `dataset_max_gb`. To keep it out, leave the Share folder out of the backup (a partial backup, or the automatic backup's data settings). Changing these options needs a restart of the add-on; the first update to 0.3.69 also adds the `share` folder mapping, which the Supervisor applies on the rebuild.

## Health

`GET /v1/health` needs no token and is the metrics endpoint. It returns HTTP 503 (same JSON, `ok:false`) while the Coral is stalled or missing.

`GET /v1/metrics` (token required) feeds a performance page: Coral invoke times and utilization over the last 60 s, per-stage percentiles, load (queue, stale drops, 429s, frames, cameras), host and process CPU, memory, and Intel GPU busy share from `rc6_residency_ms` (`gpu.available:false` when the container cannot read sysfs). Host/process CPU and GPU come from a 5 s background sampler, so a request never waits on them; anything unreadable is `null`. Details in API.md.

## Behaviour notes

Person logic is a streaming port of a 1 fps reference tracker (`tests/ref_tracker.py`): `tests/test_tracker_diff.py` runs both on thousands of random scenarios and requires zero disagreements on `present` and on the confirmation frame, also with sender jitter and 4 fps duplicates (frames less than 0.75 s apart are one tick). Frame time `t` is trusted only inside [now - 60 s, now + 5 s]; otherwise the server time is used and `t_clamped` in health counts it. `GET` state advances with the server clock, so it never shows a stale "present".

The Coral is owned by a CHILD PROCESS (multiprocessing spawn). The parent sends canvases over a pipe and waits at most 2 s per invoke; on a stall or error it SIGKILLs the child and starts a new one (at most one attempt per 10 s, the old child is dead first, so a hung invoke never leaks a thread and never overlaps a second interpreter). Stopping the service kills the child first; the child also dies with its parent (PR_SET_PDEATHSIG). Every state change is logged at ERROR with its reason (for example `cannot load Edge TPU delegate ...`). A failed recovery is a load error, a load hang, a first invoke that fails, or a stall within 30 s of the previous recovery; after 5 of them in a row the service exits with code 3. `GET /v1/health` is the metrics endpoint and returns HTTP 503 (same JSON, `ok:false`) while the Coral is stalled or missing.

Latency policy: bounded queue ordered by request arrival, oldest shed first, frames older than 400 ms (or their `deadline_ms`) answered `503 {"reason":"stale"}` (a skip, not an outage). Send pre-roll bursts sequentially. Per-stage timings are in every reply and as percentiles in health. A camera may burst 32 frames, sustained 16 fps, otherwise 429.

Exposure hardening: JPEG only (FFD8 and a parsable frame header, dimensions checked against the pixel cap before any decode), token checked before any body is read, 2 MB body cap from Content-Length, chunked refused (411), total (not per-recv) deadlines for headers and body, 64 connection cap, 2 concurrent decodes, 64 cameras, no internals in error messages.

Still objects (0.3.65): a person box that was already in the episode's first frame, before anything moved, and stays put (>= 95 % overlap) is a still object such as a bin or an appliance: it is marked `frozen` and never confirms. Once it moves, or when the camera's own AI says person, it counts as usual; someone who walks in always counts, also at the same place. The second look also never raises a box whose own score is below 0.25. Details in API.md.

Scene objects (0.3.67): the verifier learns by itself what belongs to each camera's view. A person or animal box that stays at the same place with the same look for 15 minutes (a bag, a garden ornament, a sofa) becomes a scene object and never confirms again; anything that moves there, looks different, or that the camera's own AI calls a person restarts that clock, and someone in front of the object still counts. Objects not seen for 3 days are forgotten, so there is nothing to mark or maintain. Details in API.md.

Micro-benchmark of the non-Coral cost per frame: `tests/bench_overhead.py` (fake TPU with instant invoke).

## Install

Add this repository to the Home Assistant add-on store (Settings, Add-ons, Add-on store, Repositories), install Coral Verifier (Supervisor builds the image locally, which takes a few minutes), set the `token` option and start it. The Coral is owned exclusively by one process: make sure nothing else uses the stick. Outside Home Assistant, build the Dockerfile and run the container with the USB device passed through, host networking (or port 8750 published) and `/data/options.json` providing `token`, `port` and `log_level`.

The add-on is `boot: manual`; switch it to auto once it has proven itself. Supervisor watches `/v1/health` (`watchdog:` in `config.yaml`, fixed to port 8750) and only restarts a failed container when the add-on's own Watchdog toggle is ON (default OFF). If the stick is absent at start, the service exits with code 3 after about 50 s and, with the watchdog on, restarts until the stick is back.

## Safety

Clients must fail open: any non-200 or a request taking more than 2 s means "service unavailable" and the client behaves as if the verifier did not exist (a stale 503 is a skip). The add-on has `usb: true` and host networking only (no privileged mode, no iGPU; the only mount is `/share`, read-write, used only by the optional training dataset). There is no TLS: keep the port on the LAN. Sessions are in memory and expire by themselves; a restart loses them, which clients tolerate.

## Tests

`docker buildx build --platform linux/amd64 --target test --load -t coral-verifier-test .` then `docker run --rm coral-verifier-test` runs the pytest suite (session scenarios, differential tracker test, decode and engine pixel tests, HTTP end to end with the fake TPU in a real child process, hardening, child-kill and recovery).

Without Docker: `PYTHONPATH=. python -m pytest -q tests` with numpy, opencv-python-headless and pytest installed (the fake TPU replaces the Coral).

## Event journal and review page

The service can record episodes (a trigger and the frames that follow) when a client posts `start`/`update`/`end` to `/v1/cameras/{camera}/episodes`. Each episode is stored under `/data/journal/<id>/` with its first, best and last JPEG (original bytes), periodic snapshots, a detections sidecar per frame and a `meta.json`; the journal is part of Home Assistant backups, closed episodes are kept 14 days or up to 2 GB, and ongoing episodes without news for 2 h are closed as stale. In Home Assistant open **Coral Guard** in the sidebar (ingress) to review events, filter them by camera, outcome, label and date, see the frames with their boxes, and label each event correct, false alarm, missed or wrong class (Validate: previous / next and swipe on phones, and a Change button to correct a verdict); the summary tab shows the accuracy per camera and group. Details and the HTTP routes are in API.md.

## Auto-validation of repeat empty frames (0.3.21)

An episode that asks "Is the frame really empty?" is labelled `correct` without asking when every one of its first / best / last frames shows the same scene as a frame you already validated as empty on the same camera. The comparison (`verifier/fingerprint.py`) is a 1/8-size grayscale thumbnail with the top band (the camera clock) ignored, brightness equalised, and two limits: the mean difference over the frame and the worst 10 x 10 block, so a small subject far away still breaks the match. Day and infrared frames never match each other.

Two guards: the new episode's frames must have no box of any group at 0.25 or more (boxes rejected by the second look excepted), and references are only episodes YOU labelled `correct` whose frames pass the same test (never auto-labelled ones, so matches never chain). Calibrated on 183 validated episodes: no episode labelled `missed` would have been auto-validated.

It never touches detection or the frame path: one thread of its own at nice 19 reads the files the journal already wrote, and hands its answer to the journal worker as a queued call. A closed episode waits for its check (out of Validate) at most 2 min. At start it builds the references and checks the episodes already waiting. Auto-labelled episodes carry `auto: {ref}` and an `auto:` note, show an "auto-validated" chip, are counted as `auto_validated` (Summary KPI and column), and are left out of Reviewed / precision. Your own answer on such an episode replaces the automatic one. Turn it off with `auto_validate: false` in `defaults.JOURNAL`.
