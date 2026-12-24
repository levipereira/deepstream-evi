<!--
SPDX-FileCopyrightText: Copyright (c) 2026 Levi Pereira. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Adaptive EVI — Efficient Video Inference for DeepStream

[![Status: experimental](https://img.shields.io/badge/status-experimental-orange)](#project-status)
[![Version](https://img.shields.io/badge/version-0.4.0-blue)](CHANGELOG.md)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-green)](LICENSE)
[![Checks](https://github.com/levipereira/deepstream-evi/actions/workflows/checks.yml/badge.svg)](https://github.com/levipereira/deepstream-evi/actions/workflows/checks.yml)

[![DeepStream](https://img.shields.io/badge/DeepStream-9.0%20%7C%209.1%20%7C%209.2-76B900?logo=nvidia&logoColor=white)](#requirements)
[![CUDA](https://img.shields.io/badge/CUDA-13.1%20%7C%2013.2-76B900?logo=nvidia&logoColor=white)](#requirements)
[![Platform](https://img.shields.io/badge/platform-x86__64%20dGPU-lightgrey)](#requirements)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)](CONTRIBUTING.md)

Adaptive EVI is a GStreamer plugin for the NVIDIA DeepStream SDK that stops
running inference on cameras where nothing is happening. The video keeps
flowing through the pipeline; only the detector stops receiving the frames of
an empty, unchanging scene, and starts again on the frame where something
changes.

![The same camera without and with Adaptive EVI](docs/images/street_with_and_without_evi.gif)

*The same corridor camera, twice. Left: a normal pipeline, every frame goes to
the detector. Right: with Adaptive EVI, the detector stops while the corridor
is empty and runs again from the frame where people appear. 302 of 768 frames
were inferred, 61% fewer, and every frame with a person in it was inferred.
The footage is synthetic (AI-generated), with its empty beginning and end
looped to make it 32 seconds long; clip played at 2×.*

In a fleet where a large share of the cameras is idle most of the time
(parking lots at night, corridors, perimeters), that idle share is GPU capacity
that can be returned to the cameras where something is happening.

This is an independent community project. It is not an NVIDIA product.

## What it does

- **Skips inference on empty scenes.** A camera with no change in the picture
  and no detected object is not sent to the detector. Nothing is dropped:
  every frame still reaches the encoder, the recorder and the display.
- **Wakes on the frame that changes.** Change is detected on the GPU, per
  camera, in about a quarter of a millisecond per batch.
- **Keeps watching while an object is there.** A car that arrives and parks
  keeps being inferred and tracked for as long as the detector sees it,
  although nothing moves.
- **Excluded areas.** Polygons mark what must not wake a camera: the clock it
  draws on the picture, trees, a road in the background.
- **Follows an object wherever it goes.** By default an object that was
  detected keeps the camera active even after it moves into an excluded area.
  Optionally, entering an excluded area counts as leaving the scene.
- **Looks again from time to time.** While a camera is idle, one frame is
  inferred at a set interval, to catch anything change detection cannot see.
- **Per-camera settings, changeable while running.** Each camera can have its
  own sensitivity, timings and excluded areas, reloaded without a restart.
- **Works with the stock `nvinfer`.** No fork and no patch of DeepStream.

## Quick example

Two elements go around the primary detector:

```bash
gst-launch-1.0 \
  nvstreammux name=m batch-size=2 width=1920 height=1080 batched-push-timeout=40000 ! \
  nvdsevigate config-file=evi.txt ! \
  nvinfer config-file-path=pgie.txt ! \
  nvdseviungate operate-on-class-ids="0;1;2" ! \
  nvtracker ... ! nvdsosd ! ... \
  uridecodebin uri=rtsp://camera-0 ! m.sink_0 \
  uridecodebin uri=rtsp://camera-1 ! m.sink_1
```

`evi.txt`, with one group per camera that needs something different:

```ini
[property]
config-width=1920
config-height=1080
# Look at an idle camera once every 10 s.
heartbeat-ms=10000

# Camera 0: ignore the clock it draws and the street behind the gate.
[source-0]
exclude-clock=1500;20;1900;20;1900;80;1500;80
exclude-street=0;0;1920;0;1920;380;0;300

# Camera 1: also treat an object that goes into an excluded area as gone.
[source-1]
exclude-clock=1500;20;1900;20;1900;80;1500;80
exclude-far-end=600;0;1920;0;1920;300;600;250
exclusion-as-exit=1
```

Every frame then carries an `NvDsEviMeta` that says whether it was inferred
and why, and the elements report how many frames they saved. The sections
below describe each piece: [how it works](#how-it-works), the
[properties](#gst-properties), the [configuration file](#configuration-file),
[camera health](#camera-health),
[trackers](#trackers) and the [measurements](#measured).

## Project status

> **Experimental. Not ready for production.**
>
> The plugin works and is tested, but on few scenes. It has not been run on
> enough cameras, lighting conditions, detectors and pipelines to be trusted
> with a production deployment, and its properties, configuration keys and
> metadata may still change before 1.0.

What has been verified:

- DeepStream 9.0, 9.1 and 9.2, x86_64, one GPU (RTX 2070 SUPER).
- `nvinfer` as primary detector with the DeepStream sample detector, the
  legacy `nvstreammux`, and the IOU, NvSORT and NvDCF trackers.
- Five recordings from three cameras: a rural highway (three 30-minute
  daytime recordings), a residential street and an indoor hall.
- Unit, pipeline and real-detector tests, described under [Tests](#tests).

What has not:

- Night, infrared, rain, snow, PTZ cameras, crowded scenes.
- Live RTSP sources, sources added and removed at run time, long runs.
- Fleets: the largest run had 16 sources in one batch, the same three
  recordings repeated.
- [Camera health](#camera-health) on real cameras: only synthetic pictures.
- A production detector, `nvinferserver`, the new stream muxer, Jetson.
- GPU load and the number of cameras per GPU beyond single runs on one busy
  road, with the small sample detector and one card (see
  [Measured](#measured)). A production detector or a quiet scene gives other
  figures.

If you try it on your cameras, please open a
[field report](https://github.com/levipereira/deepstream-evi/issues/new?template=field_report.md),
whatever the result. That is what moves the project towards production use.
See [Limitations](#limitations) and the [Roadmap](#roadmap).

## How it works

```
                 only the frames that need inference
               ┌───────────────────────────────────────┐
nvstreammux ─► nvdsevigate ─► nvinfer ─► nvdseviungate ─► nvtracker ─► ...
               │   ▲                         │
               │   └──── detections ─────────┘
     per-source state on the GPU
```

Two elements work as a pair around the primary inference element:

- **`nvdsevigate`**, right after `nvstreammux`, analyses every frame, decides
  which ones need inference, and hides the others from the next element.
- **`nvdseviungate`**, right after the inference element, puts the hidden
  frames back and tells the gate which frames were inferred and how many
  objects were found.

After `nvdseviungate` the batch is exactly as `nvstreammux` produced it, with
every frame in place. Frames that were not inferred carry no object metadata
and `bInferDone == FALSE` (with one exception, described under
[Trackers](#trackers)). No buffer is dropped, copied or reordered.

Without `nvdseviungate` the gate never hides a frame: it only attaches its
decision as metadata, which is a way to measure what gating would save.

### Change detection

For every batched buffer `nvdsevigate`:

1. Reads the luma plane of each frame directly from the NVMM surface with a
   CUDA kernel (no copy, no colour conversion) and averages it into cells of
   16×16 pixels (120×68 cells for 1080p).
2. Compares each cell with a per-source background model. A cell changes when
   its difference exceeds both a fixed threshold and a multiple of that
   cell's own measured noise. A uniform brightness shift (auto exposure) is
   measured as the median difference and removed first. The median is taken
   over all cells, also those in excluded areas (see `offset-exclude-masked`
   for the experiment with the other choice).
3. Updates the background. Unchanged cells follow the scene. A weakly changed
   cell (a shadow creeping, light drifting) follows it four times slower. A
   strongly changed cell, which is what an object produces, does not learn at
   all, so that whatever passes through leaves the background as it was; only
   if the change stays for four background time constants is the cell
   absorbed.
4. Confirms changed cells in space (changed neighbours) and time (changed in
   the previous frame too), and counts them.

### Decision

| State | Frames inferred | Leaves when |
|---|---|---|
| `WARMUP` | all | `warmup-ms` elapsed |
| `ACTIVE` | all (one in N+1 with [still objects](#objects-that-do-not-move), if enabled) | conditions below |
| `IDLE` | one every `heartbeat-ms` (see below for intervals that adapt) | a change is confirmed, or a heartbeat frame comes back with objects |

A source stays `ACTIVE` while any of these holds:

- a change was confirmed in the last `hold-ms` (reason `MOTION`, then `HOLD`);
- objects were detected in the last `object-hold-ms` (reason `OBJECT`). A car
  that arrives and parks keeps being inferred for as long as the detector
  sees it, although nothing moves;
- the frames inferred since the last change or detection have not all been
  reported back without objects yet (reason `HOLD`). A source never goes idle
  on results it has not seen.

Safety rules:

- A frame the gate cannot analyse is always inferred (`FAILSAFE`).
- If frames sent for inference stop coming back as inferred for
  `feedback-timeout-ms`, the source is inferred on every frame (`FAILSAFE`)
  until they do.
- A sudden jump to more than `global-change-ratio` of the cells over threshold
  (lights, IR cut, camera moved) is inferred and restarts the warm-up.
- While idle, one frame every `heartbeat-ms` is inferred. It catches what
  change detection cannot: an object that is present but produced no change.
  The interval can adapt, both ways and both off by default:
  `heartbeat-min-ms` starts each idle period with a shorter interval that
  doubles up to `heartbeat-ms`, which only costs GPU; `heartbeat-max-ms`
  lets the interval keep doubling above `heartbeat-ms` while every heartbeat
  comes back without objects, which saves GPU on a scene that stays empty
  and delays finding a motionless object by up to that long.

The second and third conditions for staying active, and the feedback timeout,
need `nvdseviungate`. Without it the decision uses change only.

### Objects that do not move

A parked car keeps its camera inferred on every frame for as long as the
detector sees it. `static-object-interval=N` lowers that to one frame in
N+1, like `interval` of `nvinfer` but for each camera on its own and only in
this situation; the tracker fills in the frames between. It is meant for car
parks, yards and loading docks. On a road, where something always moves, it
saves next to nothing.

> **It is off by default because it can delay a detection.** A new object that
> appears without putting a single cell over threshold is found up to N
> frames later, and about one second at most, instead of on the next frame.
> It is the blind spot of an idle source, with a much shorter wait. Any
> visible change is inferred on the frame where it happens, as always.

The frames in between are skipped (reason `STATIC_OBJECT`, state `ACTIVE`)
only while all of this holds:

- no change was confirmed for `static-object-delay-ms`, nor for `hold-ms`;
- the last 8 inferred frames came back with objects, and with the same
  number of them. One empty result, or a different number, and every frame is
  inferred until 8 agree again;
- not one cell of the frame is over threshold, not even unconfirmed;
- no more than N frames in a row are skipped, and the next frame is still
  within one second, and within a third of `object-hold-ms`, of the last
  inferred one. The time of the next frame is estimated with the longest
  frame interval of the last 32 frames or more, so nothing is skipped at one
  frame per second, and a camera at 2 has every other frame inferred at
  least. A frame that arrives later than that is inferred when it comes;
- the last inferred frames came back within two intervals. A pipeline whose
  results take longer than about one interval saves less;
- every object counted has at least half of its box outside the
  [excluded areas](#excluded-areas): the change detector would not see
  another one move;
- `nvdseviungate` is linked and `mode=1`.

A vehicle that has just parked is itself a change until the background
absorbs it (four times `background-tau-ms`, 40 s by default), so the lower rate
starts that much after it stops. A detector that keeps changing its mind about
a distant object keeps the source at the full rate; restrict presence with
`operate-on-class-ids`. Leave `interval` of `nvinfer` at 0: the two would
multiply. `frames-static-object` in the
[statistics per source](#nvdsevigate) counts the frames skipped. See
[Trackers](#trackers) before enabling it.

### What is per source and what is global

State is always per source: every camera has its own background model, noise
estimate, state machine and counters, keyed by its `nvstreammux` pad index, so
one camera sleeps while its neighbour in the same batch stays active.

Settings are element-wide by default and can be overridden per source in a
[configuration file](#configuration-file).

## Requirements

- DeepStream SDK 9.0, 9.1 or 9.2, x86_64 with an NVIDIA dGPU
- CUDA toolkit of the DeepStream release (13.1 for 9.0, 13.2 for 9.1 and 9.2)
- GStreamer 1.0 development packages
- yaml-cpp development package (`libyaml-cpp-dev`), already in the DeepStream
  containers

Built and tested in `nvcr.io/nvidia/deepstream:9.0-triton-multiarch`,
`nvcr.io/nvidia/deepstream:9.1-triton-multiarch` and
`ghcr.io/nvidia/deepstream:9.2-triton-multiarch`. Jetson is not supported
yet: frames in `NVBUF_MEM_SURFACE_ARRAY` memory are marked `FAILSAFE`.

## Build

```bash
make CUDA_VER=13.2                 # builds libnvdsgst_evi.so
sudo make install CUDA_VER=13.2    # copies it to the DeepStream plugin dir
```

Inside a container, with the repository mounted:

```bash
scripts/docker_run.sh make CUDA_VER=13.2
DS_IMAGE=nvcr.io/nvidia/deepstream:9.0-triton-multiarch scripts/docker_run.sh make CUDA_VER=13.1
```

## Use

```bash
export GST_PLUGIN_PATH=$PWD/src/gst-plugins/gst-nvdsevi
gst-launch-1.0 -m \
  nvstreammux name=m batch-size=2 width=1920 height=1080 batched-push-timeout=40000 ! \
  nvdsevigate stats-interval=5 ! \
  nvinfer config-file-path=<pgie config> ! \
  nvdseviungate ! \
  nvtracker ... ! nvdsosd ! ... \
  uridecodebin uri=<camera 0> ! m.sink_0 \
  uridecodebin uri=<camera 1> ! m.sink_1
```

Place `nvdsevigate` and `nvdseviungate` directly around the primary inference
element. Nothing that reads the batch (a tracker, `nvdspreprocess`,
`nvvideoconvert`, a tiler, a demuxer) may sit between them; a `queue` is fine.
The two elements find each other on their own, through a query the gate sends
downstream.

Build the detector engine with a dynamic batch (the default when `nvinfer`
builds it from ONNX): the saving comes from the detector running on a smaller
batch. A static-batch engine or DLA runs the full batch whatever it is given.

### Try it on your own videos

`scripts/run_video.sh` runs video files through the complete pipeline with the
DeepStream sample detector and writes what is needed to judge the result:

```bash
EVI_VIDEOS=~/videos scripts/docker_run.sh \
  scripts/run_video.sh -o out/test1 /videos/quiet.mp4 /videos/busy.mp4
```

`EVI_VIDEOS` mounts a directory of videos read-only at `/videos` in the
container.

| Output | Content |
|---|---|
| `recording.mp4` | The streams side by side, with detections and, on each stream, `EVI INFER/SKIP \| state \| reason \| changed cells` and the area that changed |
| `decisions.csv` | One line per frame: decision, reason, state, changed cells, brightness offset, timestamp |
| `detections.csv` | One line per frame sent for inference: inferred, objects |
| `objects.csv` | One line per object counted as presence: class, confidence, box |
| `summary.txt` | Per source: frames inferred and skipped, share of inference saved, frames per reason |

Options: `-m 0` to measure without gating, `-c FILE` for a configuration file
with per-source settings and excluded areas, `-p "hold-ms=5000 threshold=5"` for gate
properties, `-u "operate-on-class-ids=0;1;2"` for ungate properties, `-i FILE`
for another `nvinfer` configuration.

For a reference run in which every frame is inferred but still logged, to
compare what gating skipped, use `-p "warmup-ms=4000000000"`.

**Check which classes keep your cameras awake.** Any object the detector
reports counts as presence by default. A detector that reports static scene
furniture (the sample detector reports road signs) keeps a camera awake
forever; restrict presence with `operate-on-class-ids`.

## Gst properties

### nvdsevigate

| Property | Meaning | Type and range | Default |
|---|---|---|---|
| `unique-id` | Identifier written to the metadata | Unsigned integer | 31 |
| `gpu-id` | GPU the detector runs on; must be the GPU that holds the frames | Unsigned integer | 0 |
| `enable` | When false, buffers pass through and no metadata is attached | Boolean | true |
| `mode` | `0`: measure only, every frame reaches the detector. `1`: gate, frames that do not need inference are hidden from it. Needs `nvdseviungate` | 0 or 1 | 1 |
| `config-file` | Path of a [configuration file](#configuration-file). Setting it while playing reloads the file | String | |
| `debug-overlay` | Attach display metadata with the decision, the settings in effect, the changed area (yellow box) and the excluded areas (shaded red), drawn by `nvdsosd` | Boolean | false |
| `exclusion-as-exit` | When true, an object entirely inside the excluded areas of its source is treated as gone and does not keep the source active ¹ ² | Boolean | false |
| `max-sources` | Sources (mux pad indexes) the gate keeps state for; also the largest batch | 1 to 65536 | 256 |
| `max-cells` | Maximum cells per source; the cell size doubles until the grid fits | 64 to 1048576 | 8192 |
| `cell-size` | Edge of a cell in pixels | 4 to 256 | 16 |
| `row-step` | Reads one luma row out of this many | 1 to 16 | 1 |
| `threshold` | Minimum difference to the background, in grey levels ¹ | 1 to 255 | 3 |
| `noise-factor` | A cell changes when it exceeds this many times its own noise ¹ | 0 to 64 | 4 |
| `min-neighbors` | Changed neighbour cells needed to confirm a cell | 0 to 8 | 1 |
| `min-cells` | Confirmed cells needed to mark a frame as changed ¹ | Unsigned integer | 3 |
| `global-change-ratio` | Jump in the fraction of cells over threshold treated as a scene-wide change ¹ | 0.0 to 1.0 | 0.5 |
| `warmup-ms` | Time every frame of a new or reset source is inferred ¹ | Milliseconds | 2000 |
| `hold-ms` | Time a source keeps being inferred after its last change ¹ | Milliseconds | 2000 |
| `object-hold-ms` | Time a source keeps being inferred after the last frame with objects. Shorter than the time a result takes to come back (inference and queues), an object found by the heartbeat does not wake the source ¹ ² | Milliseconds | 3000 |
| `heartbeat-ms` | Interval between safety inferences while idle; 0 disables ¹ | Milliseconds | 10000 |
| `heartbeat-min-ms` | Not 0: the first heartbeat after a source goes idle comes after this long, and the interval doubles on each heartbeat up to `heartbeat-ms`. Costs GPU, never detections ¹ | Milliseconds | 0 |
| `heartbeat-max-ms` | Above `heartbeat-ms`: the interval of an idle source keeps doubling up to this, while each heartbeat comes back without objects. **An object that does not move is then found later**; 0 disables, maximum 600000 ¹ ² | Milliseconds | 0 |
| `feedback-timeout-ms` | Time without inference results after which a source is inferred on every frame ¹ ² | Milliseconds | 5000 |
| `static-object-interval` | Frames skipped between two inferred ones while objects are detected and none of them moves; see [Objects that do not move](#objects-that-do-not-move). **An object that appears without a visible change is found later.** 2 to 8 recommended, and at most a third of the tracker's `maxShadowTrackingAge`; needs `mode=1`; 0 disables ¹ ² | 0 to 60 | 0 |
| `static-object-delay-ms` | Time without change, and at least `hold-ms`, before `static-object-interval` takes effect ¹ ² | Milliseconds, 500 or more | 3000 |
| `background-tau-ms` | Time constant of the background model. A cell that stays strongly changed for 4 times this long is absorbed into it ¹ | Milliseconds | 10000 |
| `offset-exclude-masked` | **Experimental.** Brightness shift measured over the cells outside the excluded areas only, instead of over all cells; see [Excluded areas](#excluded-areas). No effect on a source without excluded areas | Boolean | false |
| `stats-interval` | Seconds between `nvdsevi-stats` bus messages; 0 disables | Seconds | 0 |
| `activity-events` | Post an `nvdsevi-activity` bus message when a source starts and when it stops being active (not idle) ¹ | Boolean | false |
| `source-stats` | Post an `nvdsevi-source-stats` bus message for every source each `stats-interval` seconds, and once more when it is removed or ends | Boolean | false |
| `stats` | Counters since start (read only) | GstStructure | |

¹ Can be overridden per source in the configuration file.
² Needs `nvdseviungate`.

The properties that size GPU memory and the kernels (`max-sources`,
`max-cells`, `cell-size`, `row-step`, `min-neighbors`, `gpu-id`) and
`unique-id` are fixed once the element starts. The others can be changed
while playing, and take effect on the next buffer. See
[Changing settings while playing](#changing-settings-while-playing).

`stats` and the `nvdsevi-stats` message carry `frames`, `frames-infer`,
`frames-skip`, `frames-gated` (really hidden from the detector),
`batches-compacted`, `batches-shared` (see [Limitations](#limitations)),
`frames-failsafe`, `frames-disabled`, `reports`, `linked`, `wake-events`,
`global-changes`, `gate-us-avg`, `gate-us-max`, `infer-latency-ms-avg` and
`infer-latency-ms-max` (over all sources; see the table below).

With `source-stats=1` each source gets an `nvdsevi-source-stats` message of
its own, for a dashboard or for tuning thresholds and excluded areas camera
by camera. All counters are since the source appeared. A source that is
removed or reaches its end posts them for the last time, whatever
`stats-interval` is, and is not posted again; another source on the same pad
starts from zero. When a source reconnects (`GST_NVEVENT_STREAM_RESET`) its
counters go on:

| Field | Meaning |
|---|---|
| `unique-id`, `source-id`, `pad-index` | The element and the source |
| `frames`, `frames-infer`, `frames-skip`, `frames-gated` | As in `nvdsevi-stats`, for this source |
| `frames-warmup`, `frames-motion`, `frames-hold`, `frames-object`, `frames-static-object`, `frames-heartbeat`, `frames-global-change`, `frames-failsafe`, `frames-no-change`, `frames-disabled` | Frames by reason of the decision; they add up to `frames` |
| `warmup-ms`, `active-ms`, `idle-ms` | Stream time in each state, from the timestamps of the frames |
| `wake-events`, `wakes-motion`, `wakes-object`, `wakes-global-change`, `wakes-failsafe` | Times the source left the idle state, in total and by reason |
| `state`, `epoch` | State on the last frame (0 warm-up, 1 active, 2 idle) and life of the source |
| `heartbeat-ms` | Heartbeat interval in effect on the last frame |
| `active-periods`, `active-periods-empty`, `frames-infer-empty` | Periods of activity that ended; those that ended with no object detected, and the frames inferred in them: the cost of waking up for nothing (the last two need `nvdseviungate`) |
| `infer-latency-ms-avg`, `infer-latency-ms-max` | Time of an inferred frame from the decision of the gate to its arrival at `nvdseviungate`: the inference element, its queue and whatever else is between the two EVI elements. 0 while no inferred frame came back; frames of a source with `enable=0` are not measured (needs `nvdseviungate`) |
| `brightness` | Mean luma of the last frame that was analysed, 0 to 255, over the cells outside the excluded areas. Luma is taken as encoded: with limited range video black is 16 and white 235 |

The latency is measured with the system clock, as the component latency of
DeepStream is: a clock that is set forward while a frame is in the detector
shows up in the maximum.

With `activity-events=1` (or the `[source-N]` key of the same name) the gate
posts an `nvdsevi-activity` message on the frame where a source stops being
idle and on the frame where it goes idle again, or when the source
reconnects, is removed or ends while active, for an application to start
and stop a recording, raise an event or send a message. It is off by default
because an application that does not read its bus would pile the messages
up. The gate only reports; what to do is up to the application.

| Field | Meaning |
|---|---|
| `unique-id`, `source-id`, `pad-index` | The element and the source |
| `active` | TRUE at the start of the activity, FALSE at its end |
| `reason` | At the start, why: `motion`, `object`, `global-change`, `failsafe` or `warmup` (a new source, or one that reconnected). At the end: `idle`, `source-reset`, `source-removed`, `end-of-stream` or `disabled` (`enable=0` set while active) |
| `frame-num`, `timestamp-ms`, `ntp-timestamp` | The frame; the last one of the source when it reconnected, was removed or ended |
| `duration-ms`, `frames-inferred` | At the end: stream time the source was active and frames inferred in it |
| `with-objects` | At the end: an object was detected in that time (needs `nvdseviungate`), to tell activity from a false wake-up. When the source reconnected, was removed or ended, the results of its last frames may be missing; the period is then not counted in `active-periods-empty` |

The end comes after `hold-ms` (and `object-hold-ms`), so a short pause does
not split one activity in two. `includes/gst-nvdsevimessage.h` has
`gst_nvdsevi_message_is_activity()` and `gst_nvdsevi_message_parse_activity()`;
the same start and end are in `NvDsEviMeta.event` for a pad probe, except the
end of a source that reconnected, was removed or ended: no frame carries it.
Neither is posted when the application stops the pipeline without an end of
stream.

Activity messages are posted with the buffer where the activity starts or
ends, however many there are. The `nvdsevi-source-stats` messages of an
interval are spread over several buffers when there are many sources: no more
are added to a buffer once it has 64 messages of either kind, and the rest
follows with the next buffers. The last message of a source that is removed or
ends is not held back.

`scripts/evi_metrics.py` turns both messages into Prometheus metrics
(`evi_frames_total{source_id,reason}`, `evi_state_seconds_total{source_id,state}`,
`evi_wake_events_total{source_id,reason}`,
`evi_infer_latency_milliseconds_avg{source_id}`,
`evi_brightness{source_id}` and others). It is a module with no
dependencies that an application imports and feeds with the bus messages; its
docstring has the three lines needed. Run as a script it takes a pipeline
description and serves its metrics; that needs the GStreamer Python bindings
(`python3-gi`, `gir1.2-gstreamer-1.0`), which the DeepStream images do not
include. The metrics endpoint of DeepStream
itself (`/api/v1/metrics` of `nvmultiurisrcbin`) has a fixed set of metrics
and cannot carry these.

### nvdseviungate

| Property | Meaning | Type and range | Default |
|---|---|---|---|
| `operate-on-gie-id` | Count only the objects of the inference element with this `unique-id` as presence; -1 counts any | Integer | -1 |
| `operate-on-class-ids` | Count only these class IDs as presence, e.g. `0;2`; empty counts every class | String | |
| `stats` | Counters since start (read only) | GstStructure | |

Use `operate-on-class-ids` when the detector also outputs classes that should
not keep a camera awake (road signs, for example).

`stats` carries `linked`, `batches`, `batches-restored`, `frames`,
`frames-restored`, `frames-inferred`, `frames-not-inferred`,
`frames-with-objects`, `objects-in-excluded-areas`, `frames-marked-empty` and `violations` (hidden frames that came back
inferred, which means an element between the pair does not follow the frame
count of the batch).

## Configuration file

`config-file` points to a configuration file in the style of the DeepStream
plugins, in one of two formats. As in `nvinfer` and `nvdsanalytics`, the
extension selects the format:

| Extension | Format | Sample |
|---|---|---|
| `.yml`, `.yaml` | YAML | [`configs/config_nvdsevi.yml`](configs/config_nvdsevi.yml) |
| anything else | key file | [`configs/config_nvdsevi.txt`](configs/config_nvdsevi.txt) |

Both have the same groups, keys, ranges and effect, and both can be
[reloaded while playing](#changing-settings-while-playing). As a key file:

```ini
[property]
config-width=1920
config-height=1080
hold-ms=2000
heartbeat-ms=10000

# Parking lot: the clock the camera draws and the street behind the lot are
# ignored.
[source-0]
exclude-clock=1500;1000;1900;1000;1900;1060;1500;1060
exclude-street=0;0;1920;0;1920;380;0;300
hold-ms=5000

# Noisy night camera.
[source-1]
threshold=6
min-cells=6

# Entrance: always inferred.
[source-2]
enable=0
```

The same in YAML:

```yaml
property:
  config-width: 1920
  config-height: 1080
  hold-ms: 2000
  heartbeat-ms: 10000

# Parking lot: the clock the camera draws and the street behind the lot are
# ignored.
source-0:
  exclude-clock: 1500;1000;1900;1000;1900;1060;1500;1060
  exclude-street: 0;0;1920;0;1920;380;0;300
  hold-ms: 5000

# Noisy night camera.
source-1:
  threshold: 6
  min-cells: 6

# Entrance: always inferred.
source-2:
  enable: 0
```

Values are written as in the key file: polygons are `x;y;x;y;...`, not YAML
lists, and switches are `0` or `1`. The rest of this document writes groups
and keys the key file way: `[source-0]` is `source-0:` in YAML.

- **`[property]`** (required) sets element properties for every source. Any
  writable property of the element is a valid key, and a value here overrides
  the one set on the element. `config-width` and `config-height` give the
  coordinate space of the polygon points, which are scaled to the frame size
  of each source; without them the points are in frame pixels.
- **`[source-N]`** overrides the settings for the source connected to
  `nvstreammux` `sink_N`. A source without a group uses the `[property]`
  values and its whole frame.

| `[source-N]` key | Meaning |
|---|---|
| `enable` | `0` turns the gate off for the source: every frame is marked for inference with reason `DISABLED` and is not analysed |
| `exclude-<label>` | Area to ignore, as a polygon `x;y;x;y;...` of three points or more. Several keys can be given. See [Excluded areas](#excluded-areas) |
| `exclusion-as-exit` | `1`: an object entirely inside the excluded areas is treated as gone; see [Excluded areas and objects](#excluded-areas-and-objects) |
| `activity-events` | `1`: post `nvdsevi-activity` messages for this source |
| `threshold`, `noise-factor`, `min-cells`, `global-change-ratio`, `warmup-ms`, `hold-ms`, `object-hold-ms`, `heartbeat-ms`, `heartbeat-min-ms`, `heartbeat-max-ms`, `feedback-timeout-ms`, `static-object-interval`, `static-object-delay-ms`, `background-tau-ms` | Same meaning and range as the property of the same name |

An unknown group or key, a value out of range or an unreadable file stops the
element from starting, with the reason in the error message. In YAML, so do a
file that is not valid YAML, a group or key given twice, a key without a
value, a YAML list or map as a value and a second document in the file. A
key file does not refuse a group or key given twice: the groups are merged and
the last value of a key is used.

### Excluded areas

The whole frame of a source is analysed, except the areas you exclude. There
is no "area of interest" to draw: anything not excluded can wake the source.

```ini
[source-0]
exclude-clock=935;15;1270;15;1270;70;935;70
exclude-trees=0;0;400;0;300;250;0;300
```

- Each area is a polygon with any number of points. Every cell the polygon
  touches is left out (cells are 16×16 pixels by default).
- Change inside an excluded area never wakes the source.
- Forgetting to exclude something costs inference, never detections: the
  source just wakes more often than it needed to.

**Exclude the clock.** Most cameras draw a clock on the picture. Its digits
change every second, which is a change like any other: left alone it wakes
the source once a second and the source never goes idle. Other candidates are
anything that moves and does not matter: vegetation, a flag, water, a road in
the background, a screen.

**Large, busy excluded areas (experimental).** The brightness shift that is
removed before looking for changes is the median over the whole picture. If
excluded areas cover more than half of it and change together (a road full of
traffic, a screen), that median follows them, and the part that is analysed
appears to change when it did not, or a change there can be cancelled.
`offset-exclude-masked=1` takes the median over the cells outside the
excluded areas. It is off by default because it has a risk of its own, which
has not been measured on real footage: with a small area left to analyse, an
object that covers more than half of it can be taken for a brightness shift.
It is a property of the element, for all its sources, and can be switched
while playing.

With `debug-overlay=1` the changed area is drawn on the picture; a small box
that sits on the clock, or that keeps returning to the same tree, shows what
to exclude.

### Excluded areas and objects

Excluded areas limit where *change* is looked for. By default they do not
affect objects: an object detected anywhere in the frame keeps the source
active. A vehicle that parks inside an excluded area stays monitored for as
long as the detector sees it.

An excluded area therefore decides what *wakes* a source, not what *keeps it
awake*. For an object that is inside an excluded area:

- Its movement does not wake the source.
- The heartbeat still infers one frame every `heartbeat-ms`, or less often,
  down to one every `heartbeat-max-ms`, if that is set. If the detector
  finds the object on that frame, the source wakes (reason `OBJECT`) and
  every frame is inferred again.
- The source then stays active for as long as the object is detected, and
  goes idle `object-hold-ms` after the last detection.

So a detectable object in an excluded area is found within `heartbeat-ms`
(up to `heartbeat-max-ms`, if that is set above it and the source has been
idle for long) and holds inference on from then. If that is not wanted, use
`exclusion-as-exit`:

| An object inside an excluded area | `exclusion-as-exit=0` (default) | `exclusion-as-exit=1` |
|---|---|---|
| Its movement wakes the source | no | no |
| The heartbeat detects it | yes | yes |
| It keeps the source active | yes | no |
| It is detected and tracked while the source is active for another reason | yes | yes |

On a street camera where only the near stretch of road is left to analyse,
people at the far end of the street kept the source active by default (13%
of inference saved); with `exclusion-as-exit=1` they did not (67% saved),
and no object crossing the near stretch was missed in either case.

![The same street camera with exclusion-as-exit off and on](docs/images/street_exclusion_as_exit.gif)

*The same camera with `debug-overlay=1`. The area shaded in red is excluded.
Left, `exclusion-as-exit` off: people at the far end of the street keep the
camera inferring. Right, on: they do not.*

With `exclusion-as-exit=1` (element property for all sources, or per source in
the configuration file), an object whose box lies entirely inside the excluded
areas of its source is treated as if it had left the scene. A vehicle that
drives into an excluded area and parks there stops counting, and the source
goes idle after `object-hold-ms` without any other object and without change.
The same applies to an object that was inside an excluded area from the
start. An object that overlaps any analysed cell still counts.

The test uses the whole box, with no anchor point: an object counts while
any part of its box is over an analysed cell, and is gone only when every
cell under its box is excluded. An object on the border of an excluded area
can alternate between the two from frame to frame; `object-hold-ms` absorbs
that, since the source only goes idle after that long without any counted
object. There is no spatial hysteresis and no choice of anchor point yet; see
the [Roadmap](#roadmap).

With a tracker, `exclusion-as-exit` lets a source go idle while the tracker
still holds targets inside the excluded areas. So that the tracker does not
keep predicting them, `nvdseviungate` hands the frames such a source skips
while idle to the tracker as inferred and empty; see
[Trackers](#trackers).

Objects inside excluded areas are still detected and tracked while the source
is active for another reason; they just do not keep it active. The option has
no effect on a source without excluded areas, and needs `nvdseviungate`,
whose `stats` count the objects left out as `objects-in-excluded-areas`.

### Changing settings while playing

Element-wide settings are properties and can be set at any time. Per-source
settings and excluded areas are changed by reloading the configuration file, as with
`nvdsanalytics`:

| How | Effect |
|---|---|
| Set `config-file` | Loads that file on the next buffer; an empty string removes all per-source settings and excluded areas |
| Emit the `reload-config` action signal | Reads the current file again, after it was edited |
| Send a `nvdsevi-reload-config` custom downstream event | Same as the signal; with a `config-file` string field, same as setting the property |

```c
g_object_set (gate, "config-file", "/etc/evi/night.txt", NULL);
g_signal_emit_by_name (gate, "reload-config");
```

- The reload replaces the per-source settings and the excluded areas. The background
  model and the state of every source are kept, so cameras do not go through
  a warm-up again.
- The file is validated as a whole before anything is applied. If it is
  invalid, a warning is posted, the previous settings stay in effect and the
  pipeline keeps running.
- `[property]` keys of properties that cannot change while playing are
  ignored on a reload, with a warning in the log if the value differs.
- After every reload the element posts a `nvdsevi-config-reloaded` element
  message with `config-file` and `success`.

#### REST

The element is ready to be driven over REST, but no REST endpoint ships with
this release.

- The hook is in place and tested: `nvdsevi-reload-config` is a custom
  downstream event, the same mechanism `nvmultiurisrcbin` uses to forward
  `/api/v1/analytics/reload-config` to `nvdsanalytics`.
- An application that starts the DeepStream REST server itself can already
  register a custom endpoint (`custom_cb_endpt` in `nvds_rest_server.h`) and
  send that event, or emit the signal, from its handler.
- With `nvmultiurisrcbin`, which starts the REST server internally with a
  fixed set of endpoints, an EVI endpoint needs a change in that element.
  That is planned for a later release; see the [Roadmap](#roadmap).

## Metadata

`includes/nvds_evi_meta.h` defines `NvDsEviMeta`, attached to every
`NvDsFrameMeta` as an `NvDsUserMeta` of type `NVDS_EVI_FRAME_META`. It survives
`nvstreamdemux`.

```c
NvDsEviMeta *evi = nvds_evi_get_frame_meta (frame_meta);
if (evi && !evi->infer) {
  /* Not inferred: the frame has no detections because the detector did not
   * run on it, not because the scene was found empty. */
}
```

| Field | Meaning |
|---|---|
| `infer` | The frame needs inference |
| `gated` | The frame was hidden from the inference element |
| `reason` | `WARMUP`, `MOTION`, `HOLD`, `OBJECT`, `STATIC_OBJECT`, `HEARTBEAT`, `GLOBAL_CHANGE`, `FAILSAFE`, `NO_CHANGE` or `DISABLED` |
| `state` | `WARMUP`, `ACTIVE` or `IDLE` after this frame |
| `score` | Fraction of the enabled cells that changed |
| `changed_cells`, `raw_cells`, `total_cells` | Confirmed, over-threshold and enabled cells |
| `global_offset` | Brightness shift removed, in grey levels |
| `change_left/top/width/height` | Bounding box of the change, in pixels of the frame as batched by the stream muxer |
| `frames_since_infer` | Consecutive frames of the source that did not need inference |
| `sequence`, `epoch`, `timestamp_ms` | Per-source frame counter, life of the source in the gate (increases each time the source starts over), and stream time of the frame |
| `heartbeat_ms` | Heartbeat interval in effect for the source |
| `event` | `NVDS_EVI_EVENT_ACTIVITY_START` or `NVDS_EVI_EVENT_ACTIVITY_END` on the frame where the source stops or starts being idle; otherwise `NVDS_EVI_EVENT_NONE`. A source that is removed, ends or reconnects while active has no frame with the end |
| `decide_system_time` | System time of the decision in milliseconds, in the format of the DeepStream latency metadata (`in_system_timestamp`) |
| `brightness` | Mean luma of the cells outside the excluded areas, 0 to 255; 0 if the frame was not analysed. No decision uses it |

`version` is `NVDS_EVI_META_VERSION`, 4 at present. New fields are added at
the end, so code built against an earlier version keeps reading the fields it
knows.

## Camera health

`nvdsevihealth` is a separate, optional element that looks at each camera
twice a second and reports when something is wrong with it. **It only
reports**: it never drops, delays or changes a buffer, and `nvdsevigate`
decides the same with or without it.

| Problem | Reported when | Property to turn it off |
|---|---|---|
| `black` | 98% of the picture is darker than `black-level` for `black-ms` | `black-ms=0` |
| `white` | 98% of the picture is at `white-level` or brighter for `white-ms` | `white-ms=0` |
| `covered` | the picture loses most of its usual detail within a few seconds, for `covered-ms` | `covered-ms=0` |
| `frozen` | the picture is exactly the same for `frozen-ms` | `frozen-ms=0` |
| `no-signal` | the source stops delivering frames for `signal-timeout-ms` | `signal-timeout-ms=0` |

A problem ends when its condition has been absent for `clear-ms`. More than
one can be present: a black picture without any noise is `black` and `frozen`.

```bash
nvstreammux name=m ... ! nvdsevihealth config-file=health.txt ! \
  nvdsevigate ... ! nvinfer ... ! nvdseviungate ... ! ...
```

Put it anywhere after `nvstreammux` and before `nvstreamdemux`, but not
between `nvdsevigate` and `nvdseviungate`, where frames are hidden. It works
without them.

It is new and has only run on synthetic pictures, not on real cameras. Watch
what it reports on yours before acting on it.

### How it decides

- **The picture** is reduced to one mean and one sharpness value per cell on
  the GPU, as in the gate. A source with nothing wrong is analysed every
  `interval-ms`; one that has a problem, or may have one, on every frame.
- **`frozen`** compares the cells of two analysed pictures and wants them
  equal. The noise of a sensor changes most cells of a scene in which nothing
  moves, so an empty corridor is not frozen. A test pattern, a still image
  used as a source or a slide is, and is reported.
- **`covered`** compares the sharpness of the picture with what is usual for
  the camera, learnt during `learn-ms` and then followed slowly
  (`baseline-tau-ms`). Only a sudden loss counts: fog and nightfall take
  longer. After turning a camera to another scene, emit the `reset-baseline`
  action signal with its pad index (`G_MAXUINT` for all of them).
- **`no-signal`** cannot use the timestamps of the source, since there are
  none. The time without frames is measured with the timestamps of the other
  sources, so a file played faster than real time gives the same result. If no
  source delivers anything, no buffer reaches the element, and the wall clock
  is used. Nothing is reported while the pipeline is paused, while an element
  further down holds the buffer, or for a source that ended, was removed or
  never delivered a frame. The source is back when its frames have arrived for
  `clear-ms` without a gap as long as the timeout.

### Properties of nvdsevihealth

| Property | Meaning | Type and range | Default |
|---|---|---|---|
| `unique-id` | Identifies the element in the metadata and the messages | Unsigned integer | 32 |
| `gpu-id` | GPU that analyses the frames; must be the one that holds them | Unsigned integer | 0 |
| `enable` | `0`: buffers pass through untouched, without metadata, and reported problems end | Boolean | 1 |
| `config-file` | Configuration file, see below | String | |
| `interval-ms` | Time between two analysed frames of a source with nothing wrong; 0 analyses every frame | 0 to 60000 | 500 |
| `black-level` | A cell is black below this mean luma. Video black is 16 | 0 to 255 | 24 |
| `black-ms` | Time the picture must be black; 0 turns the detector off | Unsigned integer | 5000 |
| `white-level` | A cell is white from this mean luma on. Video white is 235 | 0 to 255 | 230 |
| `white-ms` | Time the picture must be white; 0 turns the detector off | Unsigned integer | 5000 |
| `covered-ratio` | Fraction of the usual sharpness below which the camera is covered | 0 to 1 | 0.25 |
| `covered-ms` | Time the camera must be covered; 0 turns the detector off | Unsigned integer | 3000 |
| `frozen-max-cells` | Cells that may differ between two pictures that count as the same | Unsigned integer | 0 |
| `frozen-ms` | Time the picture must stay the same; 0 turns the detector off | Unsigned integer | 10000 |
| `signal-timeout-ms` | Time without frames after which a source has no signal; 0 turns the detector off | Unsigned integer | 10000 |
| `clear-ms` | Time without the condition after which a problem ends | Unsigned integer | 5000 |
| `learn-ms` | Time a new source is observed before `covered` is judged | Unsigned integer | 60000 |
| `baseline-tau-ms` | Time constant with which the usual sharpness follows the scene | 1 or more | 3600000 |
| `health-events` | Post `nvdsevi-health` messages | Boolean | 1 |
| `debug-overlay` | Attach the problems and measurements as text for `nvdsosd` | Boolean | 0 |
| `stats-interval` | Seconds between `nvdsevi-health-stats` messages; 0 posts none | Unsigned integer | 0 |
| `source-stats` | Post `nvdsevi-health-source-stats` for each source every `stats-interval` seconds and when it ends | Boolean | 0 |
| `max-sources`, `max-cells`, `cell-size` | As in `nvdsevigate` | | 256, 8192, 16 |
| `stats` | Counters since start (read only) | GstStructure | |

To turn a detector off use its time, as in the first table. With
`black-level=0` or `white-level=0` a blank picture is not even recognised as
such, and can then be reported as `covered`.

### Configuration file of nvdsevihealth

The same format as for `nvdsevigate` (key file or YAML, `[property]`,
`[source-N]`, `exclude-<label>`), checked and
[reloaded](#changing-settings-while-playing) in the same way, but a file of its
own with its own keys. Samples:
[`configs/config_nvdsevihealth.txt`](configs/config_nvdsevihealth.txt) and
[`.yml`](configs/config_nvdsevihealth.yml).

```ini
[property]
config-width=1920
config-height=1080

# The clock goes on over a frozen picture: ignore it.
[source-0]
exclude-clock=1500;1000;1900;1000;1900;1060;1500;1060

# A store room that is dark when the lights are out.
[source-1]
black-ms=0
covered-ms=0
```

A `[source-N]` group takes `enable` (`0` leaves the source out altogether),
`exclude-<label>`, `health-events`, and every property from `interval-ms` to
`baseline-tau-ms`.

**Exclude the clock** here too. Its digits change on a frozen picture, which is
then not recognised as frozen, and white text on more than 2% of the cells
keeps a black picture from being black.

The custom downstream event `nvdsevi-reload-config` makes both elements read
their files again. With a `config-file` field it is for the gate only; the event
of this element is `nvdsevi-health-reload-config`.

### Metadata and messages of nvdsevihealth

Every frame carries an `NvDsEviHealthMeta`
(`nvds_evi_get_health_meta()` in `includes/nvds_evi_meta.h`), which survives
`nvstreamdemux`:

| Field | Meaning |
|---|---|
| `problems` | Bits (`NVDS_EVI_HEALTH_BLACK`, `_WHITE`, `_COVERED`, `_FROZEN`, `_NO_SIGNAL`) of the problems reported and not ended |
| `suspects` | Bits of the conditions present in the last analysed frame, confirmed or not |
| `analysed` | This frame was analysed; otherwise the values are those of the last one that was |
| `brightness`, `contrast` | Mean and standard deviation of the cells, in grey levels |
| `sharpness_ratio`, `baseline_ready` | Sharpness over the usual one, and whether it can be judged (0 if not) |
| `frozen_ms` | Time the picture has been the same |
| `version`, `unique_id`, `timestamp_ms` | Version 1, the element, and the stream time of the frame |

A source without signal has no frames to carry metadata, so rely on the bus
messages for it. An `nvdsevi-health` message is posted when a problem starts and
when it ends:

| Field | Meaning |
|---|---|
| `unique-id`, `source-id`, `pad-index` | The element and the source |
| `problem` | `black`, `white`, `covered`, `frozen` or `no-signal`; later versions may add others |
| `active` | TRUE when it starts, FALSE when it ends |
| `value`, `threshold` | What was measured and the setting it is compared with: brightness, sharpness ratio, or milliseconds |
| `timestamp-ms`, `ntp-timestamp` | Stream time of the source, and NTP time of the frame (0 for `no-signal`) |
| `duration-ms` | At the end: time since the start message. It includes `clear-ms` |

A problem also ends when its detector is turned off, or when the source ends, is
removed or starts again. `gst_nvdsevi_message_is_health()` and
`gst_nvdsevi_message_parse_health()` are in `includes/gst-nvdsevimessage.h`.

`nvdsevi-health-source-stats` has the frames, the measurements and, for each
problem, `<problem>-count` and `<problem>-active-ms`.

### What it does not see

- `covered`: a camera that was covered when it was added, or while the picture
  was black; a cover with a texture of its own; part of the picture covered;
  a loss of detail that takes longer than a few seconds. A scene in which
  less than 5% of the cells have texture (a bare wall) is not judged.
- Lights that go out suddenly and leave a dim picture that is not black can be
  reported as `covered`.
- The noise of the sensor counts as detail: with a very noisy picture or a
  scene with little texture, a covered camera may stay above `covered-ratio`.
- `frozen`: a frozen picture with something drawn on it that changes, unless
  that is excluded. A decoder that adds changes of its own hides it too.
- A camera that was moved or is out of focus: not covered yet.
- Frames in formats or memory that the gate cannot analyse either (see
  [Limitations](#limitations)): only their signal is watched, with a warning in
  the log and in `frames-failed`.

## Trackers

`nvtracker` goes after `nvdseviungate` and receives every frame. On a frame
that was not inferred it finds `bInferDone == FALSE`, as with the `interval`
property of `nvinfer`.

- Supported: IOU, NvSORT, NvDeepSORT and NvDCF. IOU, NvSORT and NvDCF were
  run (see [Measured](#measured)); NvDeepSORT was not.
- Keep `object-hold-ms` longer than the tracker's `maxShadowTrackingAge`
  (in frames, converted with the stream frame rate). A source then only goes
  idle after its targets have been terminated, and an idle source holds no
  target. With the default tracker settings (`maxShadowTrackingAge` 38 to 51
  frames) the default 3000 ms is enough at 20 fps and above.
- Not supported: MaskTracker runs its image encoder on every frame of every
  source, so gating the detector saves little.
- The tracker itself is not gated. IOU and NvSORT do no work on a frame
  without detections; NvDCF and NvDeepSORT still convert the batch surface.

### Trackers and `static-object-interval`

On a frame skipped with reason `STATIC_OBJECT` the tracker predicts its
targets, as it does with `interval` of `nvinfer`. What reaches the
application depends on the tracker:

- IOU and NvDCF report the target on the skipped frames, as a predicted box.
- **NvSORT, in its sample configuration, does not**: without a detection the
  target falls below `minTrackerConfidence`. The ID is kept, but the object is
  missing from the output of N frames out of N+1, and whatever counts objects
  per frame after the tracker (`nvdsanalytics`, for example) sees it blink.
  Prefer IOU or NvDCF with this option, or an application that tolerates the
  gaps.
- Without a tracker, objects are present only on the inferred frames.

Each skipped frame ages the targets. Keep `static-object-interval` at most a
third of the tracker's `maxShadowTrackingAge`, so that a detection or two can
fail before a target ends. The sample configurations have 38 (IOU), 26
(NvSORT), 51 (NvDCF) and 68 (NvDeepSORT): up to 8 suits all of them, and 2 to
8 is the recommended range. The 8 agreeing results required first are more
than the `probationAge` of the sample configurations; with a tracker set to a
longer probation, a new target could end on the first skipped frame.

### Trackers and `exclusion-as-exit`

Without `exclusion-as-exit` a source only goes idle when it has no object
left, so the tracker holds no target for it. With `exclusion-as-exit` a
source can go idle while an object is still being tracked inside an excluded
area. Left alone, IOU and NvDCF keep reporting that target as a predicted
box on every frame that is not inferred, for as long as the source is idle.
NvSORT does not: in its sample configuration a target without a detection
falls below `minTrackerConfidence` and is not reported.

To make every tracker behave the same, `nvdseviungate` sets `bInferDone` on
the frames a source with `exclusion-as-exit` skips while idle. The tracker
then sees an inferred frame without objects, stops reporting the target and
ends it after `maxShadowTrackingAge`. This is the meaning of the option
applied to tracking: the object is treated as gone. Frames skipped by
`static-object-interval` are never marked: their objects are still there.

Consequences:

- On those frames `bInferDone` no longer tells whether the detector ran. Use
  `NvDsEviMeta.infer`, which is always right. Only `nvtracker` reads
  `bInferDone` in the DeepStream elements.
- An object in an excluded area that is still there at the next heartbeat is
  detected again. If its target has not ended yet it keeps its ID; otherwise
  it gets a new one. IDs of objects inside excluded areas are therefore not
  stable while the source is idle. IDs of objects in the analysed area are
  not affected.
- `nvdseviungate` counts these frames in `stats` as `frames-marked-empty`.

Measured on the street recording, tracker output on frames that were not
inferred went from 2,029 objects (NvDCF) and 3,024 objects (IOU) to none,
and every track crossing the analysed area was still reproduced on every
frame with a single ID. With NvSORT there was none before or after.

## Tests

```bash
make CUDA_VER=13.2 check            # CUDA kernels vs host reference, and state machines
make CUDA_VER=13.2 check-health     # camera health decisions only; no GPU
make CUDA_VER=13.2 check-config     # configuration file parser, key file vs YAML; no GPU
make CUDA_VER=13.2 check-pipeline   # metadata on every frame, configuration file
make CUDA_VER=13.2 check-health-pipeline  # nvdsevihealth on synthetic sources
make CUDA_VER=13.2 check-gating     # real gating with the sample detector
make CUDA_VER=13.2 bench            # detector timing
```

Three tools for runs on your own videos are built with
`make -C tests CUDA_VER=13.2 evi_tracker_compare evi_latency evi_capacity`;
each prints its usage when run without arguments.
`scripts/measure_gpu_load.sh` runs `evi_capacity` with and without the EVI
elements while `nvidia-smi` samples the card, and prints a table with the GPU
load of a number of cameras and the number of streams the pipeline sustains.

`check` needs only CUDA and a GPU. The CUDA kernels use integer arithmetic
and must match the host reference implementation bit for bit.

`check-config` needs GStreamer and yaml-cpp, but no GPU: it runs the parser
on a stand-in element and verifies that a YAML file and a key file with the
same settings give the same configuration, or the same error.

`check-health` feeds the health decisions with scripted statistics, and with
synthetic pictures through the host reference: each problem with its times,
each detector off, and scenes that must not be reported (still with sensor
noise, moving object, changes of light, fog, night with a lit window).
`check-health-pipeline` does it with the element: the patterns of
`videotestsrc`, scripted cameras, sources that stop and come back, pause, a
blocked pipeline, configuration files, and the decisions of the gate with and
without it. It takes about three minutes, some of it in real time.

`check-gating` runs `nvdsevigate ! nvinfer ! nvdseviungate` with the
DeepStream sample detector and verifies that every frame of every source
reaches the end once, in order and on the surface it entered with; that a
frame is inferred if and only if the gate asked for it; that a motionless
picture with vehicles is never put to sleep; that with
`static-object-interval` it is inferred at the lower rate and a tracker still
reports objects on every frame, with and without `exclusion-as-exit`; that no
source sleeps when inference results stop arriving; and that a branch sharing the buffers
through a `tee` before the gate sees every batch whole. The first run builds the TensorRT engine.

### Measured

Gating, four sources in one batch for 30 s, three static and one traffic
video, DeepStream 9.1, sample detector:

| Source | Frames | Sent to the detector | Hidden |
|---|---|---|---|
| static × 3 | 900 each | 125 each | 775 each (86%) |
| traffic | 900 | 900 | 0 |

A still picture with vehicles, 30 s: 900 of 900 frames inferred with
`nvdseviungate` (reason `OBJECT`); without it the same picture is judged idle
on 778 frames. With the vehicles inside an excluded area, 900 of 900 frames
are still inferred by default, and 775 are hidden with `exclusion-as-exit=1`.

Detector cost (submit, two kernels, result copy, synchronise), synthetic
frames in device memory, RTX 2070 SUPER shared with a desktop session:

| Batch | Median per batch | Per frame |
|---|---|---|
| 32 × 1080p | 0.24 ms | 7.4 µs |
| 64 × 1080p | 0.42 ms | 6.5 µs |
| 64 × 1080p, `row-step=4` | 0.16 ms | 2.5 µs |
| 16 × 2160p | 0.40 ms | 25 µs |

Real footage: three 30-minute recordings of a rural highway camera
(1280×720, 15 fps, 81,500 frames, light traffic), in one batch, sample
detector, DeepStream 9.1:

| Run | Inference saved | Events with a moving object not inferred |
|---|---|---|
| defaults | 0% | 0 of 30 |
| `operate-on-class-ids=0;1;2` | 40.4% (67%, 39%, 15% per camera) | 0 of 30 |
| same, with everything but the road excluded | 71.3% (84%, 72%, 58% per camera) | 2 of 30, both in the excluded area |

With defaults nothing was saved because the detector reported road signs in
almost every frame. The events are those of a reference run with every frame
inferred, grouped in time; "moving" means the detected box travelled at least
40 pixels. In one event of the second run the first 12 frames with a
detection (0.8 s) were not inferred. The events the gate did not infer in
that run were detections below 0.5 confidence at fixed positions of an empty
scene. This is one camera and one detector; it is not a general accuracy
claim.

Tracking on the same footage (cut to 27,000 frames per camera), comparing
`nvinfer ! nvtracker` with `nvdsevigate ! nvinfer ! nvdseviungate !
nvtracker`, presence restricted to classes 0, 1 and 2, sample tracker
configurations (`tests/evi_tracker_compare`):

| Tracker | Inference saved | Reference tracks with a moving object | Missed | Split over several IDs | Tracker output on frames not inferred |
|---|---|---|---|---|---|
| IOU | 40.7% | 11 | 0 | 0 | 0 |
| NvSORT | 40.7% | 8 | 0 | 0 | 0 |
| NvDCF | 40.9% | 18 | 0 | 0 | 0 |

Every frame of those tracks was reproduced in the gated run. The traffic is
light, so this shows that nothing broke on this footage, not how dense scenes
behave.

On a street camera with everything but the near stretch of road excluded
(3,304 frames), counting the reference tracks that cross that stretch and
only the part of each track inside it:

| Tracker | Configuration | Inference saved | Tracks | Missed | Split over several IDs | Frames reproduced | Tracker output on frames not inferred |
|---|---|---|---|---|---|---|---|
| IOU | default | 12.9% | 11 | 0 | 0 | 750 of 750 | 0 |
| IOU | `exclusion-as-exit` | 66.8% | 11 | 0 | 0 | 750 of 750 | 0 |
| NvSORT | default | 12.9% | 12 | 0 | 0 | 679 of 679 | 0 |
| NvSORT | `exclusion-as-exit` | 66.8% | 12 | 0 | 0 | 679 of 679 | 0 |
| NvDCF | default | 12.9% | 10 | 0 | 0 | 751 of 751 | 0 |
| NvDCF | `exclusion-as-exit` | 66.9% | 10 | 0 | 0 | 751 of 751 | 0 |

Latency, from the DeepStream component latency metadata
(`tests/evi_latency`), three 720p cameras per batch, NvDCF tracker, in
milliseconds per batch, one run of each configuration:

| | Mean | p50 | p95 | p99 |
|---|---|---|---|---|
| `nvdsevigate`, real time | 0.29 | 0.33 | 0.43 | 0.46 |
| `nvdsevigate`, pipeline saturated | 0.29 | 0.18 | 0.76 | 1.22 |
| `nvdseviungate`, real time | 0.011 | 0.011 | 0.019 | 0.034 |
| `nvdseviungate`, pipeline saturated | 0.004 | 0.003 | 0.006 | 0.013 |

| Time in `nvinfer` per batch | No EVI | EVI, `mode=0` | EVI, `mode=1` |
|---|---|---|---|
| Real time, median | 3.69 | 3.67 | 2.79 |
| Real time, mean | 4.79 | 4.66 | 3.47 |
| Pipeline saturated, mean | 6.14 | 5.48 | 3.08 |

| Mean latency of a frame, decoder to sink | No EVI | EVI, `mode=0` | EVI, `mode=1` |
|---|---|---|---|
| Pipeline saturated | 38.3 | 38.3 | 26.0 |

In real time the elements add about a third of a millisecond per batch, and
gating takes about a millisecond off `nvinfer`; the means include the first
batches, which take hundreds of milliseconds in every pipeline. With the
pipeline saturated (files played as fast as possible) the detector is the
bottleneck, and gating shortens the frame latency by a third. The frame
latency in real time is not given: with files, real time is made by holding
each frame after the decoder, and that wait is counted as latency (about
790 ms in the three pipelines alike). It needs live cameras to be measured.

GPU load (`scripts/measure_gpu_load.sh`), DeepStream 9.1, RTX 2070 SUPER with
nothing else on it, the highway recordings (720p, 15 frames per second)
repeated to fill the batch, sample detector, NvDCF tracker, presence classes
`0;1;2`. One run of 45 to 50 seconds per line; GPU, memory and power as
reported by `nvidia-smi` for the card.

Cameras playing in real time:

| Cameras | Pipeline | Frames inferred | GPU | Power | GPU memory |
|---|---|---|---|---|---|
| 4 | No EVI | 100% | 6.0% | 49.0 W | 921 MiB |
| 4 | EVI, `mode=1` | 48.9% | 3.2% | 45.4 W | 917 MiB |
| 8 | No EVI | 100% | 10.3% | 51.9 W | 1050 MiB |
| 8 | EVI, `mode=1` | 52.3% | 6.2% | 48.7 W | 1084 MiB |
| 16 | No EVI | 100% | 20.6% | 62.9 W | 1367 MiB |
| 16 | EVI, `mode=1` | 55.2% | 11.7% | 56.1 W | 1415 MiB |

With `mode=0` (measuring only) the GPU load was that of the pipeline without
EVI (6.0%, 11.0% and 20.3%). Every source kept its frame rate in every run.

Files played as fast as possible:

| Sources in the batch | Pipeline | Frames inferred | Frames per second | Real-time streams that is worth | GPU | Power |
|---|---|---|---|---|---|---|
| 4 | No EVI | 100% | 1265 | 84 | 98.5% | 205 W |
| 4 | EVI, `mode=0` | 100% | 1262 | 84 | 98.9% | 209 W |
| 4 | EVI, `mode=1` | 50.9% | 1626 | 108 | 76.2% | 168 W |
| 8 | No EVI | 100% | 1229 | 82 | 92.9% | 203 W |
| 8 | EVI, `mode=0` | 100% | 1267 | 84 | 96.0% | 206 W |
| 8 | EVI, `mode=1` | 49.4% | 1655 | 110 | 68.1% | 167 W |

On this busy road about half of the frames are inferred. In real time the
GPU load of the pipeline falls by 40% to 47% (it includes decoding and the
tracker, which gating does not remove from frames with objects). Saturated,
the pipeline delivers about 30% more frames per second while the GPU goes
from full to about 70%: with gating the detector is no longer what limits the
pipeline, and what does was not identified. These are single runs on one
scene with a small detector; a quieter camera or a heavier detector changes
them, and neither was measured.

## Limitations

- x86_64 dGPU only. Frames must be 8-bit NV12, I420 or GRAY8 in CUDA device
  or unified memory on the GPU set by `gpu-id`. Anything else (RGBA, 10-bit,
  system memory, another GPU) is marked `FAILSAFE` and always inferred.
- Tested with `nvinfer` as the primary detector and the legacy
  `nvstreammux`. `nvinferserver` follows the same frame count but has not
  been run; the new stream muxer (`USE_NEW_NVSTREAMMUX=yes`) has not been run.
- `nvmodelmux` as the primary inference element is not supported: it
  demultiplexes the batch internally and would lose the hidden frames. Use
  `mode=0` with it.
- Only the primary detector is gated. Secondary classifiers need no gating,
  since they do nothing on a frame without objects.
- No `tee` between the stream muxer and `nvdseviungate`. Hiding frames
  rearranges the batch in the buffer itself, and another branch holding the
  same buffer would see it rearranged. With a `tee` before `nvdsevigate` the
  element notices that the buffer, or only its memory (in a shallow copy, for
  example), is in use elsewhere, leaves it alone
  (every frame is inferred, `batches-shared` counts them) and posts a warning
  once. A `tee` between `nvdsevigate` and `nvdseviungate` cannot be detected
  from the gate: put it after `nvdseviungate`, or give each branch its own
  stream muxer.
- State is keyed by the mux `pad_index`; sources with a pad index of
  `max-sources` or more are always inferred.
- The object that keeps a camera awake must be one the detector reports. An
  object the detector misses and that does not move is only looked for at
  each heartbeat.
- `static-object-interval` trades detection delay for GPU load: see
  [Objects that do not move](#objects-that-do-not-move). An object that
  replaces another without any visible change is not noticed until the next
  inferred frame. It has not been measured on real footage yet.
- An object that stays still for four background time constants (40 s by
  default) is absorbed by the background model. That does not put the camera
  to sleep while the detector sees the object. When it leaves, the camera
  wakes on the change as for any other.
- Rain, snow, insects on the lens and moving vegetation keep a camera active.
  That is safe but saves nothing for that camera.
- A lighting change that affects the whole fleet (dusk, IR cut) wakes every
  camera at once. Size the GPU for all cameras active.
- Excluded areas are resolved to whole cells (16×16 pixels by default): an
  area removes every cell it touches, so slightly more than the polygon.
- With file sources, keep the `nvstreammux` `batch-size` no larger than the
  number of sources; a larger batch can stall the decoder. This is a
  property of the stream muxer, with or without this plugin.
- A pipeline with `nvtracker` and file sources of different lengths did not
  reach end of stream in our runs, with or without this plugin. The test
  tools cut every source at the same number of frames.

## Roadmap

1. ~~Gate, metadata, per-source configuration and excluded areas.~~
2. ~~Real gating around the primary detector and detection feedback.~~
3. Measurements on real camera footage: GPU load, throughput, false wakes.
4. Direction of the change, so movement in an uninteresting direction can
   be ignored.
5. Border of excluded areas with `exclusion-as-exit`: a choice of anchor
   point (whole box today; bottom centre or centre of the box) and spatial
   hysteresis, so that an object has to go further in to leave than to come
   back. Real hysteresis needs the identity of the object, which is only
   known after the tracker; a fixed margin is the simpler first step.
6. REST control: an endpoint to reload the configuration through
   `nvmultiurisrcbin`, which needs changes outside this plugin.
7. Jetson, `nvinferserver`, the new stream muxer, gating the tracker.

## Repository layout

```
includes/nvds_evi_meta.h              public metadata header
includes/gst-nvdsevimessage.h         public header of the bus messages
src/gst-plugins/gst-nvdsevi/          plugin (libnvdsgst_evi.so)
  gstnvdsevi.cpp                      plugin registration
  gstnvdsevigate.{h,cpp}              nvdsevigate element
  gstnvdseviungate.{h,cpp}            nvdseviungate element
  gstnvdsevihealth.{h,cpp}            nvdsevihealth element
  gstnvdsevi_link.{h,cpp}             gate/ungate link, batch compaction
  gstnvdsevi_surface.{h,cpp}          which surfaces can be analysed
  nvdsevi_property_parser.{h,cpp}     configuration file parser, excluded areas
  nvdsevi_property_yaml_parser.{h,cpp}  reader of configuration files in YAML
  evi_lib/evi_core.{h,cu}             change detector (CUDA)
  evi_lib/evi_core_ref.cpp            change detector (host reference)
  evi_lib/evi_state.{h,cpp}           per-source state machine
  evi_lib/evi_health_core.{h,cu}      camera health statistics (CUDA)
  evi_lib/evi_health_ref.cpp          camera health statistics (host reference)
  evi_lib/evi_health_state.{h,cpp}    camera health decisions
  evi_lib/evi_cell.h                  code shared by both kernels
configs/config_nvdsevi.{txt,yml}      sample configuration file, in both formats
configs/config_nvdsevihealth.{txt,yml}  the same for nvdsevihealth
tests/                                unit, pipeline, gating and timing tests
scripts/                              container, test media and video helpers
skills/deepstream-evi-dev/            agent skill for working in this repo
.github/                              issue and pull request templates, CI checks
```

## Contributing

Issues, field reports and pull requests are welcome. See
[CONTRIBUTING.md](CONTRIBUTING.md) for how to build, test and submit a change,
[CHANGELOG.md](CHANGELOG.md) for what changed in each version and
[SECURITY.md](SECURITY.md) for reporting a security problem.

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
