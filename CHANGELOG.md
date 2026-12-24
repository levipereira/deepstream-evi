<!--
SPDX-FileCopyrightText: Copyright (c) 2026 Levi Pereira. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). Until 1.0.0,
properties, configuration keys and metadata may change between minor versions.

## [Unreleased]

## [0.4.0] - 2026-12-25

### Added
- `nvdsevigate` property `source-stats`: an `nvdsevi-source-stats` bus
  message per source each `stats-interval` seconds, with frames by decision
  and by reason, time in each state and wake events. A source that is removed
  or ends posts it once more; the next source on the pad starts from zero. The
  counters go on when a source reconnects.
- Adaptive heartbeat, off by default. `heartbeat-min-ms` looks sooner after
  a source goes idle (2 s, 4 s, 8 s... up to `heartbeat-ms`).
  `heartbeat-max-ms` looks less often at a scene that stays empty: the
  interval keeps doubling above `heartbeat-ms`, only with `nvdseviungate`
  and only after each heartbeat came back without objects. Both are element
  properties and `[source-N]` keys.
- Activity events, off by default: with `activity-events` (element property
  and `[source-N]` key) the gate posts an `nvdsevi-activity` bus message when
  a source stops being idle and when it goes idle again (or reconnects, is
  removed or ends while active), with the reason,
  the duration, the frames inferred and whether an object was detected.
  `includes/gst-nvdsevimessage.h` has the helpers to read it.
- `nvdsevi-source-stats` counts the periods of activity, those that ended
  with no object detected and the frames inferred in them.
- `scripts/evi_metrics.py`: serves the statistics messages as Prometheus
  metrics.
- `static-object-interval` and `static-object-delay-ms` (element properties
  and `[source-N]` keys), off by default: a source whose detected objects do
  not move is inferred on one frame out of N+1 instead of on every frame.
  **It can delay the detection of an object that appears without a visible
  change, by up to N frames and about one second at most.** Any visible
  change, a result that differs or a result that does not come back returns
  the source to every frame. Needs `nvdseviungate` and `mode=1`. With the
  sample configuration of NvSORT the objects are missing from the tracker
  output on the skipped frames; IOU and NvDCF predict them. The skipped
  frames have the new reason `NVDS_EVI_REASON_STATIC_OBJECT` and are counted
  as `frames-static-object`.
- Configuration files in YAML. A `config-file` ending in `.yml` or `.yaml` is
  read as YAML, with the groups, keys, checks and runtime reload of the key
  file; `configs/config_nvdsevi.yml` is the sample. The plugin now links
  yaml-cpp, which the DeepStream containers have.
- `make check-config`: test of the configuration file parser, without a GPU.
- Inference latency: `infer-latency-ms-avg` and `infer-latency-ms-max` in
  `nvdsevi-source-stats`, and over all sources in `nvdsevi-stats` and the
  `stats` property. It is the time an inferred frame took from the decision of
  the gate to `nvdseviungate`. The metadata has the time of the decision,
  `decide_system_time`.
- Mean brightness of the analysed part of each frame: `brightness` in
  `NvDsEviMeta` and, for the last frame, in `nvdsevi-source-stats`.
- `offset-exclude-masked`, experimental and off by default: the brightness
  shift removed before looking for changes is measured outside the excluded
  areas only, so that a large and busy excluded area does not move it. With
  a small area left to analyse, an object that covers more than half of it
  can be taken for a brightness shift.
- `nvdsevihealth`, a new optional element that reports cameras with a black,
  white, covered or frozen picture and sources that stop delivering frames.
  It only reports, as metadata on every frame (`NvDsEviHealthMeta`) and as
  `nvdsevi-health` bus messages; the gate decides the same with or without it.
  Each detector can be turned off and tuned per element and per source, in a
  configuration file of its own (`configs/config_nvdsevihealth.{txt,yml}`).
  It has run on synthetic pictures only, not on real cameras.
- `make check-health`: test of the camera health decisions, without a GPU.

### Changed
- The configuration file parser logs in the debug category `nvdsevi-config`
  instead of `nvdsevigate`, since two elements use it.
- `NvDsEviMeta` is version 4: `heartbeat_ms` and `event` (version 3), and
  `decide_system_time` and `brightness` (version 4) were added at the end. Code built against
  an earlier version reads the fields it knows unchanged.
- For a source with `exclusion-as-exit`, `nvdseviungate` marks as inferred and
  empty only the frames skipped while the source is idle, not every frame that
  was not inferred. The two were the same until `static-object-interval`.

### Fixed
- A wrong number in the `[property]` group of the configuration file could be
  accepted with another meaning: an empty `heartbeat-ms=` was read as 0, which
  disables the heartbeat, and a negative or too large number wrapped around.
  They are now refused, with the checks of the `[source-N]` groups. Numbers in
  `[property]` are decimal, as in `[source-N]`: hexadecimal is refused and
  `010` is 10, not 8.
- `global-change-ratio=nan` was accepted in the configuration file.
- `NvDsEviMeta.epoch` went back to 0 when a source was removed, ended or
  reconnected. It now increases each time, and an inference result still on
  its way from before is not taken for one of the new source.
- With a `tee` before `nvdsevigate`, hiding frames rearranged a batch that
  another branch was also reading. The gate now leaves a buffer untouched
  that is in use elsewhere, or whose memory is (in a shallow copy, for
  example): its frames are all inferred, the new counter `batches-shared`
  counts them and a warning is posted once.
- The real-time runs of `tests/evi_latency` did not play the recordings at
  their own speed; the real-time frame latency published with 0.3.1 was an
  artefact of that and was removed from the README.

## [0.3.2] - 2026-12-25

### Fixed
- Excluded areas removed from the configuration file could stay in force
  after a reload, when the source had been reset (a camera that reconnected)
  or removed and no frame of it had arrived since: part of the picture was
  then not watched for changes although the file said the whole frame.

### Added
- `tests/evi_capacity` and `scripts/measure_gpu_load.sh`: GPU load and the
  number of streams a pipeline sustains, with and without the EVI elements.
  The README has the first figures (highway recordings, sample detector).

## [0.3.1] - 2026-12-23

### Fixed
- A source could keep reporting change for tens of seconds after an object
  had left. The background model learned slowly under an object, and the
  trace it left took as long to fade. A strongly changed cell now does not
  learn at all, and is absorbed only if the change stays for four background
  time constants; weakly changed cells still follow the scene slowly. On the
  recordings used so far the share of inference saved went from 57% to 67%
  (street) and from 27% to 41% (hall), stayed at 40% (highway), and no event
  of the reference runs was missed.
- `scripts/run_video.sh` appended to `summary.txt` when run twice into the
  same directory.

### Changed
- The animation at the top of the README shows a corridor camera without and
  with the plugin (synthetic footage, stated in its caption).
- Tracking and latency were measured again with the new background model;
  the README has the figures, including frame latency from decoder to sink.

## [0.3.0] - 2026-12-05

First public release. Experimental: see "Project status" in the README.

### Added
- `nvdsevigate` element: per-source change detection on the luma plane with
  CUDA kernels, a per-source state machine, and `NvDsEviMeta` with the
  decision on every frame.
- `nvdseviungate` element: placed after the primary inference element, it
  restores the batch and reports to the gate which frames were inferred and
  how many objects were found.
- Gating with the stock `nvinfer`: frames that do not need inference are
  hidden from the inference element by compacting the batch (`mode=1`).
- A source stays active while objects are detected in it, only goes idle
  once the frames inferred since its last activity came back empty, and is
  inferred on every frame when results stop arriving.
- Periodic inference of idle sources (`heartbeat-ms`).
- Per-source settings in a configuration file, with excluded areas
  (`exclude-<label>` polygons) for what must not wake a source, such as the
  clock a camera draws on the picture.
- `exclusion-as-exit`: an object entirely inside the excluded areas is
  treated as gone, and the tracker targets it leaves behind are ended. Off
  by default.
- Reloading the configuration file while playing, through the `config-file`
  property, the `reload-config` action signal or a `nvdsevi-reload-config`
  custom event.
- `debug-overlay`: decision, settings in effect, changed area and excluded
  areas drawn by `nvdsosd`.
- Host reference implementation of the detector, bit-identical to the CUDA
  one; unit, pipeline and real-detector tests.
- Tools to record and tabulate a run on video files, split a video into
  skipped and inferred frames, build a with/without comparison clip, compare
  tracking with and without gating, and measure per-element latency.
- Development skill in `skills/deepstream-evi-dev`.

### Verified on
- DeepStream 9.0, 9.1 and 9.2, x86_64, `nvinfer` with the DeepStream sample
  detector, the legacy stream muxer, and the IOU, NvSORT and NvDCF trackers.

### Known limitations
- Tested on few scenes and on one GPU; not ready for production.
- No area of interest, only excluded areas. The test of an object against
  the excluded areas uses its whole box, with no choice of anchor point and
  no spatial hysteresis.
- With `exclusion-as-exit`, `bInferDone` is set on frames that were not
  inferred; `NvDsEviMeta.infer` tells whether the detector ran.

[Unreleased]: https://github.com/levipereira/deepstream-evi/compare/v0.4.0...HEAD
[0.4.0]: https://github.com/levipereira/deepstream-evi/compare/v0.3.2...v0.4.0
[0.3.2]: https://github.com/levipereira/deepstream-evi/compare/v0.3.1...v0.3.2
[0.3.1]: https://github.com/levipereira/deepstream-evi/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/levipereira/deepstream-evi/releases/tag/v0.3.0
