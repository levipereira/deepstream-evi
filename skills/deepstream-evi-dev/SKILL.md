---
name: deepstream-evi-dev
description: Development of the Adaptive EVI (Efficient Video Inference) DeepStream plugin in C++/CUDA. Use when changing the nvdsevigate or nvdsevihealth element, their CUDA kernels, the state machines, NvDsEviMeta, the Makefiles or the tests in the deepstream-evi repository, or when writing a DeepStream GStreamer plugin in the same style.
owner: Levi Pereira
metadata:
  author: "Levi Pereira"
  tags: [deepstream, gstreamer, cuda, plugin, video-analytics]
  languages: [cpp, cuda, make]
  domain: video-analytics
service: deepstream
version: 0.4.0
reviewed: 2026-12-05
license: Apache-2.0
---

# Adaptive EVI Development Skill

Adaptive EVI decides per camera and per frame whether a frame of a DeepStream
batch needs inference. This skill covers how to change the plugin without
breaking its contracts, and the DeepStream plugin conventions it follows.

Read `references/plugin_conventions.md` before adding a file, a property or an
element, and `references/deepstream_facts.md` before touching anything that
depends on how `nvstreammux`, `nvinfer` or `nvtracker` behave. Do not rely on
memory for those: the facts were checked against the DeepStream 9.2 source and
several are counter-intuitive.

## Architecture Quick Reference

```text
nvstreammux → nvdsevigate → nvinfer → nvdseviungate → nvtracker → ...
                  │  ▲                     │
                  │  └──── reports ────────┘
     evi::Core (CUDA)  +  evi::SourceState (host), one per mux pad_index
```

The gate hides the frames that need no inference by compacting the batch;
the ungate element restores it and reports the detections back.
`nvdsevihealth` is independent of both: it reports camera problems and may sit
anywhere on the batched link but between the pair.

| Piece | File | Depends on |
|---|---|---|
| Change detector, CUDA | `src/gst-plugins/gst-nvdsevi/evi_lib/evi_core.cu` | CUDA only |
| Change detector, host reference | `evi_lib/evi_core_ref.cpp` | nothing |
| State machine | `evi_lib/evi_state.{h,cpp}` | nothing |
| Gate element | `gstnvdsevigate.{h,cpp}` | GStreamer, DeepStream |
| Ungate element | `gstnvdseviungate.{h,cpp}` | GStreamer, DeepStream |
| Health statistics, CUDA and host reference | `evi_lib/evi_health_core.{h,cu}`, `evi_health_ref.cpp` | CUDA only / nothing |
| Health decisions, no-signal watch | `evi_lib/evi_health_state.{h,cpp}` | nothing |
| Health element | `gstnvdsevihealth.{h,cpp}` | GStreamer, DeepStream |
| Mean of a cell, shared by both kernels | `evi_lib/evi_cell.h` | CUDA only |
| Which surfaces can be analysed | `gstnvdsevi_surface.{h,cpp}` | DeepStream |
| Link query, batch compaction and restore | `gstnvdsevi_link.{h,cpp}` | GStreamer, DeepStream |
| Configuration file parser, excluded areas | `nvdsevi_property_parser.{h,cpp}` | GStreamer |
| Reader of configuration files in YAML | `nvdsevi_property_yaml_parser.{h,cpp}` | GLib, yaml-cpp |
| Public metadata | `includes/nvds_evi_meta.h` | `nvdsmeta.h` |

`evi_lib` must stay free of GStreamer and DeepStream headers so it can be
tested with CUDA alone.

## Critical Rules

1. **Never drop buffers, and leave the batch as it entered.** `nvstreamdemux`
   and `nvtiler` assume the position in `frame_meta_list` equals the position
   in `surfaceList`. The only place a batch is rearranged is
   `gst_nvdsevi_batch_compact`, and `gst_nvdsevi_batch_restore` must undo it
   exactly: frame order, `batch_id`, `surfaceList`, `numFilled` and
   `num_frames_in_batch`. The gate compacts only while an ungate element is
   attached to its link.
   **A source never sleeps on results it has not seen.** Going idle requires
   acknowledged, really inferred, empty frames after the last activity;
   missing reports lead to `FAILSAFE`, never to sleep.
2. **Fail open.** Any frame the gate cannot judge (unsupported memory or
   format, detector error, unknown source) is marked `infer = TRUE` with
   reason `FAILSAFE`. A bug must cost GPU, never detections.
3. **Key state by `pad_index`, never by batch position.** Batch order is not
   stable and a source can be absent from a batch or appear twice. Use
   `frame_meta->batch_id` only to index `surfaceList` of the current buffer.
4. **The CUDA detector and the host reference must stay bit-identical.**
   Change both in the same commit. Use integer arithmetic and order-independent
   reductions (sum, min, max) only; no floating point in the kernels.
5. **Frames of one source must not be processed in the same kernel launch.**
   `CudaCore::process` splits them into waves; keep that when changing it.
6. **No allocation of GPU memory per buffer.** Everything is allocated in
   `start()`. One `cudaStreamSynchronize` per batch, on the element's own
   non-blocking stream. Call `cudaSetDevice` at the start of every entry point.
7. **Do not attach object metadata, and set `bInferDone` in one case only.**
   `nvtracker` reads `bInferDone` as "detections present" and deletes
   untracked objects. The single exception is in `nvdseviungate`: frames
   skipped while a source with `exclusion-as-exit` is `IDLE` are marked
   inferred and empty so that the tracker ends the targets it holds in
   excluded areas. A `STATIC_OBJECT` frame must never be marked: its objects
   are still there.
   Everything that needs to know whether the detector ran uses
   `NvDsEviMeta.infer`.
8. **User metadata needs `copy_func` and `release_func`.** Metadata without a
   copy function is silently dropped by `nvstreamdemux` and `nvdsmetamux`.
9. **Time comes from the stream** (`frame_meta->buf_pts`), not from the wall
   clock, so results are the same at any playback speed.
   `NvDsEviMeta.decide_system_time` is system time, for the latency statistics
   only: no decision may depend on it.
10. **Only excluded areas, no areas of interest.** The whole frame is
    analysed except the `exclude-<label>` polygons, so a mistake in the
    configuration costs inference, never detections. Excluded areas limit
    change, not objects: they decide what wakes a source, not what keeps it
    awake. By default an object detected anywhere keeps its source active,
    including one the heartbeat finds inside an excluded area. `exclusion-as-exit` treats an object entirely inside the
    excluded areas as gone; it is off by default and must stay so. The gate
    publishes the analysed cells of such sources on the link; the ungate
    element does the overlap test.
11. **Settings are per source where it makes sense.** Decision settings,
    `threshold`, `noise-factor`, `enable` and excluded areas can be set in a
    `[source-N]` group; a new tuning setting must be added to the element
    property, to `source_keys` in the parser and to the README tables.
    Settings that size GPU memory or the kernel launch stay element-wide, and
   so does `offset-exclude-masked`, an experiment: it must stay off by
   default and bit-identical when off.
12. **`static-object-interval` is the only case where a source with objects
    skips frames.** It is off by default and must stay so; off, the decisions
    are pinned by the hashes in `tests/test_evi_state.cpp`. Every doubt (a
    cell over threshold, an empty or different result, a late result, an
    object in an area that is not analysed, new cells published) returns the
    source to every frame. Do not relax a condition without a run with
    trackers.
13. **`nvdsevihealth` only reports.** It never touches the batch, and nothing
    in the gate reads its metadata. What it cannot judge is not a problem: a
    false alarm every night teaches people to ignore the real one. A new
    detector needs a time property (0 turns it off), a per-source key, a bit
    of `NvDsEviHealthProblem` (4 and 5 are reserved for a moved camera and
    blur), and a scene in `tests/test_evi_health_state.cpp` in which it must
    stay quiet.
14. **The wall clock has one use: a pipeline in which no source delivers.** A
    source without frames is timed by the timestamps of the others
    (`SignalWatch`). The watchdog thread adds wall clock time only when no
    buffer arrives, and never while the pipeline is paused, after the end of
    the stream, or while the last buffer is still downstream.
15. **Every source file starts with the SPDX header** (`Copyright (c) 2026
    Levi Pereira`, `Apache-2.0`).

## Workflow

1. Change `evi_lib` first and extend `tests/test_evi_core.cpp` or
   `tests/test_evi_state.cpp` (`test_evi_health_core.cpp`,
   `test_evi_health_state.cpp`) with a case that fails before the change.
2. Build and test inside a DeepStream container:

   ```bash
   scripts/docker_run.sh make CUDA_VER=13.2
   scripts/docker_run.sh make CUDA_VER=13.2 check
   scripts/docker_run.sh make CUDA_VER=13.2 check-config
   scripts/docker_run.sh make CUDA_VER=13.2 check-health
   scripts/docker_run.sh bash -c 'GST_REGISTRY=/tmp/reg.bin make CUDA_VER=13.2 check-pipeline'
   scripts/docker_run.sh bash -c 'GST_REGISTRY=/tmp/reg.bin make CUDA_VER=13.2 check-health-pipeline'
   scripts/docker_run.sh bash -c 'GST_REGISTRY=/tmp/reg.bin make CUDA_VER=13.2 check-gating'
   scripts/docker_run.sh make CUDA_VER=13.2 bench
   ```

   `check-config` and `check-health` need no GPU.
3. Repeat `make`, `check`, `check-config`, `check-pipeline`,
   `check-health-pipeline` and `check-gating MEDIA=media-9.0` in the 9.0 image (`DS_IMAGE=nvcr.io/nvidia/deepstream:9.0-triton-multiarch`,
   `CUDA_VER=13.1`). TensorRT engines are tied to the release, hence the
   separate media directory.
4. Run `scripts/run_scenarios.sh` inside the container and compare the
   decision counts with the expected ones in `references/deepstream_facts.md`.
5. When a property, a metadata field or a limitation changes, update
   `README.md` in the same commit.

## Key Paths

| Path | Content |
|---|---|
| `/opt/nvidia/deepstream/deepstream/sources/includes` | DeepStream headers, 9.0 and 9.1 |
| `/opt/nvidia/deepstream/deepstream/includes` | DeepStream headers, 9.2 |
| `/opt/nvidia/deepstream/deepstream/lib` | `libnvdsgst_helper`, `libnvdsgst_meta`, `libnvds_meta`, `libnvbufsurface` |
| `/opt/nvidia/deepstream/deepstream/samples/streams` | sample videos |
| `/usr/local/cuda-$(CUDA_VER)` | CUDA toolkit |

## Reference Documents

- `references/plugin_conventions.md` — file layout, naming, Makefile, element
  boilerplate, properties, logging and documentation conventions.
- `references/deepstream_facts.md` — verified behaviour of `nvstreammux`,
  `nvinfer`, `nvtracker`, metadata and NVMM memory that the design rests on,
  and the expected results of the scenario script.

## Quick Error Reference

| Symptom | Cause |
|---|---|
| `No such element or plugin 'nvdsevigate'` | `GST_PLUGIN_PATH` not set, or the `.so` has an unresolved symbol: run `gst-inspect-1.0` on the file |
| `GST_DEBUG=nvdsevigate:6` prints nothing | debug category not initialised in `class_init` |
| messages of the configuration file parser are missing | they are in the category `nvdsevi-config`, not in that of the element |
| every frame `FAILSAFE` | frames are RGBA, 10-bit, in system memory or on another GPU than `gpu-id` |
| CUDA and reference results differ | a change was made in only one of them, or a kernel reads state another thread of the block writes without `__syncthreads()` |
| a busy scene loops on `GLOBAL_CHANGE` | the global-change rule must require a jump from a calm frame, not a high level |
| pipeline with one file source stalls after a few frames | `nvstreammux` `batch-size` larger than the number of sources; not caused by the plugin |
| `frames-gated` stays 0 with `mode=1` | no `nvdseviungate` answered the link query (`linked` is false in `stats`), or an element between the pair blocks custom queries |
| `violations` above 0 in `nvdseviungate` stats | an element between the pair does not honour `num_frames_in_batch` |
