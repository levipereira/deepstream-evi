<!--
SPDX-FileCopyrightText: Copyright (c) 2026 Levi Pereira. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# DeepStream behaviour the design rests on

Read from the DeepStream 9.2 source (github.com/NVIDIA/DeepStream, `src/`).
Line numbers are for 9.2 and drift between releases. Items marked *(run)* were
also observed running in the 9.0 and 9.1 containers; the rest come from
reading the source and should be re-checked before relying on them in a new
way.

## Batches and metadata

- `frame_meta->batch_id` indexes `NvBufSurface.surfaceList` for the current
  buffer. `pad_index` is the mux sink pad and is stable per source.
- Batch order is not stable (the new mux iterates an unordered map) and a
  source can be missing from a batch. The legacy mux can put several frames of
  one source in a batch when `batch-size` exceeds the number of pads.
- `nvstreamdemux` and `nvtiler` assume frame-meta position equals surface
  position.
- The new mux forwards the decoder surfaces without scaling, so one batch can
  mix resolutions. The legacy mux scales every source to its `width`/`height`.
- User metadata with a NULL `copy_func` is dropped on every metadata copy.
  *(run: `NvDsEviMeta` survives `nvstreamdemux`.)*
- Stream lifecycle events sent downstream by the mux: `GST_NVEVENT_PAD_ADDED`,
  `PAD_DELETED`, `STREAM_EOS`, `STREAM_RESET` (`gst-nvevent.h`), each carrying
  the source id.
- `nvurisrcbin` and the source bin of `deepstream-app` reset their source each
  time they try to connect again (`reset_source_pipeline`,
  `gstdsnvurisrcbin.cpp` around line 1913 and
  `deepstream_source_bin.c`), and `STREAM_RESET` goes downstream whether or not
  a frame follows. It must not count as the source being back. *(read, not
  run)*
- The timestamps of `nvds_latency_meta.h` are `gettimeofday()` in
  milliseconds, as a double (`nvds_get_current_system_timestamp` in
  `gstnvdsmeta_latency_measurement.c`, not in a public header), and exist only
  with `NVDS_ENABLE_LATENCY_MEASUREMENT` set. `gst_nvdsevi_system_time_ms`
  reads the same clock. *(read, not run)*

## NVMM memory

- dGPU: luma is `dataPtr + planeParams.offset[0]` with stride
  `planeParams.pitch[0]`, readable from a CUDA kernel for
  `NVBUF_MEM_CUDA_DEVICE` and `NVBUF_MEM_CUDA_UNIFIED`. *(run)*
- Jetson `NVBUF_MEM_SURFACE_ARRAY` has no usable `dataPtr`; it needs an EGL
  image mapped into CUDA, and registering it per frame is expensive. Not
  implemented here.

## nvinfer (primary mode)

- `gst_nvinfer_process_full_frame` (`gstnvinfer.cpp`, around line 1700) loops
  `i < batch_meta->num_frames_in_batch`, takes `surfaceList[i]` and the i-th
  frame meta, and sends every frame to the engine. There is no per-frame or
  per-source filter. The same loop is in 9.0 and 9.1.
- `interval` skips whole batches and is global to the element. The
  `GST_NVEVENT_INFER_INTERVAL_UPDATE` event carries a stream id that is ignored.
- `bInferDone` is set only after real inference output.
- A smaller batch reduces TensorRT work only for dynamic-shape engines. Static
  batch engines and DLA run the full batch.
- Secondary mode does no inference work for a frame without objects.

## Compaction around nvinfer *(run)*

- Shortening `frame_meta_list`, `num_frames_in_batch` and `numFilled`, with
  the visible frames first in `surfaceList`, makes the stock `nvinfer` infer
  only those frames. A batch with no visible frame passes through `nvinfer`
  untouched and is pushed downstream.
- Custom non-serialized queries sent downstream cross `nvinfer`; the gate and
  the ungate element find each other this way.
- `nvds_destroy_batch_meta` frees the frame meta pool as a whole and then the
  list, so frame metas left out of the list of an unrestored batch are not
  leaked. The legacy mux releases its input buffers from its own
  `orig_buffer_ptrs` array, independent of `numFilled`. *(read, not run)*
- `nvstreamdemux` loops on `num_frames_in_batch`: a compacted batch must never
  reach it. *(read, not run)*

- A shallow copy (`gst_buffer_copy`, `gst_buffer_make_writable`) shares the
  memory, and with it the surface list. If the buffer comes from a pool, the
  copy also holds a reference to it (a parent buffer meta), so
  `gst_buffer_is_writable` is false for as long as the copy lives. Without a
  pool, or for a new buffer made with the memory only, it is true:
  `gst_buffer_is_all_memory_writable` is needed too. *(run on GStreamer
  1.24.2 of the three images, without DeepStream elements.)* The batches of
  the legacy mux come from a pool. *(read, not run)*

## nvtracker

- Reads `bInferDone` as "detections present". Frames with `bInferDone == FALSE`
  are still processed; existing targets are predicted.
- Deletes object metas it did not track. Never attach objects from the gate.
- Target ages count frames the tracker processed for that stream, not
  `frame_num` or wall time. A stream whose frames are not handed to the
  tracker keeps its targets frozen.
- Cost of a frame without detections: none for IOU and NvSORT; NvDCF and
  NvDeepSORT convert the whole batch surface; MaskTracker runs its image
  encoder on every frame.
- There is no per-frame or per-stream skip property.
- A frame with `bInferDone == TRUE` and no object leaves every target of the
  stream unmatched: it is no longer reported and ends after
  `maxShadowTrackingAge`. A frame with `bInferDone == FALSE` makes IOU and
  NvDCF report their targets as predicted boxes; NvSORT's sample
  configuration does not. *(run)*

## Real footage *(run)*

- A background that keeps learning under a changed cell leaves a trace when
  the object goes, and the source reports change for as long as the trace
  takes to fade. People walking slowly towards a corridor camera showed it:
  20 s of change after they had left. Strongly changed cells must not learn.
  Freezing every changed cell is too much, though: on an outdoor camera,
  shadows and light drift then pile up; weakly changed cells keep learning.

- Camera clock overlays change every second. With the default `hold-ms` of
  2 s a source with a visible clock never goes idle; the area must be
  excluded with `exclude-<label>`. Seen on every real camera tried so far.
- A detector that reports static scene furniture (the sample detector reports
  road signs) keeps a source awake forever; restrict presence with
  `operate-on-class-ids`.

## Expected results of `scripts/run_scenarios.sh` *(run)*

| Scenario | Frames | Expected decisions |
|---|---|---|
| Static test pattern, 40 s | 1200 | 61 warm-up, 59 hold, 3 heartbeat, 1077 no-change |
| Moving ball, 20 s | 600 | 61 warm-up, 539 motion |
| Still image through H.264 encode and decode, 40 s | 1200 | 61 warm-up, 59 hold, 3 heartbeat, 1077 no-change |
| Traffic sample (busy scene) | 1443 | 61 warm-up, 1382 motion |

Use `pattern=smpte100` for a static pattern: `pattern=smpte` contains a block
of random noise that changes every frame.
