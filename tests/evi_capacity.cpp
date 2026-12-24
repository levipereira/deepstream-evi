/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Levi Pereira. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
/**
 * @file evi_capacity.cpp
 * @brief Measures how many frames per second a pipeline delivers, per source
 *        and in total, with and without the Adaptive EVI elements. Used with
 *        scripts/measure_gpu_load.sh, which samples the GPU while it runs.
 *
 * Runs N sources (the given videos, repeated in order until there are N)
 * through one of
 *   reference:  mux ! nvinfer ! [nvtracker !] fakesink
 *   measure:    mux ! nvdsevigate mode=0 ! nvinfer ! nvdseviungate ! ...
 *   gate:       mux ! nvdsevigate mode=1 ! nvinfer ! nvdseviungate ! ...
 *
 * Usage: evi_capacity MODE SOURCES SECONDS SYNC INFER_CONFIG TRACKER_CONFIG
 *                     "GATE PROPS" "UNGATE PROPS" VIDEO [VIDEO...]
 *   MODE            reference, measure or gate
 *   SOURCES         number of sources in the batch
 *   SECONDS         stop after this long (0: run to the end of the videos)
 *   SYNC            1: play at the frame rate of the videos (the load of N
 *                   cameras; each source is paced on its own timestamps),
 *                   0: as fast as possible (the frame rate the pipeline can
 *                   sustain)
 *   TRACKER_CONFIG  low-level tracker configuration, or "none"
 *
 * Environment: EVI_MUX_WIDTH, EVI_MUX_HEIGHT (1280x720), EVI_SKIP_SECONDS
 * (5: time at the start left out of the figures), EVI_MAX_FRAMES.
 *
 * The last line of the output starts with "RESULT" and has the figures as
 * key=value pairs; window_start_ms and window_end_ms are the wall-clock
 * limits of the measured time, in milliseconds since the epoch.
 */

#include <gst/gst.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "gstnvdsmeta.h"
#include "nvds_evi_meta.h"

struct Source
{
  guint64 frames = 0;
  guint64 inferred = 0;
  gint64 first_wall_us = 0;
  gint64 last_wall_us = 0;
  guint64 first_pts = GST_CLOCK_TIME_NONE;
  guint64 last_pts = GST_CLOCK_TIME_NONE;
};

struct Stats
{
  std::mutex lock;
  gint64 start_us = 0;          /* first buffer at the sink */
  gint64 skip_us = 0;
  gint64 window_start_ms = 0;   /* wall clock, for the GPU samples */
  gint64 window_end_ms = 0;
  guint64 batches = 0;
  guint64 first_batch_pts = GST_CLOCK_TIME_NONE;
  guint64 last_batch_pts = GST_CLOCK_TIME_NONE;
  std::map<guint, Source> sources;
};

static GstPadProbeReturn
probe (GstPad * pad, GstPadProbeInfo * info, gpointer user_data)
{
  Stats *stats = (Stats *) user_data;
  NvDsBatchMeta *batch_meta =
      gst_buffer_get_nvds_batch_meta (GST_PAD_PROBE_INFO_BUFFER (info));
  const gint64 now = g_get_monotonic_time ();

  if (!batch_meta)
    return GST_PAD_PROBE_OK;
  std::lock_guard<std::mutex> guard (stats->lock);
  if (!stats->start_us)
    stats->start_us = now;
  /* Start-up (engine load, decoder start, gate warm-up) is left out. */
  if (now - stats->start_us < stats->skip_us)
    return GST_PAD_PROBE_OK;
  stats->batches++;
  if (!GST_CLOCK_TIME_IS_VALID (stats->first_batch_pts))
    stats->first_batch_pts = GST_BUFFER_PTS (GST_PAD_PROBE_INFO_BUFFER (info));
  stats->last_batch_pts = GST_BUFFER_PTS (GST_PAD_PROBE_INFO_BUFFER (info));
  stats->window_end_ms = g_get_real_time () / 1000;
  if (!stats->window_start_ms)
    stats->window_start_ms = stats->window_end_ms;

  for (NvDsMetaList * l = batch_meta->frame_meta_list; l; l = l->next) {
    NvDsFrameMeta *f = (NvDsFrameMeta *) l->data;
    NvDsEviMeta *evi = nvds_evi_get_frame_meta (f);
    Source & s = stats->sources[f->pad_index];

    if (!s.frames) {
      s.first_wall_us = now;
      s.first_pts = f->buf_pts;
    }
    s.last_wall_us = now;
    s.last_pts = f->buf_pts;
    s.frames++;
    /* bInferDone is also set on frames skipped with exclusion-as-exit. */
    if (evi ? evi->infer : f->bInferDone)
      s.inferred++;
  }
  return GST_PAD_PROBE_OK;
}

/* Real-time pacing of one source: a buffer leaves when as much time has
 * passed since the first one as there is between their timestamps. Counted
 * from the first buffer because recordings cut from a longer one do not
 * start at zero. */
struct Pace
{
  guint64 first_pts = GST_CLOCK_TIME_NONE;
  gint64 first_us = 0;
};

static GstPadProbeReturn
pace_probe (GstPad * pad, GstPadProbeInfo * info, gpointer user_data)
{
  Pace *pace = (Pace *) user_data;
  const guint64 pts = GST_BUFFER_PTS (GST_PAD_PROBE_INFO_BUFFER (info));

  if (!GST_CLOCK_TIME_IS_VALID (pts))
    return GST_PAD_PROBE_OK;
  if (!GST_CLOCK_TIME_IS_VALID (pace->first_pts)) {
    pace->first_pts = pts;
    pace->first_us = g_get_monotonic_time ();
  } else if (pts > pace->first_pts) {
    const gint64 due = pace->first_us +
        (gint64) ((pts - pace->first_pts) / GST_USECOND);
    const gint64 wait = due - g_get_monotonic_time ();
    /* A wait this long is a jump in the timestamps, not a frame period. */
    if (wait > 0 && wait < 2 * G_USEC_PER_SEC)
      g_usleep ((gulong) wait);
  }
  return GST_PAD_PROBE_OK;
}

static gboolean
send_eos (gpointer pipeline)
{
  gst_element_send_event (GST_ELEMENT (pipeline), gst_event_new_eos ());
  return G_SOURCE_REMOVE;
}

static guint
env_uint (const char *name, guint fallback)
{
  const gchar *v = g_getenv (name);
  return v ? (guint) atoi (v) : fallback;
}

int
main (int argc, char **argv)
{
  gst_init (&argc, &argv);
  if (argc < 10) {
    std::printf ("usage: %s MODE SOURCES SECONDS SYNC INFER_CONFIG "
        "TRACKER_CONFIG \"GATE PROPS\" \"UNGATE PROPS\" VIDEO [VIDEO...]\n"
        "  MODE: reference, measure or gate; TRACKER_CONFIG: a file or "
        "\"none\"\n", argv[0]);
    return 1;
  }
  const std::string mode = argv[1];
  const int n = atoi (argv[2]);
  const guint seconds = (guint) atoi (argv[3]);
  const bool sync = atoi (argv[4]) != 0;
  const std::string infer_config = argv[5], tracker_config = argv[6];
  const std::string gate_props = argv[7], ungate_props = argv[8];
  const int videos = argc - 9;
  const guint max_frames = env_uint ("EVI_MAX_FRAMES", 27000);

  if (n < 1 || (mode != "reference" && mode != "measure" && mode != "gate")) {
    std::printf ("bad MODE or SOURCES\n");
    return 1;
  }

  /* nvtracker pipelines do not reach EOS when file sources end at different
   * times, so every source is cut at the same number of frames. */
  std::string desc = "nvstreammux name=m batch-size=" + std::to_string (n) +
      " width=" + std::to_string (env_uint ("EVI_MUX_WIDTH", 1280)) +
      " height=" + std::to_string (env_uint ("EVI_MUX_HEIGHT", 720)) +
      " batched-push-timeout=40000 ! ";
  if (mode != "reference")
    desc += "nvdsevigate name=evigate mode=" +
        std::string (mode == "gate" ? "1 " : "0 ") + gate_props + " ! ";
  /* The batch size is the one of the configuration file: it names the
   * engine file, and an engine built for more frames serves fewer. */
  desc += "nvinfer name=pgie config-file-path=" + infer_config + " ! ";
  if (mode != "reference")
    desc += "nvdseviungate name=eviungate " + ungate_props + " ! ";
  if (tracker_config != "none")
    desc += "nvtracker name=tracker tracker-width=960 tracker-height=544 "
        "ll-lib-file=/opt/nvidia/deepstream/deepstream/lib/"
        "libnvds_nvmultiobjecttracker.so ll-config-file=" + tracker_config +
        " ! ";
  /* Real time is paced per source, on the timestamps of the frames, before
   * the stream muxer (pace_probe): the legacy muxer stamps the batches from
   * the frame rate in the caps, which for some files is not the rate of the
   * frames, so a sink waiting for the clock would play them at another
   * speed. */
  desc += "fakesink name=sink async=0 qos=0 sync=0";
  for (int i = 0; i < n; i++)
    desc += std::string (" uridecodebin uri=file://") + argv[9 + i % videos] +
        " ! identity eos-after=" + std::to_string (max_frames + 1) +
        " name=src" + std::to_string (i) + " ! m.sink_" + std::to_string (i);

  GError *error = NULL;
  GstElement *pipeline = gst_parse_launch (desc.c_str (), &error);
  if (!pipeline || error) {
    std::printf ("pipeline error: %s\n", error ? error->message : "none");
    return 1;
  }
  Stats stats;
  stats.skip_us = (gint64) env_uint ("EVI_SKIP_SECONDS", 5) * G_USEC_PER_SEC;
  GstElement *sink = gst_bin_get_by_name (GST_BIN (pipeline), "sink");
  GstPad *pad = gst_element_get_static_pad (sink, "sink");
  gst_pad_add_probe (pad, GST_PAD_PROBE_TYPE_BUFFER, probe, &stats, NULL);
  gst_object_unref (pad);
  gst_object_unref (sink);

  std::vector<Pace> paces (n);
  for (int i = 0; sync && i < n; i++) {
    GstElement *src = gst_bin_get_by_name (GST_BIN (pipeline),
        ("src" + std::to_string (i)).c_str ());
    GstPad *src_pad = gst_element_get_static_pad (src, "src");
    gst_pad_add_probe (src_pad, GST_PAD_PROBE_TYPE_BUFFER, pace_probe,
        &paces[i], NULL);
    gst_object_unref (src_pad);
    gst_object_unref (src);
  }

  gst_element_set_state (pipeline, GST_STATE_PLAYING);
  if (seconds > 0)
    g_timeout_add_seconds (seconds, send_eos, pipeline);

  GstBus *bus = gst_element_get_bus (pipeline);
  GMainContext *ctx = g_main_context_default ();
  bool done = false, ok = false;
  while (!done) {
    g_main_context_iteration (ctx, FALSE);
    GstMessage *msg = gst_bus_timed_pop_filtered (bus, 50 * GST_MSECOND,
        (GstMessageType) (GST_MESSAGE_EOS | GST_MESSAGE_ERROR));
    if (!msg)
      continue;
    done = true;
    ok = GST_MESSAGE_TYPE (msg) == GST_MESSAGE_EOS;
    if (!ok) {
      GError *e = NULL;
      gchar *dbg = NULL;
      gst_message_parse_error (msg, &e, &dbg);
      std::printf ("pipeline error: %s (%s)\n", e->message, dbg);
      g_error_free (e);
      g_free (dbg);
    }
    gst_message_unref (msg);
  }
  gst_element_set_state (pipeline, GST_STATE_NULL);
  gst_object_unref (bus);
  gst_object_unref (pipeline);

  /* Per source: frames per second delivered, and how fast the stream ran
   * against its own timestamps (1.0: real time; below: falling behind when
   * SYNC is 1; above: faster than real time when SYNC is 0). */
  guint64 frames = 0, inferred = 0;
  gint64 first_us = G_MAXINT64, last_us = 0;
  double min_fps = 0, min_speed = 0, sum_speed = 0;
  guint counted = 0;
  for (const auto & kv : stats.sources) {
    const Source & s = kv.second;
    const double wall_s = (s.last_wall_us - s.first_wall_us) / 1e6;
    if (s.frames < 2 || wall_s <= 0)
      continue;
    const double fps = (s.frames - 1) / wall_s;
    const double speed = (GST_CLOCK_TIME_IS_VALID (s.first_pts) &&
        s.last_pts > s.first_pts) ?
        (s.last_pts - s.first_pts) / (double) GST_SECOND / wall_s : 0;
    std::printf ("  source %-3u frames %-7" G_GUINT64_FORMAT " inferred %-7"
        G_GUINT64_FORMAT " fps %7.2f  speed %5.3f\n", kv.first, s.frames,
        s.inferred, fps, speed);
    frames += s.frames;
    inferred += s.inferred;
    first_us = std::min (first_us, s.first_wall_us);
    last_us = std::max (last_us, s.last_wall_us);
    min_fps = counted ? std::min (min_fps, fps) : fps;
    min_speed = counted ? std::min (min_speed, speed) : speed;
    sum_speed += speed;
    counted++;
  }
  if (!counted) {
    std::printf ("no frames after the first %u seconds\n",
        env_uint ("EVI_SKIP_SECONDS", 5));
    return 1;
  }
  const double span_s = (last_us - first_us) / 1e6;
  std::printf ("  batches %" G_GUINT64_FORMAT ", %.2f frames per batch, batch "
      "timestamps span %.1f s\n", stats.batches,
      (double) frames / stats.batches,
      (stats.last_batch_pts - stats.first_batch_pts) / (double) GST_SECOND);
  std::printf ("RESULT mode=%s sources=%d sync=%d ok=%d measured_s=%.1f "
      "frames=%" G_GUINT64_FORMAT " inferred=%" G_GUINT64_FORMAT
      " inferred_pct=%.1f total_fps=%.1f min_source_fps=%.2f "
      "mean_speed=%.3f min_speed=%.3f sources_seen=%u window_start_ms=%"
      G_GINT64_FORMAT " window_end_ms=%" G_GINT64_FORMAT "\n", mode.c_str (), n,
      sync ? 1 : 0, ok ? 1 : 0, span_s, frames, inferred,
      100.0 * inferred / frames, span_s > 0 ? frames / span_s : 0, min_fps,
      sum_speed / counted, min_speed, counted, stats.window_start_ms,
      stats.window_end_ms);
  return ok ? 0 : 1;
}
