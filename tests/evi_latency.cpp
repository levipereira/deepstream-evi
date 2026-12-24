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
 * @file evi_latency.cpp
 * @brief Measures the latency each element adds to a pipeline, with and
 *        without the Adaptive EVI elements, using the DeepStream component
 *        latency metadata.
 *
 * Runs the given videos through
 *   reference:  mux ! nvinfer ! nvtracker ! fakesink
 *   gated:      mux ! nvdsevigate ! nvinfer ! nvdseviungate ! nvtracker ! fakesink
 * and reports, per element, the time between a buffer entering and leaving
 * it, and the latency of the frames from decoder to sink.
 *
 * Usage: evi_latency INFER_CONFIG TRACKER_CONFIG SECONDS SYNC "UNGATE PROPS"
 *                    VIDEO [VIDEO...]
 *   SECONDS  stop after this long (0: run to the end of the videos)
 *   SYNC     1: play at the frame rate of the videos (each source paced on
 *            its own timestamps), 0: as fast as possible
 *
 * EVI_PIPELINE=reference|measure|gate runs one pipeline only. Use it for
 * SYNC=1: one pipeline per process.
 */

#include <gst/gst.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "gstnvdsmeta.h"
#include "nvds_latency_meta.h"

#define MAX_FRAMES 1024

struct Stats
{
  std::mutex lock;
  std::map<std::string, std::vector<double>> component_ms;
  std::vector<double> frame_ms;
  guint64 batches = 0;
};

static GstPadProbeReturn
probe (GstPad * pad, GstPadProbeInfo * info, gpointer user_data)
{
  Stats *stats = (Stats *) user_data;
  GstBuffer *buf = GST_PAD_PROBE_INFO_BUFFER (info);
  NvDsBatchMeta *batch_meta = gst_buffer_get_nvds_batch_meta (buf);
  static NvDsFrameLatencyInfo latency_info[MAX_FRAMES];

  if (!batch_meta)
    return GST_PAD_PROBE_OK;
  std::lock_guard<std::mutex> guard (stats->lock);
  stats->batches++;

  for (NvDsMetaList * l = batch_meta->batch_user_meta_list; l; l = l->next) {
    NvDsUserMeta *user_meta = (NvDsUserMeta *) l->data;
    if (user_meta->base_meta.meta_type != NVDS_LATENCY_MEASUREMENT_META)
      continue;
    NvDsMetaCompLatency *c = (NvDsMetaCompLatency *) user_meta->user_meta_data;
    if (c->out_system_timestamp > 0 &&
        c->out_system_timestamp >= c->in_system_timestamp)
      stats->component_ms[c->component_name].push_back (
          c->out_system_timestamp - c->in_system_timestamp);
  }

  if (batch_meta->num_frames_in_batch <= MAX_FRAMES) {
    const guint n = nvds_measure_buffer_latency (buf, latency_info);
    for (guint i = 0; i < n; i++)
      stats->frame_ms.push_back (latency_info[i].latency);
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

static void
print_row (const char *name, std::vector<double> v)
{
  if (v.empty ())
    return;
  std::sort (v.begin (), v.end ());
  double sum = 0;
  for (double x : v)
    sum += x;
  std::printf ("  %-22s n=%-7zu mean %8.3f  p50 %8.3f  p95 %8.3f  "
      "p99 %8.3f  max %8.3f\n", name, v.size (), sum / v.size (),
      v[v.size () / 2], v[v.size () * 95 / 100], v[v.size () * 99 / 100],
      v.back ());
}

static bool
run (const char *title, const std::string & desc, guint seconds, Stats * stats,
    int paced_sources)
{
  GError *error = NULL;
  GstElement *pipeline = gst_parse_launch (desc.c_str (), &error);

  if (!pipeline || error) {
    std::printf ("pipeline error: %s\n", error ? error->message : "none");
    return false;
  }
  GstElement *sink = gst_bin_get_by_name (GST_BIN (pipeline), "sink");
  GstPad *pad = gst_element_get_static_pad (sink, "sink");
  gst_pad_add_probe (pad, GST_PAD_PROBE_TYPE_BUFFER, probe, stats, NULL);
  gst_object_unref (pad);
  gst_object_unref (sink);

  std::vector<Pace> paces (paced_sources);
  for (int i = 0; i < paced_sources; i++) {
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

  std::printf ("%s: %" G_GUINT64_FORMAT " batches, times in ms\n", title,
      stats->batches);
  for (const auto & c : stats->component_ms)
    print_row (c.first.c_str (), c.second);
  print_row ("frame, decoder to sink", stats->frame_ms);
  return ok;
}

int
main (int argc, char **argv)
{
  /* The latency metadata is only produced with these set. */
  g_setenv ("NVDS_ENABLE_LATENCY_MEASUREMENT", "1", TRUE);
  g_setenv ("NVDS_ENABLE_COMPONENT_LATENCY_MEASUREMENT", "1", TRUE);
  gst_init (&argc, &argv);
  if (argc < 7) {
    std::printf ("usage: %s INFER_CONFIG TRACKER_CONFIG SECONDS SYNC "
        "\"UNGATE PROPS\" VIDEO [VIDEO...]\n", argv[0]);
    return 1;
  }
  const std::string infer_config = argv[1], tracker_config = argv[2];
  const guint seconds = (guint) atoi (argv[3]);
  /* Real time is paced per source before the stream muxer (pace_probe): the
   * legacy muxer stamps the batches from the frame rate in the caps, which
   * for some files is not the rate of the frames, so a sink waiting for the
   * clock would play them at another speed. */
  const int paced = atoi (argv[4]) ? argc - 6 : 0;
  const std::string ungate_props = argv[5];
  const int n = argc - 6;
  /* nvtracker pipelines do not reach EOS when file sources end at different
   * times, so every source is cut at the same number of frames. */
  const guint max_frames = g_getenv ("EVI_MAX_FRAMES") ?
      (guint) atoi (g_getenv ("EVI_MAX_FRAMES")) : 27000;

  std::string sources;
  for (int i = 0; i < n; i++)
    sources += std::string (" uridecodebin uri=file://") + argv[6 + i] +
        " ! identity eos-after=" + std::to_string (max_frames + 1) +
        " name=src" + std::to_string (i) + " ! m.sink_" + std::to_string (i);
  const std::string mux = "nvstreammux name=m batch-size=" +
      std::to_string (n) + " width=1280 height=720 "
      "batched-push-timeout=40000 ! ";
  const std::string infer = "nvinfer name=pgie config-file-path=" +
      infer_config + " batch-size=" + std::to_string (n) + " ! ";
  const std::string tail = "nvtracker name=tracker tracker-width=960 "
      "tracker-height=544 ll-lib-file=/opt/nvidia/deepstream/deepstream/lib/"
      "libnvds_nvmultiobjecttracker.so ll-config-file=" + tracker_config +
      " ! fakesink name=sink async=0 sync=0";

  /* One pipeline per process: EVI_PIPELINE=reference|measure|gate. Running
   * them one after another in the same process skews the real-time runs. */
  const std::string which = g_getenv ("EVI_PIPELINE") ?
      g_getenv ("EVI_PIPELINE") : "all";
  Stats ref, measure, gated;
  bool ok = true;
  if (which == "all" || which == "reference")
    ok = run ("reference (no EVI elements)", mux + infer + tail + sources,
        seconds, &ref, paced) && ok;
  if (which == "all" || which == "measure")
    ok = run ("EVI measuring only (mode=0)",
        mux + "nvdsevigate name=evigate mode=0 ! " + infer +
        "nvdseviungate name=eviungate " + ungate_props + " ! " + tail +
        sources, seconds, &measure, paced) && ok;
  if (which == "all" || which == "gate")
    ok = run ("EVI gating (mode=1)",
        mux + "nvdsevigate name=evigate mode=1 ! " + infer +
        "nvdseviungate name=eviungate " + ungate_props + " ! " + tail +
        sources, seconds, &gated, paced) && ok;
  return ok ? 0 : 1;
}
