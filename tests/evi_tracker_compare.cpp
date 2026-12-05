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
 * @file evi_tracker_compare.cpp
 * @brief Compares tracking with and without gating on the same videos.
 *
 * Runs
 *   reference:  mux ! nvinfer ! nvtracker
 *   gated:      mux ! nvdsevigate ! nvinfer ! nvdseviungate ! nvtracker
 * and, for every track of the reference run in which the object moved,
 * reports how much of it the gated run reproduced and with how many track
 * IDs. Also counts the objects the tracker output on frames that were not
 * inferred.
 *
 * Usage: evi_tracker_compare INFER_CONFIG TRACKER_CONFIG "GATE PROPS"
 *                            "UNGATE PROPS" VIDEO [VIDEO...]
 *
 * Environment:
 *   EVI_MUX_WIDTH, EVI_MUX_HEIGHT  stream muxer size (default 1280x720)
 *   EVI_MAX_FRAMES                 frames taken from each video
 *   EVI_AREA                       polygon "x,y;x,y;..." in muxer pixels; the
 *                                  tracks that touch it are reported apart
 *                                  from the others, e.g. the area left by
 *                                  the excluded areas of a single source
 */

#include <gst/gst.h>

#include <algorithm>
#include <cstdio>
#include <utility>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <vector>

#include "gstnvdsmeta.h"
#include "nvds_evi_meta.h"

struct Obj
{
  guint64 id;
  gint class_id;
  gfloat l, t, w, h;
};

struct Run
{
  std::mutex lock;
  /* (source, frame) -> objects after the tracker. */
  std::map<std::pair<guint, gint>, std::vector<Obj>> frames;
  guint64 total_frames = 0;
  guint64 inferred_frames = 0;
  guint64 objects_on_skipped = 0;
  guint64 skipped_frames_with_objects = 0;
  std::set<gint> classes;
};

static GstPadProbeReturn
probe (GstPad * pad, GstPadProbeInfo * info, gpointer user_data)
{
  Run *run = (Run *) user_data;
  NvDsBatchMeta *batch_meta =
      gst_buffer_get_nvds_batch_meta (GST_PAD_PROBE_INFO_BUFFER (info));

  if (!batch_meta)
    return GST_PAD_PROBE_OK;
  std::lock_guard<std::mutex> guard (run->lock);
  for (NvDsMetaList * l = batch_meta->frame_meta_list; l; l = l->next) {
    NvDsFrameMeta *f = (NvDsFrameMeta *) l->data;
    NvDsEviMeta *evi = nvds_evi_get_frame_meta (f);
    const bool skipped = evi && !evi->infer;
    std::vector<Obj> & objs =
        run->frames[std::make_pair (f->pad_index, f->frame_num)];
    guint counted = 0;

    run->total_frames++;
    if (run->total_frames % 10000 == 0)
      g_printerr ("  %" G_GUINT64_FORMAT " frames\n", run->total_frames);
    /* bInferDone is also set on frames skipped with exclusion-as-exit. */
    if (evi ? evi->infer : f->bInferDone)
      run->inferred_frames++;
    for (NvDsMetaList * o = f->obj_meta_list; o; o = o->next) {
      NvDsObjectMeta *obj = (NvDsObjectMeta *) o->data;
      if (!run->classes.empty () && !run->classes.count (obj->class_id))
        continue;
      objs.push_back ({ obj->object_id, obj->class_id, obj->rect_params.left,
            obj->rect_params.top, obj->rect_params.width,
            obj->rect_params.height });
      counted++;
    }
    if (skipped && counted) {
      run->objects_on_skipped += counted;
      run->skipped_frames_with_objects++;
    }
  }
  return GST_PAD_PROBE_OK;
}

static bool
run_pipeline (const std::string & desc, Run * run)
{
  GError *error = NULL;
  GstElement *pipeline = gst_parse_launch (desc.c_str (), &error);

  if (!pipeline || error) {
    std::printf ("pipeline error: %s\n", error ? error->message : "none");
    return false;
  }
  GstElement *sink = gst_bin_get_by_name (GST_BIN (pipeline), "sink");
  GstPad *pad = gst_element_get_static_pad (sink, "sink");
  gst_pad_add_probe (pad, GST_PAD_PROBE_TYPE_BUFFER, probe, run, NULL);
  gst_object_unref (pad);
  gst_object_unref (sink);

  gst_element_set_state (pipeline, GST_STATE_PLAYING);
  GstBus *bus = gst_element_get_bus (pipeline);
  GstMessage *msg = gst_bus_timed_pop_filtered (bus, 3600 * GST_SECOND,
      (GstMessageType) (GST_MESSAGE_EOS | GST_MESSAGE_ERROR));
  bool ok = msg && GST_MESSAGE_TYPE (msg) == GST_MESSAGE_EOS;
  if (msg && GST_MESSAGE_TYPE (msg) == GST_MESSAGE_ERROR) {
    GError *e = NULL;
    gchar *dbg = NULL;
    gst_message_parse_error (msg, &e, &dbg);
    std::printf ("pipeline error: %s (%s)\n", e->message, dbg);
    g_error_free (e);
    g_free (dbg);
  }
  if (msg)
    gst_message_unref (msg);
  gst_element_set_state (pipeline, GST_STATE_NULL);
  gst_object_unref (bus);
  gst_object_unref (pipeline);
  return ok;
}

static float
iou (const Obj & a, const Obj & b)
{
  const float x0 = std::max (a.l, b.l), y0 = std::max (a.t, b.t);
  const float x1 = std::min (a.l + a.w, b.l + b.w);
  const float y1 = std::min (a.t + a.h, b.t + b.h);
  const float inter = std::max (0.f, x1 - x0) * std::max (0.f, y1 - y0);
  const float uni = a.w * a.h + b.w * b.h - inter;

  return uni > 0 ? inter / uni : 0;
}

int
main (int argc, char **argv)
{
  gst_init (&argc, &argv);
  if (argc < 6) {
    std::printf ("usage: %s INFER_CONFIG TRACKER_CONFIG \"GATE PROPS\" "
        "\"UNGATE PROPS\" VIDEO [VIDEO...]\n", argv[0]);
    return 1;
  }
  const std::string infer_config = argv[1], tracker_config = argv[2];
  const std::string gate_props = argv[3], ungate_props = argv[4];
  const int n = argc - 5;
  /* nvtracker pipelines do not reach EOS when file sources end at different
   * times, so every source is cut at the same number of frames. */
  const guint max_frames = g_getenv ("EVI_MAX_FRAMES") ?
      (guint) atoi (g_getenv ("EVI_MAX_FRAMES")) : 27000;

  std::string sources;
  for (int i = 0; i < n; i++)
    sources += std::string (" uridecodebin uri=file://") + argv[5 + i] +
        " ! identity eos-after=" + std::to_string (max_frames + 1) +
        " ! m.sink_" + std::to_string (i);
  const std::string mux_w = g_getenv ("EVI_MUX_WIDTH") ?
      g_getenv ("EVI_MUX_WIDTH") : "1280";
  const std::string mux_h = g_getenv ("EVI_MUX_HEIGHT") ?
      g_getenv ("EVI_MUX_HEIGHT") : "720";
  const std::string mux = "nvstreammux name=m batch-size=" +
      std::to_string (n) + " width=" + mux_w + " height=" + mux_h +
      " batched-push-timeout=40000 ! ";

  /* Optional area of interest for the report. */
  std::vector<std::pair<float, float>> area;
  if (g_getenv ("EVI_AREA")) {
    gchar **points = g_strsplit (g_getenv ("EVI_AREA"), ";", -1);
    for (gchar ** pt = points; *pt; pt++) {
      float x = 0, y = 0;
      if (std::sscanf (*pt, "%f,%f", &x, &y) == 2)
        area.push_back (std::make_pair (x, y));
    }
    g_strfreev (points);
  }
  auto in_area = [&area] (const Obj & o) {
    /* Ground contact point of the box. */
    const float px = o.l + o.w / 2, py = o.t + o.h;
    bool in = false;
    for (size_t i = 0, j = area.size () - 1; i < area.size (); j = i++) {
      const float xi = area[i].first, yi = area[i].second;
      const float xj = area[j].first, yj = area[j].second;
      if (((yi > py) != (yj > py)) &&
          (px < (xj - xi) * (py - yi) / (yj - yi) + xi))
        in = !in;
    }
    return in;
  };
  const std::string infer = "nvinfer config-file-path=" + infer_config +
      " batch-size=" + std::to_string (n) + " ! ";
  const std::string tracker = "nvtracker tracker-width=960 tracker-height=544 "
      "ll-lib-file=/opt/nvidia/deepstream/deepstream/lib/"
      "libnvds_nvmultiobjecttracker.so ll-config-file=" + tracker_config +
      " ! fakesink name=sink sync=0 async=0";

  /* Vehicles, bicycles and people of the sample detector. */
  Run ref, gated;
  ref.classes = gated.classes = { 0, 1, 2 };

  if (!run_pipeline (mux + infer + tracker + sources, &ref))
    return 1;
  if (!run_pipeline (mux + "nvdsevigate mode=1 " + gate_props + " ! " + infer +
          "nvdseviungate " + ungate_props + " ! " + tracker + sources, &gated))
    return 1;

  /* Reference tracks: (source, id) -> frames. */
  struct Track
  {
    std::vector<std::pair<gint, Obj>> frames;
  };
  std::map<std::pair<guint, guint64>, Track> tracks;
  for (const auto & f : ref.frames)
    for (const Obj & o : f.second)
      tracks[std::make_pair (f.first.first, o.id)].frames.push_back (
          std::make_pair (f.first.second, o));

  guint moving = 0, missed = 0, fragmented = 0, complete = 0, late = 0;
  double coverage_sum = 0;
  guint64 moving_frames = 0, moving_matched = 0;
  guint max_lead = 0;
  guint outside = 0, outside_missed = 0;
  for (const auto & t : tracks) {
    const Track & track = t.second;
    float x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
    for (const auto & f : track.frames) {
      const float cx = f.second.l + f.second.w / 2;
      const float cy = f.second.t + f.second.h / 2;
      x0 = std::min (x0, cx);
      x1 = std::max (x1, cx);
      y0 = std::min (y0, cy);
      y1 = std::max (y1, cy);
    }
    if (track.frames.size () < 5 || std::max (x1 - x0, y1 - y0) < 40)
      continue;

    /* With an area given, tracks that never touch it are only counted. */
    bool touches = area.empty ();
    for (const auto & f : track.frames)
      if (!touches && in_area (f.second))
        touches = true;
    if (!touches) {
      bool found = false;
      for (const auto & f : track.frames) {
        auto it = gated.frames.find (std::make_pair (t.first.first, f.first));
        if (it != gated.frames.end ())
          for (const Obj & o : it->second)
            if (iou (o, f.second) >= 0.5f)
              found = true;
      }
      outside++;
      if (!found)
        outside_missed++;
      continue;
    }
    moving++;

    std::set<guint64> ids;
    guint matched = 0, lead = 0, considered = 0;
    bool seen = false;
    for (const auto & f : track.frames) {
      /* With an area given, only the part of the track inside it is
       * expected in the gated run. */
      if (!area.empty () && !in_area (f.second))
        continue;
      considered++;
      auto it = gated.frames.find (std::make_pair (t.first.first, f.first));
      const Obj *best = NULL;
      float best_iou = 0.5f;
      if (it != gated.frames.end ())
        for (const Obj & o : it->second) {
          const float v = iou (o, f.second);
          if (v >= best_iou) {
            best_iou = v;
            best = &o;
          }
        }
      if (best) {
        ids.insert (best->id);
        matched++;
        seen = true;
      } else if (!seen) {
        lead++;
      }
    }
    moving_frames += considered;
    moving_matched += matched;
    coverage_sum += considered ? (double) matched / considered : 1.0;
    if (matched == 0) {
      missed++;
      std::printf ("  missed track: source %u frames %d..%d (%zu frames, %u "
          "considered)\n", t.first.first, track.frames.front ().first,
          track.frames.back ().first, track.frames.size (), considered);
    } else {
      if (ids.size () > 1)
        fragmented++;
      if (matched == considered)
        complete++;
      if (lead > 0)
        late++;
      max_lead = std::max (max_lead, lead);
    }
  }

  std::printf ("reference: %" G_GUINT64_FORMAT " frames, %" G_GUINT64_FORMAT
      " inferred, %zu tracks, %u with a moving object%s\n", ref.total_frames,
      ref.inferred_frames, tracks.size (), moving,
      area.empty () ? "" : " that touches the area");
  std::printf ("gated:     %" G_GUINT64_FORMAT " frames, %" G_GUINT64_FORMAT
      " inferred (%.1f%% of inference saved)\n", gated.total_frames,
      gated.inferred_frames, gated.total_frames ? 100.0 *
      (gated.total_frames - gated.inferred_frames) / gated.total_frames : 0.0);
  std::printf ("moving tracks of the reference in the gated run:\n"
      "  missed entirely:            %u of %u\n"
      "  reproduced on every frame:  %u\n"
      "  split over several IDs:     %u\n"
      "  started late:               %u (at most %u frames late)\n"
      "  frames reproduced:          %" G_GUINT64_FORMAT " of %"
      G_GUINT64_FORMAT " (%.1f%%), mean per track %.1f%%\n", missed, moving,
      complete, fragmented, late, max_lead, moving_matched, moving_frames,
      moving_frames ? 100.0 * moving_matched / moving_frames : 0.0,
      moving ? 100.0 * coverage_sum / moving : 0.0);
  if (!area.empty ())
    std::printf ("moving tracks that never touch the area: %u, of which %u "
        "are absent from the gated run\n", outside, outside_missed);
  std::printf ("tracker output on frames that were not inferred: %"
      G_GUINT64_FORMAT " objects on %" G_GUINT64_FORMAT " frames\n",
      gated.objects_on_skipped, gated.skipped_frames_with_objects);
  return 0;
}
