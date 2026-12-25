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
 * @file test_evi_pipeline.cpp
 * @brief Pipeline test of nvdsevigate: every frame must carry an NvDsEviMeta,
 *        before and after nvstreamdemux, a static source must go idle and a
 *        moving source must stay active, and no buffer may be lost.
 *
 * Run inside a DeepStream container with GST_PLUGIN_PATH pointing at the
 * built plugin.
 */

#include <gst/gst.h>

#include <cstdio>
#include <string>
#include <initializer_list>

#include "gst-nvevent.h"
#include "gstnvdsmeta.h"
#include "gst-nvevent.h"
#include "nvds_evi_meta.h"
#include "gst-nvdsevimessage.h"

#define NUM_FRAMES 600

struct Counters
{
  guint frames[2] = { 0, 0 };
  guint missing = 0;
  guint infer[2] = { 0, 0 };
  guint skip[2] = { 0, 0 };
  guint darkest[2] = { 255, 255 };
  guint brightest[2] = { 0, 0 };
  guint bad = 0;
};

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf ("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)

static GstPadProbeReturn
probe (GstPad * pad, GstPadProbeInfo * info, gpointer user_data)
{
  Counters *c = (Counters *) user_data;
  NvDsBatchMeta *batch_meta =
      gst_buffer_get_nvds_batch_meta (GST_PAD_PROBE_INFO_BUFFER (info));

  if (!batch_meta) {
    c->missing++;
    return GST_PAD_PROBE_OK;
  }
  for (NvDsMetaList * l = batch_meta->frame_meta_list; l; l = l->next) {
    NvDsFrameMeta *frame_meta = (NvDsFrameMeta *) l->data;
    NvDsEviMeta *meta = nvds_evi_get_frame_meta (frame_meta);
    guint s = frame_meta->pad_index < 2 ? frame_meta->pad_index : 0;

    c->frames[s]++;
    if (!meta) {
      c->missing++;
      continue;
    }
    if (meta->version != NVDS_EVI_META_VERSION ||
        (meta->total_cells == 0 && meta->reason != NVDS_EVI_REASON_DISABLED) ||
        (!meta->infer && meta->reason != NVDS_EVI_REASON_NO_CHANGE) ||
        (meta->infer && meta->reason == NVDS_EVI_REASON_NO_CHANGE) ||
        (meta->reason == NVDS_EVI_REASON_MOTION && meta->change_width <= 0) ||
        meta->decide_system_time <= 0 || meta->brightness > 255)
      c->bad++;
    c->darkest[s] = MIN (c->darkest[s], meta->brightness);
    c->brightest[s] = MAX (c->brightest[s], meta->brightness);
    if (meta->infer)
      c->infer[s]++;
    else
      c->skip[s]++;
  }
  return GST_PAD_PROBE_OK;
}

static void
add_probe (GstElement * pipeline, const char *element, Counters * c)
{
  GstElement *e = gst_bin_get_by_name (GST_BIN (pipeline), element);
  GstPad *pad = gst_element_get_static_pad (e, "sink");

  gst_pad_add_probe (pad, GST_PAD_PROBE_TYPE_BUFFER, probe, c, NULL);
  gst_object_unref (pad);
  gst_object_unref (e);
}

int
main (int argc, char **argv)
{
  gst_init (&argc, &argv);

  /* Source 0: flat static picture. Source 1: moving ball. */
  const char *desc =
      "nvstreammux name=m batch-size=2 width=1280 height=720 "
      "batched-push-timeout=40000 ! nvdsevigate name=gate ! "
      "fakesink name=batched_sink sync=0 async=0 "
      "videotestsrc pattern=smpte100 num-buffers=600 ! "
      "video/x-raw,width=1280,height=720,framerate=30/1 ! nvvideoconvert ! "
      "video/x-raw(memory:NVMM),format=NV12 ! m.sink_0 "
      "videotestsrc pattern=ball num-buffers=600 ! "
      "video/x-raw,width=1280,height=720,framerate=30/1 ! nvvideoconvert ! "
      "video/x-raw(memory:NVMM),format=NV12 ! m.sink_1 ";
  const char *desc_demux =
      "nvstreammux name=m batch-size=2 width=1280 height=720 "
      "batched-push-timeout=40000 ! nvdsevigate name=gate ! "
      "nvstreamdemux name=d "
      "d.src_0 ! fakesink name=sink0 sync=0 async=0 "
      "d.src_1 ! fakesink name=sink1 sync=0 async=0 "
      "videotestsrc pattern=smpte100 num-buffers=600 ! "
      "video/x-raw,width=1280,height=720,framerate=30/1 ! nvvideoconvert ! "
      "video/x-raw(memory:NVMM),format=NV12 ! m.sink_0 "
      "videotestsrc pattern=ball num-buffers=600 ! "
      "video/x-raw,width=1280,height=720,framerate=30/1 ! nvvideoconvert ! "
      "video/x-raw(memory:NVMM),format=NV12 ! m.sink_1 ";

  for (int pass = 0; pass < 2; pass++) {
    GError *error = NULL;
    GstElement *pipeline = gst_parse_launch (pass ? desc_demux : desc, &error);
    Counters c;

    if (!pipeline || error) {
      std::printf ("FAIL: %s\n", error ? error->message : "no pipeline");
      return 1;
    }
    if (pass) {
      add_probe (pipeline, "sink0", &c);
      add_probe (pipeline, "sink1", &c);
    } else {
      add_probe (pipeline, "batched_sink", &c);
    }

    gst_element_set_state (pipeline, GST_STATE_PLAYING);
    GstBus *bus = gst_element_get_bus (pipeline);
    GstMessage *msg = gst_bus_timed_pop_filtered (bus, 120 * GST_SECOND,
        (GstMessageType) (GST_MESSAGE_EOS | GST_MESSAGE_ERROR));
    CHECK (msg && GST_MESSAGE_TYPE (msg) == GST_MESSAGE_EOS);
    if (msg)
      gst_message_unref (msg);

    GstElement *gate = gst_bin_get_by_name (GST_BIN (pipeline), "gate");
    GstStructure *stats = NULL;
    guint64 frames = 0, failsafe = 1;
    g_object_get (gate, "stats", &stats, NULL);
    gst_structure_get_uint64 (stats, "frames", &frames);
    gst_structure_get_uint64 (stats, "frames-failsafe", &failsafe);
    gst_structure_free (stats);
    gst_object_unref (gate);

    gst_element_set_state (pipeline, GST_STATE_NULL);
    gst_object_unref (bus);
    gst_object_unref (pipeline);

    std::printf ("%s: source 0 frames=%u infer=%u skip=%u | "
        "source 1 frames=%u infer=%u skip=%u | missing=%u bad=%u\n",
        pass ? "after nvstreamdemux" : "batched", c.frames[0], c.infer[0],
        c.skip[0], c.frames[1], c.infer[1], c.skip[1], c.missing, c.bad);

    /* No frame lost, every frame carries valid metadata. */
    CHECK (c.frames[0] == NUM_FRAMES && c.frames[1] == NUM_FRAMES);
    CHECK (frames == 2 * NUM_FRAMES && failsafe == 0);
    CHECK (c.missing == 0 && c.bad == 0);
    /* 20 s static: 2 s warm-up + 2 s hold + 1 heartbeat inferred. */
    CHECK (c.skip[0] > NUM_FRAMES / 2 && c.infer[0] > 100);
    /* The moving source is never skipped. */
    CHECK (c.skip[1] == 0 && c.infer[1] == NUM_FRAMES);
    /* Colour bars; a small white ball on black. */
    std::printf ("  brightness: source 0 %u to %u, source 1 %u to %u\n",
        c.darkest[0], c.brightest[0], c.darkest[1], c.brightest[1]);
    CHECK (c.darkest[0] >= 80 && c.brightest[0] <= 150);
    CHECK (c.brightest[1] < 40);
  }

  /* Counters per source, posted at the end of the stream. */
  {
    GstElement *pipeline = gst_parse_launch ((std::string (
            "nvstreammux name=m batch-size=2 width=1280 height=720 "
            "batched-push-timeout=40000 ! nvdsevigate name=gate "
            "source-stats=1 activity-events=1 heartbeat-min-ms=2000 ! "
            "fakesink sync=0 async=0 "
            "videotestsrc pattern=smpte100 num-buffers=600 ! "
            "video/x-raw,width=1280,height=720,framerate=30/1 ! "
            "nvvideoconvert ! video/x-raw(memory:NVMM),format=NV12 ! "
            "m.sink_0 videotestsrc pattern=ball num-buffers=600 ! "
            "video/x-raw,width=1280,height=720,framerate=30/1 ! "
            "nvvideoconvert ! video/x-raw(memory:NVMM),format=NV12 ! "
            "m.sink_1 ")).c_str (), NULL);
    GstBus *bus = gst_element_get_bus (pipeline);
    guint seen = 0, starts[2] = { 0, 0 }, ends[2] = { 0, 0 };
    bool eos = false;

    gst_element_set_state (pipeline, GST_STATE_PLAYING);
    while (!eos) {
      GstMessage *msg = gst_bus_timed_pop_filtered (bus, 120 * GST_SECOND,
          (GstMessageType) (GST_MESSAGE_EOS | GST_MESSAGE_ERROR |
              GST_MESSAGE_ELEMENT));
      if (!msg || GST_MESSAGE_TYPE (msg) != GST_MESSAGE_ELEMENT) {
        eos = msg && GST_MESSAGE_TYPE (msg) == GST_MESSAGE_EOS;
        CHECK (eos);
        if (msg)
          gst_message_unref (msg);
        break;
      }
      const GstStructure *st = gst_message_get_structure (msg);
      guint activity_source = 99;
      gboolean activity_on = FALSE;
      if (gst_nvdsevi_message_parse_activity (msg, &activity_source,
              &activity_on)) {
        guint64 duration = 0, inferred = 0;
        gboolean with_objects = TRUE;
        const gchar *reason = gst_structure_get_string (st, "reason");

        CHECK (activity_source < 2);
        if (activity_source < 2)
          (activity_on ? starts : ends)[activity_source]++;
        if (activity_on) {
          /* A new source starts active, warming up. */
          CHECK (reason && !g_strcmp0 (reason, "warmup"));
        } else {
          CHECK (gst_structure_get_uint64 (st, "duration-ms", &duration));
          CHECK (gst_structure_get_uint64 (st, "frames-inferred", &inferred));
          CHECK (gst_structure_get_boolean (st, "with-objects", &with_objects));
          std::printf ("activity end: source %u after %" G_GUINT64_FORMAT
              " ms, %" G_GUINT64_FORMAT " frames inferred\n", activity_source,
              duration, inferred);
          CHECK (!with_objects);
          if (activity_source == 0) {
            /* 2 s of warm-up and 2 s of hold at 30 frames per second. */
            CHECK (reason && !g_strcmp0 (reason, "idle"));
            CHECK (duration >= 3900 && duration <= 4100);
            CHECK (inferred >= 118 && inferred <= 123);
          } else {
            /* Still moving when the stream ends. */
            CHECK (reason && !g_strcmp0 (reason, "end-of-stream"));
            CHECK (duration >= 19900 && duration <= 20000);
            CHECK (inferred == NUM_FRAMES);
          }
        }
      }
      if (gst_structure_has_name (st, "nvdsevi-source-stats")) {
        static const char *reasons[] = { "frames-warmup", "frames-motion",
          "frames-hold", "frames-heartbeat", "frames-global-change",
          "frames-failsafe", "frames-no-change", "frames-disabled",
          "frames-object", "frames-static-object" };
        guint pad_index = 99;
        guint64 frames = 0, infer = 0, skip = 0, by_reason = 0, v = 0;
        guint64 warmup = 0, active = 0, idle = 0, wakes = 9;

        gst_structure_get_uint (st, "pad-index", &pad_index);
        gst_structure_get_uint64 (st, "frames", &frames);
        gst_structure_get_uint64 (st, "frames-infer", &infer);
        gst_structure_get_uint64 (st, "frames-skip", &skip);
        for (const char *r : reasons) {
          CHECK (gst_structure_get_uint64 (st, r, &v));
          by_reason += v;
        }
        gst_structure_get_uint64 (st, "warmup-ms", &warmup);
        gst_structure_get_uint64 (st, "active-ms", &active);
        gst_structure_get_uint64 (st, "idle-ms", &idle);
        gst_structure_get_uint64 (st, "wake-events", &wakes);
        std::printf ("source stats %u: frames=%" G_GUINT64_FORMAT " infer=%"
            G_GUINT64_FORMAT " skip=%" G_GUINT64_FORMAT " warmup-ms=%"
            G_GUINT64_FORMAT " active-ms=%" G_GUINT64_FORMAT " idle-ms=%"
            G_GUINT64_FORMAT " wake-events=%" G_GUINT64_FORMAT "\n",
            pad_index, frames, infer, skip, warmup, active, idle, wakes);
        /* Once per source. */
        CHECK (!(seen & (1u << pad_index)));
        seen |= 1u << pad_index;
        CHECK (pad_index < 2);
        CHECK (frames == NUM_FRAMES && infer + skip == frames);
        CHECK (by_reason == frames);
        /* 600 frames at 30 per second: 599 frame periods. */
        CHECK (warmup + active + idle >= 19900 && warmup + active + idle <= 20000);
        guint64 heartbeats = 0, hb_ms = 0;
        gst_structure_get_uint64 (st, "frames-heartbeat", &heartbeats);
        gst_structure_get_uint64 (st, "heartbeat-ms", &hb_ms);
        /* Idle from 4 s on, heartbeats 2, 4 and 8 s apart instead of one
         * after 10 s; the next interval is the base one. */
        guint64 periods = 9, empty = 9;
        gst_structure_get_uint64 (st, "active-periods", &periods);
        gst_structure_get_uint64 (st, "active-periods-empty", &empty);
        /* Without nvdseviungate no period is known to be empty. */
        CHECK (periods == 1 && empty == 0);
        guint brightness = 999;
        CHECK (gst_structure_get_uint (st, "brightness", &brightness));
        CHECK (pad_index == 0 ? brightness >= 80 && brightness <= 150 :
            brightness < 40);
        /* Nor is any frame reported back. */
        gdouble latency_avg = 9, latency_max = 9;
        CHECK (gst_structure_get_double (st, "infer-latency-ms-avg",
                &latency_avg) && latency_avg == 0);
        CHECK (gst_structure_get_double (st, "infer-latency-ms-max",
                &latency_max) && latency_max == 0);
        if (pad_index == 0)
          CHECK (idle > 10000 && skip > NUM_FRAMES / 2 && heartbeats == 3 &&
              hb_ms == 10000);
        else
          CHECK (idle == 0 && skip == 0);
      }
      gst_message_unref (msg);
    }
    CHECK (seen == 3);
    /* The static source was active once; the moving one until the end. */
    CHECK (starts[0] == 1 && ends[0] == 1 && starts[1] == 1 && ends[1] == 1);
    gst_element_set_state (pipeline, GST_STATE_NULL);
    gst_object_unref (bus);
    gst_object_unref (pipeline);
  }

  /* A source that is reset (a reconnection), removed or ended while the
   * pipeline runs: the same pad starts a new life each time, and its period
   * of activity ends with the old one. The counters go on over a reset and
   * start again after the other two. The events are those of the stream
   * muxer, sent here at fixed frames. */
  {
    struct Lives
    {
      GstPad *sinkpad;
      guint buffers = 0;
      guint frames = 0;
      guint wrong_epoch = 0;
      guint warmup[4] = { 0, 0, 0, 0 };
      guint epoch[4] = { 0, 0, 0, 0 };
    } lives;
    GstElement *pipeline = gst_parse_launch (
        "nvstreammux name=m batch-size=1 width=1280 height=720 ! "
        "nvdsevigate name=gate source-stats=1 activity-events=1 ! "
        "fakesink name=batched_sink sync=0 async=0 "
        "videotestsrc pattern=smpte100 num-buffers=600 ! "
        "video/x-raw,width=1280,height=720,framerate=30/1 ! nvvideoconvert ! "
        "video/x-raw(memory:NVMM),format=NV12 ! m.sink_0 ", NULL);
    GstElement *gate = gst_bin_get_by_name (GST_BIN (pipeline), "gate");

    lives.sinkpad = gst_element_get_static_pad (gate, "sink");
    gst_pad_add_probe (lives.sinkpad, GST_PAD_PROBE_TYPE_BUFFER,
        [] (GstPad *, GstPadProbeInfo *, gpointer data) -> GstPadProbeReturn {
          Lives *l = (Lives *) data;
          GstEvent *event = l->buffers == 100 ? gst_nvevent_new_stream_reset (0)
              : l->buffers == 200 ? gst_nvevent_new_pad_deleted (0)
              : l->buffers == 300 ? gst_nvevent_new_stream_eos (0) : NULL;

          if (event)
            gst_pad_send_event (l->sinkpad, event);
          l->buffers++;
          return GST_PAD_PROBE_OK;
        }, &lives, NULL);
    GstElement *sink = gst_bin_get_by_name (GST_BIN (pipeline), "batched_sink");
    GstPad *pad = gst_element_get_static_pad (sink, "sink");
    gst_pad_add_probe (pad, GST_PAD_PROBE_TYPE_BUFFER,
        [] (GstPad *, GstPadProbeInfo * info, gpointer data) -> GstPadProbeReturn {
          Lives *l = (Lives *) data;
          NvDsBatchMeta *batch_meta = gst_buffer_get_nvds_batch_meta (
              GST_PAD_PROBE_INFO_BUFFER (info));
          for (NvDsMetaList * m = batch_meta->frame_meta_list; m; m = m->next) {
            NvDsEviMeta *meta =
                nvds_evi_get_frame_meta ((NvDsFrameMeta *) m->data);
            const guint life = MIN (l->frames / 100, 3u);

            if (!meta)
              continue;
            if (l->frames == life * 100)
              l->epoch[life] = meta->epoch;
            else if (l->epoch[life] != meta->epoch)
              l->wrong_epoch++;
            if (meta->reason == NVDS_EVI_REASON_WARMUP)
              l->warmup[life]++;
            l->frames++;
          }
          return GST_PAD_PROBE_OK;
        }, &lives, NULL);
    gst_object_unref (pad);
    gst_object_unref (sink);

    /* Every activity and statistics message, in order. */
    std::string log;
    bool eos = false;
    gst_element_set_state (pipeline, GST_STATE_PLAYING);
    GstBus *bus = gst_element_get_bus (pipeline);
    while (!eos) {
      GstMessage *msg = gst_bus_timed_pop_filtered (bus, 120 * GST_SECOND,
          (GstMessageType) (GST_MESSAGE_EOS | GST_MESSAGE_ERROR |
              GST_MESSAGE_ELEMENT));
      if (!msg || GST_MESSAGE_TYPE (msg) == GST_MESSAGE_ERROR) {
        if (msg)
          gst_message_unref (msg);
        break;
      }
      eos = GST_MESSAGE_TYPE (msg) == GST_MESSAGE_EOS;
      const GstStructure *st = gst_message_get_structure (msg);
      guint source = 99;
      gboolean active = FALSE;
      guint64 frames = 0, periods = 0;
      if (gst_nvdsevi_message_parse_activity (msg, &source, &active)) {
        gint frame_num = -1;
        gst_structure_get_int (st, "frame-num", &frame_num);
        gst_structure_get_uint64 (st, "frames-inferred", &frames);
        log += std::string (active ? "start " : "end ") +
            gst_structure_get_string (st, "reason");
        /* When the static source goes idle is checked above. */
        if (active || frames == 100)
          log += " frame " + std::to_string (frame_num);
        log += "; ";
      } else if (st && gst_structure_has_name (st, "nvdsevi-source-stats")) {
        gst_structure_get_uint64 (st, "frames", &frames);
        gst_structure_get_uint64 (st, "active-periods", &periods);
        log += "stats frames " + std::to_string (frames) + " periods " +
            std::to_string (periods) + "; ";
      }
      gst_message_unref (msg);
    }
    CHECK (eos);
    std::printf ("messages: %s\n", log.c_str ());
    CHECK (log ==
        "start warmup frame 0; "
        "end source-reset frame 99; "
        "start warmup frame 100; "
        "end source-removed frame 199; stats frames 200 periods 2; "
        "start warmup frame 200; "
        "end end-of-stream frame 299; stats frames 100 periods 1; "
        "start warmup frame 300; "
        "end idle; stats frames 300 periods 1; ");
    gst_element_set_state (pipeline, GST_STATE_NULL);
    gst_object_unref (bus);
    gst_object_unref (lives.sinkpad);
    gst_object_unref (gate);
    gst_object_unref (pipeline);

    std::printf ("lives of a source: %u frames, epochs %u %u %u %u, warm-up "
        "%u %u %u %u\n", lives.frames, lives.epoch[0], lives.epoch[1],
        lives.epoch[2], lives.epoch[3], lives.warmup[0], lives.warmup[1],
        lives.warmup[2], lives.warmup[3]);
    CHECK (lives.frames == 600 && lives.wrong_epoch == 0);
    for (int i = 0; i < 4; i++) {
      CHECK (i == 0 || lives.epoch[i] > lives.epoch[i - 1]);
      CHECK (lives.warmup[i] >= 58 && lives.warmup[i] <= 63);
    }
  }

  /* Configuration file: per-source overrides and excluded areas. */
  {
    GError *error = NULL;
    gchar *d = g_strdup_printf ("nvstreammux name=m batch-size=2 width=1280 "
        "height=720 batched-push-timeout=40000 ! nvdsevigate name=gate "
        "hold-ms=9000 config-file=configs/config_test_sources.txt ! "
        "fakesink name=batched_sink sync=0 async=0 "
        "videotestsrc pattern=smpte100 num-buffers=600 ! "
        "video/x-raw,width=1280,height=720,framerate=30/1 ! nvvideoconvert ! "
        "video/x-raw(memory:NVMM),format=NV12 ! m.sink_0 "
        "videotestsrc pattern=ball num-buffers=600 ! "
        "video/x-raw,width=1280,height=720,framerate=30/1 ! nvvideoconvert ! "
        "video/x-raw(memory:NVMM),format=NV12 ! m.sink_1 ");
    GstElement *pipeline = gst_parse_launch (d, &error);
    Counters c;

    g_free (d);
    add_probe (pipeline, "batched_sink", &c);
    gst_element_set_state (pipeline, GST_STATE_PLAYING);
    GstBus *bus = gst_element_get_bus (pipeline);
    GstMessage *msg = gst_bus_timed_pop_filtered (bus, 120 * GST_SECOND,
        (GstMessageType) (GST_MESSAGE_EOS | GST_MESSAGE_ERROR));
    CHECK (msg && GST_MESSAGE_TYPE (msg) == GST_MESSAGE_EOS);
    if (msg)
      gst_message_unref (msg);

    GstElement *gate = gst_bin_get_by_name (GST_BIN (pipeline), "gate");
    GstStructure *stats = NULL;
    guint hold = 0, heartbeat = 1, static_interval = 0;
    guint64 disabled = 0;
    g_object_get (gate, "stats", &stats, "hold-ms", &hold, "heartbeat-ms",
        &heartbeat, "static-object-interval", &static_interval, NULL);
    gst_structure_get_uint64 (stats, "frames-disabled", &disabled);
    gst_structure_free (stats);
    gst_object_unref (gate);
    gst_element_set_state (pipeline, GST_STATE_NULL);
    gst_object_unref (bus);
    gst_object_unref (pipeline);

    std::printf ("config file: source 0 frames=%u infer=%u skip=%u | "
        "source 1 frames=%u infer=%u skip=%u | missing=%u bad=%u\n",
        c.frames[0], c.infer[0], c.skip[0], c.frames[1], c.infer[1],
        c.skip[1], c.missing, c.bad);

    /* [property] overrides the value set on the element. */
    CHECK (hold == 500 && heartbeat == 0 && static_interval == 4);
    /* Source 0 has the gate disabled: static, yet every frame is inferred. */
    CHECK (c.infer[0] == NUM_FRAMES && c.skip[0] == 0);
    CHECK (disabled == NUM_FRAMES);
    /* Source 1 moves, but almost never in the corner left to analyse. */
    CHECK (c.frames[1] == NUM_FRAMES && c.skip[1] > NUM_FRAMES / 2);
    CHECK (c.missing == 0 && c.bad == 0);
  }

  /* Excluded areas: everything right of x=136 is ignored, so only the
   * first 8 of 80 cell columns are analysed. */
  {
    static guint total_cells = 0, skipped = 0, frames = 0;
    GstElement *pipeline = gst_parse_launch (
        "nvstreammux name=m batch-size=1 width=1280 height=720 ! "
        "nvdsevigate config-file=configs/config_test_exclude.txt ! "
        "fakesink name=batched_sink sync=0 async=0 "
        "videotestsrc pattern=ball num-buffers=600 ! "
        "video/x-raw,width=1280,height=720,framerate=30/1 ! nvvideoconvert ! "
        "video/x-raw(memory:NVMM),format=NV12 ! m.sink_0 ", NULL);
    GstElement *sink = gst_bin_get_by_name (GST_BIN (pipeline), "batched_sink");
    GstPad *pad = gst_element_get_static_pad (sink, "sink");
    gst_pad_add_probe (pad, GST_PAD_PROBE_TYPE_BUFFER,
        [] (GstPad *, GstPadProbeInfo * info, gpointer) -> GstPadProbeReturn {
          NvDsBatchMeta *batch_meta = gst_buffer_get_nvds_batch_meta (
              GST_PAD_PROBE_INFO_BUFFER (info));
          for (NvDsMetaList * l = batch_meta->frame_meta_list; l; l = l->next) {
            NvDsEviMeta *meta =
                nvds_evi_get_frame_meta ((NvDsFrameMeta *) l->data);
            frames++;
            if (meta) {
              total_cells = meta->total_cells;
              if (!meta->infer)
                skipped++;
            }
          }
          return GST_PAD_PROBE_OK;
        }, NULL, NULL);
    gst_object_unref (pad);
    gst_object_unref (sink);

    gst_element_set_state (pipeline, GST_STATE_PLAYING);
    GstBus *bus = gst_element_get_bus (pipeline);
    GstMessage *msg = gst_bus_timed_pop_filtered (bus, 120 * GST_SECOND,
        (GstMessageType) (GST_MESSAGE_EOS | GST_MESSAGE_ERROR));
    CHECK (msg && GST_MESSAGE_TYPE (msg) == GST_MESSAGE_EOS);
    if (msg)
      gst_message_unref (msg);
    gst_element_set_state (pipeline, GST_STATE_NULL);
    gst_object_unref (bus);
    gst_object_unref (pipeline);

    std::printf ("excluded area: %u cells analysed, %u of %u frames skipped\n",
        total_cells, skipped, frames);
    CHECK (frames == 600);
    CHECK (total_cells == 8 * 45);
    /* The ball spends most of its time in the excluded area. */
    CHECK (skipped > 300);
  }

  /* Reloading the configuration file while playing. */
  {
    struct Reload
    {
      GstElement *gate;
      guint buffers = 0;
      guint skip[3] = { 0, 0, 0 };
      guint frames[3] = { 0, 0, 0 };
    } reload;
    GstElement *pipeline = gst_parse_launch (
        "nvstreammux name=m batch-size=1 width=1280 height=720 ! "
        "nvdsevigate name=gate config-file=configs/config_test_reload_a.txt ! "
        "fakesink name=batched_sink sync=0 async=0 "
        "videotestsrc pattern=ball num-buffers=900 ! "
        "video/x-raw,width=1280,height=720,framerate=30/1 ! nvvideoconvert ! "
        "video/x-raw(memory:NVMM),format=NV12 ! m.sink_0 ", NULL);

    reload.gate = gst_bin_get_by_name (GST_BIN (pipeline), "gate");
    GstPad *pad = gst_element_get_static_pad (reload.gate, "sink");
    gst_pad_add_probe (pad, GST_PAD_PROBE_TYPE_BUFFER,
        [] (GstPad *, GstPadProbeInfo *, gpointer data) -> GstPadProbeReturn {
          Reload *r = (Reload *) data;
          /* All but a corner excluded (property), an invalid file (property,
           * then signal), then no file (event). */
          if (r->buffers == 300)
            g_object_set (r->gate, "config-file",
                "configs/config_test_reload_b.txt", NULL);
          else if (r->buffers == 600)
            g_object_set (r->gate, "config-file",
                "configs/config_test_bad_key.txt", NULL);
          else if (r->buffers == 650)
            g_signal_emit_by_name (r->gate, "reload-config");
          else if (r->buffers == 750) {
            /* The way an upstream element (a source bin handling a REST
             * call) would ask for it: a custom event travelling downstream. */
            GstPad *sinkpad = gst_element_get_static_pad (r->gate, "sink");
            /* The source is reset first, as a camera that reconnects: the
             * excluded areas must go all the same, though the element has
             * not seen a frame of the source since. */
            gst_pad_send_event (sinkpad, gst_nvevent_new_stream_reset (0));
            gst_pad_send_event (sinkpad, gst_event_new_custom (
                    GST_EVENT_CUSTOM_DOWNSTREAM,
                    gst_structure_new ("nvdsevi-reload-config", "config-file",
                        G_TYPE_STRING, "", NULL)));
            gst_object_unref (sinkpad);
          }
          r->buffers++;
          return GST_PAD_PROBE_OK;
        }, &reload, NULL);
    gst_object_unref (pad);

    GstElement *sink = gst_bin_get_by_name (GST_BIN (pipeline), "batched_sink");
    pad = gst_element_get_static_pad (sink, "sink");
    gst_pad_add_probe (pad, GST_PAD_PROBE_TYPE_BUFFER,
        [] (GstPad *, GstPadProbeInfo * info, gpointer data) -> GstPadProbeReturn {
          Reload *r = (Reload *) data;
          NvDsBatchMeta *batch_meta = gst_buffer_get_nvds_batch_meta (
              GST_PAD_PROBE_INFO_BUFFER (info));
          for (NvDsMetaList * l = batch_meta->frame_meta_list; l; l = l->next) {
            NvDsFrameMeta *f = (NvDsFrameMeta *) l->data;
            NvDsEviMeta *meta = nvds_evi_get_frame_meta (f);
            const int part = f->frame_num < 300 ? 0 : f->frame_num < 750 ? 1 : 2;
            r->frames[part]++;
            if (meta && !meta->infer)
              r->skip[part]++;
          }
          return GST_PAD_PROBE_OK;
        }, &reload, NULL);
    gst_object_unref (pad);
    gst_object_unref (sink);

    gst_element_set_state (pipeline, GST_STATE_PLAYING);
    GstBus *bus = gst_element_get_bus (pipeline);
    guint ok_msgs = 0, failed_msgs = 0, warnings = 0;
    bool eos = false;
    while (!eos) {
      GstMessage *msg = gst_bus_timed_pop_filtered (bus, 120 * GST_SECOND,
          (GstMessageType) (GST_MESSAGE_EOS | GST_MESSAGE_ERROR |
              GST_MESSAGE_WARNING | GST_MESSAGE_ELEMENT));
      if (!msg)
        break;
      if (GST_MESSAGE_TYPE (msg) == GST_MESSAGE_EOS)
        eos = true;
      else if (GST_MESSAGE_TYPE (msg) == GST_MESSAGE_ERROR)
        break;
      else if (GST_MESSAGE_TYPE (msg) == GST_MESSAGE_WARNING)
        warnings++;
      else if (gst_message_has_name (msg, "nvdsevi-config-reloaded")) {
        gboolean success = FALSE;
        gst_structure_get_boolean (gst_message_get_structure (msg), "success",
            &success);
        if (success)
          ok_msgs++;
        else
          failed_msgs++;
      }
      gst_message_unref (msg);
    }

    guint hold = 0, cell = 0;
    guint64 reloads = 0;
    GstStructure *stats = NULL;
    g_object_get (reload.gate, "hold-ms", &hold, "cell-size", &cell, "stats",
        &stats, NULL);
    gst_structure_get_uint64 (stats, "config-reloads", &reloads);
    gst_structure_free (stats);
    gst_element_set_state (pipeline, GST_STATE_NULL);
    gst_object_unref (reload.gate);
    gst_object_unref (bus);
    gst_object_unref (pipeline);

    std::printf ("runtime reload: whole frame %u/%u skipped | corner only "
        "%u/%u skipped | whole frame again %u/%u skipped | reloads ok=%u "
        "failed=%u warnings=%u\n", reload.skip[0], reload.frames[0],
        reload.skip[1], reload.frames[1], reload.skip[2], reload.frames[2],
        ok_msgs, failed_msgs, warnings);

    CHECK (eos);
    CHECK (reload.frames[0] == 300 && reload.frames[1] == 450 &&
        reload.frames[2] == 150);
    /* Whole frame: the ball is always moving. */
    CHECK (reload.skip[0] == 0);
    /* Corner only, kept through the two failed reloads. */
    CHECK (reload.skip[1] > 300);
    /* File removed: whole frame again. */
    CHECK (reload.skip[2] < 20);
    /* Two reloads applied, two refused with a warning, pipeline kept going. */
    CHECK (ok_msgs == 2 && failed_msgs == 2 && warnings >= 2);
    CHECK (reloads == 2);
    /* hold-ms follows the last valid file; cell-size cannot change. */
    CHECK (hold == 400 && cell == 16);
  }

  /* A broken configuration file stops the pipeline with an error. */
  for (const char *cfg : { "configs/config_test_bad_key.txt",
        "configs/config_test_bad_value.txt", "configs/does_not_exist.txt",
        "configs/config_test_bad_key.yml", "configs/config_test_bad_value.yml",
        "configs/config_test_malformed.yml", "configs/does_not_exist.yml" }) {
    gchar *d = g_strdup_printf ("videotestsrc num-buffers=5 ! nvvideoconvert ! "
        "video/x-raw(memory:NVMM),format=NV12 ! m.sink_0 nvstreammux name=m "
        "batch-size=1 width=320 height=240 ! nvdsevigate config-file=%s ! "
        "fakesink", cfg);
    GstElement *pipeline = gst_parse_launch (d, NULL);

    g_free (d);
    gst_element_set_state (pipeline, GST_STATE_PLAYING);
    GstBus *bus = gst_element_get_bus (pipeline);
    GstMessage *msg = gst_bus_timed_pop_filtered (bus, 30 * GST_SECOND,
        (GstMessageType) (GST_MESSAGE_EOS | GST_MESSAGE_ERROR));
    CHECK (msg && GST_MESSAGE_TYPE (msg) == GST_MESSAGE_ERROR);
    if (msg && GST_MESSAGE_TYPE (msg) == GST_MESSAGE_ERROR) {
      GError *e = NULL;
      gchar *dbg = NULL;
      gst_message_parse_error (msg, &e, &dbg);
      std::printf ("%s -> error: %s (%s)\n", cfg, e->message, dbg);
      g_error_free (e);
      g_free (dbg);
    }
    if (msg)
      gst_message_unref (msg);
    gst_element_set_state (pipeline, GST_STATE_NULL);
    gst_object_unref (bus);
    gst_object_unref (pipeline);
  }

  /* The same configuration in YAML gives the same decisions. */
  {
    static const char *configs[] = { "configs/config_test_sources.txt",
      "configs/config_test_sources.yml" };
    struct Run
    {
      Counters c;
      guint total_cells = 0;
      guint hold = 0;
      guint heartbeat = 1;
    } runs[2];

    for (int i = 0; i < 2; i++) {
      gchar *d = g_strdup_printf ("nvstreammux name=m batch-size=2 width=1280 "
          "height=720 batched-push-timeout=40000 ! nvdsevigate name=gate "
          "hold-ms=9000 config-file=%s ! "
          "fakesink name=batched_sink sync=0 async=0 "
          "videotestsrc pattern=smpte100 num-buffers=600 ! "
          "video/x-raw,width=1280,height=720,framerate=30/1 ! nvvideoconvert ! "
          "video/x-raw(memory:NVMM),format=NV12 ! m.sink_0 "
          "videotestsrc pattern=ball num-buffers=600 ! "
          "video/x-raw,width=1280,height=720,framerate=30/1 ! nvvideoconvert ! "
          "video/x-raw(memory:NVMM),format=NV12 ! m.sink_1 ", configs[i]);
      GstElement *pipeline = gst_parse_launch (d, NULL);

      g_free (d);
      add_probe (pipeline, "batched_sink", &runs[i].c);
      GstElement *sink =
          gst_bin_get_by_name (GST_BIN (pipeline), "batched_sink");
      GstPad *pad = gst_element_get_static_pad (sink, "sink");
      gst_pad_add_probe (pad, GST_PAD_PROBE_TYPE_BUFFER,
          [] (GstPad *, GstPadProbeInfo * info,
              gpointer data) -> GstPadProbeReturn {
            NvDsBatchMeta *batch_meta = gst_buffer_get_nvds_batch_meta (
                GST_PAD_PROBE_INFO_BUFFER (info));
            for (NvDsMetaList * l = batch_meta ? batch_meta->frame_meta_list :
                    NULL; l; l = l->next) {
              NvDsFrameMeta *f = (NvDsFrameMeta *) l->data;
              NvDsEviMeta *meta = nvds_evi_get_frame_meta (f);
              if (meta && f->pad_index == 1)
                *(guint *) data = meta->total_cells;
            }
            return GST_PAD_PROBE_OK;
          }, &runs[i].total_cells, NULL);
      gst_object_unref (pad);
      gst_object_unref (sink);

      gst_element_set_state (pipeline, GST_STATE_PLAYING);
      GstBus *bus = gst_element_get_bus (pipeline);
      GstMessage *msg = gst_bus_timed_pop_filtered (bus, 120 * GST_SECOND,
          (GstMessageType) (GST_MESSAGE_EOS | GST_MESSAGE_ERROR));
      CHECK (msg && GST_MESSAGE_TYPE (msg) == GST_MESSAGE_EOS);
      if (msg)
        gst_message_unref (msg);

      GstElement *gate = gst_bin_get_by_name (GST_BIN (pipeline), "gate");
      g_object_get (gate, "hold-ms", &runs[i].hold, "heartbeat-ms",
          &runs[i].heartbeat, NULL);
      gst_object_unref (gate);
      gst_element_set_state (pipeline, GST_STATE_NULL);
      gst_object_unref (bus);
      gst_object_unref (pipeline);

      std::printf ("%s: source 0 frames=%u infer=%u skip=%u | "
          "source 1 frames=%u infer=%u skip=%u, %u cells analysed\n",
          configs[i], runs[i].c.frames[0], runs[i].c.infer[0],
          runs[i].c.skip[0], runs[i].c.frames[1], runs[i].c.infer[1],
          runs[i].c.skip[1], runs[i].total_cells);
    }

    const Run & ini = runs[0], & yaml = runs[1];
    CHECK (yaml.hold == 500 && yaml.heartbeat == 0);
    CHECK (yaml.c.infer[0] == NUM_FRAMES && yaml.c.skip[0] == 0);
    CHECK (yaml.c.frames[1] == NUM_FRAMES && yaml.c.skip[1] > NUM_FRAMES / 2);
    CHECK (yaml.c.missing == 0 && yaml.c.bad == 0);
    /* The 96x96 corner left to analyse, in cells of 16x16. */
    CHECK (yaml.total_cells > 0 && yaml.total_cells <= 6 * 6);
    CHECK (yaml.total_cells == ini.total_cells);
    for (int s = 0; s < 2; s++)
      CHECK (yaml.c.infer[s] == ini.c.infer[s] &&
          yaml.c.skip[s] == ini.c.skip[s]);
  }

  /* Reloading a YAML file while playing, starting from a key file. */
  {
    struct Reload
    {
      GstElement *gate;
      guint buffers = 0;
      guint skip[2] = { 0, 0 };
      guint frames[2] = { 0, 0 };
    } reload;
    GstElement *pipeline = gst_parse_launch (
        "nvstreammux name=m batch-size=1 width=1280 height=720 ! "
        "nvdsevigate name=gate config-file=configs/config_test_reload_a.txt ! "
        "fakesink name=batched_sink sync=0 async=0 "
        "videotestsrc pattern=ball num-buffers=600 ! "
        "video/x-raw,width=1280,height=720,framerate=30/1 ! nvvideoconvert ! "
        "video/x-raw(memory:NVMM),format=NV12 ! m.sink_0 ", NULL);

    reload.gate = gst_bin_get_by_name (GST_BIN (pipeline), "gate");
    GstPad *pad = gst_element_get_static_pad (reload.gate, "sink");
    gst_pad_add_probe (pad, GST_PAD_PROBE_TYPE_BUFFER,
        [] (GstPad *, GstPadProbeInfo *, gpointer data) -> GstPadProbeReturn {
          Reload *r = (Reload *) data;
          /* All but a corner excluded, the same file again (signal), then
           * files that are not valid. */
          if (r->buffers == 200)
            g_object_set (r->gate, "config-file",
                "configs/config_test_reload_b.yml", NULL);
          else if (r->buffers == 300)
            g_signal_emit_by_name (r->gate, "reload-config");
          else if (r->buffers == 400)
            g_object_set (r->gate, "config-file",
                "configs/config_test_malformed.yml", NULL);
          else if (r->buffers == 450)
            g_object_set (r->gate, "config-file",
                "configs/config_test_bad_key.yml", NULL);
          r->buffers++;
          return GST_PAD_PROBE_OK;
        }, &reload, NULL);
    gst_object_unref (pad);

    GstElement *sink = gst_bin_get_by_name (GST_BIN (pipeline), "batched_sink");
    pad = gst_element_get_static_pad (sink, "sink");
    gst_pad_add_probe (pad, GST_PAD_PROBE_TYPE_BUFFER,
        [] (GstPad *, GstPadProbeInfo * info, gpointer data) -> GstPadProbeReturn {
          Reload *r = (Reload *) data;
          NvDsBatchMeta *batch_meta = gst_buffer_get_nvds_batch_meta (
              GST_PAD_PROBE_INFO_BUFFER (info));
          for (NvDsMetaList * l = batch_meta->frame_meta_list; l; l = l->next) {
            NvDsFrameMeta *f = (NvDsFrameMeta *) l->data;
            NvDsEviMeta *meta = nvds_evi_get_frame_meta (f);
            const int part = f->frame_num < 200 ? 0 : 1;
            r->frames[part]++;
            if (meta && !meta->infer)
              r->skip[part]++;
          }
          return GST_PAD_PROBE_OK;
        }, &reload, NULL);
    gst_object_unref (pad);
    gst_object_unref (sink);

    gst_element_set_state (pipeline, GST_STATE_PLAYING);
    GstBus *bus = gst_element_get_bus (pipeline);
    guint ok_msgs = 0, failed_msgs = 0, warnings = 0;
    bool eos = false;
    while (!eos) {
      GstMessage *msg = gst_bus_timed_pop_filtered (bus, 120 * GST_SECOND,
          (GstMessageType) (GST_MESSAGE_EOS | GST_MESSAGE_ERROR |
              GST_MESSAGE_WARNING | GST_MESSAGE_ELEMENT));
      if (!msg)
        break;
      if (GST_MESSAGE_TYPE (msg) == GST_MESSAGE_ERROR) {
        gst_message_unref (msg);
        break;
      }
      if (GST_MESSAGE_TYPE (msg) == GST_MESSAGE_EOS)
        eos = true;
      else if (GST_MESSAGE_TYPE (msg) == GST_MESSAGE_WARNING)
        warnings++;
      else if (gst_message_has_name (msg, "nvdsevi-config-reloaded")) {
        gboolean success = FALSE;
        gst_structure_get_boolean (gst_message_get_structure (msg), "success",
            &success);
        if (success)
          ok_msgs++;
        else
          failed_msgs++;
      }
      gst_message_unref (msg);
    }

    guint hold = 0, cell = 0;
    guint64 reloads = 0;
    GstStructure *stats = NULL;
    g_object_get (reload.gate, "hold-ms", &hold, "cell-size", &cell, "stats",
        &stats, NULL);
    gst_structure_get_uint64 (stats, "config-reloads", &reloads);
    gst_structure_free (stats);
    gst_element_set_state (pipeline, GST_STATE_NULL);
    gst_object_unref (reload.gate);
    gst_object_unref (bus);
    gst_object_unref (pipeline);

    std::printf ("runtime reload, YAML: whole frame %u/%u skipped | corner "
        "only %u/%u skipped | reloads ok=%u failed=%u warnings=%u\n",
        reload.skip[0], reload.frames[0], reload.skip[1], reload.frames[1],
        ok_msgs, failed_msgs, warnings);

    CHECK (eos);
    CHECK (reload.frames[0] == 200 && reload.frames[1] == 400);
    CHECK (reload.skip[0] == 0);
    /* Corner only, kept through the two refused files. */
    CHECK (reload.skip[1] > 200);
    CHECK (ok_msgs == 2 && failed_msgs == 2 && warnings >= 2);
    CHECK (reloads == 2);
    /* 700 is in the malformed file: none of it may be applied. */
    CHECK (hold == 400 && cell == 16);
  }

  std::printf ("test_evi_pipeline: %s\n", g_fail ? "FAILED" : "PASSED");
  return g_fail ? 1 : 0;
}
