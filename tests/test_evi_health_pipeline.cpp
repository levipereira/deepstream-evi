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
 * @file test_evi_health_pipeline.cpp
 * @brief Pipeline test of nvdsevihealth: every problem it reports on
 *        synthetic sources, and pictures and situations in which it must
 *        report nothing.
 *
 * Run inside a DeepStream container with GST_PLUGIN_PATH pointing at the
 * built plugin. An optional argument runs only the tests whose name contains
 * it.
 */

#include <gst/gst.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "gstnvdsmeta.h"
#include "gst-nvevent.h"
#include "nvds_evi_meta.h"
#include "gst-nvdsevimessage.h"

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf ("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)

#define MAX_PADS 8

/* Settings that make the scripted tests short. */
#define SHORT_TIMES "black-ms=2000 white-ms=2000 covered-ms=1000 " \
    "frozen-ms=3000 clear-ms=2000 learn-ms=5000 "

struct Event
{
  guint pad;
  std::string problem;
  bool active;
  double value;
  double threshold;
  guint64 t_ms;
  guint64 duration_ms;
};

/* What the metadata said about the frames of a source. */
struct PadCounters
{
  guint frames = 0;
  guint missing = 0;
  guint bad = 0;
  guint analysed = 0;
  guint overlays = 0;
  /* Frames marked with each problem. */
  guint marked[7] = { 0 };
  guint problems_seen = 0;
  guint brightness = 0;
  bool baseline_ready = false;
};

struct SourceStats
{
  guint pad;
  guint64 frames;
  guint64 analysed;
  guint64 black_count;
  guint64 black_ms;
};

struct GateDecision
{
  guint pad;
  gint frame;
  gboolean infer;
  gint reason;
  guint changed;
  bool operator == (const GateDecision & o) const
  {
    return pad == o.pad && frame == o.frame && infer == o.infer &&
        reason == o.reason && changed == o.changed;
  }
  bool operator < (const GateDecision & o) const
  {
    return pad != o.pad ? pad < o.pad : frame < o.frame;
  }
};

struct Run
{
  std::string name;
  GstElement *pipeline = nullptr;
  std::vector<Event> events;
  std::vector<SourceStats> source_stats;
  std::vector<GateDecision> decisions;
  PadCounters pads[MAX_PADS];
  GMutex lock;
  guint reload_ok = 0;
  guint reload_failed = 0;
  guint warnings = 0;
  bool eos = false;
  std::string error;
  guint64 frames_failed = 0;
  guint64 frames_analysed = 0;

  explicit Run (const char *n) : name (n) { g_mutex_init (&lock); }
  Run (const Run &) = delete;
  ~Run () { g_mutex_clear (&lock); }

  /* The start or the end of a problem, if it was reported exactly once. */
  const Event *find (guint pad, const char *problem, bool active) const
  {
    const Event *found = nullptr;
    for (const Event & e : events) {
      if (e.pad != pad || e.problem != problem || e.active != active)
        continue;
      if (found) {
        std::printf ("  source %u: %s reported more than once\n", pad,
            problem);
        return nullptr;
      }
      found = &e;
    }
    return found;
  }

  guint count (guint pad) const
  {
    guint n = 0;
    for (const Event & e : events)
      n += e.pad == pad;
    return n;
  }
};

static bool
between (double v, double lo, double hi)
{
  if (v < lo || v > hi)
    std::printf ("  %.1f is not in [%.1f, %.1f]\n", v, lo, hi);
  return v >= lo && v <= hi;
}

static GstPadProbeReturn
meta_probe (GstPad *, GstPadProbeInfo * info, gpointer user_data)
{
  Run *run = (Run *) user_data;
  NvDsBatchMeta *batch_meta =
      gst_buffer_get_nvds_batch_meta (GST_PAD_PROBE_INFO_BUFFER (info));

  g_mutex_lock (&run->lock);
  for (NvDsMetaList * l = batch_meta ? batch_meta->frame_meta_list : NULL; l;
      l = l->next) {
    NvDsFrameMeta *frame_meta = (NvDsFrameMeta *) l->data;
    if (frame_meta->pad_index >= MAX_PADS)
      continue;
    PadCounters & c = run->pads[frame_meta->pad_index];
    const NvDsEviHealthMeta *meta = nvds_evi_get_health_meta (frame_meta);
    const NvDsEviMeta *gate = nvds_evi_get_frame_meta (frame_meta);

    c.frames++;
    c.overlays += frame_meta->display_meta_list != NULL;
    if (gate)
      run->decisions.push_back ({ frame_meta->pad_index,
            frame_meta->frame_num, gate->infer, (gint) gate->reason,
            gate->changed_cells });
    if (!meta) {
      c.missing++;
      continue;
    }
    if (meta->version != NVDS_EVI_HEALTH_META_VERSION ||
        meta->unique_id != 32 || meta->brightness > 255 ||
        meta->timestamp_ms != frame_meta->buf_pts / GST_MSECOND ||
        (!meta->baseline_ready && meta->sharpness_ratio != 0))
      c.bad++;
    c.analysed += meta->analysed != 0;
    c.brightness = meta->brightness;
    c.baseline_ready = meta->baseline_ready;
    c.problems_seen |= meta->problems;
    for (guint b = 0; b < G_N_ELEMENTS (c.marked); b++)
      c.marked[b] += (meta->problems >> b) & 1;
  }
  g_mutex_unlock (&run->lock);
  return GST_PAD_PROBE_OK;
}

static GstPad *
get_pad (GstElement * pipeline, const char *element, const char *name)
{
  GstElement *e = gst_bin_get_by_name (GST_BIN (pipeline), element);
  GstPad *pad = e ? gst_element_get_static_pad (e, name) : NULL;

  if (e)
    gst_object_unref (e);
  if (!pad) {
    std::printf ("FAIL: no pad %s of %s\n", name, element);
    g_fail++;
  }
  return pad;
}

/* Calls @a f with the number of each buffer that enters @a element; it
 * returns false to drop the buffer. */
typedef std::function<bool (guint, GstPadProbeInfo *)> BufferHook;

static void
hook (Run & run, const char *element, const char *pad_name, BufferHook f)
{
  struct Data
  {
    BufferHook f;
    guint n = 0;
  };
  GstPad *pad = get_pad (run.pipeline, element, pad_name);

  if (!pad)
    return;
  Data *data = new Data ();
  data->f = f;
  gst_pad_add_probe (pad, GST_PAD_PROBE_TYPE_BUFFER,
      [] (GstPad *, GstPadProbeInfo * info, gpointer d) -> GstPadProbeReturn {
        Data *data = (Data *) d;
        return data->f (data->n++, info) ? GST_PAD_PROBE_OK :
            GST_PAD_PROBE_DROP;
      }, data, [] (gpointer d) { delete (Data *) d; });
  gst_object_unref (pad);
}

static void
handle_message (Run & run, GstMessage * msg)
{
  const GstStructure *st = gst_message_get_structure (msg);
  guint source_id = 0;
  const gchar *problem = NULL;
  gboolean active = FALSE;

  switch (GST_MESSAGE_TYPE (msg)) {
    case GST_MESSAGE_EOS:
      run.eos = true;
      break;
    case GST_MESSAGE_WARNING:
      run.warnings++;
      break;
    case GST_MESSAGE_ERROR:{
      GError *e = NULL;
      gst_message_parse_error (msg, &e, NULL);
      run.error = e->message;
      g_error_free (e);
      break;
    }
    case GST_MESSAGE_ELEMENT:
      if (gst_nvdsevi_message_parse_health (msg, &source_id, &problem,
              &active)) {
        Event e = { 99, problem, active != FALSE, -1, -1, 0, 0 };
        guint id = 0;
        guint64 ntp = 0;

        CHECK (gst_structure_get_uint (st, "unique-id", &id) && id == 32);
        CHECK (gst_structure_get_uint (st, "pad-index", &e.pad) &&
            e.pad == source_id);
        CHECK (gst_structure_get_double (st, "value", &e.value));
        CHECK (gst_structure_get_double (st, "threshold", &e.threshold));
        CHECK (gst_structure_get_uint64 (st, "timestamp-ms", &e.t_ms));
        CHECK (gst_structure_get_uint64 (st, "ntp-timestamp", &ntp));
        CHECK (gst_structure_get_uint64 (st, "duration-ms", &e.duration_ms) ==
            !active);
        std::printf ("  %6.2f s  source %u: %s %s, value %.2f, threshold "
            "%.2f%s\n", e.t_ms / 1000.0, e.pad, problem,
            active ? "starts" : "ends", e.value, e.threshold,
            active ? "" : (", after " + std::to_string (e.duration_ms) +
                " ms").c_str ());
        run.events.push_back (e);
      } else if (gst_structure_has_name (st, "nvdsevi-health-source-stats")) {
        SourceStats s = { 99, 0, 0, 0, 0 };
        CHECK (gst_structure_get_uint (st, "pad-index", &s.pad));
        CHECK (gst_structure_get_uint64 (st, "frames", &s.frames));
        CHECK (gst_structure_get_uint64 (st, "frames-analysed", &s.analysed));
        CHECK (gst_structure_get_uint64 (st, "black-count", &s.black_count));
        CHECK (gst_structure_get_uint64 (st, "black-active-ms", &s.black_ms));
        CHECK (gst_structure_has_field (st, "no-signal-count") &&
            gst_structure_has_field (st, "sharpness-ratio"));
        run.source_stats.push_back (s);
      } else if (gst_structure_has_name (st, "nvdsevi-config-reloaded")) {
        gboolean success = FALSE;
        gst_structure_get_boolean (st, "success", &success);
        (success ? run.reload_ok : run.reload_failed)++;
      }
      break;
    default:
      break;
  }
}

/* Runs a pipeline to its end. @a prepare adds the hooks, @a during runs on
 * this thread while it plays. The sinks are "sink", or "sink0"... after a
 * demuxer. */
static void
play (Run & run, const std::string & desc,
    const std::function<void (Run &)> & prepare = nullptr,
    const std::function<void (Run &)> & during = nullptr)
{
  GError *error = NULL;

  std::printf ("%s\n", run.name.c_str ());
  run.pipeline = gst_parse_launch (desc.c_str (), &error);
  if (!run.pipeline || error) {
    std::printf ("FAIL: %s\n", error ? error->message : "no pipeline");
    g_fail++;
    g_clear_error (&error);
    return;
  }
  for (const char *name : { "sink", "sink0", "sink1" }) {
    GstElement *e = gst_bin_get_by_name (GST_BIN (run.pipeline), name);
    if (!e)
      continue;
    gst_object_unref (e);
    GstPad *pad = get_pad (run.pipeline, name, "sink");
    gst_pad_add_probe (pad, GST_PAD_PROBE_TYPE_BUFFER, meta_probe, &run,
        NULL);
    gst_object_unref (pad);
  }
  if (prepare)
    prepare (run);

  GstBus *bus = gst_element_get_bus (run.pipeline);
  gst_element_set_state (run.pipeline, GST_STATE_PLAYING);
  if (during)
    during (run);
  while (!run.eos && run.error.empty ()) {
    GstMessage *msg = gst_bus_timed_pop_filtered (bus, 120 * GST_SECOND,
        (GstMessageType) (GST_MESSAGE_EOS | GST_MESSAGE_ERROR |
            GST_MESSAGE_WARNING | GST_MESSAGE_ELEMENT));
    if (!msg) {
      run.error = "timeout";
      break;
    }
    handle_message (run, msg);
    gst_message_unref (msg);
  }

  GstElement *health = gst_bin_get_by_name (GST_BIN (run.pipeline), "health");
  if (health) {
    GstStructure *stats = NULL;
    gdouble us = 0, core_us = 0;

    g_object_get (health, "stats", &stats, NULL);
    gst_structure_get_uint64 (stats, "frames-failed", &run.frames_failed);
    gst_structure_get_uint64 (stats, "frames-analysed", &run.frames_analysed);
    gst_structure_get_double (stats, "health-us-avg", &us);
    gst_structure_get_double (stats, "analysis-us-avg", &core_us);
    std::printf ("  %.0f us per batch, %.0f us per analysis\n", us, core_us);
    gst_structure_free (stats);
    gst_object_unref (health);
  }
  gst_element_set_state (run.pipeline, GST_STATE_NULL);
  gst_object_unref (bus);
  gst_object_unref (run.pipeline);
  run.pipeline = nullptr;

  for (guint p = 0; p < MAX_PADS; p++) {
    const PadCounters & c = run.pads[p];
    if (c.frames)
      std::printf ("  source %u: %u frames, %u analysed, brightness %u, "
          "problems seen 0x%x, missing %u, bad %u\n", p, c.frames,
          c.analysed, c.brightness, c.problems_seen, c.missing, c.bad);
  }
  if (!run.error.empty ())
    std::printf ("  error: %s\n", run.error.c_str ());
}

static void
check_complete (const Run & run, guint pads, guint frames)
{
  CHECK (run.eos && run.error.empty () && run.frames_failed == 0);
  for (guint p = 0; p < pads; p++)
    CHECK (run.pads[p].frames == frames && run.pads[p].missing == 0 &&
        run.pads[p].bad == 0);
}

static std::string
mux (guint batch, guint w, guint h, const std::string & props)
{
  return "nvstreammux name=m batch-size=" + std::to_string (batch) +
      " width=" + std::to_string (w) + " height=" + std::to_string (h) +
      " batched-push-timeout=40000 " + props + " ! ";
}

static const std::string kSink = "fakesink name=sink sync=0 async=0 ";

/* A videotestsrc on input @a pad of the muxer. The picture goes through
 * system memory first, where the scripted tests write it. */
static std::string
source (guint pad, const std::string & props, guint w, guint h, guint fps)
{
  const std::string n = std::to_string (pad);

  return "videotestsrc name=src" + n + " " + props + " ! "
      "video/x-raw,format=NV12,width=" + std::to_string (w) + ",height=" +
      std::to_string (h) + ",framerate=" + std::to_string (fps) + "/1 ! "
      "nvvideoconvert ! video/x-raw(memory:NVMM),format=NV12 ! m.sink_" + n +
      " ";
}

/* The patterns of videotestsrc, with the default settings. */
static void
test_patterns ()
{
  static const guint black = NVDS_EVI_HEALTH_BLACK,
      white = NVDS_EVI_HEALTH_WHITE, frozen = NVDS_EVI_HEALTH_FROZEN;
  /* These pictures have no camera noise. The ones that repeat exactly are
   * frozen, as they should; smpte has a corner with random pixels, which
   * makes it a still scene. The ball is so small that its picture is black. */
  static const struct
  {
    const char *name;
    guint expected;
  } patterns[] = {
    { "black", black | frozen }, { "white", white | frozen },
    { "smpte100", frozen }, { "ball", black }, { "smpte", 0 }, { "snow", 0 }
  };
  const guint n = G_N_ELEMENTS (patterns);
  std::string desc = mux (n + 1, 1280, 720, "") + "nvdsevihealth name=health "
      "debug-overlay=1 source-stats=1 ! " + kSink;
  Run run ("patterns, default settings");

  for (guint i = 0; i < n; i++)
    desc += source (i, std::string ("num-buffers=600 pattern=") +
        patterns[i].name, 1280, 720, 30);
  /* One picture, repeated. */
  desc += "videotestsrc num-buffers=1 pattern=snow ! video/x-raw,format=NV12,"
      "width=1280,height=720 ! imagefreeze num-buffers=600 ! "
      "video/x-raw,framerate=30/1 ! nvvideoconvert ! "
      "video/x-raw(memory:NVMM),format=NV12 ! m.sink_" + std::to_string (n) +
      " ";
  play (run, desc);

  check_complete (run, n + 1, 600);
  for (guint i = 0; i <= n; i++) {
    const guint expected = i < n ? patterns[i].expected : frozen;
    std::printf ("  %s: expected 0x%x\n", i < n ? patterns[i].name :
        "imagefreeze", expected);
    CHECK (run.pads[i].problems_seen == expected);
    for (const auto & p : { std::make_pair ("black", black),
            std::make_pair ("white", white),
            std::make_pair ("frozen", frozen) }) {
      const Event *e = run.find (i, p.first, true);
      CHECK ((e != nullptr) == ((expected & p.second) != 0));
      if (e)
        CHECK (p.second == frozen ? between (e->t_ms, 10000, 10100) :
            between (e->t_ms, 5000, 5100));
    }
    CHECK (run.pads[i].overlays == 600);
    /* Twice a second if there is nothing to look closer at. */
    if (!expected)
      CHECK (between (run.pads[i].analysed, 38, 42));
  }
  CHECK (run.pads[0].brightness >= 14 && run.pads[0].brightness <= 18);
  CHECK (run.pads[1].brightness >= 230);
  CHECK (run.source_stats.size () == n + 1);
  for (const SourceStats & s : run.source_stats) {
    CHECK (s.frames == 600 && s.analysed > 0);
    if (s.pad == 0)
      CHECK (s.black_count == 1 && between (s.black_ms, 14800, 15000));
  }
}

/* What a scripted camera shows between second 10 and second 20. */
enum class Act { MOVING, STILL, BLACK, WHITE, COVERED, FROZEN, CLOCK, TURNED };

/* Writes the picture of a camera, with its noise, in a buffer in system
 * memory. */
struct Camera
{
  static constexpr guint W = 640, H = 360, FPS = 10, FRAMES = 320;
  Act act;
  uint32_t rng;
  std::vector<guint8> scene, picture;

  uint32_t next () { rng = rng * 1664525u + 1013904223u; return rng >> 8; }

  Camera (Act a, uint32_t seed) : act (a), rng (seed)
  {
    scene.resize (W * H);
    picture.resize (W * H);
    /* Blocks of different brightness, with detail on two thirds of them. */
    for (guint y = 0; y < H; y++)
      for (guint x = 0; x < W; x++) {
        const guint block = x / 40 + y / 30 * 16;
        scene[y * W + x] = (guint8) (80 + block * 37 % 80 +
            (block % 3 ? next () % 41 : 0));
      }
  }

  void draw (guint frame, guint8 * luma)
  {
    const bool on = frame >= 10 * FPS &&
        (frame < 20 * FPS || act == Act::TURNED);
    const bool frozen = on && (act == Act::FROZEN || act == Act::CLOCK);
    const guint square = act == Act::MOVING ? frame * 5 % (W - 64) : W;

    for (guint y = 0; y < H && !frozen; y++)
      for (guint x = 0; x < W; x++) {
        int v = scene[y * W + x];
        if (on && act == Act::BLACK)
          v = 16;
        else if (on && act == Act::WHITE)
          v = 235;
        else if (on && (act == Act::COVERED || act == Act::TURNED))
          v = 110;
        else if (x >= square && x < square + 64 && y >= 100 && y < 164)
          v = 220;
        v += (int) (next () % 5) - 2;
        picture[y * W + x] = (guint8) std::max (16, std::min (235, v));
      }
    std::memcpy (luma, picture.data (), picture.size ());
    if (act == Act::CLOCK)
      for (guint y = 0; y < 16; y++)
        for (guint x = 560; x < W; x++)
          luma[y * W + x] = (frame / FPS + x / 16) % 2 ? 235 : 16;
  }
};

static void
script (Run & run, guint pad, Act act)
{
  std::shared_ptr<Camera> cam (new Camera (act, 100 + pad));

  hook (run, ("src" + std::to_string (pad)).c_str (), "src",
      [cam] (guint frame, GstPadProbeInfo * info) {
        GstBuffer *buf = gst_buffer_make_writable (GST_PAD_PROBE_INFO_BUFFER (
                info));
        GstMapInfo map;

        GST_PAD_PROBE_INFO_DATA (info) = buf;
        if (gst_buffer_map (buf, &map, GST_MAP_WRITE)) {
          if (map.size >= Camera::W * Camera::H * 3 / 2)
            cam->draw (frame, map.data);
          gst_buffer_unmap (buf, &map);
        }
        return true;
      });
}

static const Act kActs[] = { Act::MOVING, Act::STILL, Act::BLACK, Act::WHITE,
  Act::COVERED, Act::FROZEN, Act::CLOCK };

static void
play_cameras (Run & run, const std::string & props)
{
  const guint n = G_N_ELEMENTS (kActs);
  std::string desc = mux (n, Camera::W, Camera::H, "") +
      "nvdsevihealth name=health " + props + " ! " + kSink;

  for (guint i = 0; i < n; i++)
    desc += source (i, "num-buffers=" + std::to_string (Camera::FRAMES),
        Camera::W, Camera::H, Camera::FPS);
  play (run, desc, [n] (Run & r) {
        for (guint i = 0; i < n; i++)
          script (r, i, kActs[i]);
      });
  check_complete (run, n, Camera::FRAMES);
}

/* A problem that starts and ends within the script. */
static void
check_problem (const Run & run, guint pad, const char *problem, guint bit,
    double start, double end)
{
  const Event *s = run.find (pad, problem, true);
  const Event *e = run.find (pad, problem, false);

  std::printf ("  source %u: %s\n", pad, problem);
  CHECK (s && e && run.count (pad) == 2);
  if (!s || !e)
    return;
  /* The first frame of the problem may wait half a second to be analysed. */
  CHECK (between (s->t_ms, start - 100, start + 500));
  CHECK (between (e->t_ms, end, end + 100));
  CHECK (e->duration_ms == e->t_ms - s->t_ms);
  /* The frames in between carry it, from the one that started it on. */
  guint index = 0;
  while (bit >> (index + 1))
    index++;
  CHECK (run.pads[pad].problems_seen == bit);
  CHECK (run.pads[pad].marked[index] == e->duration_ms / 100);
}

static void
test_cameras ()
{
  Run run ("scripted cameras");

  play_cameras (run, SHORT_TIMES);
  /* A busy scene and a still one, both with noise. */
  for (guint pad : { 0u, 1u }) {
    CHECK (run.count (pad) == 0 && run.pads[pad].problems_seen == 0);
    CHECK (run.pads[pad].baseline_ready);
    CHECK (between (run.pads[pad].analysed, 60, 70));
  }
  check_problem (run, 2, "black", NVDS_EVI_HEALTH_BLACK, 12000, 22000);
  check_problem (run, 3, "white", NVDS_EVI_HEALTH_WHITE, 12000, 22000);
  check_problem (run, 4, "covered", NVDS_EVI_HEALTH_COVERED, 11000, 22000);
  check_problem (run, 5, "frozen", NVDS_EVI_HEALTH_FROZEN, 13000, 22000);
  /* A limit: the clock that goes on over the frozen picture hides it. */
  CHECK (run.count (6) == 0);

  const Event *e = run.find (4, "covered", true);
  if (e)
    CHECK (e->value < 0.25 && e->threshold == 0.25);
  e = run.find (2, "black", true);
  if (e)
    CHECK (between (e->value, 15, 20) && e->threshold == 24);
}

/* A detector turned off for each source that has its problem, an area
 * excluded and a source left out; the same in both formats. */
static void
test_config ()
{
  for (const char *file : { "configs/config_test_health.txt",
          "configs/config_test_health.yml" }) {
    Run run (file);

    /* The settings of the file win over the ones of the element. */
    play_cameras (run, std::string ("black-ms=100 clear-ms=9000 config-file=") +
        file);
    for (guint pad = 0; pad < 6; pad++)
      CHECK (run.count (pad) == 0 && run.pads[pad].problems_seen == 0);
    CHECK (run.pads[1].analysed == 0);
    /* interval-ms=0 for this source. */
    CHECK (run.pads[0].analysed == Camera::FRAMES);
    check_problem (run, 6, "frozen", NVDS_EVI_HEALTH_FROZEN, 13000, 22000);
  }

  /* Files that are not valid stop the pipeline. */
  for (const char *file : { "configs/config_test_health_bad_key.txt",
          "configs/config_test_health_bad_key.yml",
          "configs/does_not_exist.txt" }) {
    Run run (file);

    play (run, mux (1, 320, 240, "") + "nvdsevihealth name=health "
        "config-file=" + file + " ! " + kSink + source (0, "num-buffers=5",
            320, 240, 30));
    CHECK (!run.eos && !run.error.empty () && run.error != "timeout");
  }
}

/* The camera was turned on purpose, and the application says so. */
static void
test_reset_baseline ()
{
  Run run ("reset-baseline");

  play (run, mux (1, Camera::W, Camera::H, "") + "nvdsevihealth name=health "
      SHORT_TIMES " ! " + kSink + source (0, "num-buffers=" +
          std::to_string (Camera::FRAMES), Camera::W, Camera::H, Camera::FPS),
      [] (Run & r) {
        script (r, 0, Act::TURNED);
        GstElement *health = gst_bin_get_by_name (GST_BIN (r.pipeline),
            "health");
        /* The pipeline keeps it alive. */
        gst_object_unref (health);
        hook (r, "health", "sink", [health] (guint n, GstPadProbeInfo *) {
              if (n == 200)
                g_signal_emit_by_name (health, "reset-baseline", 0u);
              return true;
            });
      });
  check_complete (run, 1, Camera::FRAMES);
  check_problem (run, 0, "covered", NVDS_EVI_HEALTH_COVERED, 11000, 22000);
}

/* Settings that change while playing, on a black picture. */
static void
test_runtime ()
{
  const std::string desc = mux (1, 320, 240, "") + "nvdsevihealth name=health "
      "black-ms=2000 clear-ms=1000 frozen-ms=0 ! " + kSink +
      source (0, "pattern=black num-buffers=600", 320, 240, 20);

  {
    Run run ("reload");
    play (run, desc, [] (Run & r) {
          GstElement *health = gst_bin_get_by_name (GST_BIN (r.pipeline),
              "health");
          gst_object_unref (health);
          auto send = [health] (const char *name, const char *file) {
            GstPad *pad = gst_element_get_static_pad (health, "sink");
            gst_pad_send_event (pad, gst_event_new_custom (
                    GST_EVENT_CUSTOM_DOWNSTREAM, gst_structure_new (name,
                        "config-file", G_TYPE_STRING, file, NULL)));
            gst_object_unref (pad);
          };
          hook (r, "health", "sink", [health, send] (guint n,
                  GstPadProbeInfo *) {
                /* A file that turns the detector off, one that is not valid,
                 * none, and one meant for the gate. */
                if (n == 200)
                  g_object_set (health, "config-file",
                      "configs/config_test_health_reload.txt", NULL);
                else if (n == 300)
                  g_object_set (health, "config-file",
                      "configs/config_test_health_bad_key.txt", NULL);
                else if (n == 400)
                  send ("nvdsevi-health-reload-config", "");
                else if (n == 450)
                  send ("nvdsevi-reload-config",
                      "configs/config_test_sources.txt");
                else if (n == 500)
                  g_object_set (health, "black-ms", 2000, NULL);
                return true;
              });
        });
    check_complete (run, 1, 600);
    CHECK (run.reload_ok == 2 && run.reload_failed == 1 && run.warnings >= 1);
    /* A fourth one tells that the last problem ended with the source. */
    CHECK (run.events.size () >= 3);
    if (run.events.size () >= 3) {
      const std::vector<Event> & e = run.events;
      CHECK (e[0].active && between (e[0].t_ms, 2000, 2100));
      CHECK (!e[1].active && between (e[1].t_ms, 10000, 10500) &&
          e[1].duration_ms == e[1].t_ms - e[0].t_ms);
      CHECK (e[2].active && between (e[2].t_ms, 27000, 27600));
    }
  }
  {
    Run run ("enable");
    play (run, desc, [] (Run & r) {
          GstElement *health = gst_bin_get_by_name (GST_BIN (r.pipeline),
              "health");
          gst_object_unref (health);
          hook (r, "health", "sink", [health] (guint n, GstPadProbeInfo *) {
                if (n == 200 || n == 300)
                  g_object_set (health, "enable", n == 300, NULL);
                return true;
              });
        });
    CHECK (run.eos && run.pads[0].frames == 600);
    /* No metadata while it is disabled. */
    CHECK (run.pads[0].missing == 100 && run.pads[0].bad == 0);
    CHECK (run.events.size () >= 3);
    if (run.events.size () >= 3) {
      const std::vector<Event> & e = run.events;
      CHECK (e[0].active && between (e[0].t_ms, 2000, 2100));
      CHECK (!e[1].active && between (e[1].t_ms, 9900, 10000));
      CHECK (e[2].active && between (e[2].t_ms, 17000, 17100));
    }
  }
  {
    Run run ("health-events=0");
    std::string quiet = desc;
    quiet.replace (quiet.find ("frozen-ms=0"), 11,
        "frozen-ms=0 health-events=0");
    play (run, quiet);
    check_complete (run, 1, 600);
    CHECK (run.events.empty ());
    CHECK (run.pads[0].problems_seen == NVDS_EVI_HEALTH_BLACK);
  }
}

/* Drops the frames of @a source numbered from @a from to @a to - 1. */
static void
silence (Run & run, const char *source, guint from, guint to)
{
  hook (run, source, "src", [from, to] (guint n, GstPadProbeInfo *) {
        return n < from || n >= to;
      });
}

/* Sources in real time that stop delivering. Pattern smpte changes all the
 * time, so only the signal can be reported. */
static void
test_signal ()
{
  const std::string health = "nvdsevihealth name=health "
      "signal-timeout-ms=2000 clear-ms=1000 ! " + kSink;
  const std::string live = "is-live=1 pattern=smpte num-buffers=";
  const std::string live_mux = "live-source=1";

  {
    Run run ("one of two sources stops from second 3 to second 10");
    play (run, mux (2, 640, 480, live_mux) + health +
        source (0, live + "300", 640, 480, 20) +
        source (1, live + "300", 640, 480, 20), [] (Run & r) {
          silence (r, "src1", 60, 200);
          /* A failed attempt to connect to the camera again, at second 7,
           * does not mean that it is back. */
          GstElement *health = gst_bin_get_by_name (GST_BIN (r.pipeline),
              "health");
          gst_object_unref (health);
          hook (r, "health", "sink", [health] (guint n, GstPadProbeInfo *) {
                if (n == 140) {
                  GstPad *pad = gst_element_get_static_pad (health, "sink");
                  gst_pad_send_event (pad, gst_nvevent_new_stream_reset (1));
                  gst_object_unref (pad);
                }
                return true;
              });
        });
    CHECK (run.eos && run.count (0) == 0 && run.count (1) == 2);
    CHECK (run.pads[0].frames == 300 && run.pads[0].problems_seen == 0);
    CHECK (run.pads[1].frames == 160 &&
        run.pads[1].problems_seen == NVDS_EVI_HEALTH_NO_SIGNAL);
    CHECK (run.pads[0].missing + run.pads[1].missing == 0);
    const Event *s = run.find (1, "no-signal", true);
    const Event *e = run.find (1, "no-signal", false);
    CHECK (s && e);
    if (s && e) {
      CHECK (between (s->t_ms, 4900, 5300) && between (s->value, 2000, 2300) &&
          s->threshold == 2000);
      CHECK (between (e->t_ms, 11000, 11200));
      CHECK (between (e->duration_ms, 5700, 6400));
      /* The frames that come back carry it for as long as clear-ms. */
      CHECK (between (run.pads[1].marked[6], 18, 23));
    }
  }
  {
    Run run ("the only source stops from second 3 to second 8");
    play (run, mux (1, 640, 480, live_mux) + health +
        source (0, live + "240", 640, 480, 20), [] (Run & r) {
          silence (r, "src0", 60, 160);
        });
    CHECK (run.eos && run.count (0) == 2 && run.pads[0].frames == 140);
    const Event *s = run.find (0, "no-signal", true);
    const Event *e = run.find (0, "no-signal", false);
    CHECK (s && e);
    if (s && e) {
      CHECK (between (s->value, 2000, 2700) && between (s->t_ms, 4900, 5700));
      CHECK (between (e->t_ms, 9000, 9200));
      CHECK (between (e->duration_ms, 3300, 4300));
    }
  }
  {
    /* In real time as above, but nothing is wrong. */
    Run run ("paused for four seconds");
    play (run, mux (1, 640, 480, live_mux) + health +
        source (0, live + "120", 640, 480, 20), nullptr, [] (Run & r) {
          g_usleep (2 * G_USEC_PER_SEC);
          gst_element_set_state (r.pipeline, GST_STATE_PAUSED);
          g_usleep (4 * G_USEC_PER_SEC);
          gst_element_set_state (r.pipeline, GST_STATE_PLAYING);
        });
    CHECK (run.eos && run.events.empty ());
    CHECK (run.pads[0].problems_seen == 0);
  }
  {
    Run run ("downstream blocks for four seconds");
    play (run, mux (1, 640, 480, live_mux) + health +
        source (0, live + "160", 640, 480, 20), [] (Run & r) {
          hook (r, "sink", "sink", [] (guint n, GstPadProbeInfo *) {
                if (n == 40)
                  g_usleep (4 * G_USEC_PER_SEC);
                return true;
              });
        });
    CHECK (run.eos && run.events.empty ());
    CHECK (run.pads[0].problems_seen == 0);
  }
  {
    /* A source that ends is not missed, and what it had ends with it. */
    Run run ("a source ends before the other");
    play (run, mux (2, 640, 480, "") + "nvdsevihealth name=health "
        "black-ms=2000 frozen-ms=0 source-stats=1 ! " +
        kSink + source (0, "pattern=black num-buffers=100", 640, 480, 20) +
        source (1, "pattern=smpte num-buffers=400", 640, 480, 20));
    CHECK (run.eos && run.pads[0].frames == 100 && run.pads[1].frames == 400);
    const Event *e = run.find (0, "black", false);
    CHECK (run.find (0, "black", true) && e && run.count (0) == 2 &&
        run.count (1) == 0);
    if (e)
      CHECK (between (e->t_ms, 4900, 5000));
    CHECK (run.source_stats.size () == 2);
  }
}

/* The decisions of the gate and the frames that reach the end are the same
 * with and without the element. */
static void
test_with_gate ()
{
  const std::string gate = "nvdsevigate name=gate ! ";
  const std::string health = "nvdsevihealth name=health ! ";
  const std::string sources =
      source (0, "pattern=smpte100 num-buffers=600", 1280, 720, 30) +
      source (1, "pattern=ball num-buffers=600", 1280, 720, 30);
  Run without ("gate alone"), before ("health before the gate"),
      after ("health after the gate, then nvstreamdemux");

  play (without, mux (2, 1280, 720, "") + gate + kSink + sources);
  play (before, mux (2, 1280, 720, "") + health + gate + kSink + sources);
  play (after, mux (2, 1280, 720, "") + gate + health + "nvstreamdemux "
      "name=d d.src_0 ! fakesink name=sink0 sync=0 async=0 "
      "d.src_1 ! fakesink name=sink1 sync=0 async=0 " + sources);

  check_complete (before, 2, 600);
  /* The metadata survives the demuxer. */
  check_complete (after, 2, 600);
  for (Run * run : { &without, &before, &after })
    std::sort (run->decisions.begin (), run->decisions.end ());
  CHECK (without.decisions.size () == 1200);
  CHECK (without.decisions == before.decisions);
  CHECK (without.decisions == after.decisions);
  for (const Run * run : { &before, &after }) {
    CHECK (run->pads[0].problems_seen == NVDS_EVI_HEALTH_FROZEN);
    CHECK (run->pads[1].problems_seen == NVDS_EVI_HEALTH_BLACK);
  }
}

int
main (int argc, char **argv)
{
  static const struct
  {
    const char *name;
    void (*run) ();
  } tests[] = {
    { "patterns", test_patterns }, { "cameras", test_cameras },
    { "config", test_config }, { "baseline", test_reset_baseline },
    { "runtime", test_runtime }, { "signal", test_signal },
    { "gate", test_with_gate }
  };

  std::setvbuf (stdout, NULL, _IOLBF, 0);
  gst_init (&argc, &argv);
  for (const auto & t : tests)
    if (argc < 2 || std::strstr (t.name, argv[1]))
      t.run ();
  std::printf ("test_evi_health_pipeline: %s\n", g_fail ? "FAILED" : "PASSED");
  return g_fail ? 1 : 0;
}
