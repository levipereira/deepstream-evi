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
 * @file test_evi_gating.cpp
 * @brief Tests of real gating with nvdsevigate, nvinfer and nvdseviungate.
 *
 * Checks, with a real detector:
 *   1. Batch integrity: every frame of every source reaches the end of the
 *      pipeline once and in order, on the surface it entered with, and a
 *      frame is inferred if and only if the gate marked it for inference.
 *   2. A motionless scene with detectable objects is never put to sleep.
 *   3. Without feedback from inference, no source is put to sleep.
 *   4. Excluded areas and exclusion-as-exit.
 *   5. With a tee before the gate, the other branch sees every batch whole,
 *      whether it holds the buffer, a shallow copy or only the memory.
 *   6. With static-object-interval, a motionless scene with detectable
 *      objects is inferred at the reduced rate, and the tracker still
 *      reports objects on every frame.
 *
 * Run scripts/prepare_test_media.sh first, inside a DeepStream container.
 */

#include <gst/gst.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <deque>
#include <future>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "gstnvdsmeta.h"
#include "nvbufsurface.h"
#include "nvds_evi_meta.h"
#include "gst-nvdsevimessage.h"

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf ("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)

#define MAX_SOURCES 4

struct Counters
{
  /* The two probes run in different streaming threads. */
  std::mutex lock;
  /* (source, frame_num) -> luma address seen before the gate. */
  std::map<std::pair<guint, gint>, gpointer> entered;
  guint frames[MAX_SOURCES] = { 0 };
  guint infer[MAX_SOURCES] = { 0 };
  guint skip[MAX_SOURCES] = { 0 };
  guint with_objects[MAX_SOURCES] = { 0 };
  guint reason[MAX_SOURCES][16] = { { 0 } };
  gint last_frame[MAX_SOURCES] = { -1, -1, -1, -1 };
  guint missing_meta = 0;
  guint out_of_order = 0;
  guint wrong_surface = 0;
  guint bad_layout = 0;
  guint infer_mismatch = 0;
  guint gated = 0;
  guint not_gated_skip = 0;
  /* Skipped frames handed to the tracker as inferred and empty. */
  guint marked_empty = 0;
  /* Consecutive skipped frames: the current run and the longest. */
  guint skip_run[MAX_SOURCES] = { 0 };
  guint longest_skip[MAX_SOURCES] = { 0 };
  /* Inferred frames by number of objects detected. */
  std::map<guint, guint> objects;
};

/* Output of a tracker placed after the point checked by exit_probe. */
struct Tracked
{
  guint frames = 0;
  guint skipped = 0;
  guint skipped_without_objects = 0;
};

static GstPadProbeReturn
tracked_probe (GstPad * pad, GstPadProbeInfo * info, gpointer user_data)
{
  Tracked *t = (Tracked *) user_data;
  NvDsBatchMeta *batch_meta =
      gst_buffer_get_nvds_batch_meta (GST_PAD_PROBE_INFO_BUFFER (info));

  if (!batch_meta)
    return GST_PAD_PROBE_OK;
  for (NvDsMetaList * l = batch_meta->frame_meta_list; l; l = l->next) {
    NvDsFrameMeta *f = (NvDsFrameMeta *) l->data;
    NvDsEviMeta *meta = nvds_evi_get_frame_meta (f);

    t->frames++;
    if (!meta || meta->infer)
      continue;
    t->skipped++;
    if (f->num_obj_meta == 0)
      t->skipped_without_objects++;
  }
  return GST_PAD_PROBE_OK;
}

static GstPadProbeReturn
entry_probe (GstPad * pad, GstPadProbeInfo * info, gpointer user_data)
{
  Counters *c = (Counters *) user_data;
  GstBuffer *buf = GST_PAD_PROBE_INFO_BUFFER (info);
  NvDsBatchMeta *batch_meta = gst_buffer_get_nvds_batch_meta (buf);
  GstMapInfo map;

  if (!batch_meta || !gst_buffer_map (buf, &map, GST_MAP_READ))
    return GST_PAD_PROBE_OK;
  NvBufSurface *surf = (NvBufSurface *) map.data;
  std::lock_guard<std::mutex> guard (c->lock);
  for (NvDsMetaList * l = batch_meta->frame_meta_list; l; l = l->next) {
    NvDsFrameMeta *f = (NvDsFrameMeta *) l->data;
    c->entered[std::make_pair (f->pad_index, f->frame_num)] =
        surf->surfaceList[f->batch_id].dataPtr;
  }
  gst_buffer_unmap (buf, &map);
  return GST_PAD_PROBE_OK;
}

static GstPadProbeReturn
exit_probe (GstPad * pad, GstPadProbeInfo * info, gpointer user_data)
{
  Counters *c = (Counters *) user_data;
  GstBuffer *buf = GST_PAD_PROBE_INFO_BUFFER (info);
  NvDsBatchMeta *batch_meta = gst_buffer_get_nvds_batch_meta (buf);
  GstMapInfo map;
  guint pos = 0;
  std::lock_guard<std::mutex> guard (c->lock);

  if (!batch_meta || !gst_buffer_map (buf, &map, GST_MAP_READ)) {
    c->bad_layout++;
    return GST_PAD_PROBE_OK;
  }
  NvBufSurface *surf = (NvBufSurface *) map.data;
  const guint n = g_list_length (batch_meta->frame_meta_list);
  if (n != batch_meta->num_frames_in_batch || n != surf->numFilled)
    c->bad_layout++;

  for (NvDsMetaList * l = batch_meta->frame_meta_list; l; l = l->next, pos++) {
    NvDsFrameMeta *f = (NvDsFrameMeta *) l->data;
    NvDsEviMeta *meta = nvds_evi_get_frame_meta (f);
    const guint s = f->pad_index < MAX_SOURCES ? f->pad_index : 0;

    c->frames[s]++;
    if (f->batch_id != pos || f->batch_id >= surf->numFilled)
      c->bad_layout++;
    if (f->frame_num != c->last_frame[s] + 1)
      c->out_of_order++;
    c->last_frame[s] = f->frame_num;

    auto it = c->entered.find (std::make_pair (f->pad_index, f->frame_num));
    if (it == c->entered.end () ||
        it->second != surf->surfaceList[f->batch_id].dataPtr)
      c->wrong_surface++;
    else
      c->entered.erase (it);

    if (!meta) {
      c->missing_meta++;
      continue;
    }
    if (f->bInferDone && !meta->infer && f->num_obj_meta == 0)
      c->marked_empty++;
    else if ((gboolean) f->bInferDone != meta->infer)
      c->infer_mismatch++;
    if (!f->bInferDone && f->num_obj_meta != 0)
      c->infer_mismatch++;
    if (meta->gated)
      c->gated++;
    if (!meta->infer && !meta->gated)
      c->not_gated_skip++;
    if (meta->infer) {
      c->infer[s]++;
      c->skip_run[s] = 0;
      c->objects[f->num_obj_meta]++;
    } else {
      c->skip[s]++;
      c->longest_skip[s] = std::max (c->longest_skip[s], ++c->skip_run[s]);
    }
    if (f->num_obj_meta)
      c->with_objects[s]++;
    if ((guint) meta->reason < 16)
      c->reason[s][meta->reason]++;
  }
  gst_buffer_unmap (buf, &map);
  return GST_PAD_PROBE_OK;
}

/* Probe on a branch that shares the buffers with the gated branch: the
 * batch it sees must be whole. It keeps each buffer for a while, so that the
 * gate receives buffers that are still in use here. */
struct Other
{
  guint batches = 0;
  guint bad_layout = 0;
};

static GstPadProbeReturn
other_probe (GstPad * pad, GstPadProbeInfo * info, gpointer user_data)
{
  Other *o = (Other *) user_data;
  GstBuffer *buf = GST_PAD_PROBE_INFO_BUFFER (info);
  NvDsBatchMeta *batch_meta = gst_buffer_get_nvds_batch_meta (buf);
  GstMapInfo map;
  guint pos = 0;

  o->batches++;
  if (!batch_meta || !gst_buffer_map (buf, &map, GST_MAP_READ)) {
    o->bad_layout++;
    return GST_PAD_PROBE_OK;
  }
  for (int pass = 0; pass < 2; pass++) {
    NvBufSurface *surf = (NvBufSurface *) map.data;
    const guint n = g_list_length (batch_meta->frame_meta_list);

    if (n != batch_meta->num_frames_in_batch || n != surf->numFilled)
      o->bad_layout++;
    pos = 0;
    for (NvDsMetaList * l = batch_meta->frame_meta_list; l; l = l->next, pos++)
      if (((NvDsFrameMeta *) l->data)->batch_id != pos)
        o->bad_layout++;
    /* Look again after the gated branch had time to work on the buffer. */
    if (!pass)
      g_usleep (4000);
  }
  gst_buffer_unmap (buf, &map);
  return GST_PAD_PROBE_OK;
}

/* A branch that lets go of each buffer but keeps its memory, where the surface
 * list is: in a shallow copy, as an element that calls
 * gst_buffer_make_writable() does, or in a new buffer of its own. The copy of
 * a buffer from a pool still holds that buffer; the new buffer does not, and
 * the gate is then the only one to hold the original. Each copy is looked at
 * when the gate is done with the buffer, before the ungate element can
 * restore it. */
struct Copies
{
  /* The memory in a new buffer, instead of a shallow copy. */
  bool only_memory = false;
  struct Copy
  {
    GstBuffer *buf;
    GstMemory *mem;
    guint num_filled;
    std::vector<gpointer> surfaces;
  };
  std::mutex lock;
  std::deque<Copy> held;
  guint batches = 0;
  guint checked = 0;
  /* Copies whose surface list was not as when they were made. */
  guint changed = 0;
  /* Buffers that reached the gate with the memory shared, but not the buffer:
   * the case under test. */
  guint memory_only = 0;
};

static bool
read_surfaces (GstBuffer * buf, guint * num_filled,
    std::vector<gpointer> * surfaces)
{
  GstMapInfo map;

  if (!gst_buffer_map (buf, &map, GST_MAP_READ))
    return false;
  const NvBufSurface *surf = (const NvBufSurface *) map.data;
  *num_filled = surf->numFilled;
  surfaces->clear ();
  for (guint i = 0; i < surf->batchSize; i++)
    surfaces->push_back (surf->surfaceList[i].dataPtr);
  gst_buffer_unmap (buf, &map);
  return true;
}

static GstPadProbeReturn
copier_probe (GstPad * pad, GstPadProbeInfo * info, gpointer user_data)
{
  Copies *c = (Copies *) user_data;
  Copies::Copy copy;

  if (c->only_memory) {
    copy.buf = gst_buffer_new ();
    gst_buffer_append_memory (copy.buf,
        gst_buffer_get_memory (GST_PAD_PROBE_INFO_BUFFER (info), 0));
  } else {
    copy.buf = gst_buffer_copy (GST_PAD_PROBE_INFO_BUFFER (info));
  }
  copy.mem = gst_buffer_peek_memory (copy.buf, 0);
  read_surfaces (copy.buf, &copy.num_filled, &copy.surfaces);
  std::lock_guard<std::mutex> guard (c->lock);
  c->held.push_back (copy);
  c->batches++;
  return GST_PAD_PROBE_DROP;
}

/* Before the gate: waits until the other branch has its copy, and, when that is
 * possible, until it and the tee let go of the buffer. */
static GstPadProbeReturn
settle_probe (GstPad * pad, GstPadProbeInfo * info, gpointer user_data)
{
  Copies *c = (Copies *) user_data;
  GstBuffer *buf = GST_PAD_PROBE_INFO_BUFFER (info);

  for (int i = 0; i < 500; i++) {
    {
      std::lock_guard<std::mutex> guard (c->lock);
      const GstMemory *mem = gst_buffer_peek_memory (buf, 0);
      if (std::any_of (c->held.begin (), c->held.end (),
              [mem] (const Copies::Copy & copy) { return copy.mem == mem; }) &&
          (!c->only_memory || gst_buffer_is_writable (buf)))
        break;
    }
    g_usleep (200);
  }
  if (gst_buffer_is_writable (buf) && !gst_buffer_is_all_memory_writable (buf))
    c->memory_only++;
  return GST_PAD_PROBE_OK;
}

/* After the gate, in its streaming thread. */
static GstPadProbeReturn
copies_probe (GstPad * pad, GstPadProbeInfo * info, gpointer user_data)
{
  Copies *c = (Copies *) user_data;
  const GstMemory *mem =
      gst_buffer_peek_memory (GST_PAD_PROBE_INFO_BUFFER (info), 0);
  std::lock_guard<std::mutex> guard (c->lock);

  for (auto it = c->held.begin (); it != c->held.end (); ++it) {
    std::vector<gpointer> surfaces;
    guint num_filled = 0;

    if (it->mem != mem)
      continue;
    c->checked++;
    if (!read_surfaces (it->buf, &num_filled, &surfaces) ||
        num_filled != it->num_filled || surfaces != it->surfaces)
      c->changed++;
    gst_buffer_unref (it->buf);
    c->held.erase (it);
    break;
  }
  return GST_PAD_PROBE_OK;
}

/* An application may read properties of the gate from a synchronous bus
 * handler, which runs inside the call that posts the message. */
struct SyncReader
{
  GstElement *gate = NULL;
  std::mutex lock;
  std::vector<std::future<void>> reads;
  guint messages = 0;
  /* Messages posted while the gate held its lock. */
  guint blocked = 0;
};

static GstBusSyncReply
sync_handler (GstBus * bus, GstMessage * msg, gpointer user_data)
{
  SyncReader *r = (SyncReader *) user_data;

  if (GST_MESSAGE_SRC (msg) != GST_OBJECT (r->gate) ||
      !(GST_MESSAGE_TYPE (msg) & (GST_MESSAGE_WARNING | GST_MESSAGE_ELEMENT)))
    return GST_BUS_PASS;
  /* Read in another thread, so that a message posted under the lock is
   * counted instead of blocking the pipeline for good. */
  GstElement *gate = r->gate;
  std::future<void> read = std::async (std::launch::async, [gate] {
    GstStructure *stats = NULL;
    g_object_get (gate, "stats", &stats, NULL);
    gst_structure_free (stats);
  });
  const bool ok = read.wait_for (std::chrono::seconds (2)) ==
      std::future_status::ready;
  std::lock_guard<std::mutex> guard (r->lock);
  r->messages++;
  if (!ok) {
    r->blocked++;
    r->reads.push_back (std::move (read));
  }
  return GST_BUS_PASS;
}

struct Result
{
  Counters c;
  SyncReader sync;
  Other other;
  Copies copies;
  Tracked tracked;
  guint64 gate_batches_shared = 0;
  /* From the nvdsevi-activity and nvdsevi-source-stats messages. */
  guint activity_starts[MAX_SOURCES] = { 0 };
  guint activity_ends[MAX_SOURCES] = { 0 };
  guint ends_with_objects = 0;
  guint64 periods_empty[MAX_SOURCES] = { 0 };
  guint64 infer_empty[MAX_SOURCES] = { 0 };
  gdouble latency_avg[MAX_SOURCES] = { 0 };
  gdouble latency_max[MAX_SOURCES] = { 0 };
  guint brightness[MAX_SOURCES] = { 0 };
  /* Over all sources, from the stats property. */
  gdouble gate_latency_avg = -1;
  gdouble gate_latency_max = -1;
  guint64 gate_frames_gated = 0;
  guint64 gate_batches_compacted = 0;
  gboolean gate_linked = FALSE;
  guint64 ungate_restored = 0;
  guint64 ungate_violations = 0;
  gboolean eos = FALSE;
};

static void
run (const std::string & desc, bool has_ungate, Result * r)
{
  GError *error = NULL;
  GstElement *pipeline = gst_parse_launch (desc.c_str (), &error);

  if (!pipeline || error) {
    std::printf ("FAIL: %s\n", error ? error->message : "no pipeline");
    g_fail++;
    return;
  }
  GstElement *gate = gst_bin_get_by_name (GST_BIN (pipeline), "gate");
  GstElement *sink = gst_bin_get_by_name (GST_BIN (pipeline), "sink");
  GstPad *pad = gst_element_get_static_pad (gate, "sink");
  GstElement *copier = gst_bin_get_by_name (GST_BIN (pipeline), "copier");
  if (copier)
    gst_pad_add_probe (pad, GST_PAD_PROBE_TYPE_BUFFER, settle_probe,
        &r->copies, NULL);
  gst_pad_add_probe (pad, GST_PAD_PROBE_TYPE_BUFFER, entry_probe, &r->c, NULL);
  gst_object_unref (pad);
  pad = gst_element_get_static_pad (sink, "sink");
  gst_pad_add_probe (pad, GST_PAD_PROBE_TYPE_BUFFER, exit_probe, &r->c, NULL);
  gst_object_unref (pad);
  GstElement *other = gst_bin_get_by_name (GST_BIN (pipeline), "other");
  if (other) {
    pad = gst_element_get_static_pad (other, "sink");
    gst_pad_add_probe (pad, GST_PAD_PROBE_TYPE_BUFFER, other_probe, &r->other,
        NULL);
    gst_object_unref (pad);
    gst_object_unref (other);
  }
  if (copier) {
    pad = gst_element_get_static_pad (copier, "sink");
    gst_pad_add_probe (pad, GST_PAD_PROBE_TYPE_BUFFER, copier_probe,
        &r->copies, NULL);
    gst_object_unref (pad);
    gst_object_unref (copier);
    pad = gst_element_get_static_pad (gate, "src");
    gst_pad_add_probe (pad, GST_PAD_PROBE_TYPE_BUFFER, copies_probe,
        &r->copies, NULL);
    gst_object_unref (pad);
  }
  GstElement *tracked = gst_bin_get_by_name (GST_BIN (pipeline), "tracked");
  if (tracked) {
    pad = gst_element_get_static_pad (tracked, "sink");
    gst_pad_add_probe (pad, GST_PAD_PROBE_TYPE_BUFFER, tracked_probe,
        &r->tracked, NULL);
    gst_object_unref (pad);
    gst_object_unref (tracked);
  }

  GstBus *bus = gst_element_get_bus (pipeline);
  r->sync.gate = gate;
  gst_bus_set_sync_handler (bus, sync_handler, &r->sync, NULL);
  gst_element_set_state (pipeline, GST_STATE_PLAYING);
  /* The first run builds the TensorRT engine, which takes minutes. */
  GstMessage *msg;
  while ((msg = gst_bus_timed_pop_filtered (bus, 900 * GST_SECOND,
              (GstMessageType) (GST_MESSAGE_EOS | GST_MESSAGE_ERROR |
                  GST_MESSAGE_ELEMENT))) != NULL &&
      GST_MESSAGE_TYPE (msg) == GST_MESSAGE_ELEMENT) {
    const GstStructure *st = gst_message_get_structure (msg);
    guint source = MAX_SOURCES;
    gboolean active = FALSE, with_objects = FALSE;

    if (gst_nvdsevi_message_parse_activity (msg, &source, &active) &&
        source < MAX_SOURCES) {
      (active ? r->activity_starts : r->activity_ends)[source]++;
      if (!active && gst_structure_get_boolean (st, "with-objects",
              &with_objects) && with_objects)
        r->ends_with_objects++;
    } else if (st && gst_structure_has_name (st, "nvdsevi-source-stats") &&
        gst_structure_get_uint (st, "pad-index", &source) &&
        source < MAX_SOURCES) {
      gst_structure_get_uint64 (st, "active-periods-empty",
          &r->periods_empty[source]);
      gst_structure_get_uint64 (st, "frames-infer-empty",
          &r->infer_empty[source]);
      gst_structure_get_double (st, "infer-latency-ms-avg",
          &r->latency_avg[source]);
      gst_structure_get_double (st, "infer-latency-ms-max",
          &r->latency_max[source]);
      gst_structure_get_uint (st, "brightness", &r->brightness[source]);
    }
    gst_message_unref (msg);
  }
  r->eos = msg && GST_MESSAGE_TYPE (msg) == GST_MESSAGE_EOS;
  if (msg && GST_MESSAGE_TYPE (msg) == GST_MESSAGE_ERROR) {
    GError *e = NULL;
    gchar *dbg = NULL;
    gst_message_parse_error (msg, &e, &dbg);
    std::printf ("pipeline error: %s (%s)\n", e->message, dbg);
    g_error_free (e);
    g_free (dbg);
  }
  if (!msg)
    std::printf ("no end of stream within 900 s; pipeline: %s\n",
        desc.c_str ());
  if (msg)
    gst_message_unref (msg);

  GstStructure *stats = NULL;
  g_object_get (gate, "stats", &stats, NULL);
  gst_structure_get_uint64 (stats, "frames-gated", &r->gate_frames_gated);
  gst_structure_get_uint64 (stats, "batches-compacted",
      &r->gate_batches_compacted);
  gst_structure_get_uint64 (stats, "batches-shared", &r->gate_batches_shared);
  gst_structure_get_boolean (stats, "linked", &r->gate_linked);
  gst_structure_get_double (stats, "infer-latency-ms-avg",
      &r->gate_latency_avg);
  gst_structure_get_double (stats, "infer-latency-ms-max",
      &r->gate_latency_max);
  gst_structure_free (stats);
  if (has_ungate) {
    GstElement *ungate = gst_bin_get_by_name (GST_BIN (pipeline), "ungate");
    g_object_get (ungate, "stats", &stats, NULL);
    gst_structure_get_uint64 (stats, "frames-restored", &r->ungate_restored);
    gst_structure_get_uint64 (stats, "violations", &r->ungate_violations);
    gst_structure_free (stats);
    gst_object_unref (ungate);
  }

  {
    std::lock_guard<std::mutex> guard (r->copies.lock);
    for (Copies::Copy & copy : r->copies.held)
      gst_buffer_unref (copy.buf);
    r->copies.held.clear ();
  }
  gst_element_set_state (pipeline, GST_STATE_NULL);
  gst_bus_set_sync_handler (bus, NULL, NULL, NULL);
  r->sync.reads.clear ();
  CHECK (r->sync.blocked == 0);
  gst_object_unref (gate);
  gst_object_unref (sink);
  gst_object_unref (bus);
  gst_object_unref (pipeline);
}

static void
print (const char *name, const Result & r, guint sources)
{
  std::printf ("%s:\n", name);
  for (guint s = 0; s < sources; s++)
    std::printf ("  source %u: frames=%u infer=%u skip=%u with-objects=%u "
        "[motion=%u hold=%u heartbeat=%u object=%u static-object=%u "
        "failsafe=%u]\n", s,
        r.c.frames[s], r.c.infer[s], r.c.skip[s], r.c.with_objects[s],
        r.c.reason[s][NVDS_EVI_REASON_MOTION],
        r.c.reason[s][NVDS_EVI_REASON_HOLD],
        r.c.reason[s][NVDS_EVI_REASON_HEARTBEAT],
        r.c.reason[s][NVDS_EVI_REASON_OBJECT],
        r.c.reason[s][NVDS_EVI_REASON_STATIC_OBJECT],
        r.c.reason[s][NVDS_EVI_REASON_FAILSAFE]);
  std::printf ("  gate: linked=%d frames-gated=%" G_GUINT64_FORMAT
      " batches-compacted=%" G_GUINT64_FORMAT " | ungate: restored=%"
      G_GUINT64_FORMAT " violations=%" G_GUINT64_FORMAT
      " | infer-latency-ms: avg=%.2f max=%.2f\n", r.gate_linked,
      r.gate_frames_gated, r.gate_batches_compacted, r.ungate_restored,
      r.ungate_violations, r.gate_latency_avg, r.gate_latency_max);
  std::printf ("  integrity: missing-meta=%u out-of-order=%u wrong-surface=%u "
      "bad-layout=%u infer-mismatch=%u unmatched-entries=%zu\n",
      r.c.missing_meta, r.c.out_of_order, r.c.wrong_surface, r.c.bad_layout,
      r.c.infer_mismatch, r.c.entered.size ());
  for (const auto & e : r.c.entered)
    std::printf ("  entered but did not leave: source %u frame %d\n",
        e.first.first, e.first.second);
}

static void
check_integrity (const Result & r)
{
  CHECK (r.eos);
  CHECK (r.c.missing_meta == 0 && r.c.out_of_order == 0);
  CHECK (r.c.wrong_surface == 0 && r.c.bad_layout == 0);
  CHECK (r.c.infer_mismatch == 0);
  CHECK (r.c.entered.empty ());
  CHECK (r.ungate_violations == 0);
}

int
main (int argc, char **argv)
{
  gst_init (&argc, &argv);

  const std::string media = argc > 1 ? argv[1] : "media";
  const std::string samples =
      "/opt/nvidia/deepstream/deepstream/samples/streams/";
  const std::string infer =
      "nvinfer name=pgie config-file-path=" + media +
      "/config_infer_primary.txt ";
  const std::string nv12 = "video/x-raw(memory:NVMM),format=NV12";

  /* Sources. */
  const std::string still_pattern =
      "videotestsrc pattern=smpte100 num-buffers=900 ! "
      "video/x-raw,width=1280,height=720,framerate=30/1 ! nvvideoconvert ! " +
      nv12 + " ! ";
  const std::string traffic =
      "filesrc location=" + samples + "sample_1080p_h264.mp4 ! qtdemux ! "
      "h264parse ! nvv4l2decoder ! identity eos-after=901 ! ";
  const std::string parked =
      "filesrc location=" + media + "/traffic_still.jpg ! jpegdec ! "
      "imagefreeze num-buffers=900 ! video/x-raw,framerate=30/1 ! "
      "nvvideoconvert ! " + nv12 + " ! nvv4l2h264enc bitrate=4000000 "
      "iframeinterval=30 ! h264parse ! nvv4l2decoder ! ";
  const std::string mux =
      "nvstreammux name=m batch-size=4 width=1280 height=720 "
      "batched-push-timeout=40000 ! ";
  /* A batch larger than the number of file sources makes the stream muxer
   * hold several decoder buffers of one source and stall the decoder. */
  const std::string mux1 =
      "nvstreammux name=m batch-size=1 width=1280 height=720 ! ";

  /* 1. Batch integrity with an idle and a busy source in the same batch,
   *    two idle sources around them so that batches lose 0 to 3 frames. */
  {
    Result r;
    run (mux + "nvdsevigate name=gate mode=1 source-stats=1 "
        "activity-events=1 ! " + infer +
        "! nvdseviungate name=ungate ! fakesink name=sink sync=0 async=0 " +
        still_pattern + "m.sink_0 " + traffic + "m.sink_1 " +
        still_pattern + "m.sink_2 " + still_pattern + "m.sink_3 ", true, &r);
    print ("1. idle and busy sources, gated", r, 4);
    check_integrity (r);
    CHECK (r.gate_linked);
    for (guint s = 0; s < 4; s++)
      CHECK (r.c.frames[s] == 900);
    /* Idle sources: gated for most of the run, inferred frames are few. */
    for (guint s : { 0u, 2u, 3u }) {
      CHECK (r.c.skip[s] > 600);
      CHECK (r.c.with_objects[s] == 0);
    }
    /* Busy source: never gated, detections on almost every frame. */
    CHECK (r.c.skip[1] == 0 && r.c.with_objects[1] > 800);
    /* Every skipped frame was really hidden from the detector. */
    CHECK (r.c.not_gated_skip == 0);
    CHECK (r.gate_frames_gated == r.c.skip[0] + r.c.skip[2] + r.c.skip[3]);
    CHECK (r.ungate_restored == r.gate_frames_gated);
    /* Without a tee no buffer is taken for a shared one. */
    std::printf ("  batches-shared=%" G_GUINT64_FORMAT "\n",
        r.gate_batches_shared);
    CHECK (r.gate_batches_compacted > 600 && r.gate_batches_shared == 0);
    CHECK (r.c.marked_empty == 0);
    /* Activity: every source starts active; the idle ones stop once, with
     * no object seen, and that period counts as empty with its inferred
     * frames. The busy one, with objects, stops at the end of the stream. */
    for (guint s : { 0u, 2u, 3u }) {
      CHECK (r.activity_starts[s] == 1 && r.activity_ends[s] == 1);
      CHECK (r.periods_empty[s] == 1 && r.infer_empty[s] > 100);
    }
    CHECK (r.activity_starts[1] == 1 && r.activity_ends[1] == 1);
    CHECK (r.periods_empty[1] == 0 && r.ends_with_objects == 1);
    /* Every source had inferred frames; the maximum over all sources is that
     * of one of them. */
    gdouble longest = 0;
    for (guint s = 0; s < 4; s++) {
      std::printf ("  source %u: infer-latency-ms avg=%.2f max=%.2f "
          "brightness=%u\n", s, r.latency_avg[s], r.latency_max[s],
          r.brightness[s]);
      CHECK (r.latency_avg[s] > 0 && r.latency_max[s] >= r.latency_avg[s]);
      CHECK (r.brightness[s] > 16 && r.brightness[s] <= 255);
      longest = std::max (longest, r.latency_max[s]);
    }
    CHECK (r.gate_latency_avg > 0 && r.gate_latency_max >= longest);
  }

  /* 2. Parked vehicles: a motionless picture with detectable objects. */
  {
    Result gated, measured;
    run (mux1 + "nvdsevigate name=gate mode=1 ! " + infer +
        "! nvdseviungate name=ungate ! fakesink name=sink sync=0 async=0 " +
        parked + "m.sink_0 ", true, &gated);
    print ("2a. parked vehicles, with nvdseviungate", gated, 1);
    check_integrity (gated);
    CHECK (gated.c.frames[0] == 900);
    /* Objects keep the source inferred on every frame. */
    CHECK (gated.c.skip[0] == 0 && gated.gate_frames_gated == 0);
    CHECK (gated.c.with_objects[0] > 850);
    CHECK (gated.c.reason[0][NVDS_EVI_REASON_OBJECT] > 600);

    /* The same scene without feedback is judged by change alone. */
    run (mux1 + "nvdsevigate name=gate mode=1 ! " + infer +
        "! fakesink name=sink sync=0 async=0 " + parked + "m.sink_0 ", false,
        &measured);
    print ("2b. parked vehicles, without nvdseviungate", measured, 1);
    CHECK (measured.eos && !measured.gate_linked);
    CHECK (measured.c.frames[0] == 900 && measured.c.skip[0] > 600);
    /* Without the ungate element nothing is hidden: all frames inferred. */
    CHECK (measured.gate_frames_gated == 0);
    CHECK (measured.gate_latency_avg == 0 && measured.gate_latency_max == 0);
    CHECK (measured.c.with_objects[0] > 850);
  }

  /* 3. Inference results never arrive (detector skips every batch). */
  {
    Result r;
    run (mux1 + "nvdsevigate name=gate mode=1 ! " + infer +
        "interval=100000 ! nvdseviungate name=ungate ! "
        "fakesink name=sink sync=0 async=0 " + still_pattern + "m.sink_0 ",
        true, &r);
    print ("3. no feedback from inference", r, 1);
    CHECK (r.eos && r.gate_linked);
    CHECK (r.c.frames[0] == 900 && r.c.out_of_order == 0);
    /* The first batch is inferred; after that nothing comes back. */
    CHECK (r.c.skip[0] == 0 && r.gate_frames_gated == 0);
    CHECK (r.c.reason[0][NVDS_EVI_REASON_FAILSAFE] > 400);
  }

  /* 4. Excluded areas and presence, on the motionless picture with
   *    vehicles. */
  {
    const std::string tail = "! " + infer + "! nvdseviungate name=ungate ! "
        "fakesink name=sink sync=0 async=0 " + parked + "m.sink_0 ";
    Result by_default, inside, outside, global;

    /* Default: a vehicle anywhere in the frame keeps the source active,
     * even inside an excluded area. */
    run (mux1 + "nvdsevigate name=gate "
        "config-file=configs/config_test_exit_default.txt " + tail, true,
        &by_default);
    print ("4a. vehicles in an excluded area, default", by_default, 1);
    check_integrity (by_default);
    CHECK (by_default.c.skip[0] == 0);
    CHECK (by_default.c.reason[0][NVDS_EVI_REASON_OBJECT] > 600);
    CHECK (by_default.c.marked_empty == 0);

    /* exclusion-as-exit: vehicles inside the excluded area are gone. */
    run (mux1 + "nvdsevigate name=gate "
        "config-file=configs/config_test_exit_inside.txt " + tail, true,
        &inside);
    print ("4b. vehicles in an excluded area, exclusion-as-exit", inside, 1);
    check_integrity (inside);
    CHECK (inside.c.skip[0] > 600);
    CHECK (inside.c.reason[0][NVDS_EVI_REASON_OBJECT] == 0);
    CHECK (inside.gate_frames_gated == inside.c.skip[0]);
    /* Every skipped frame reaches the tracker as inferred and empty. */
    CHECK (inside.c.marked_empty == inside.c.skip[0]);

    /* exclusion-as-exit with the vehicles outside the excluded area. */
    run (mux1 + "nvdsevigate name=gate "
        "config-file=configs/config_test_exit_outside.txt " + tail, true,
        &outside);
    print ("4c. vehicles outside the excluded area, exclusion-as-exit",
        outside, 1);
    check_integrity (outside);
    CHECK (outside.c.skip[0] == 0);
    CHECK (outside.c.reason[0][NVDS_EVI_REASON_OBJECT] > 600);

    /* The element property sets the default for every source. */
    run (mux1 + "nvdsevigate name=gate exclusion-as-exit=1 "
        "config-file=configs/config_test_exit_default.txt " + tail, true,
        &global);
    print ("4d. vehicles in an excluded area, exclusion-as-exit as property",
        global, 1);
    check_integrity (global);
    CHECK (global.c.skip[0] > 600);
  }

  /* 5. A tee before the gate: the other branch holds the same buffers, so
   *    the gate must not move their frames. */
  {
    Result r;
    run (mux + "tee name=t t. ! queue ! nvdsevigate name=gate mode=1 ! " +
        infer + "! nvdseviungate name=ungate ! "
        "fakesink name=sink sync=0 async=0 "
        "t. ! queue ! fakesink name=other sync=0 async=0 " +
        still_pattern + "m.sink_0 " + traffic + "m.sink_1 " +
        still_pattern + "m.sink_2 " + still_pattern + "m.sink_3 ", true, &r);
    print ("5a. tee before the gate", r, 4);
    std::printf ("  other branch: batches=%u bad-layout=%u | gate: "
        "batches-shared=%" G_GUINT64_FORMAT "\n", r.other.batches,
        r.other.bad_layout, r.gate_batches_shared);
    CHECK (r.eos && r.gate_linked);
    for (guint s = 0; s < 4; s++)
      CHECK (r.c.frames[s] == 900);
    CHECK (r.c.missing_meta == 0 && r.c.out_of_order == 0);
    CHECK (r.c.wrong_surface == 0 && r.c.bad_layout == 0);
    CHECK (r.ungate_violations == 0);
    /* The other branch saw every batch whole. */
    CHECK (r.other.batches > 800 && r.other.bad_layout == 0);
    /* Buffers in use by the other branch were left alone. */
    CHECK (r.gate_batches_shared > 0);
    /* The warning about it was posted. */
    CHECK (r.sync.messages > 0);
  }
  /* The other branch keeps a shallow copy of each buffer, or only its memory.
   * The gate must leave every batch alone: none is compacted, and no copy
   * changes. */
  for (bool only_memory : { false, true }) {
    Result r;
    r.copies.only_memory = only_memory;
    run (mux + "tee name=t t. ! fakesink name=copier sync=0 async=0 "
        "t. ! queue ! nvdsevigate name=gate mode=1 ! " + infer +
        "! nvdseviungate name=ungate ! "
        "fakesink name=sink sync=0 async=0 " +
        still_pattern + "m.sink_0 " + traffic + "m.sink_1 " +
        still_pattern + "m.sink_2 " + still_pattern + "m.sink_3 ", true, &r);
    print (only_memory ?
        "5c. tee before the gate, the other branch keeps only the memory" :
        "5b. tee before the gate, the other branch keeps a shallow copy", r,
        4);
    std::printf ("  other branch: copies=%u checked=%u changed=%u | gate: "
        "memory-only-shared=%u batches-shared=%" G_GUINT64_FORMAT "\n",
        r.copies.batches, r.copies.checked, r.copies.changed,
        r.copies.memory_only, r.gate_batches_shared);
    CHECK (r.eos && r.gate_linked);
    for (guint s = 0; s < 4; s++)
      CHECK (r.c.frames[s] == 900);
    CHECK (r.c.missing_meta == 0 && r.c.out_of_order == 0);
    CHECK (r.c.wrong_surface == 0 && r.c.bad_layout == 0);
    CHECK (r.ungate_violations == 0);
    CHECK (r.copies.batches > 800 && r.copies.checked == r.copies.batches);
    /* 5c is the case the check of the memory is for: the gate had the only
     * reference to the buffer. In 5b the copy held the buffer as well. */
    CHECK (r.copies.memory_only == (only_memory ? r.copies.batches : 0));
    /* In 5c these fail if only the buffer is checked. */
    CHECK (r.copies.changed == 0);
    CHECK (r.gate_batches_compacted == 0 && r.gate_frames_gated == 0);
    CHECK (r.gate_batches_shared == r.copies.batches);
  }

  /* 6. static-object-interval, on the motionless picture with vehicles. */
  {
    const std::string to_tracker = "! " + infer + "! nvdseviungate "
        "name=ungate ! identity name=sink ! nvtracker tracker-width=960 "
        "tracker-height=544 ll-lib-file=/opt/nvidia/deepstream/deepstream/"
        "lib/libnvds_nvmultiobjecttracker.so ll-config-file=/opt/nvidia/"
        "deepstream/deepstream/samples/configs/deepstream-app/"
        "config_tracker_IOU.yml ! fakesink name=tracked sync=0 async=0 " +
        parked + "m.sink_0 ";
    Result plain, as_exit, blind;

    /* 2 s of warm-up and 3 s of delay are inferred whole. The other 750
     * frames are inferred one in five: 600 skipped at most. A key frame of
     * the encoded picture can disturb the detector or the background, and
     * return the source to every frame for a while. */
    auto check_reduced = [] (const Result & r) {
      const guint skipped = r.c.skip[0];

      std::printf ("  skipped=%u longest=%u | tracker: frames=%u skipped=%u "
          "skipped-without-objects=%u | objects on inferred frames:",
          skipped, r.c.longest_skip[0], r.tracked.frames, r.tracked.skipped,
          r.tracked.skipped_without_objects);
      for (const auto & n : r.c.objects)
        std::printf (" %u:%u", n.first, n.second);
      std::printf ("\n");
      CHECK (r.gate_linked && r.c.frames[0] == 900);
      CHECK (skipped > 350 && skipped <= 600);
      CHECK (r.c.longest_skip[0] == 4);
      /* The source never went idle: that is the only reason to skip. */
      CHECK (r.c.reason[0][NVDS_EVI_REASON_STATIC_OBJECT] == skipped);
      CHECK (r.gate_frames_gated == skipped);
      /* No skipped frame is handed over as empty, and the tracker reports
       * objects on all of them. */
      CHECK (r.c.marked_empty == 0);
      CHECK (r.tracked.frames == 900 && r.tracked.skipped == skipped);
      CHECK (r.tracked.skipped_without_objects == 0);
    };

    run (mux1 + "nvdsevigate name=gate static-object-interval=4 " +
        to_tracker, true, &plain);
    print ("6a. parked vehicles, static-object-interval", plain, 1);
    check_integrity (plain);
    check_reduced (plain);

    /* The same for a source with exclusion-as-exit, whose idle frames are
     * marked as empty for the tracker: these are not idle. */
    run (mux1 + "nvdsevigate name=gate "
        "config-file=configs/config_test_static_exit.txt " + to_tracker, true,
        &as_exit);
    print ("6b. the same, with exclusion-as-exit", as_exit, 1);
    check_integrity (as_exit);
    check_reduced (as_exit);

    /* Vehicles inside an excluded area cannot be seen moving: every frame is
     * inferred. */
    run (mux1 + "nvdsevigate name=gate static-object-interval=4 "
        "config-file=configs/config_test_exit_default.txt " + to_tracker,
        true, &blind);
    print ("6c. the same, vehicles in an excluded area", blind, 1);
    check_integrity (blind);
    CHECK (blind.c.frames[0] == 900 && blind.c.skip[0] == 0);
    CHECK (blind.c.reason[0][NVDS_EVI_REASON_OBJECT] > 600);
  }

  std::printf ("test_evi_gating: %s\n", g_fail ? "FAILED" : "PASSED");
  return g_fail ? 1 : 0;
}
