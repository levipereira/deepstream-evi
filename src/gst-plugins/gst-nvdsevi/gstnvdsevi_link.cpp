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
 * @file gstnvdsevi_link.cpp
 * @brief Link query and batch compaction shared by nvdsevigate and
 *        nvdseviungate.
 */

#include <cstring>

#include "gstnvdsevi_link.h"

#define NVDS_EVI_BATCH_RECORD_META \
    (nvds_get_user_meta_type ((gchar *) "NVDSEVI.BATCH.RECORD"))

/* What is needed to undo the compaction of one batch. */
struct BatchRecord
{
  bool compacted = false;
  guint num_filled = 0;
  /* Original frame meta list, in order, and the batch_id of each frame. */
  std::vector<NvDsFrameMeta *> frames;
  std::vector<guint> batch_ids;
  std::vector<bool> infer;
  /* Original surfaceList[0 .. num_filled). */
  std::vector<NvBufSurfaceParams> surfaces;
};

gboolean
gst_nvdsevi_link_offer (GstPad * srcpad, GstNvDsEviLinkPtr * link)
{
  GstStructure *s = gst_structure_new (GST_NVDSEVI_LINK_QUERY,
      "link", G_TYPE_POINTER, link, "accepted", G_TYPE_BOOLEAN, FALSE, NULL);
  GstQuery *query = gst_query_new_custom (GST_QUERY_CUSTOM, s);
  gboolean accepted = FALSE;

  if (gst_pad_peer_query (srcpad, query))
    gst_structure_get_boolean (gst_query_get_structure (query), "accepted",
        &accepted);
  gst_query_unref (query);
  return accepted;
}

gboolean
gst_nvdsevi_link_accept (GstQuery * query, GstNvDsEviLinkPtr * link)
{
  const GstStructure *s;
  gpointer ptr = NULL;

  if (GST_QUERY_TYPE (query) != GST_QUERY_CUSTOM)
    return FALSE;
  s = gst_query_get_structure (query);
  if (!s || !gst_structure_has_name (s, GST_NVDSEVI_LINK_QUERY) ||
      !gst_structure_get (s, "link", G_TYPE_POINTER, &ptr, NULL) || !ptr)
    return FALSE;

  *link = *(GstNvDsEviLinkPtr *) ptr;
  gst_structure_set (gst_query_writable_structure (query), "accepted",
      G_TYPE_BOOLEAN, TRUE, NULL);
  return TRUE;
}

static gpointer
batch_record_copy (gpointer data, gpointer user_data)
{
  /* A copy of the metadata belongs to another buffer and cannot be used to
   * restore it. */
  return new BatchRecord ();
}

static void
batch_record_release (gpointer data, gpointer user_data)
{
  NvDsUserMeta *user_meta = (NvDsUserMeta *) data;

  delete (BatchRecord *) user_meta->user_meta_data;
  user_meta->user_meta_data = NULL;
}

static NvDsUserMeta *
find_record (NvDsBatchMeta * batch_meta)
{
  const NvDsMetaType type = NVDS_EVI_BATCH_RECORD_META;

  for (NvDsMetaList * l = batch_meta->batch_user_meta_list; l; l = l->next) {
    NvDsUserMeta *user_meta = (NvDsUserMeta *) l->data;
    if (user_meta && user_meta->base_meta.meta_type == type)
      return user_meta;
  }
  return NULL;
}

guint
gst_nvdsevi_batch_compact (NvBufSurface * surf, NvDsBatchMeta * batch_meta,
    const std::vector<bool> & infer)
{
  const guint n = batch_meta->num_frames_in_batch;
  guint pos = 0, active = 0;

  /* Only batches with the layout the inference elements assume. */
  if (n == 0 || n != surf->numFilled || infer.size () != n ||
      g_list_length (batch_meta->frame_meta_list) != n ||
      find_record (batch_meta))
    return 0;
  for (NvDsMetaList * l = batch_meta->frame_meta_list; l; l = l->next) {
    NvDsFrameMeta *frame_meta = (NvDsFrameMeta *) l->data;
    if (!frame_meta || frame_meta->batch_id >= n)
      return 0;
    if (infer[pos++])
      active++;
  }
  if (active == n)
    return 0;

  BatchRecord *record = new BatchRecord ();
  record->num_filled = n;
  record->infer = infer;
  record->surfaces.assign (surf->surfaceList, surf->surfaceList + n);
  for (NvDsMetaList * l = batch_meta->frame_meta_list; l; l = l->next) {
    NvDsFrameMeta *frame_meta = (NvDsFrameMeta *) l->data;
    record->frames.push_back (frame_meta);
    record->batch_ids.push_back (frame_meta->batch_id);
  }

  nvds_acquire_meta_lock (batch_meta);

  /* Visible frames first, hidden frames after them, both in their order. */
  g_list_free (batch_meta->frame_meta_list);
  batch_meta->frame_meta_list = NULL;
  guint k = 0;
  for (guint i = 0; i < n; i++) {
    if (!infer[i])
      continue;
    surf->surfaceList[k] = record->surfaces[record->batch_ids[i]];
    record->frames[i]->batch_id = k++;
    batch_meta->frame_meta_list =
        g_list_append (batch_meta->frame_meta_list, record->frames[i]);
  }
  for (guint i = 0; i < n; i++) {
    if (infer[i])
      continue;
    surf->surfaceList[k] = record->surfaces[record->batch_ids[i]];
    record->frames[i]->batch_id = k++;
  }
  batch_meta->num_frames_in_batch = active;
  surf->numFilled = active;
  record->compacted = true;

  NvDsUserMeta *user_meta = nvds_acquire_user_meta_from_pool (batch_meta);
  user_meta->user_meta_data = record;
  user_meta->base_meta.meta_type = NVDS_EVI_BATCH_RECORD_META;
  user_meta->base_meta.copy_func = batch_record_copy;
  user_meta->base_meta.release_func = batch_record_release;
  nvds_add_user_meta_to_batch (batch_meta, user_meta);

  nvds_release_meta_lock (batch_meta);
  return n - active;
}

gboolean
gst_nvdsevi_batch_restore (NvBufSurface * surf, NvDsBatchMeta * batch_meta,
    std::vector<NvDsFrameMeta *> * hidden)
{
  NvDsUserMeta *user_meta = find_record (batch_meta);
  BatchRecord *record;
  gboolean restored = FALSE;

  if (!user_meta)
    return FALSE;
  record = (BatchRecord *) user_meta->user_meta_data;

  nvds_acquire_meta_lock (batch_meta);
  if (record && record->compacted) {
    const guint n = record->num_filled;

    g_list_free (batch_meta->frame_meta_list);
    batch_meta->frame_meta_list = NULL;
    for (guint i = 0; i < n; i++) {
      record->frames[i]->batch_id = record->batch_ids[i];
      batch_meta->frame_meta_list =
          g_list_append (batch_meta->frame_meta_list, record->frames[i]);
      if (hidden && !record->infer[i])
        hidden->push_back (record->frames[i]);
    }
    memcpy (surf->surfaceList, record->surfaces.data (),
        n * sizeof (NvBufSurfaceParams));
    batch_meta->num_frames_in_batch = n;
    surf->numFilled = n;
    record->compacted = false;
    restored = TRUE;
  }
  nvds_remove_user_meta_from_batch (batch_meta, user_meta);
  nvds_release_meta_lock (batch_meta);
  return restored;
}
