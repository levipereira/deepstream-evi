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
 * @file gstnvdsevi_link.h
 * @brief Shared pieces of the nvdsevigate / nvdseviungate pair: the link
 *        through which inference results are reported back to the gate, and
 *        the compaction of a batch around the inference element.
 *
 * Compaction: the stock inference elements process the first
 * num_frames_in_batch frames of a batch, taking surfaceList[i] and the i-th
 * frame meta. The gate moves the frames that need inference to the front,
 * and shortens the frame meta list and the frame counts to cover only them.
 * The ungate element restores the original batch. Nothing is copied or
 * dropped; the hidden frames stay in the buffer.
 */

#ifndef __GST_NVDSEVI_LINK_H__
#define __GST_NVDSEVI_LINK_H__

#include <gst/gst.h>

#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "gstnvdsmeta.h"
#include "nvbufsurface.h"

/** Name of the custom query the gate sends downstream to find its ungate. */
#define GST_NVDSEVI_LINK_QUERY "nvdsevi-link"

/** Inference result of one frame, reported by the ungate element. */
struct GstNvDsEviReport
{
  guint source;
  guint epoch;
  guint64 t_ms;
  gboolean inferred;
  guint objects;
  /** Of the objects, those with less than half of their box over analysed
   * cells: the gate may not see them move. */
  guint blind_objects;
  /** Time from the decision of the gate to the arrival at the ungate element,
   * in microseconds; -1 if the frame was not inferred or the system clock was
   * set back meanwhile. */
  gint64 latency_us;
};

/** Cells of a source that are not in an excluded area. */
struct GstNvDsEviPresenceZones
{
  guint cell = 0;
  guint grid_w = 0;
  guint grid_h = 0;
  /** One byte per cell, 0 inside the excluded areas. */
  std::vector<guint8> mask;
  /** exclusion-as-exit: objects entirely inside the excluded areas are
   * treated as gone. When FALSE the cells only tell which objects are
   * blind. */
  gboolean as_exit = FALSE;
};

/** State shared by a gate and the ungate element paired with it. */
struct GstNvDsEviLink
{
  std::mutex lock;
  /** An ungate element is running downstream. */
  bool attached = false;
  guint gate_id = 0;
  std::vector<GstNvDsEviReport> reports;
  /** Sources with excluded areas and exclusion-as-exit or
   * static-object-interval. */
  std::unordered_map<guint, GstNvDsEviPresenceZones> presence_zones;
};

typedef std::shared_ptr<GstNvDsEviLink> GstNvDsEviLinkPtr;

/**
 * System time in milliseconds, for NvDsEviMeta.decide_system_time. The clock
 * and the format are those of nvds_set_input_system_timestamp(), whose own
 * function to read the clock is not in a public header.
 */
static inline gdouble
gst_nvdsevi_system_time_ms (void)
{
  return g_get_real_time () / 1000.0;
}

/**
 * Sends the link query downstream from @a srcpad.
 * @return TRUE if an ungate element took the link.
 */
gboolean gst_nvdsevi_link_offer (GstPad * srcpad, GstNvDsEviLinkPtr * link);

/**
 * Handles a link query in the ungate element.
 * @return TRUE if @a query was a link query; @a link then holds the link.
 */
gboolean gst_nvdsevi_link_accept (GstQuery * query, GstNvDsEviLinkPtr * link);

/**
 * Compacts a batch: the frames with @a infer set (indexed by position in the
 * frame meta list) stay visible, the others are hidden. Attaches the record
 * needed to restore the batch.
 *
 * @return The number of frames hidden; 0 if the batch was left untouched.
 */
guint gst_nvdsevi_batch_compact (NvBufSurface * surf,
    NvDsBatchMeta * batch_meta, const std::vector<bool> & infer);

/**
 * Restores a batch compacted by gst_nvdsevi_batch_compact().
 *
 * @param[out] hidden  Frames that were hidden, in their original order.
 * @return TRUE if the batch was compacted and is now restored.
 */
gboolean gst_nvdsevi_batch_restore (NvBufSurface * surf,
    NvDsBatchMeta * batch_meta, std::vector<NvDsFrameMeta *> * hidden);

#endif /* __GST_NVDSEVI_LINK_H__ */
