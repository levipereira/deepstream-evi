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
 * @file nvds_evi_meta.h
 * @brief Adaptive EVI (Efficient Video Inference) metadata.
 *
 * The nvdsevigate element attaches one NvDsEviMeta to every NvDsFrameMeta as
 * an NvDsUserMeta of type NVDS_EVI_FRAME_META. The metadata carries the gate
 * decision for the frame: whether it needs inference, why, and the change
 * statistics the decision was based on.
 *
 * A frame with infer == FALSE carries no detections because it was not
 * inferred, not because the scene was found empty; with reason STATIC_OBJECT
 * objects are known to be there. NvDsFrameMeta.bInferDone is FALSE on such a
 * frame, except while a source with exclusion-as-exit is idle, where
 * nvdseviungate sets it so that the tracker ends the targets it still holds.
 * Use infer, not bInferDone, to know whether the detector ran on a frame.
 */

#ifndef __NVDS_EVI_META_H__
#define __NVDS_EVI_META_H__

#include <glib.h>
#include "nvdsmeta.h"

#ifdef __cplusplus
extern "C"
{
#endif

/** User meta type of NvDsEviMeta. */
#define NVDS_EVI_FRAME_META \
    (nvds_get_user_meta_type ((gchar *) "NVDSEVI.FRAME.META"))

/** Version of the NvDsEviMeta layout. */
#define NVDS_EVI_META_VERSION 4

/** State of a source in the Adaptive EVI gate. */
typedef enum
{
  /** Background model is forming; every frame is inferred. */
  NVDS_EVI_STATE_WARMUP = 0,
  /** Change or objects seen recently; every frame is inferred, except the
   * ones skipped with reason STATIC_OBJECT. */
  NVDS_EVI_STATE_ACTIVE = 1,
  /** No change; only heartbeat frames are inferred. */
  NVDS_EVI_STATE_IDLE = 2
} NvDsEviState;

/** Reason of the gate decision for a frame. */
typedef enum
{
  /** Background model is forming. */
  NVDS_EVI_REASON_WARMUP = 0,
  /** Confirmed change inside the zones. */
  NVDS_EVI_REASON_MOTION = 1,
  /** Tail after the last change. */
  NVDS_EVI_REASON_HOLD = 2,
  /** Periodic safety inference while idle. */
  NVDS_EVI_REASON_HEARTBEAT = 3,
  /** Scene-wide change; the background model is rebuilt. */
  NVDS_EVI_REASON_GLOBAL_CHANGE = 4,
  /** The frame could not be analysed. */
  NVDS_EVI_REASON_FAILSAFE = 5,
  /** Idle; the frame does not need inference. */
  NVDS_EVI_REASON_NO_CHANGE = 6,
  /** The gate is disabled for the source; the frame was not analysed. */
  NVDS_EVI_REASON_DISABLED = 7,
  /** Objects are detected in the source. Requires nvdseviungate. */
  NVDS_EVI_REASON_OBJECT = 8,
  /** The objects detected in the source do not move; the frame is one of
   * those skipped between two inferred ones. Requires nvdseviungate and
   * static-object-interval. */
  NVDS_EVI_REASON_STATIC_OBJECT = 9
} NvDsEviReason;

/** Start or end of a period of activity of a source, on the frame where it
 * happens. A source is active while it is not idle. */
typedef enum
{
  NVDS_EVI_EVENT_NONE = 0,
  /** The source left the idle state, or is new, on this frame. */
  NVDS_EVI_EVENT_ACTIVITY_START = 1,
  /** The source went idle on this frame. */
  NVDS_EVI_EVENT_ACTIVITY_END = 2
} NvDsEviEvent;

/** Holds the Adaptive EVI gate decision for one frame. */
typedef struct
{
  /** Layout version, NVDS_EVI_META_VERSION. */
  guint version;
  /** unique-id of the nvdsevigate element that produced the metadata. */
  guint unique_id;
  /** TRUE if the frame needs inference. */
  gboolean infer;
  /** Reason of the decision. */
  NvDsEviReason reason;
  /** State of the source after this frame. */
  NvDsEviState state;
  /** Fraction of the enabled cells that changed, 0.0 to 1.0. */
  gfloat score;
  /** Cells that changed, confirmed in space and time. */
  guint changed_cells;
  /** Cells over threshold before confirmation. */
  guint raw_cells;
  /** Cells enabled for analysis. */
  guint total_cells;
  /** Global brightness offset removed before comparison, in grey levels. */
  gint global_offset;
  /** Bounding box of the changed cells, in pixels of the frame as batched
   * by the stream muxer. Width and height are 0 when no cell changed. */
  gfloat change_left;
  gfloat change_top;
  gfloat change_width;
  gfloat change_height;
  /** Consecutive frames of this source that did not need inference. */
  guint64 frames_since_infer;
  /** Per-source frame counter of the gate; restarts when the source resets. */
  guint64 sequence;
  /** Stream time of the frame used by the gate, in milliseconds. */
  guint64 timestamp_ms;
  /** Life of the source in the gate; increases when the source resets, and
   * when another one takes its pad. */
  guint epoch;
  /** TRUE if the gate hid the frame from the inference element. */
  gboolean gated;
  /** Heartbeat interval in effect for the source, in milliseconds. */
  guint heartbeat_ms;
  /** Start or end of a period of activity on this frame. */
  NvDsEviEvent event;
  /** System time at which the gate decided the frame, in milliseconds; the
   * clock and the format of in_system_timestamp in nvds_latency_meta.h. */
  gdouble decide_system_time;
  /** Mean luma of the cells enabled for analysis, 0 to 255, as encoded: with
   * limited range video black is 16. 0 if the frame was not analysed or
   * total_cells is 0. */
  guint brightness;
} NvDsEviMeta;

/**
 * Gets the Adaptive EVI metadata of a frame.
 *
 * @param[in] frame_meta  A pointer to the frame metadata.
 * @return  A pointer to the NvDsEviMeta, or NULL if the frame has none.
 */
static inline NvDsEviMeta *
nvds_evi_get_frame_meta (NvDsFrameMeta * frame_meta)
{
  NvDsMetaList *l;
  NvDsMetaType type = NVDS_EVI_FRAME_META;

  for (l = frame_meta->frame_user_meta_list; l != NULL; l = l->next) {
    NvDsUserMeta *user_meta = (NvDsUserMeta *) l->data;
    if (user_meta && user_meta->base_meta.meta_type == type)
      return (NvDsEviMeta *) user_meta->user_meta_data;
  }
  return NULL;
}

#ifdef __cplusplus
}
#endif

#endif /* __NVDS_EVI_META_H__ */
