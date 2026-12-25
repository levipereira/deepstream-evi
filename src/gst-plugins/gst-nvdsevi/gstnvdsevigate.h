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
#ifndef __GST_NVDSEVIGATE_H__
#define __GST_NVDSEVIGATE_H__

#include <gst/gst.h>
#include <gst/base/gstbasetransform.h>

#include <map>
#include <memory>
#include <unordered_map>
#include <vector>

#include "evi_core.h"
#include "evi_state.h"
#include "nvds_evi_meta.h"
#include "nvdsevi_property_parser.h"
#include "gstnvdsevi_link.h"

G_BEGIN_DECLS

#define GST_TYPE_NVDSEVIGATE (gst_nvdsevigate_get_type())
#define GST_NVDSEVIGATE(obj) \
    (G_TYPE_CHECK_INSTANCE_CAST((obj),GST_TYPE_NVDSEVIGATE,GstNvDsEviGate))
#define GST_NVDSEVIGATE_CLASS(klass) \
    (G_TYPE_CHECK_CLASS_CAST((klass),GST_TYPE_NVDSEVIGATE,GstNvDsEviGateClass))
#define GST_IS_NVDSEVIGATE(obj) \
    (G_TYPE_CHECK_INSTANCE_TYPE((obj),GST_TYPE_NVDSEVIGATE))
#define GST_IS_NVDSEVIGATE_CLASS(klass) \
    (G_TYPE_CHECK_CLASS_TYPE((klass),GST_TYPE_NVDSEVIGATE))

typedef struct _GstNvDsEviGate GstNvDsEviGate;
typedef struct _GstNvDsEviGateClass GstNvDsEviGateClass;

/** Time inferred frames took from the decision of the gate to the ungate
 * element, in microseconds. */
typedef struct
{
  guint64 frames;
  gdouble us_sum;
  gdouble us_max;
} GstNvDsEviLatency;

/** Counters exported through the "stats" property and bus message. */
typedef struct
{
  guint64 batches;
  guint64 frames;
  guint64 frames_infer;
  guint64 frames_skip;
  guint64 frames_failsafe;
  guint64 frames_disabled;
  guint64 frames_gated;
  guint64 batches_compacted;
  guint64 batches_shared;
  guint64 reports;
  guint64 config_reloads;
  guint64 wake_events;
  guint64 global_changes;
  gdouble gate_us_sum;
  gdouble gate_us_max;
  GstNvDsEviLatency infer_latency;
} GstNvDsEviGateStats;

#define GST_NVDSEVI_NUM_REASONS 10
#define GST_NVDSEVI_NUM_STATES 3

/** Counters of one source, posted as "nvdsevi-source-stats" messages. */
typedef struct
{
  guint source_id;
  guint64 frames;
  guint64 frames_infer;
  guint64 frames_skip;
  guint64 frames_gated;
  /** Frames by reason of the decision (NvDsEviReason). */
  guint64 frames_reason[GST_NVDSEVI_NUM_REASONS];
  /** Stream time spent in each state (NvDsEviState), in milliseconds. */
  guint64 state_ms[GST_NVDSEVI_NUM_STATES];
  guint64 wake_events;
  /** Times the source left IDLE, by reason. */
  guint64 wakes_reason[GST_NVDSEVI_NUM_REASONS];
  guint state;
  guint epoch;
  /** Heartbeat interval in effect on the last frame, in milliseconds. */
  guint64 heartbeat_ms;
  /** Timestamp of the last frame, in milliseconds; G_MAXUINT64 if none since
   * the source appeared or was reset. */
  guint64 last_ms;
  gint last_frame_num;
  guint64 last_ntp;
  /** Periods of activity that ended, and those that ended with no object
   * detected (counted only with nvdseviungate linked). */
  guint64 active_periods;
  guint64 active_periods_empty;
  /** Frames inferred in periods that ended with no object detected. */
  guint64 frames_infer_empty;
  GstNvDsEviLatency infer_latency;
  /** Mean luma of the last frame that was analysed. */
  guint brightness;
  /* Current period of activity. */
  gboolean active;
  guint64 active_since_ms;
  guint64 period_infer;
  gboolean period_objects;
  /* Epoch the period started in. Reports of an earlier one do not count. */
  guint period_epoch;
} GstNvDsEviSourceStats;

struct _GstNvDsEviGate
{
  GstBaseTransform base_trans;

  /* Properties. */
  guint unique_id;
  guint gpu_id;
  gboolean enable;
  guint max_sources;
  guint max_cells;
  guint cell_size;
  guint row_step;
  guint threshold;
  guint noise_factor;
  guint min_neighbors;
  guint stats_interval;
  guint mode;
  gboolean debug_overlay;
  gboolean exclusion_as_exit;
  gboolean offset_exclude_masked;
  gboolean source_stats;
  gboolean activity_events;
  gchar *config_file;
  evi::StateConfig state_config;

  /* Guards state_config, stats and sources. */
  GMutex lock;

  std::unique_ptr<evi::Core> *core;
  /* By pad index. An entry is never erased while the element runs: a source
   * that ends is reset, which gives the next one on the pad a new epoch, so
   * that reports still on their way are not taken for its own. */
  std::unordered_map<guint, evi::SourceState> *sources;
  std::vector<evi::FrameInput> *inputs;
  std::vector<evi::FrameResult> *results;
  std::vector<gint> *input_index;

  /* Parsed configuration file and the detector settings in use. */
  GstNvDsEviConfig *config;
  evi::CoreConfig *core_config;
  /* Grid (width << 32 | height) the zone map of a source was built for. */
  std::unordered_map<guint, guint64> *zone_grid;
  /** Sources whose cell map in the detector is not the whole frame, with
   * the grid it was set for. Unlike zone_grid it outlives a reset of the
   * source and a reload, as the map in the detector does. */
  std::unordered_map<guint, guint64> *zone_core;
  std::vector<guint8> *zone_scratch;
  /* Cell map of each source that has excluded areas, as built for
   * zone_grid. */
  std::unordered_map<guint, GstNvDsEviPresenceZones> *zone_maps;
  /* What is currently published to the ungate element for each source: one
   * of the PRESENCE_ values. */
  std::unordered_map<guint, guint> *presence_published;

  /* Link to the nvdseviungate element downstream, if there is one. */
  GstNvDsEviLinkPtr *link;
  std::vector<GstNvDsEviReport> *reports;
  std::vector<bool> *infer_flags;
  std::vector<NvDsEviMeta *> *metas;
  guint link_retry;
  gboolean linked;
  gboolean warned_no_ungate;

  /* A configuration reload was requested; done on the next buffer. */
  gboolean reload_config;
  gboolean running;

  GstNvDsEviGateStats stats;
  gint64 last_stats_time;
  gboolean warned_unsupported;
  gboolean warned_shared;
  /* Counters per source (pad index), from its first frame until it is
   * removed or ends, and the sources whose message of the current interval is
   * still to be posted. */
  std::map<guint, GstNvDsEviSourceStats> *per_source;
  std::vector<guint> *stats_pending;
};

struct _GstNvDsEviGateClass
{
  GstBaseTransformClass parent_class;
};

GType gst_nvdsevigate_get_type (void);

G_END_DECLS

#endif /* __GST_NVDSEVIGATE_H__ */
