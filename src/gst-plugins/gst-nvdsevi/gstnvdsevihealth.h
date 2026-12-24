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
#ifndef __GST_NVDSEVIHEALTH_H__
#define __GST_NVDSEVIHEALTH_H__

#include <gst/gst.h>
#include <gst/base/gstbasetransform.h>

#include <map>
#include <memory>
#include <unordered_map>
#include <vector>

#include "evi_health_core.h"
#include "evi_health_state.h"
#include "nvds_evi_meta.h"
#include "nvdsevi_property_parser.h"

G_BEGIN_DECLS

#define GST_TYPE_NVDSEVIHEALTH (gst_nvdsevihealth_get_type())
#define GST_NVDSEVIHEALTH(obj) \
    (G_TYPE_CHECK_INSTANCE_CAST((obj),GST_TYPE_NVDSEVIHEALTH,GstNvDsEviHealth))
#define GST_NVDSEVIHEALTH_CLASS(klass) \
    (G_TYPE_CHECK_CLASS_CAST((klass),GST_TYPE_NVDSEVIHEALTH,GstNvDsEviHealthClass))
#define GST_IS_NVDSEVIHEALTH(obj) \
    (G_TYPE_CHECK_INSTANCE_TYPE((obj),GST_TYPE_NVDSEVIHEALTH))
#define GST_IS_NVDSEVIHEALTH_CLASS(klass) \
    (G_TYPE_CHECK_CLASS_TYPE((klass),GST_TYPE_NVDSEVIHEALTH))

typedef struct _GstNvDsEviHealth GstNvDsEviHealth;
typedef struct _GstNvDsEviHealthClass GstNvDsEviHealthClass;

/** What the element keeps for one source (stream muxer pad index). */
struct GstNvDsEviHealthSource
{
  evi::HealthState state;
  /** source-id of its last frame. */
  guint source_id = 0;
  guint64 frames = 0;
  guint64 frames_analysed = 0;
};

/** Counters exported through the "stats" property and bus message. */
typedef struct
{
  guint64 batches;
  /** Batches in which at least one frame was analysed. */
  guint64 batches_analysed;
  guint64 frames;
  guint64 frames_analysed;
  /** Frames that were due but could not be analysed. */
  guint64 frames_failed;
  guint64 config_reloads;
  gdouble health_us_sum;
  gdouble health_us_max;
  gdouble analysis_us_sum;
} GstNvDsEviHealthStats;

struct _GstNvDsEviHealth
{
  GstBaseTransform base_trans;

  /* Properties. */
  guint unique_id;
  guint gpu_id;
  gboolean enable;
  guint max_sources;
  guint max_cells;
  guint cell_size;
  guint stats_interval;
  gboolean source_stats;
  gboolean health_events;
  gboolean debug_overlay;
  gchar *config_file;
  evi::HealthConfig health_config;

  /* Guards everything below and the properties. */
  GMutex lock;

  std::unique_ptr<evi::HealthCore> *core;
  std::map<guint, GstNvDsEviHealthSource> *sources;
  evi::SignalWatch *watch;
  std::vector<evi::HealthInput> *inputs;
  std::vector<evi::HealthResult> *results;
  std::vector<gint> *input_index;

  /* Parsed configuration file and the settings of the core in use. */
  GstNvDsEviHealthConfig *config;
  evi::CoreConfig *core_config;
  /* Grid (width << 32 | height) the zone map of a source was built for. */
  std::unordered_map<guint, guint64> *zone_grid;
  std::vector<guint8> *zone_scratch;

  /* Thread that notices that no source delivers anything: without buffers
   * the streaming thread never gets here. */
  GThread *watchdog;
  GCond watchdog_cond;
  gboolean watchdog_stop;
  gboolean playing;
  gboolean eos;
  /* The last buffer is still being handled downstream: whatever waits is
   * not the source. */
  gboolean pushing;
  /* Wall clock, in microseconds, up to which the watch accounts for time
   * without buffers; 0 until the first buffer. */
  gint64 last_buffer_time;
  /* The watchdog has added wall clock time since the last buffer. */
  gboolean on_wall_clock;

  /* A configuration reload was requested; done on the next buffer. */
  gboolean reload_config;
  gboolean running;

  GstNvDsEviHealthStats stats;
  gint64 last_stats_time;
  gboolean warned_unsupported;
  gboolean warned_core;
  /* Sources whose statistics message of the current interval is still to be
   * posted. */
  std::vector<guint> *stats_pending;
};

struct _GstNvDsEviHealthClass
{
  GstBaseTransformClass parent_class;
};

GType gst_nvdsevihealth_get_type (void);

G_END_DECLS

#endif /* __GST_NVDSEVIHEALTH_H__ */
