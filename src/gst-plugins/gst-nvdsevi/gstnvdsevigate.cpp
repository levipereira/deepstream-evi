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
 * @file gstnvdsevigate.cpp
 * @brief nvdsevigate: Adaptive EVI gate element.
 *
 * Analyses the luma plane of every frame of a batched NVMM buffer on the GPU,
 * keeps a per-source change detector and state machine, and attaches an
 * NvDsEviMeta with the decision to every NvDsFrameMeta. Buffers are never
 * dropped or modified.
 */

#include <algorithm>
#include <cstring>

#include <gst/video/video.h>

#include "gstnvdsevigate.h"
#include "gst-nvdsevimessage.h"

#include "gstnvdsmeta.h"
#include "gst-nvevent.h"
#include "nvbufsurface.h"
#include "nvds_latency_meta.h"
#include "nvds_evi_meta.h"

GST_DEBUG_CATEGORY (gst_nvdsevigate_debug);
#define GST_CAT_DEFAULT gst_nvdsevigate_debug

enum
{
  SIGNAL_RELOAD_CONFIG,
  LAST_SIGNAL
};

static guint gst_nvdsevigate_signals[LAST_SIGNAL] = { 0 };

/* Name of the custom downstream event that asks for a configuration reload.
 * An optional "config-file" string field changes the file first. */
#define GST_NVDSEVI_RELOAD_EVENT "nvdsevi-reload-config"

enum
{
  PROP_0,
  PROP_UNIQUE_ID,
  PROP_GPU_DEVICE_ID,
  PROP_ENABLE,
  PROP_CONFIG_FILE,
  PROP_MODE,
  PROP_DEBUG_OVERLAY,
  PROP_EXCLUSION_AS_EXIT,
  PROP_OBJECT_HOLD_MS,
  PROP_FEEDBACK_TIMEOUT_MS,
  PROP_STATIC_OBJECT_INTERVAL,
  PROP_STATIC_OBJECT_DELAY_MS,
  PROP_MAX_SOURCES,
  PROP_MAX_CELLS,
  PROP_CELL_SIZE,
  PROP_ROW_STEP,
  PROP_THRESHOLD,
  PROP_NOISE_FACTOR,
  PROP_MIN_NEIGHBORS,
  PROP_MIN_CELLS,
  PROP_GLOBAL_CHANGE_RATIO,
  PROP_WARMUP_MS,
  PROP_HOLD_MS,
  PROP_HEARTBEAT_MS,
  PROP_HEARTBEAT_MIN_MS,
  PROP_HEARTBEAT_MAX_MS,
  PROP_BACKGROUND_TAU_MS,
  PROP_STATS_INTERVAL,
  PROP_STATS,
  PROP_SOURCE_STATS,
  PROP_ACTIVITY_EVENTS,
  PROP_OFFSET_EXCLUDE_MASKED
};

#define DEFAULT_UNIQUE_ID 31
#define DEFAULT_GPU_ID 0
#define DEFAULT_ENABLE TRUE
#define DEFAULT_MAX_SOURCES 256
#define DEFAULT_MAX_CELLS 8192
#define DEFAULT_CELL_SIZE 16
#define DEFAULT_ROW_STEP 1
#define DEFAULT_THRESHOLD 3
#define DEFAULT_NOISE_FACTOR 4
#define DEFAULT_MIN_NEIGHBORS 1
#define DEFAULT_MIN_CELLS 3
#define DEFAULT_GLOBAL_CHANGE_RATIO 0.5
#define DEFAULT_WARMUP_MS 2000
#define DEFAULT_HOLD_MS 2000
#define DEFAULT_HEARTBEAT_MS 10000
#define DEFAULT_BACKGROUND_TAU_MS 10000
#define DEFAULT_STATS_INTERVAL 0
#define DEFAULT_MODE 1
#define DEFAULT_DEBUG_OVERLAY FALSE
#define DEFAULT_EXCLUSION_AS_EXIT FALSE
#define DEFAULT_OFFSET_EXCLUDE_MASKED FALSE
#define DEFAULT_OBJECT_HOLD_MS 3000
#define DEFAULT_FEEDBACK_TIMEOUT_MS 5000
#define DEFAULT_STATIC_OBJECT_INTERVAL 0
#define DEFAULT_STATIC_OBJECT_DELAY_MS 3000

/* Batches between attempts to find an nvdseviungate element downstream. */
#define LINK_RETRY_BATCHES 64

/* Values of input_index for frames the detector does not analyse. */
/* A longer time between two frames of a source is not counted as time in a
 * state. */
#define MAX_FRAME_GAP_MS 60000
/* "nvdsevi-source-stats" messages are not added to a buffer that has this many
 * messages. Activity messages are never held back. */
#define MAX_SOURCE_MESSAGES 64

#define INDEX_UNSUPPORTED (-1)
#define INDEX_DISABLED (-2)

/* Values of presence_published. */
#define PRESENCE_NONE 0
/* The cell map, to tell the objects the change detector cannot follow. */
#define PRESENCE_CELLS 1
/* The cell map, with objects inside the excluded areas treated as gone. */
#define PRESENCE_AS_EXIT 2

#define GST_CAPS_FEATURE_MEMORY_NVMM "memory:NVMM"

static GstStaticPadTemplate gst_nvdsevigate_sink_template =
GST_STATIC_PAD_TEMPLATE ("sink",
    GST_PAD_SINK,
    GST_PAD_ALWAYS,
    GST_STATIC_CAPS (GST_VIDEO_CAPS_MAKE_WITH_FEATURES
        (GST_CAPS_FEATURE_MEMORY_NVMM, "{ NV12, I420, RGBA }")));

static GstStaticPadTemplate gst_nvdsevigate_src_template =
GST_STATIC_PAD_TEMPLATE ("src",
    GST_PAD_SRC,
    GST_PAD_ALWAYS,
    GST_STATIC_CAPS (GST_VIDEO_CAPS_MAKE_WITH_FEATURES
        (GST_CAPS_FEATURE_MEMORY_NVMM, "{ NV12, I420, RGBA }")));

#define gst_nvdsevigate_parent_class parent_class
G_DEFINE_TYPE (GstNvDsEviGate, gst_nvdsevigate, GST_TYPE_BASE_TRANSFORM);

static void gst_nvdsevigate_set_property (GObject * object, guint prop_id,
    const GValue * value, GParamSpec * pspec);
static void gst_nvdsevigate_get_property (GObject * object, guint prop_id,
    GValue * value, GParamSpec * pspec);
static void gst_nvdsevigate_finalize (GObject * object);
static gboolean gst_nvdsevigate_start (GstBaseTransform * btrans);
static gboolean gst_nvdsevigate_stop (GstBaseTransform * btrans);
static gboolean gst_nvdsevigate_sink_event (GstBaseTransform * btrans,
    GstEvent * event);
static GstFlowReturn gst_nvdsevigate_transform_ip (GstBaseTransform * btrans,
    GstBuffer * inbuf);
static void gst_nvdsevigate_request_reload (GstNvDsEviGate * self);
static GstStructure *gst_nvdsevigate_source_stats_structure (GstNvDsEviGate *
    self, guint pad_index, const GstNvDsEviSourceStats * s);

static void
gst_nvdsevigate_class_init (GstNvDsEviGateClass * klass)
{
  GObjectClass *gobject_class = (GObjectClass *) klass;
  GstElementClass *gstelement_class = (GstElementClass *) klass;
  GstBaseTransformClass *gstbasetransform_class =
      (GstBaseTransformClass *) klass;
  const GParamFlags rw_ready = (GParamFlags) (G_PARAM_READWRITE |
      G_PARAM_STATIC_STRINGS | GST_PARAM_MUTABLE_READY);
  const GParamFlags rw_playing = (GParamFlags) (G_PARAM_READWRITE |
      G_PARAM_STATIC_STRINGS | GST_PARAM_MUTABLE_PLAYING);

  GST_DEBUG_CATEGORY_INIT (gst_nvdsevigate_debug, "nvdsevigate", 0,
      "Adaptive EVI gate");

  /* Indicates we want to use DS buf api */
  g_setenv ("DS_NEW_BUFAPI", "1", TRUE);

  gobject_class->set_property = GST_DEBUG_FUNCPTR (gst_nvdsevigate_set_property);
  gobject_class->get_property = GST_DEBUG_FUNCPTR (gst_nvdsevigate_get_property);
  gobject_class->finalize = GST_DEBUG_FUNCPTR (gst_nvdsevigate_finalize);

  gstbasetransform_class->start = GST_DEBUG_FUNCPTR (gst_nvdsevigate_start);
  gstbasetransform_class->stop = GST_DEBUG_FUNCPTR (gst_nvdsevigate_stop);
  gstbasetransform_class->sink_event =
      GST_DEBUG_FUNCPTR (gst_nvdsevigate_sink_event);
  gstbasetransform_class->transform_ip =
      GST_DEBUG_FUNCPTR (gst_nvdsevigate_transform_ip);

  g_object_class_install_property (gobject_class, PROP_UNIQUE_ID,
      g_param_spec_uint ("unique-id", "Unique ID",
          "Unique ID for the element, written to the metadata it attaches",
          0, G_MAXUINT, DEFAULT_UNIQUE_ID, rw_ready));

  g_object_class_install_property (gobject_class, PROP_GPU_DEVICE_ID,
      g_param_spec_uint ("gpu-id", "Set GPU Device ID",
          "Set GPU Device ID", 0, G_MAXUINT, DEFAULT_GPU_ID, rw_ready));

  g_object_class_install_property (gobject_class, PROP_ENABLE,
      g_param_spec_boolean ("enable", "Enable",
          "Enable the gate. When disabled, buffers pass through untouched "
          "and no metadata is attached", DEFAULT_ENABLE, rw_playing));

  g_object_class_install_property (gobject_class, PROP_CONFIG_FILE,
      g_param_spec_string ("config-file", "Configuration file",
          "Path of a configuration file: YAML if it ends in .yml or .yaml, "
          "a key file otherwise. Its [property] group sets element "
          "properties and overrides the ones set on the element; [source-N] "
          "groups override them for the source with pad index N and list the "
          "areas of its picture to ignore. Setting it while playing reloads "
          "the file",
          NULL, rw_playing));

  g_object_class_install_property (gobject_class, PROP_MODE,
      g_param_spec_uint ("mode", "Mode",
          "0: measure only, frames are marked but all of them reach the "
          "inference element. 1: gate, frames that do not need inference are "
          "hidden from the inference element; needs an nvdseviungate element "
          "after it, otherwise the element measures only", 0, 1, DEFAULT_MODE,
          rw_playing));

  g_object_class_install_property (gobject_class, PROP_DEBUG_OVERLAY,
      g_param_spec_boolean ("debug-overlay", "Debug overlay",
          "Attach display metadata with the state, the reason, the settings "
          "in effect, the area that changed and the excluded areas shaded, "
          "to be drawn by nvdsosd", DEFAULT_DEBUG_OVERLAY,
          rw_playing));

  g_object_class_install_property (gobject_class, PROP_EXCLUSION_AS_EXIT,
      g_param_spec_boolean ("exclusion-as-exit", "Exclusion as exit",
          "When false, an object detected anywhere in the frame keeps its "
          "source active. When true, an object that is entirely inside the "
          "excluded areas of its source is treated as gone and does not. "
          "Needs nvdseviungate",
          DEFAULT_EXCLUSION_AS_EXIT, rw_playing));

  g_object_class_install_property (gobject_class, PROP_OBJECT_HOLD_MS,
      g_param_spec_uint ("object-hold-ms", "Object hold time",
          "Time in milliseconds a source keeps being inferred after the last "
          "frame in which objects were detected. Needs nvdseviungate", 0,
          G_MAXUINT, DEFAULT_OBJECT_HOLD_MS, rw_playing));

  g_object_class_install_property (gobject_class, PROP_FEEDBACK_TIMEOUT_MS,
      g_param_spec_uint ("feedback-timeout-ms", "Feedback timeout",
          "When frames sent for inference are not reported back as inferred "
          "for this long, the source is inferred on every frame until they "
          "are. Needs nvdseviungate", 100, G_MAXUINT,
          DEFAULT_FEEDBACK_TIMEOUT_MS, rw_playing));

  g_object_class_install_property (gobject_class, PROP_STATIC_OBJECT_INTERVAL,
      g_param_spec_uint ("static-object-interval", "Static object interval",
          "Number of consecutive frames of a source to be skipped for "
          "inference while objects are detected in it and none of them "
          "moves. An object that appears without a visible change is then "
          "found up to this many frames later. Keep it at most a third of "
          "the maxShadowTrackingAge of the tracker; 2 to 8 recommended. "
          "Needs nvdseviungate and mode=1. 0 infers every frame", 0, 60,
          DEFAULT_STATIC_OBJECT_INTERVAL, rw_playing));

  g_object_class_install_property (gobject_class, PROP_STATIC_OBJECT_DELAY_MS,
      g_param_spec_uint ("static-object-delay-ms", "Static object delay",
          "Time in milliseconds without change, and at least hold-ms, before "
          "static-object-interval takes effect on a source with objects", 500,
          G_MAXUINT, DEFAULT_STATIC_OBJECT_DELAY_MS, rw_playing));

  g_object_class_install_property (gobject_class, PROP_MAX_SOURCES,
      g_param_spec_uint ("max-sources", "Maximum sources",
          "Number of sources (stream pad indexes) the gate keeps state for. "
          "Frames of sources beyond it are always marked for inference",
          1, 65536, DEFAULT_MAX_SOURCES, rw_ready));

  g_object_class_install_property (gobject_class, PROP_MAX_CELLS,
      g_param_spec_uint ("max-cells", "Maximum cells",
          "Maximum number of analysis cells per source. The cell size is "
          "doubled per source until its grid fits", 64, 1048576,
          DEFAULT_MAX_CELLS, rw_ready));

  g_object_class_install_property (gobject_class, PROP_CELL_SIZE,
      g_param_spec_uint ("cell-size", "Cell size",
          "Edge of an analysis cell in pixels", 4, 256, DEFAULT_CELL_SIZE,
          rw_ready));

  g_object_class_install_property (gobject_class, PROP_ROW_STEP,
      g_param_spec_uint ("row-step", "Row step",
          "Read one luma row out of this many. Higher values reduce the "
          "memory read per frame at the cost of more noise", 1, 16,
          DEFAULT_ROW_STEP, rw_ready));

  g_object_class_install_property (gobject_class, PROP_THRESHOLD,
      g_param_spec_uint ("threshold", "Threshold",
          "Minimum difference to the background, in grey levels, for a cell "
          "to count as changed", 1, 255, DEFAULT_THRESHOLD, rw_playing));

  g_object_class_install_property (gobject_class, PROP_NOISE_FACTOR,
      g_param_spec_uint ("noise-factor", "Noise factor",
          "A cell changes when its difference exceeds this many times its "
          "own measured noise", 0, 64, DEFAULT_NOISE_FACTOR, rw_playing));

  g_object_class_install_property (gobject_class, PROP_MIN_NEIGHBORS,
      g_param_spec_uint ("min-neighbors", "Minimum neighbors",
          "Changed neighbor cells required to confirm a changed cell",
          0, 8, DEFAULT_MIN_NEIGHBORS, rw_ready));

  g_object_class_install_property (gobject_class, PROP_MIN_CELLS,
      g_param_spec_uint ("min-cells", "Minimum cells",
          "Confirmed changed cells required to mark a frame as changed",
          1, G_MAXUINT, DEFAULT_MIN_CELLS, rw_playing));

  g_object_class_install_property (gobject_class, PROP_GLOBAL_CHANGE_RATIO,
      g_param_spec_double ("global-change-ratio", "Global change ratio",
          "A sudden jump to more than this fraction of cells over threshold "
          "is treated as a scene-wide change (lighting, IR switch, camera "
          "move). The frame is inferred and the background model is rebuilt", 0.0, 1.0,
          DEFAULT_GLOBAL_CHANGE_RATIO, rw_playing));

  g_object_class_install_property (gobject_class, PROP_WARMUP_MS,
      g_param_spec_uint ("warmup-ms", "Warm-up time",
          "Time in milliseconds during which every frame of a new or reset "
          "source is inferred while the background model forms", 0, G_MAXUINT,
          DEFAULT_WARMUP_MS, rw_playing));

  g_object_class_install_property (gobject_class, PROP_HOLD_MS,
      g_param_spec_uint ("hold-ms", "Hold time",
          "Time in milliseconds a source keeps being inferred after its "
          "last change", 0, G_MAXUINT, DEFAULT_HOLD_MS, rw_playing));

  g_object_class_install_property (gobject_class, PROP_HEARTBEAT_MS,
      g_param_spec_uint ("heartbeat-ms", "Heartbeat interval",
          "Interval in milliseconds between safety inferences of an idle "
          "source. 0 disables the heartbeat", 0, G_MAXUINT,
          DEFAULT_HEARTBEAT_MS, rw_playing));

  g_object_class_install_property (gobject_class, PROP_HEARTBEAT_MIN_MS,
      g_param_spec_uint ("heartbeat-min-ms", "Shortest heartbeat interval",
          "Not 0: the first heartbeat after a source goes idle comes after "
          "this many milliseconds, and the interval doubles on each "
          "heartbeat up to heartbeat-ms. 0: every interval is heartbeat-ms",
          0, G_MAXUINT, 0, rw_playing));

  g_object_class_install_property (gobject_class, PROP_HEARTBEAT_MAX_MS,
      g_param_spec_uint ("heartbeat-max-ms", "Longest heartbeat interval",
          "Above heartbeat-ms: the interval of an idle source keeps doubling "
          "up to this many milliseconds, while each heartbeat comes back "
          "without objects. An object that does not move is then found "
          "later. Needs nvdseviungate. 0 or up to heartbeat-ms: disabled",
          0, 600000, 0, rw_playing));

  g_object_class_install_property (gobject_class, PROP_BACKGROUND_TAU_MS,
      g_param_spec_uint ("background-tau-ms", "Background time constant",
          "Time constant in milliseconds of the background model. A cell "
          "that stays changed for 4 times this long is absorbed into it", 1, G_MAXUINT,
          DEFAULT_BACKGROUND_TAU_MS, rw_playing));

  g_object_class_install_property (gobject_class, PROP_STATS_INTERVAL,
      g_param_spec_uint ("stats-interval", "Statistics interval",
          "Interval in seconds between \"nvdsevi-stats\" element messages "
          "on the bus. 0 disables the messages", 0, G_MAXUINT,
          DEFAULT_STATS_INTERVAL, rw_playing));

  g_object_class_install_property (gobject_class, PROP_SOURCE_STATS,
      g_param_spec_boolean ("source-stats", "Statistics per source",
          "Post an \"nvdsevi-source-stats\" element message for every source "
          "each stats-interval seconds: frames by decision and by reason, "
          "time in each state, wake events, inference latency and brightness",
          FALSE,
          rw_playing));

  g_object_class_install_property (gobject_class, PROP_ACTIVITY_EVENTS,
      g_param_spec_boolean ("activity-events", "Activity events",
          "Post an \"nvdsevi-activity\" element message when a source starts "
          "and when it stops being active (not idle). Can be set per source "
          "in the configuration file", FALSE, rw_playing));

  g_object_class_install_property (gobject_class, PROP_OFFSET_EXCLUDE_MASKED,
      g_param_spec_boolean ("offset-exclude-masked",
          "Offset without excluded areas",
          "EXPERIMENTAL. The brightness shift of the whole picture is "
          "removed before looking for changes; it is the median difference "
          "of the cells to the background. When false, over all the cells, "
          "those in excluded areas too. When true, over the cells outside "
          "the excluded areas only, so that what happens in a large excluded "
          "area does not move it; an object that covers more than half of "
          "the area left can then be taken for a brightness shift",
          DEFAULT_OFFSET_EXCLUDE_MASKED, rw_playing));

  g_object_class_install_property (gobject_class, PROP_STATS,
      g_param_spec_boxed ("stats", "Statistics",
          "Counters since start: batches, frames, frames-infer, frames-skip, "
          "frames-failsafe, frames-disabled, frames-gated, batches-compacted, "
          "batches-shared, "
          "reports, config-reloads, linked, wake-events, global-changes, "
          "gate-us-avg, "
          "gate-us-max, infer-latency-ms-avg, infer-latency-ms-max",
          GST_TYPE_STRUCTURE,
          (GParamFlags) (G_PARAM_READABLE | G_PARAM_STATIC_STRINGS)));

  /**
   * GstNvDsEviGate::reload-config:
   *
   * Reads the configuration file again on the next buffer. Per-source
   * settings and excluded areas are replaced; the background model and the state of
   * the sources are kept. If the file is invalid a warning is posted and the
   * previous settings stay in effect.
   */
  gst_nvdsevigate_signals[SIGNAL_RELOAD_CONFIG] =
      g_signal_new_class_handler ("reload-config", G_TYPE_FROM_CLASS (klass),
      (GSignalFlags) (G_SIGNAL_RUN_LAST | G_SIGNAL_ACTION),
      G_CALLBACK (gst_nvdsevigate_request_reload), NULL, NULL, NULL,
      G_TYPE_NONE, 0);

  gst_element_class_add_pad_template (gstelement_class,
      gst_static_pad_template_get (&gst_nvdsevigate_src_template));
  gst_element_class_add_pad_template (gstelement_class,
      gst_static_pad_template_get (&gst_nvdsevigate_sink_template));

  gst_element_class_set_details_simple (gstelement_class,
      "Adaptive EVI gate",
      "Filter/Analyzer/Video",
      "Marks the frames of a batch that need inference, from per-source "
      "change detection on the GPU",
      "Levi Pereira");
}

static void
gst_nvdsevigate_init (GstNvDsEviGate * self)
{
  GstBaseTransform *btrans = GST_BASE_TRANSFORM (self);

  gst_base_transform_set_in_place (btrans, TRUE);
  gst_base_transform_set_passthrough (btrans, TRUE);

  self->unique_id = DEFAULT_UNIQUE_ID;
  self->gpu_id = DEFAULT_GPU_ID;
  self->enable = DEFAULT_ENABLE;
  self->max_sources = DEFAULT_MAX_SOURCES;
  self->max_cells = DEFAULT_MAX_CELLS;
  self->cell_size = DEFAULT_CELL_SIZE;
  self->row_step = DEFAULT_ROW_STEP;
  self->threshold = DEFAULT_THRESHOLD;
  self->noise_factor = DEFAULT_NOISE_FACTOR;
  self->min_neighbors = DEFAULT_MIN_NEIGHBORS;
  self->stats_interval = DEFAULT_STATS_INTERVAL;
  self->mode = DEFAULT_MODE;
  self->debug_overlay = DEFAULT_DEBUG_OVERLAY;
  self->exclusion_as_exit = DEFAULT_EXCLUSION_AS_EXIT;
  self->offset_exclude_masked = DEFAULT_OFFSET_EXCLUDE_MASKED;
  self->config_file = NULL;
  self->reload_config = FALSE;
  self->running = FALSE;
  new (&self->state_config) evi::StateConfig ();
  self->state_config.min_cells = DEFAULT_MIN_CELLS;
  self->state_config.global_change_ratio = DEFAULT_GLOBAL_CHANGE_RATIO;
  self->state_config.warmup_ms = DEFAULT_WARMUP_MS;
  self->state_config.hold_ms = DEFAULT_HOLD_MS;
  self->state_config.heartbeat_ms = DEFAULT_HEARTBEAT_MS;
  self->state_config.background_tau_ms = DEFAULT_BACKGROUND_TAU_MS;
  self->state_config.object_hold_ms = DEFAULT_OBJECT_HOLD_MS;
  self->state_config.feedback_timeout_ms = DEFAULT_FEEDBACK_TIMEOUT_MS;
  self->state_config.static_interval = DEFAULT_STATIC_OBJECT_INTERVAL;
  self->state_config.static_delay_ms = DEFAULT_STATIC_OBJECT_DELAY_MS;

  g_mutex_init (&self->lock);
  self->core = new std::unique_ptr<evi::Core> ();
  self->sources = new std::unordered_map<guint, evi::SourceState> ();
  self->inputs = new std::vector<evi::FrameInput> ();
  self->results = new std::vector<evi::FrameResult> ();
  self->input_index = new std::vector<gint> ();
  self->config = new GstNvDsEviConfig ();
  self->core_config = new evi::CoreConfig ();
  self->zone_grid = new std::unordered_map<guint, guint64> ();
  self->zone_core = new std::unordered_map<guint, guint64> ();
  self->zone_scratch = new std::vector<guint8> ();
  self->zone_maps = new std::unordered_map<guint, GstNvDsEviPresenceZones> ();
  self->presence_published = new std::unordered_map<guint, guint> ();
  self->link = new GstNvDsEviLinkPtr ();
  self->reports = new std::vector<GstNvDsEviReport> ();
  self->infer_flags = new std::vector<bool> ();
  self->metas = new std::vector<NvDsEviMeta *> ();
  self->per_source = new std::map<guint, GstNvDsEviSourceStats> ();
  self->stats_pending = new std::vector<guint> ();
  self->source_stats = FALSE;
  self->activity_events = FALSE;
  memset (&self->stats, 0, sizeof (self->stats));
}

static void
gst_nvdsevigate_finalize (GObject * object)
{
  GstNvDsEviGate *self = GST_NVDSEVIGATE (object);

  delete self->core;
  delete self->sources;
  delete self->inputs;
  delete self->results;
  delete self->input_index;
  delete self->config;
  delete self->core_config;
  delete self->zone_grid;
  delete self->zone_core;
  delete self->zone_scratch;
  delete self->zone_maps;
  delete self->presence_published;
  delete self->link;
  delete self->reports;
  delete self->infer_flags;
  delete self->metas;
  delete self->per_source;
  delete self->stats_pending;
  g_free (self->config_file);
  g_mutex_clear (&self->lock);

  G_OBJECT_CLASS (parent_class)->finalize (object);
}

static void
gst_nvdsevigate_add_latency (GstNvDsEviLatency * latency, gint64 us)
{
  latency->frames++;
  latency->us_sum += (gdouble) us;
  latency->us_max = MAX (latency->us_max, (gdouble) us);
}

/* 0 while no inferred frame came back, e.g. without nvdseviungate. */
static gdouble
gst_nvdsevigate_latency_ms_avg (const GstNvDsEviLatency * latency)
{
  return latency->frames ? latency->us_sum / latency->frames / 1000.0 : 0.0;
}

static GstStructure *
gst_nvdsevigate_stats_structure (GstNvDsEviGate * self)
{
  const GstNvDsEviGateStats *s = &self->stats;

  return gst_structure_new ("nvdsevi-stats",
      "unique-id", G_TYPE_UINT, self->unique_id,
      "batches", G_TYPE_UINT64, s->batches,
      "frames", G_TYPE_UINT64, s->frames,
      "frames-infer", G_TYPE_UINT64, s->frames_infer,
      "frames-skip", G_TYPE_UINT64, s->frames_skip,
      "frames-failsafe", G_TYPE_UINT64, s->frames_failsafe,
      "frames-disabled", G_TYPE_UINT64, s->frames_disabled,
      "frames-gated", G_TYPE_UINT64, s->frames_gated,
      "batches-compacted", G_TYPE_UINT64, s->batches_compacted,
      "batches-shared", G_TYPE_UINT64, s->batches_shared,
      "reports", G_TYPE_UINT64, s->reports,
      "config-reloads", G_TYPE_UINT64, s->config_reloads,
      "linked", G_TYPE_BOOLEAN, self->linked,
      "wake-events", G_TYPE_UINT64, s->wake_events,
      "global-changes", G_TYPE_UINT64, s->global_changes,
      "gate-us-avg", G_TYPE_DOUBLE,
      s->batches ? s->gate_us_sum / s->batches : 0.0,
      "gate-us-max", G_TYPE_DOUBLE, s->gate_us_max,
      "infer-latency-ms-avg", G_TYPE_DOUBLE,
      gst_nvdsevigate_latency_ms_avg (&s->infer_latency),
      "infer-latency-ms-max", G_TYPE_DOUBLE,
      s->infer_latency.us_max / 1000.0, NULL);
}

/* Field names of the reasons and states, in the order of NvDsEviReason and
 * NvDsEviState. */
static const gchar *const reason_fields[GST_NVDSEVI_NUM_REASONS] = {
  "warmup", "motion", "hold", "heartbeat", "global-change", "failsafe",
  "no-change", "disabled", "object", "static-object"
};
static const gchar *const state_fields[GST_NVDSEVI_NUM_STATES] = {
  "warmup-ms", "active-ms", "idle-ms"
};

static GstStructure *
gst_nvdsevigate_source_stats_structure (GstNvDsEviGate * self, guint pad_index,
    const GstNvDsEviSourceStats * s)
{
  GstStructure *st = gst_structure_new ("nvdsevi-source-stats",
      "unique-id", G_TYPE_UINT, self->unique_id,
      "source-id", G_TYPE_UINT, s->source_id,
      "pad-index", G_TYPE_UINT, pad_index,
      "frames", G_TYPE_UINT64, s->frames,
      "frames-infer", G_TYPE_UINT64, s->frames_infer,
      "frames-skip", G_TYPE_UINT64, s->frames_skip,
      "frames-gated", G_TYPE_UINT64, s->frames_gated,
      "wake-events", G_TYPE_UINT64, s->wake_events,
      "state", G_TYPE_UINT, s->state,
      "heartbeat-ms", G_TYPE_UINT64, s->heartbeat_ms,
      "active-periods", G_TYPE_UINT64, s->active_periods,
      "active-periods-empty", G_TYPE_UINT64, s->active_periods_empty,
      "frames-infer-empty", G_TYPE_UINT64, s->frames_infer_empty,
      "infer-latency-ms-avg", G_TYPE_DOUBLE,
      gst_nvdsevigate_latency_ms_avg (&s->infer_latency),
      "infer-latency-ms-max", G_TYPE_DOUBLE,
      s->infer_latency.us_max / 1000.0,
      "brightness", G_TYPE_UINT, s->brightness,
      "epoch", G_TYPE_UINT, s->epoch, NULL);

  for (guint i = 0; i < GST_NVDSEVI_NUM_REASONS; i++) {
    gchar *name = g_strconcat ("frames-", reason_fields[i], NULL);
    gst_structure_set (st, name, G_TYPE_UINT64, s->frames_reason[i], NULL);
    g_free (name);
    /* A source leaves IDLE for these reasons only. */
    if (i == NVDS_EVI_REASON_MOTION || i == NVDS_EVI_REASON_GLOBAL_CHANGE ||
        i == NVDS_EVI_REASON_FAILSAFE || i == NVDS_EVI_REASON_OBJECT) {
      name = g_strconcat ("wakes-", reason_fields[i], NULL);
      gst_structure_set (st, name, G_TYPE_UINT64, s->wakes_reason[i], NULL);
      g_free (name);
    }
  }
  for (guint i = 0; i < GST_NVDSEVI_NUM_STATES; i++)
    gst_structure_set (st, state_fields[i], G_TYPE_UINT64, s->state_ms[i],
        NULL);
  return st;
}

static void
gst_nvdsevigate_set_property (GObject * object, guint prop_id,
    const GValue * value, GParamSpec * pspec)
{
  GstNvDsEviGate *self = GST_NVDSEVIGATE (object);

  g_mutex_lock (&self->lock);
  switch (prop_id) {
    case PROP_UNIQUE_ID:
      self->unique_id = g_value_get_uint (value);
      break;
    case PROP_GPU_DEVICE_ID:
      self->gpu_id = g_value_get_uint (value);
      break;
    case PROP_ENABLE:
      self->enable = g_value_get_boolean (value);
      break;
    case PROP_CONFIG_FILE:
      g_free (self->config_file);
      self->config_file = g_value_dup_string (value);
      if (self->running)
        self->reload_config = TRUE;
      break;
    case PROP_MODE:
      self->mode = g_value_get_uint (value);
      break;
    case PROP_SOURCE_STATS:
      self->source_stats = g_value_get_boolean (value);
      break;
    case PROP_ACTIVITY_EVENTS:
      self->activity_events = g_value_get_boolean (value);
      break;
    case PROP_DEBUG_OVERLAY:
      self->debug_overlay = g_value_get_boolean (value);
      break;
    case PROP_EXCLUSION_AS_EXIT:
      self->exclusion_as_exit = g_value_get_boolean (value);
      break;
    case PROP_OFFSET_EXCLUDE_MASKED:
      self->offset_exclude_masked = g_value_get_boolean (value);
      break;
    case PROP_OBJECT_HOLD_MS:
      self->state_config.object_hold_ms = g_value_get_uint (value);
      break;
    case PROP_FEEDBACK_TIMEOUT_MS:
      self->state_config.feedback_timeout_ms = g_value_get_uint (value);
      break;
    case PROP_STATIC_OBJECT_INTERVAL:
      self->state_config.static_interval = g_value_get_uint (value);
      break;
    case PROP_STATIC_OBJECT_DELAY_MS:
      self->state_config.static_delay_ms = g_value_get_uint (value);
      break;
    case PROP_MAX_SOURCES:
      self->max_sources = g_value_get_uint (value);
      break;
    case PROP_MAX_CELLS:
      self->max_cells = g_value_get_uint (value);
      break;
    case PROP_CELL_SIZE:
      self->cell_size = g_value_get_uint (value);
      break;
    case PROP_ROW_STEP:
      self->row_step = g_value_get_uint (value);
      break;
    case PROP_THRESHOLD:
      self->threshold = g_value_get_uint (value);
      break;
    case PROP_NOISE_FACTOR:
      self->noise_factor = g_value_get_uint (value);
      break;
    case PROP_MIN_NEIGHBORS:
      self->min_neighbors = g_value_get_uint (value);
      break;
    case PROP_MIN_CELLS:
      self->state_config.min_cells = g_value_get_uint (value);
      break;
    case PROP_GLOBAL_CHANGE_RATIO:
      self->state_config.global_change_ratio = g_value_get_double (value);
      break;
    case PROP_WARMUP_MS:
      self->state_config.warmup_ms = g_value_get_uint (value);
      break;
    case PROP_HOLD_MS:
      self->state_config.hold_ms = g_value_get_uint (value);
      break;
    case PROP_HEARTBEAT_MIN_MS:
      self->state_config.heartbeat_min_ms = g_value_get_uint (value);
      break;
    case PROP_HEARTBEAT_MAX_MS:
      self->state_config.heartbeat_max_ms = g_value_get_uint (value);
      break;
    case PROP_HEARTBEAT_MS:
      self->state_config.heartbeat_ms = g_value_get_uint (value);
      break;
    case PROP_BACKGROUND_TAU_MS:
      self->state_config.background_tau_ms = g_value_get_uint (value);
      break;
    case PROP_STATS_INTERVAL:
      self->stats_interval = g_value_get_uint (value);
      break;
    default:
      G_OBJECT_WARN_INVALID_PROPERTY_ID (object, prop_id, pspec);
      break;
  }
  g_mutex_unlock (&self->lock);
}

static void
gst_nvdsevigate_get_property (GObject * object, guint prop_id,
    GValue * value, GParamSpec * pspec)
{
  GstNvDsEviGate *self = GST_NVDSEVIGATE (object);

  g_mutex_lock (&self->lock);
  switch (prop_id) {
    case PROP_UNIQUE_ID:
      g_value_set_uint (value, self->unique_id);
      break;
    case PROP_GPU_DEVICE_ID:
      g_value_set_uint (value, self->gpu_id);
      break;
    case PROP_ENABLE:
      g_value_set_boolean (value, self->enable);
      break;
    case PROP_CONFIG_FILE:
      g_value_set_string (value, self->config_file);
      break;
    case PROP_MODE:
      g_value_set_uint (value, self->mode);
      break;
    case PROP_SOURCE_STATS:
      g_value_set_boolean (value, self->source_stats);
      break;
    case PROP_ACTIVITY_EVENTS:
      g_value_set_boolean (value, self->activity_events);
      break;
    case PROP_DEBUG_OVERLAY:
      g_value_set_boolean (value, self->debug_overlay);
      break;
    case PROP_EXCLUSION_AS_EXIT:
      g_value_set_boolean (value, self->exclusion_as_exit);
      break;
    case PROP_OFFSET_EXCLUDE_MASKED:
      g_value_set_boolean (value, self->offset_exclude_masked);
      break;
    case PROP_OBJECT_HOLD_MS:
      g_value_set_uint (value, (guint) self->state_config.object_hold_ms);
      break;
    case PROP_FEEDBACK_TIMEOUT_MS:
      g_value_set_uint (value,
          (guint) self->state_config.feedback_timeout_ms);
      break;
    case PROP_STATIC_OBJECT_INTERVAL:
      g_value_set_uint (value, self->state_config.static_interval);
      break;
    case PROP_STATIC_OBJECT_DELAY_MS:
      g_value_set_uint (value, (guint) self->state_config.static_delay_ms);
      break;
    case PROP_MAX_SOURCES:
      g_value_set_uint (value, self->max_sources);
      break;
    case PROP_MAX_CELLS:
      g_value_set_uint (value, self->max_cells);
      break;
    case PROP_CELL_SIZE:
      g_value_set_uint (value, self->cell_size);
      break;
    case PROP_ROW_STEP:
      g_value_set_uint (value, self->row_step);
      break;
    case PROP_THRESHOLD:
      g_value_set_uint (value, self->threshold);
      break;
    case PROP_NOISE_FACTOR:
      g_value_set_uint (value, self->noise_factor);
      break;
    case PROP_MIN_NEIGHBORS:
      g_value_set_uint (value, self->min_neighbors);
      break;
    case PROP_MIN_CELLS:
      g_value_set_uint (value, self->state_config.min_cells);
      break;
    case PROP_GLOBAL_CHANGE_RATIO:
      g_value_set_double (value, self->state_config.global_change_ratio);
      break;
    case PROP_WARMUP_MS:
      g_value_set_uint (value, (guint) self->state_config.warmup_ms);
      break;
    case PROP_HOLD_MS:
      g_value_set_uint (value, (guint) self->state_config.hold_ms);
      break;
    case PROP_HEARTBEAT_MIN_MS:
      g_value_set_uint (value, (guint) self->state_config.heartbeat_min_ms);
      break;
    case PROP_HEARTBEAT_MAX_MS:
      g_value_set_uint (value, (guint) self->state_config.heartbeat_max_ms);
      break;
    case PROP_HEARTBEAT_MS:
      g_value_set_uint (value, (guint) self->state_config.heartbeat_ms);
      break;
    case PROP_BACKGROUND_TAU_MS:
      g_value_set_uint (value, (guint) self->state_config.background_tau_ms);
      break;
    case PROP_STATS_INTERVAL:
      g_value_set_uint (value, self->stats_interval);
      break;
    case PROP_STATS:
      g_value_take_boxed (value, gst_nvdsevigate_stats_structure (self));
      break;
    default:
      G_OBJECT_WARN_INVALID_PROPERTY_ID (object, prop_id, pspec);
      break;
  }
  g_mutex_unlock (&self->lock);
}

static gboolean
gst_nvdsevigate_start (GstBaseTransform * btrans)
{
  GstNvDsEviGate *self = GST_NVDSEVIGATE (btrans);
  evi::CoreConfig cfg;
  std::string err;

  /* The [property] group sets element properties, so parse it first. */
  *self->config = GstNvDsEviConfig ();
  if (self->config_file && self->config_file[0] &&
      !nvdsevi_parse_config_file (GST_ELEMENT (self), self->config_file,
          self->config, FALSE))
    return FALSE;

  cfg.gpu_id = (int) self->gpu_id;
  cfg.max_sources = self->max_sources;
  cfg.max_cells = self->max_cells;
  cfg.max_batch = self->max_sources;
  cfg.cell_size = self->cell_size;
  cfg.row_step = self->row_step;
  cfg.min_neighbors = self->min_neighbors;
  *self->core_config = cfg;

  *self->core = evi::create_cuda_core (cfg, err);
  if (!*self->core) {
    GST_ELEMENT_ERROR (self, RESOURCE, FAILED,
        ("Failed to create the change detector on gpu-id %u", self->gpu_id),
        ("%s", err.c_str ()));
    return FALSE;
  }

  self->sources->clear ();
  self->zone_grid->clear ();
  self->zone_core->clear ();
  self->zone_maps->clear ();
  self->presence_published->clear ();
  *self->link = std::make_shared<GstNvDsEviLink> ();
  (*self->link)->gate_id = self->unique_id;
  self->link_retry = 0;
  self->linked = FALSE;
  self->warned_no_ungate = FALSE;
  self->zone_scratch->resize (cfg.max_cells);
  self->inputs->reserve (cfg.max_batch);
  self->results->reserve (cfg.max_batch);
  self->input_index->reserve (cfg.max_batch);
  memset (&self->stats, 0, sizeof (self->stats));
  self->last_stats_time = g_get_monotonic_time ();
  self->warned_unsupported = FALSE;
  self->warned_shared = FALSE;
  self->per_source->clear ();
  self->stats_pending->clear ();
  self->reload_config = FALSE;
  self->running = TRUE;
  return TRUE;
}

static gboolean
gst_nvdsevigate_stop (GstBaseTransform * btrans)
{
  GstNvDsEviGate *self = GST_NVDSEVIGATE (btrans);

  g_mutex_lock (&self->lock);
  self->running = FALSE;
  g_mutex_unlock (&self->lock);
  self->core->reset ();
  self->zone_core->clear ();
  self->sources->clear ();
  self->link->reset ();
  return TRUE;
}

/* Takes what the ungate element reported since the last call. Called with the
 * element lock held. */
static void
gst_nvdsevigate_take_reports (GstNvDsEviGate * self)
{
  if (!*self->link)
    return;
  {
    std::lock_guard<std::mutex> guard ((*self->link)->lock);
    self->reports->swap ((*self->link)->reports);
    (*self->link)->reports.clear ();
  }
  for (const GstNvDsEviReport & report : *self->reports) {
    auto it = self->sources->find (report.source);
    auto ps = self->per_source->find (report.source);

    /* Not for this source, but for an earlier one on the same pad. */
    if (ps != self->per_source->end () &&
        report.epoch < ps->second.period_epoch)
      ps = self->per_source->end ();
    if (it != self->sources->end ())
      it->second.report (report.epoch, report.t_ms, report.inferred,
          report.objects, report.blind_objects);
    if (report.objects > 0 && ps != self->per_source->end ())
      ps->second.period_objects = TRUE;
    if (report.latency_us >= 0) {
      gst_nvdsevigate_add_latency (&self->stats.infer_latency,
          report.latency_us);
      if (ps != self->per_source->end ())
        gst_nvdsevigate_add_latency (&ps->second.infer_latency,
            report.latency_us);
    }
  }
  self->stats.reports += self->reports->size ();
  self->reports->clear ();
}

/* An "nvdsevi-activity" message about the last frame of a source, or NULL if
 * the source does not post them. Called with the element lock held. */
static GstStructure *
gst_nvdsevigate_activity_structure (GstNvDsEviGate * self, guint pad_index,
    const GstNvDsEviSourceStats * s, gboolean active, const gchar * reason)
{
  auto src = self->config->sources.find (pad_index);
  const gboolean post = (src != self->config->sources.end () &&
      (src->second.set & NVDSEVI_SET_ACTIVITY_EVENTS)) ?
      src->second.activity_events : self->activity_events;

  if (!post)
    return NULL;
  return gst_structure_new (GST_NVDSEVI_MESSAGE_ACTIVITY,
      "unique-id", G_TYPE_UINT, self->unique_id,
      "source-id", G_TYPE_UINT, s->source_id,
      "pad-index", G_TYPE_UINT, pad_index,
      "active", G_TYPE_BOOLEAN, active,
      "reason", G_TYPE_STRING, reason,
      "frame-num", G_TYPE_INT, s->last_frame_num,
      "timestamp-ms", G_TYPE_UINT64, s->last_ms,
      "ntp-timestamp", G_TYPE_UINT64, s->last_ntp, NULL);
}

/* Ends the period of activity of a source, if it is in one, and adds its
 * message to @a msgs. @a complete is FALSE when inferred frames of the period
 * may not have come back: a period without objects is then not known to be
 * empty. Called with the element lock held. */
static void
gst_nvdsevigate_end_activity (GstNvDsEviGate * self, guint pad_index,
    GstNvDsEviSourceStats * s, const gchar * reason, gboolean complete,
    std::vector<GstStructure *> * msgs)
{
  GstStructure *st;

  if (!s->active)
    return;
  s->active = FALSE;
  s->active_periods++;
  /* Without the inference results an empty period is not known either. */
  if (self->linked && complete && !s->period_objects) {
    s->active_periods_empty++;
    s->frames_infer_empty += s->period_infer;
  }
  st = gst_nvdsevigate_activity_structure (self, pad_index, s, FALSE, reason);
  if (st) {
    gst_structure_set (st,
        "duration-ms", G_TYPE_UINT64, s->last_ms > s->active_since_ms ?
        s->last_ms - s->active_since_ms : (guint64) 0,
        "frames-inferred", G_TYPE_UINT64, s->period_infer,
        "with-objects", G_TYPE_BOOLEAN, s->period_objects, NULL);
    msgs->push_back (st);
  }
}

/* Starts a source over. Its period of activity ends; if the source is @a gone
 * its counters are posted for the last time and dropped too, otherwise they
 * go on. The messages are added to @a msgs, to be posted without the element
 * lock, which must be held here. */
static void
gst_nvdsevigate_restart_source (GstNvDsEviGate * self, guint pad_index,
    const gchar * reason, gboolean gone, std::vector<GstStructure *> * msgs)
{
  auto state = self->sources->find (pad_index);
  auto found = self->per_source->find (pad_index);

  if (found != self->per_source->end ()) {
    gst_nvdsevigate_end_activity (self, pad_index, &found->second, reason,
        state != self->sources->end () && !state->second.results_pending (),
        msgs);
    if (gone) {
      if (self->source_stats)
        msgs->push_back (gst_nvdsevigate_source_stats_structure (self,
                pad_index, &found->second));
      self->per_source->erase (found);
    } else {
      /* The time until the source is back is not time in a state. */
      found->second.last_ms = G_MAXUINT64;
    }
  }
  /* Not erased: the epoch must keep increasing. */
  if (state != self->sources->end ())
    state->second.reset ();
  self->zone_grid->erase (pad_index);
  self->zone_maps->erase (pad_index);
  self->presence_published->erase (pad_index);
}

static gboolean
gst_nvdsevigate_sink_event (GstBaseTransform * btrans, GstEvent * event)
{
  GstNvDsEviGate *self = GST_NVDSEVIGATE (btrans);
  const guint type = (guint) GST_EVENT_TYPE (event);
  guint source_id = G_MAXUINT;
  const gchar *reason = "source-removed";
  gboolean gone = TRUE;

  /* A source that appears, disappears, ends or restarts starts over. After a
   * reset (a reconnection) it is the same camera, whose counters go on. In the
   * other cases the source is gone; one that appears on a pad still in use
   * replaces the one that was there. */
  if (type == (guint) GST_NVEVENT_PAD_ADDED) {
    gst_nvevent_parse_pad_added (event, &source_id);
  } else if (type == (guint) GST_NVEVENT_PAD_DELETED) {
    gst_nvevent_parse_pad_deleted (event, &source_id);
  } else if (type == (guint) GST_NVEVENT_STREAM_EOS) {
    gst_nvevent_parse_stream_eos (event, &source_id);
    reason = "end-of-stream";
  } else if (type == (guint) GST_NVEVENT_STREAM_RESET) {
    gst_nvevent_parse_stream_reset (event, &source_id);
    reason = "source-reset";
    gone = FALSE;
  }

  if (source_id != G_MAXUINT || GST_EVENT_TYPE (event) == GST_EVENT_EOS) {
    std::vector<GstStructure *> msgs;

    g_mutex_lock (&self->lock);
    gst_nvdsevigate_take_reports (self);
    if (source_id != G_MAXUINT) {
      GST_DEBUG_OBJECT (self, "source %u starts over: %s", source_id, reason);
      gst_nvdsevigate_restart_source (self, source_id, reason, gone, &msgs);
    } else {
      /* The end of the pipeline, for the sources that did not end before. The
       * counters are posted here too, so that runs shorter than
       * stats-interval report. */
      std::vector<guint> pads;

      for (const auto & kv : *self->per_source)
        pads.push_back (kv.first);
      for (guint pad_index : pads)
        gst_nvdsevigate_restart_source (self, pad_index, "end-of-stream", TRUE,
            &msgs);
      self->stats_pending->clear ();
    }
    g_mutex_unlock (&self->lock);
    for (GstStructure * st : msgs)
      gst_element_post_message (GST_ELEMENT (self),
          gst_message_new_element (GST_OBJECT (self), st));
  }

  if (GST_EVENT_TYPE (event) == GST_EVENT_CUSTOM_DOWNSTREAM &&
      gst_event_has_name (event, GST_NVDSEVI_RELOAD_EVENT)) {
    const gchar *path = gst_structure_get_string (
        gst_event_get_structure (event), "config-file");

    if (path)
      g_object_set (self, "config-file", path, NULL);
    else
      gst_nvdsevigate_request_reload (self);
  }

  return GST_BASE_TRANSFORM_CLASS (parent_class)->sink_event (btrans, event);
}

static gpointer
gst_nvdsevigate_meta_copy (gpointer data, gpointer user_data)
{
  NvDsUserMeta *user_meta = (NvDsUserMeta *) data;

  return g_memdup2 (user_meta->user_meta_data, sizeof (NvDsEviMeta));
}

static void
gst_nvdsevigate_meta_release (gpointer data, gpointer user_data)
{
  NvDsUserMeta *user_meta = (NvDsUserMeta *) data;

  g_free (user_meta->user_meta_data);
  user_meta->user_meta_data = NULL;
}

/* Returns TRUE if the detector can read the luma plane of the surface. */
static gboolean
gst_nvdsevigate_surface_supported (GstNvDsEviGate * self,
    const NvBufSurface * surf, const NvBufSurfaceParams * params)
{
  gboolean mem_ok;

  switch (surf->memType) {
    case NVBUF_MEM_CUDA_DEVICE:
    case NVBUF_MEM_CUDA_UNIFIED:
      mem_ok = TRUE;
      break;
    case NVBUF_MEM_DEFAULT:
#ifdef __aarch64__
      mem_ok = FALSE;
#else
      mem_ok = TRUE;
#endif
      break;
    default:
      mem_ok = FALSE;
      break;
  }
  if (!mem_ok || surf->gpuId != self->gpu_id || !params->dataPtr)
    return FALSE;

  switch (params->colorFormat) {
    case NVBUF_COLOR_FORMAT_GRAY8:
    case NVBUF_COLOR_FORMAT_GRAY8_ER:
    case NVBUF_COLOR_FORMAT_YUV420:
    case NVBUF_COLOR_FORMAT_YUV420_ER:
    case NVBUF_COLOR_FORMAT_YUV420_709:
    case NVBUF_COLOR_FORMAT_YUV420_709_ER:
    case NVBUF_COLOR_FORMAT_YUV420_2020:
    case NVBUF_COLOR_FORMAT_NV12:
    case NVBUF_COLOR_FORMAT_NV12_ER:
    case NVBUF_COLOR_FORMAT_NV12_709:
    case NVBUF_COLOR_FORMAT_NV12_709_ER:
    case NVBUF_COLOR_FORMAT_NV12_2020:
      break;
    default:
      return FALSE;
  }
  return params->planeParams.width[0] > 0 && params->planeParams.height[0] > 0
      && params->planeParams.pitch[0] >= params->planeParams.width[0];
}

/* Settings in effect for a source: the element properties with the
 * [source-N] overrides applied. Called with the element lock held. */
static const GstNvDsEviSourceConfig *
gst_nvdsevigate_source_config (GstNvDsEviGate * self, guint source,
    evi::StateConfig * cfg, guint * threshold, guint * noise_factor)
{
  auto it = self->config->sources.find (source);

  *cfg = self->state_config;
  cfg->feedback = self->linked;
  /* Frames that are only marked, not hidden, have detections of their own. */
  if (self->mode != 1)
    cfg->static_interval = 0;
  *threshold = self->threshold;
  *noise_factor = self->noise_factor;
  if (it == self->config->sources.end ())
    return NULL;

  const GstNvDsEviSourceConfig & src = it->second;
  if (src.set & NVDSEVI_SET_THRESHOLD)
    *threshold = src.threshold;
  if (src.set & NVDSEVI_SET_NOISE_FACTOR)
    *noise_factor = src.noise_factor;
  if (src.set & NVDSEVI_SET_MIN_CELLS)
    cfg->min_cells = src.state.min_cells;
  if (src.set & NVDSEVI_SET_GLOBAL_CHANGE_RATIO)
    cfg->global_change_ratio = src.state.global_change_ratio;
  if (src.set & NVDSEVI_SET_WARMUP_MS)
    cfg->warmup_ms = src.state.warmup_ms;
  if (src.set & NVDSEVI_SET_HOLD_MS)
    cfg->hold_ms = src.state.hold_ms;
  if (src.set & NVDSEVI_SET_HEARTBEAT_MS)
    cfg->heartbeat_ms = src.state.heartbeat_ms;
  if (src.set & NVDSEVI_SET_HEARTBEAT_MIN_MS)
    cfg->heartbeat_min_ms = src.state.heartbeat_min_ms;
  if (src.set & NVDSEVI_SET_HEARTBEAT_MAX_MS)
    cfg->heartbeat_max_ms = src.state.heartbeat_max_ms;
  if (src.set & NVDSEVI_SET_BACKGROUND_TAU_MS)
    cfg->background_tau_ms = src.state.background_tau_ms;
  if (src.set & NVDSEVI_SET_OBJECT_HOLD_MS)
    cfg->object_hold_ms = src.state.object_hold_ms;
  if (src.set & NVDSEVI_SET_FEEDBACK_TIMEOUT_MS)
    cfg->feedback_timeout_ms = src.state.feedback_timeout_ms;
  if ((src.set & NVDSEVI_SET_STATIC_OBJECT_INTERVAL) && self->mode == 1)
    cfg->static_interval = src.state.static_interval;
  if (src.set & NVDSEVI_SET_STATIC_OBJECT_DELAY_MS)
    cfg->static_delay_ms = src.state.static_delay_ms;
  return &src;
}

/* Builds the cell map of a source from its excluded areas when the source is
 * first seen or its frame size changes. Returns FALSE if the map cannot be set. */
static gboolean
gst_nvdsevigate_update_zones (GstNvDsEviGate * self, guint source,
    const GstNvDsEviSourceConfig * src, guint width, guint height)
{
  uint32_t cell, gw, gh;

  evi::compute_grid (*self->core_config, width, height, cell, gw, gh);
  const guint64 key = ((guint64) gw << 32) | gh;
  auto it = self->zone_grid->find (source);
  if (it != self->zone_grid->end () && it->second == key)
    return TRUE;

  const guint enabled = nvdsevi_rasterize_excludes (src->excludes,
      self->config->config_width, self->config->config_height, width, height,
      cell, gw, gh, self->zone_scratch->data ());
  if (enabled == 0)
    GST_WARNING_OBJECT (self, "the excluded areas of source %u cover the "
        "whole frame (%ux%u, cell %u); the source will only be inferred by "
        "the heartbeat", source, width, height, cell);
  if (!(*self->core)->set_zone_map (source, self->zone_scratch->data (), gw,
          gh)) {
    GST_WARNING_OBJECT (self, "failed to set the excluded areas of source %u "
        "(%s)",
        source, (*self->core)->error ().c_str ());
    return FALSE;
  }
  (*self->zone_grid)[source] = key;
  (*self->zone_core)[source] = key;
  {
    GstNvDsEviPresenceZones & zones = (*self->zone_maps)[source];
    zones.cell = cell;
    zones.grid_w = gw;
    zones.grid_h = gh;
    zones.mask.assign (self->zone_scratch->begin (),
        self->zone_scratch->begin () + (size_t) gw * gh);
    /* Publish the new map on the next frame of the source. */
    self->presence_published->erase (source);
  }
  GST_INFO_OBJECT (self, "source %u: %u of %u cells analysed, %zu excluded "
      "area(s)", source, enabled, gw * gh, src->excludes.size ());
  return TRUE;
}

static NvDsEviMeta *
gst_nvdsevigate_attach_meta (GstNvDsEviGate * self, NvDsBatchMeta * batch_meta,
    NvDsFrameMeta * frame_meta, const evi::Decision & d,
    const evi::FrameResult * r, guint64 frames_since_infer, guint64 sequence,
    guint epoch, guint64 timestamp_ms, gdouble decide_system_time, guint width,
    guint height)
{
  NvDsEviMeta *meta = (NvDsEviMeta *) g_malloc0 (sizeof (NvDsEviMeta));
  NvDsUserMeta *user_meta = nvds_acquire_user_meta_from_pool (batch_meta);

  meta->version = NVDS_EVI_META_VERSION;
  meta->unique_id = self->unique_id;
  meta->infer = d.infer;
  meta->reason = (NvDsEviReason) d.reason;
  meta->state = (NvDsEviState) d.state;
  meta->frames_since_infer = frames_since_infer;
  meta->sequence = sequence;
  meta->epoch = epoch;
  meta->timestamp_ms = timestamp_ms;
  meta->decide_system_time = decide_system_time;
  if (r) {
    meta->changed_cells = r->changed_cells;
    meta->raw_cells = r->raw_cells;
    meta->total_cells = r->zone_cells;
    meta->global_offset = r->offset;
    meta->brightness = r->brightness;
    meta->score = r->zone_cells ?
        (gfloat) r->changed_cells / (gfloat) r->zone_cells : 0.0f;
    if (r->changed_cells > 0 && r->x1 >= r->x0 && r->y1 >= r->y0) {
      const gfloat w = (gfloat) width;
      const gfloat h = (gfloat) height;
      gfloat right = (gfloat) ((r->x1 + 1) * r->cell);
      gfloat bottom = (gfloat) ((r->y1 + 1) * r->cell);

      meta->change_left = (gfloat) (r->x0 * r->cell);
      meta->change_top = (gfloat) (r->y0 * r->cell);
      if (w > 0 && right > w)
        right = w;
      if (h > 0 && bottom > h)
        bottom = h;
      meta->change_width = right - meta->change_left;
      meta->change_height = bottom - meta->change_top;
    }
  }

  user_meta->user_meta_data = meta;
  user_meta->base_meta.meta_type = NVDS_EVI_FRAME_META;
  user_meta->base_meta.copy_func = gst_nvdsevigate_meta_copy;
  user_meta->base_meta.release_func = gst_nvdsevigate_meta_release;
  nvds_add_user_meta_to_frame (frame_meta, user_meta);
  return meta;
}

/* Display metadata with the decision, for recordings and tuning. */
static void
gst_nvdsevigate_attach_overlay (NvDsBatchMeta * batch_meta,
    NvDsFrameMeta * frame_meta, const NvDsEviMeta * meta, guint excluded_areas,
    gboolean exclusion_as_exit, gboolean gating)
{
  NvDsDisplayMeta *display_meta =
      nvds_acquire_display_meta_from_pool (batch_meta);
  NvOSD_TextParams *text = &display_meta->text_params[0];

  display_meta->num_labels = 1;
  text->display_text = g_strdup_printf ("EVI %s | %s | %s | cells %u/%u",
      meta->infer ? "INFER" : "SKIP",
      evi::state_name ((evi::State) meta->state),
      evi::reason_name ((evi::Reason) meta->reason), meta->changed_cells,
      meta->total_cells);
  text->x_offset = 10;
  text->y_offset = 10;
  text->font_params.font_name = (gchar *) "Serif";
  text->font_params.font_size = 14;
  text->font_params.font_color = meta->infer ?
      (NvOSD_ColorParams) { 0.2, 1.0, 0.2, 1.0 } :
      (NvOSD_ColorParams) { 1.0, 0.6, 0.1, 1.0 };
  text->set_bg_clr = 1;
  text->text_bg_clr = (NvOSD_ColorParams) { 0.0, 0.0, 0.0, 0.7 };

  /* Second line: the settings in effect for the source. */
  text = &display_meta->text_params[1];
  display_meta->num_labels = 2;
  text->display_text = g_strdup_printf ("%s | excluded areas: %u | "
      "exclusion-as-exit: %s", gating ? "gating" : "measuring only",
      excluded_areas, exclusion_as_exit ? "ON" : "OFF");
  text->x_offset = 10;
  text->y_offset = 40;
  text->font_params.font_name = (gchar *) "Serif";
  text->font_params.font_size = 12;
  text->font_params.font_color = (NvOSD_ColorParams) { 1.0, 1.0, 1.0, 1.0 };
  text->set_bg_clr = 1;
  text->text_bg_clr = (NvOSD_ColorParams) { 0.0, 0.0, 0.0, 0.7 };

  if (meta->change_width > 0 && meta->change_height > 0) {
    NvOSD_RectParams *rect = &display_meta->rect_params[0];

    display_meta->num_rects = 1;
    rect->left = meta->change_left;
    rect->top = meta->change_top;
    rect->width = meta->change_width;
    rect->height = meta->change_height;
    rect->border_width = 2;
    rect->border_color = (NvOSD_ColorParams) { 1.0, 1.0, 0.0, 1.0 };
    rect->has_bg_color = 0;
  }
  nvds_add_display_meta_to_frame (frame_meta, display_meta);
}

static void
gst_nvdsevigate_request_reload (GstNvDsEviGate * self)
{
  g_mutex_lock (&self->lock);
  if (self->running)
    self->reload_config = TRUE;
  g_mutex_unlock (&self->lock);
}

/* Reads the configuration file again. Called from the streaming thread,
 * without the element lock: the [property] group sets properties. */
static void
gst_nvdsevigate_reload_config (GstNvDsEviGate * self)
{
  GstNvDsEviConfig config;
  gchar *path;
  gboolean ok;

  g_mutex_lock (&self->lock);
  self->reload_config = FALSE;
  path = g_strdup (self->config_file);
  g_mutex_unlock (&self->lock);

  if (path && path[0]) {
    ok = nvdsevi_parse_config_file (GST_ELEMENT (self), path, &config, TRUE);
  } else {
    /* No file: back to the element properties and the whole frame. */
    ok = TRUE;
  }

  if (ok) {
    g_mutex_lock (&self->lock);
    /* Sources that lose their excluded areas go back to the whole frame; the
     * others are rasterised again on their next frame. The map of a source
     * stays in the detector when the source is reset or removed and over a
     * reload, so this goes by zone_core, not by the sources seen since. */
    for (auto z = self->zone_core->begin (); z != self->zone_core->end ();) {
      auto it = config.sources.find (z->first);
      if (it == config.sources.end () || it->second.excludes.empty ()) {
        const guint gw = (guint) (z->second >> 32);
        const guint gh = (guint) (z->second & 0xFFFFFFFFu);
        std::fill (self->zone_scratch->begin (),
            self->zone_scratch->begin () + (size_t) gw * gh, 1);
        if ((*self->core)->set_zone_map (z->first, self->zone_scratch->data (),
                gw, gh)) {
          z = self->zone_core->erase (z);
          continue;
        }
        GST_WARNING_OBJECT (self, "failed to remove the excluded areas of "
            "source %u (%s)", z->first, (*self->core)->error ().c_str ());
      }
      ++z;
    }
    self->zone_grid->clear ();
    self->zone_maps->clear ();
    self->presence_published->clear ();
    {
      std::lock_guard<std::mutex> guard ((*self->link)->lock);
      (*self->link)->presence_zones.clear ();
    }
    *self->config = config;
    self->stats.config_reloads++;
    g_mutex_unlock (&self->lock);
    GST_INFO_OBJECT (self, "configuration reloaded from %s",
        path && path[0] ? path : "(none)");
  }

  gst_element_post_message (GST_ELEMENT (self),
      gst_message_new_element (GST_OBJECT (self),
          gst_structure_new ("nvdsevi-config-reloaded",
              "unique-id", G_TYPE_UINT, self->unique_id,
              "config-file", G_TYPE_STRING, path ? path : "",
              "success", G_TYPE_BOOLEAN, ok, NULL)));
  g_free (path);
}

/* Shades the cells of a source that are excluded from the analysis, for
 * recordings. nvdsosd fills rectangles but not polygons, and the cells are
 * what the detector really ignores, so each row of the grid is drawn as runs
 * of excluded cells. */
static void
gst_nvdsevigate_attach_excluded_areas (GstNvDsEviGate * self,
    NvDsBatchMeta * batch_meta, NvDsFrameMeta * frame_meta, guint source,
    guint width, guint height)
{
  auto it = self->zone_maps->find (source);
  NvDsDisplayMeta *display_meta = NULL;

  if (it == self->zone_maps->end ())
    return;
  const GstNvDsEviPresenceZones & zones = it->second;

  for (guint cy = 0; cy < zones.grid_h; cy++) {
    guint cx = 0;

    while (cx < zones.grid_w) {
      if (zones.mask[cy * zones.grid_w + cx]) {
        cx++;
        continue;
      }
      guint end = cx;
      while (end < zones.grid_w && !zones.mask[cy * zones.grid_w + end])
        end++;

      if (!display_meta ||
          display_meta->num_rects == MAX_ELEMENTS_IN_DISPLAY_META) {
        display_meta = nvds_acquire_display_meta_from_pool (batch_meta);
        nvds_add_display_meta_to_frame (frame_meta, display_meta);
      }
      NvOSD_RectParams *rect =
          &display_meta->rect_params[display_meta->num_rects++];
      const guint left = cx * zones.cell, top = cy * zones.cell;

      rect->left = left;
      rect->top = top;
      rect->width = MIN (end * zones.cell, width) - left;
      rect->height = MIN ((cy + 1) * zones.cell, height) - top;
      /* nvdsosd does not draw a rectangle without a border. */
      rect->border_width = 1;
      rect->border_color = (NvOSD_ColorParams) { 0.9, 0.0, 0.0, 0.3 };
      rect->has_bg_color = 1;
      rect->bg_color = (NvOSD_ColorParams) { 0.9, 0.0, 0.0, 0.3 };
      cx = end;
    }
  }
}

static GstFlowReturn
gst_nvdsevigate_transform_ip (GstBaseTransform * btrans, GstBuffer * inbuf)
{
  GstNvDsEviGate *self = GST_NVDSEVIGATE (btrans);
  GstMapInfo map;
  NvBufSurface *surf;
  NvDsBatchMeta *batch_meta;
  NvDsMetaList *l;
  GstStructure *stats_msg = NULL;
  std::vector<GstStructure *> source_msgs;
  std::vector<guint> pad_indexes;
  gboolean core_ok = TRUE;
  gboolean warn_shared = FALSE;
  gint64 t0, now;
  gdouble decide_ms;
  guint n = 0;

  if (self->reload_config)
    gst_nvdsevigate_reload_config (self);

  if (!self->enable)
    return GST_FLOW_OK;

  batch_meta = gst_buffer_get_nvds_batch_meta (inbuf);
  if (batch_meta == NULL) {
    GST_ELEMENT_ERROR (self, STREAM, FAILED,
        ("NvDsBatchMeta not found for input buffer."), (NULL));
    return GST_FLOW_ERROR;
  }
  if (!gst_buffer_map (inbuf, &map, GST_MAP_READ)) {
    GST_ELEMENT_ERROR (self, STREAM, FAILED,
        ("Failed to map the input buffer."), (NULL));
    return GST_FLOW_ERROR;
  }
  surf = (NvBufSurface *) map.data;

  nvds_set_input_system_timestamp (inbuf, GST_ELEMENT_NAME (self));
  t0 = g_get_monotonic_time ();

  g_mutex_lock (&self->lock);

  /* Find the nvdseviungate element downstream, and take what it reported. */
  {
    bool attached;

    gst_nvdsevigate_take_reports (self);
    {
      std::lock_guard<std::mutex> guard ((*self->link)->lock);
      attached = (*self->link)->attached;
    }
    if (!attached && self->link_retry == 0) {
      attached = gst_nvdsevi_link_offer (GST_BASE_TRANSFORM_SRC_PAD (btrans),
          self->link);
      if (attached)
        GST_INFO_OBJECT (self, "linked to an nvdseviungate element");
    }
    self->link_retry = attached ? 0 :
        (self->link_retry + 1) % LINK_RETRY_BATCHES;
    if (attached != (bool) self->linked) {
      /* Sources restart so that none sleeps on stale feedback. */
      for (auto & s : *self->sources)
        s.second.reset ();
      self->linked = attached;
    }
    if (self->mode == 1 && !attached && !self->warned_no_ungate) {
      self->warned_no_ungate = TRUE;
      GST_WARNING_OBJECT (self, "mode=1 needs an nvdseviungate element after "
          "the inference element; none answered, frames are only marked");
    }
  }

  /* Pass 1: collect the frames the detector can analyse. */
  self->inputs->clear ();
  self->input_index->clear ();
  for (l = batch_meta->frame_meta_list; l != NULL; l = l->next, n++) {
    NvDsFrameMeta *frame_meta = (NvDsFrameMeta *) l->data;
    const guint source = frame_meta->pad_index;
    evi::StateConfig cfg;
    guint threshold, noise_factor;
    const GstNvDsEviSourceConfig *src = gst_nvdsevigate_source_config (self,
        source, &cfg, &threshold, &noise_factor);
    gint index = INDEX_UNSUPPORTED;

    if (src && !src->enable) {
      index = INDEX_DISABLED;
    } else if (frame_meta->batch_id < surf->numFilled &&
        source < self->max_sources &&
        self->inputs->size () < self->max_sources) {
      const NvBufSurfaceParams *params =
          &surf->surfaceList[frame_meta->batch_id];

      if (gst_nvdsevigate_surface_supported (self, surf, params) &&
          (!src || src->excludes.empty () ||
              gst_nvdsevigate_update_zones (self, source, src,
                  params->planeParams.width[0],
                  params->planeParams.height[0]))) {
        const guint64 t_ms = GST_CLOCK_TIME_IS_VALID (frame_meta->buf_pts) ?
            frame_meta->buf_pts / GST_MSECOND : (guint64) (t0 / 1000);
        const evi::Prepare p = (*self->sources)[source].prepare (cfg, t_ms);
        evi::FrameInput in;

        in.luma = (const uint8_t *) params->dataPtr +
            params->planeParams.offset[0];
        in.pitch = params->planeParams.pitch[0];
        in.width = params->planeParams.width[0];
        in.height = params->planeParams.height[0];
        in.slot = source;
        in.alpha_q16 = p.alpha_q16;
        in.dt_ms = p.dt_ms;
        in.absorb_ms = p.absorb_ms;
        in.flags = (p.reset ? evi::kFrameReset : 0) |
            (p.learn_all ? evi::kFrameLearnAll : 0) |
            (self->offset_exclude_masked ? evi::kFrameOffsetZoneOnly : 0);
        in.threshold = threshold;
        in.noise_factor = noise_factor;
        index = (gint) self->inputs->size ();
        self->inputs->push_back (in);
      }
    }
    self->input_index->push_back (index);

    /* Tell the ungate element where objects of this source count, and where
     * the change detector can see them move. */
    {
      const gboolean as_exit = (src &&
          (src->set & NVDSEVI_SET_EXCLUSION_AS_EXIT)) ?
          src->exclusion_as_exit : self->exclusion_as_exit;
      const guint wanted = !self->zone_maps->count (source) ? PRESENCE_NONE :
          as_exit ? PRESENCE_AS_EXIT :
          cfg.static_interval > 0 ? PRESENCE_CELLS : PRESENCE_NONE;
      auto pub = self->presence_published->find (source);

      if (pub == self->presence_published->end () || pub->second != wanted) {
        {
          std::lock_guard<std::mutex> guard ((*self->link)->lock);
          if (wanted != PRESENCE_NONE) {
            GstNvDsEviPresenceZones & zones =
                (*self->link)->presence_zones[source];

            zones = (*self->zone_maps)[source];
            zones.as_exit = wanted == PRESENCE_AS_EXIT;
          } else {
            (*self->link)->presence_zones.erase (source);
          }
        }
        (*self->presence_published)[source] = wanted;
        /* Reports made with the previous cells may have missed an object
         * that cannot be seen moving. */
        auto state = self->sources->find (source);
        if (state != self->sources->end ())
          state->second.restart_static ();
      }
    }
  }

  /* Run the detector on the whole batch. */
  self->results->resize (self->inputs->size ());
  if (!self->inputs->empty () &&
      !(*self->core)->process (self->inputs->data (),
          (uint32_t) self->inputs->size (), self->results->data ())) {
    GST_WARNING_OBJECT (self, "change detector failed (%s); marking the "
        "batch for inference", (*self->core)->error ().c_str ());
    core_ok = FALSE;
    for (auto & s : *self->sources)
      s.second.reset ();
  }

  /* Pass 2: decide and attach the metadata. */
  decide_ms = gst_nvdsevi_system_time_ms ();
  n = 0;
  self->infer_flags->clear ();
  self->metas->clear ();
  for (l = batch_meta->frame_meta_list; l != NULL; l = l->next, n++) {
    NvDsFrameMeta *frame_meta = (NvDsFrameMeta *) l->data;
    const gint index = (*self->input_index)[n];
    const evi::FrameResult *r =
        (index >= 0 && core_ok) ? &(*self->results)[index] : NULL;
    evi::SourceState & state = (*self->sources)[frame_meta->pad_index];
    evi::StateConfig cfg;
    guint threshold, noise_factor;
    evi::Decision d;

    gst_nvdsevigate_source_config (self, frame_meta->pad_index, &cfg,
        &threshold, &noise_factor);
    if (index == INDEX_DISABLED) {
      d.infer = true;
      d.reason = evi::Reason::DISABLED;
      d.state = evi::State::ACTIVE;
      d.wake = false;
      self->stats.frames_disabled++;
    } else {
      d = state.update (cfg, r);
    }

    NvDsEviMeta *meta = gst_nvdsevigate_attach_meta (self, batch_meta,
        frame_meta, d, r,
        index == INDEX_DISABLED ? 0 : state.frames_since_infer (),
        index == INDEX_DISABLED ? 0 : state.sequence (), state.epoch (),
        state.now (), decide_ms,
        index >= 0 ? (*self->inputs)[index].width : 0,
        index >= 0 ? (*self->inputs)[index].height : 0);
    self->infer_flags->push_back (d.infer);
    pad_indexes.push_back (frame_meta->pad_index);
    self->metas->push_back (meta);
    if (self->debug_overlay) {
      auto src_it = self->config->sources.find (frame_meta->pad_index);

      const gboolean has_src = src_it != self->config->sources.end ();
      const gboolean as_exit = (has_src &&
          (src_it->second.set & NVDSEVI_SET_EXCLUSION_AS_EXIT)) ?
          src_it->second.exclusion_as_exit : self->exclusion_as_exit;

      gst_nvdsevigate_attach_overlay (batch_meta, frame_meta, meta,
          has_src ? (guint) src_it->second.excludes.size () : 0, as_exit,
          self->mode == 1 && self->linked);
      if (index >= 0)
        gst_nvdsevigate_attach_excluded_areas (self, batch_meta, frame_meta,
            frame_meta->pad_index, (*self->inputs)[index].width,
            (*self->inputs)[index].height);
    }

    self->stats.frames++;
    if (d.infer)
      self->stats.frames_infer++;
    else
      self->stats.frames_skip++;
    {
      auto found = self->per_source->find (frame_meta->pad_index);
      const guint64 t_ms = GST_CLOCK_TIME_IS_VALID (frame_meta->buf_pts) ?
          frame_meta->buf_pts / GST_MSECOND : (guint64) (t0 / 1000);

      if (found == self->per_source->end ()) {
        GstNvDsEviSourceStats fresh;

        memset (&fresh, 0, sizeof (fresh));
        fresh.last_ms = G_MAXUINT64;
        found = self->per_source->emplace (frame_meta->pad_index, fresh).first;
      }
      GstNvDsEviSourceStats & ps = found->second;

      ps.source_id = frame_meta->source_id;
      ps.frames++;
      if (d.infer)
        ps.frames_infer++;
      else
        ps.frames_skip++;
      if ((guint) d.reason < GST_NVDSEVI_NUM_REASONS) {
        ps.frames_reason[(guint) d.reason]++;
        if (d.wake)
          ps.wakes_reason[(guint) d.reason]++;
      }
      if (d.wake)
        ps.wake_events++;
      /* The time since the previous frame counts for the state the source
       * is left in; a step back or a long gap is not stream time. */
      if (ps.last_ms != G_MAXUINT64 && t_ms > ps.last_ms &&
          t_ms - ps.last_ms <= MAX_FRAME_GAP_MS &&
          (guint) d.state < GST_NVDSEVI_NUM_STATES)
        ps.state_ms[(guint) d.state] += t_ms - ps.last_ms;
      ps.last_ms = t_ms;
      ps.last_frame_num = frame_meta->frame_num;
      ps.last_ntp = frame_meta->ntp_timestamp;
      ps.state = (guint) d.state;
      if (r)
        ps.brightness = r->brightness;
      ps.heartbeat_ms = index == INDEX_DISABLED ? 0 : state.heartbeat_ms (cfg);
      meta->heartbeat_ms = (guint) ps.heartbeat_ms;

      /* Activity: the source is not idle. A disabled source has none. */
      const gboolean active = index != INDEX_DISABLED &&
          d.state != evi::State::IDLE;
      if (active && !ps.active) {
        GstStructure *st = gst_nvdsevigate_activity_structure (self,
            frame_meta->pad_index, &ps, TRUE,
            (guint) d.reason < GST_NVDSEVI_NUM_REASONS ?
            reason_fields[(guint) d.reason] : "");

        meta->event = NVDS_EVI_EVENT_ACTIVITY_START;
        ps.active = TRUE;
        ps.active_since_ms = t_ms;
        ps.period_infer = 0;
        ps.period_epoch = state.epoch ();
        /* The object a heartbeat found was reported just before the period
         * it starts, and may be the only one of the period. */
        ps.period_objects = state.object_held (cfg);
        if (st)
          source_msgs.push_back (st);
      } else if (!active && ps.active) {
        const gboolean disabled = index == INDEX_DISABLED;

        meta->event = NVDS_EVI_EVENT_ACTIVITY_END;
        gst_nvdsevigate_end_activity (self, frame_meta->pad_index, &ps,
            disabled ? "disabled" : "idle",
            !disabled || !state.results_pending (), &source_msgs);
      }
      if (active && d.infer)
        ps.period_infer++;
      ps.epoch = state.epoch ();
    }
    if (d.reason == evi::Reason::FAILSAFE) {
      self->stats.frames_failsafe++;
      if (index == INDEX_UNSUPPORTED && !self->warned_unsupported) {
        self->warned_unsupported = TRUE;
        GST_WARNING_OBJECT (self, "source %u cannot be analysed (memory type "
            "%d, gpu-id %u, pad index beyond max-sources, or unsupported "
            "format); its frames are always marked for inference",
            frame_meta->pad_index, (int) surf->memType, surf->gpuId);
      }
    }
    if (d.wake)
      self->stats.wake_events++;
    if (d.reason == evi::Reason::GLOBAL_CHANGE)
      self->stats.global_changes++;

    GST_LOG_OBJECT (self, "source %u frame %d: infer=%d reason=%s state=%s "
        "changed=%u raw=%u offset=%d pts=%" GST_TIME_FORMAT,
        frame_meta->pad_index, frame_meta->frame_num, d.infer,
        evi::reason_name (d.reason), evi::state_name (d.state),
        r ? r->changed_cells : 0, r ? r->raw_cells : 0, r ? r->offset : 0,
        GST_TIME_ARGS (frame_meta->buf_pts));
  }

  /* Hide the frames that do not need inference from the inference element.
   * Only with an nvdseviungate element downstream to bring them back. */
  if (self->mode == 1 && self->linked && !(gst_buffer_is_writable (inbuf) &&
          gst_buffer_is_all_memory_writable (inbuf))) {
    /* Another branch holds the same buffer (a tee before this element), or
     * only its memory, which is where the surface list is. Moving its frames
     * would change the batch that branch sees. The frames are marked only,
     * and all of them are inferred.
     * A shallow copy of a buffer from a pool, as those of nvstreammux, holds
     * the buffer too; one of a buffer without a pool, or a new buffer made
     * with the memory, does not. The buffer is checked first: a branch takes
     * the memory before it lets go of the buffer. */
    self->stats.batches_shared++;
    if (!self->warned_shared) {
      self->warned_shared = TRUE;
      warn_shared = TRUE;
    }
  } else if (self->mode == 1 && self->linked) {
    const guint hidden = gst_nvdsevi_batch_compact (surf, batch_meta,
        *self->infer_flags);

    if (hidden > 0) {
      for (size_t i = 0; i < self->metas->size (); i++) {
        if ((*self->infer_flags)[i])
          continue;
        (*self->metas)[i]->gated = TRUE;
        (*self->per_source)[pad_indexes[i]].frames_gated++;
      }
      self->stats.frames_gated += hidden;
      self->stats.batches_compacted++;
    }
  }

  now = g_get_monotonic_time ();
  self->stats.batches++;
  self->stats.gate_us_sum += (gdouble) (now - t0);
  if ((gdouble) (now - t0) > self->stats.gate_us_max)
    self->stats.gate_us_max = (gdouble) (now - t0);
  if (self->stats_interval > 0 &&
      now - self->last_stats_time >=
      (gint64) self->stats_interval * G_USEC_PER_SEC) {
    self->last_stats_time = now;
    stats_msg = gst_nvdsevigate_stats_structure (self);
    if (self->source_stats) {
      self->stats_pending->clear ();
      for (const auto & kv : *self->per_source)
        self->stats_pending->push_back (kv.first);
    }
  }
  /* A limited number per buffer; the rest goes with the next buffers. The
   * activity messages of the buffer are already in source_msgs. */
  while (!self->stats_pending->empty () &&
      source_msgs.size () < MAX_SOURCE_MESSAGES) {
    const guint pad_index = self->stats_pending->back ();
    auto found = self->per_source->find (pad_index);

    self->stats_pending->pop_back ();
    if (found != self->per_source->end ())
      source_msgs.push_back (gst_nvdsevigate_source_stats_structure (self,
              pad_index, &found->second));
  }
  g_mutex_unlock (&self->lock);

  nvds_set_output_system_timestamp (inbuf, GST_ELEMENT_NAME (self));
  gst_buffer_unmap (inbuf, &map);

  /* Messages are posted without the lock: a synchronous bus handler of the
   * application may read or set properties of this element. */
  if (warn_shared)
    GST_ELEMENT_WARNING (self, STREAM, FAILED,
        ("The buffer is shared with another branch of the pipeline; "
            "frames are marked but not hidden from the inference element."),
        ("Put the tee after nvdseviungate, or give each branch its own "
            "stream muxer."));
  if (stats_msg)
    gst_element_post_message (GST_ELEMENT (self),
        gst_message_new_element (GST_OBJECT (self), stats_msg));
  for (GstStructure * st : source_msgs)
    gst_element_post_message (GST_ELEMENT (self),
        gst_message_new_element (GST_OBJECT (self), st));

  return GST_FLOW_OK;
}
