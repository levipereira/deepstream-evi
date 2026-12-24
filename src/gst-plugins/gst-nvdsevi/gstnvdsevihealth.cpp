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
 * @file gstnvdsevihealth.cpp
 * @brief nvdsevihealth: camera health element of Adaptive EVI.
 *
 * Looks at each source of a batched NVMM buffer a few times per second and
 * reports black, white, covered and frozen pictures, and sources that stop
 * delivering frames, as metadata on every frame and as bus messages. It
 * reports only: buffers are never dropped, delayed or modified, and nothing
 * that nvdsevigate decides depends on it.
 */

#include <algorithm>
#include <cstring>
#include <string>

#include <gst/video/video.h>

#include "gstnvdsevihealth.h"
#include "gstnvdsevi_surface.h"
#include "gst-nvdsevimessage.h"

#include "gstnvdsmeta.h"
#include "gst-nvevent.h"
#include "nvbufsurface.h"
#include "nvds_latency_meta.h"

GST_DEBUG_CATEGORY_STATIC (gst_nvdsevihealth_debug);
#define GST_CAT_DEFAULT gst_nvdsevihealth_debug

enum
{
  SIGNAL_RELOAD_CONFIG,
  SIGNAL_RESET_BASELINE,
  LAST_SIGNAL
};

static guint gst_nvdsevihealth_signals[LAST_SIGNAL] = { 0 };

/* Custom downstream events that ask for a configuration reload. The first one
 * is shared with nvdsevigate; if it names a file, that is a file of the gate.
 * An optional "config-file" string field of the second changes the file. */
#define GST_NVDSEVI_RELOAD_EVENT "nvdsevi-reload-config"
#define GST_NVDSEVIHEALTH_RELOAD_EVENT "nvdsevi-health-reload-config"

enum
{
  PROP_0,
  PROP_UNIQUE_ID,
  PROP_GPU_DEVICE_ID,
  PROP_ENABLE,
  PROP_CONFIG_FILE,
  PROP_INTERVAL_MS,
  PROP_MAX_SOURCES,
  PROP_MAX_CELLS,
  PROP_CELL_SIZE,
  PROP_BLACK_LEVEL,
  PROP_BLACK_MS,
  PROP_WHITE_LEVEL,
  PROP_WHITE_MS,
  PROP_COVERED_RATIO,
  PROP_COVERED_MS,
  PROP_FROZEN_MAX_CELLS,
  PROP_FROZEN_MS,
  PROP_SIGNAL_TIMEOUT_MS,
  PROP_CLEAR_MS,
  PROP_LEARN_MS,
  PROP_BASELINE_TAU_MS,
  PROP_HEALTH_EVENTS,
  PROP_DEBUG_OVERLAY,
  PROP_STATS_INTERVAL,
  PROP_SOURCE_STATS,
  PROP_STATS
};

#define DEFAULT_UNIQUE_ID 32
#define DEFAULT_GPU_ID 0
#define DEFAULT_ENABLE TRUE
#define DEFAULT_INTERVAL_MS 500
#define DEFAULT_MAX_SOURCES 256
#define DEFAULT_MAX_CELLS 8192
#define DEFAULT_CELL_SIZE 16
#define DEFAULT_BLACK_LEVEL 24
#define DEFAULT_BLACK_MS 5000
#define DEFAULT_WHITE_LEVEL 230
#define DEFAULT_WHITE_MS 5000
#define DEFAULT_COVERED_RATIO 0.25
#define DEFAULT_COVERED_MS 3000
#define DEFAULT_FROZEN_MAX_CELLS 0
#define DEFAULT_FROZEN_MS 10000
#define DEFAULT_SIGNAL_TIMEOUT_MS 10000
#define DEFAULT_CLEAR_MS 5000
#define DEFAULT_LEARN_MS 60000
#define DEFAULT_BASELINE_TAU_MS 3600000
#define DEFAULT_HEALTH_EVENTS TRUE
#define DEFAULT_DEBUG_OVERLAY FALSE
#define DEFAULT_STATS_INTERVAL 0
#define DEFAULT_SOURCE_STATS FALSE

/* Values of input_index for frames that are not analysed. */
#define INDEX_NOT_ANALYSED (-1)

/* "nvdsevi-health-source-stats" messages posted per buffer. */
#define MAX_SOURCE_MESSAGES 64

/* How often the watchdog looks, and the time without buffers after which it
 * takes the wall clock into account. */
#define WATCHDOG_PERIOD_US (500 * G_TIME_SPAN_MILLISECOND)
#define WATCHDOG_IDLE_MS 1000

/* Where the overlay goes: below the two lines of nvdsevigate. */
#define OVERLAY_Y 70

#define GST_CAPS_FEATURE_MEMORY_NVMM "memory:NVMM"

static GstStaticPadTemplate gst_nvdsevihealth_sink_template =
GST_STATIC_PAD_TEMPLATE ("sink",
    GST_PAD_SINK,
    GST_PAD_ALWAYS,
    GST_STATIC_CAPS (GST_VIDEO_CAPS_MAKE_WITH_FEATURES
        (GST_CAPS_FEATURE_MEMORY_NVMM, "{ NV12, I420, RGBA }")));

static GstStaticPadTemplate gst_nvdsevihealth_src_template =
GST_STATIC_PAD_TEMPLATE ("src",
    GST_PAD_SRC,
    GST_PAD_ALWAYS,
    GST_STATIC_CAPS (GST_VIDEO_CAPS_MAKE_WITH_FEATURES
        (GST_CAPS_FEATURE_MEMORY_NVMM, "{ NV12, I420, RGBA }")));

#define gst_nvdsevihealth_parent_class parent_class
G_DEFINE_TYPE (GstNvDsEviHealth, gst_nvdsevihealth, GST_TYPE_BASE_TRANSFORM);

typedef std::vector<GstStructure *> Messages;

static const evi::Problem all_problems[] = {
  evi::Problem::BLACK, evi::Problem::WHITE, evi::Problem::COVERED,
  evi::Problem::FROZEN, evi::Problem::NO_SIGNAL
};

G_STATIC_ASSERT (NVDS_EVI_HEALTH_BLACK ==
    evi::problem_bit (evi::Problem::BLACK));
G_STATIC_ASSERT (NVDS_EVI_HEALTH_WHITE ==
    evi::problem_bit (evi::Problem::WHITE));
G_STATIC_ASSERT (NVDS_EVI_HEALTH_COVERED ==
    evi::problem_bit (evi::Problem::COVERED));
G_STATIC_ASSERT (NVDS_EVI_HEALTH_FROZEN ==
    evi::problem_bit (evi::Problem::FROZEN));
G_STATIC_ASSERT (NVDS_EVI_HEALTH_NO_SIGNAL ==
    evi::problem_bit (evi::Problem::NO_SIGNAL));

static void gst_nvdsevihealth_set_property (GObject * object, guint prop_id,
    const GValue * value, GParamSpec * pspec);
static void gst_nvdsevihealth_get_property (GObject * object, guint prop_id,
    GValue * value, GParamSpec * pspec);
static void gst_nvdsevihealth_finalize (GObject * object);
static GstStateChangeReturn gst_nvdsevihealth_change_state (GstElement *
    element, GstStateChange transition);
static gboolean gst_nvdsevihealth_start (GstBaseTransform * btrans);
static gboolean gst_nvdsevihealth_stop (GstBaseTransform * btrans);
static gboolean gst_nvdsevihealth_sink_event (GstBaseTransform * btrans,
    GstEvent * event);
static GstFlowReturn gst_nvdsevihealth_generate_output (GstBaseTransform *
    btrans, GstBuffer ** outbuf);
static GstFlowReturn gst_nvdsevihealth_transform_ip (GstBaseTransform *
    btrans, GstBuffer * inbuf);
static void gst_nvdsevihealth_request_reload (GstNvDsEviHealth * self);
static void gst_nvdsevihealth_reset_baseline (GstNvDsEviHealth * self,
    guint source);

static void
gst_nvdsevihealth_class_init (GstNvDsEviHealthClass * klass)
{
  GObjectClass *gobject_class = (GObjectClass *) klass;
  GstElementClass *gstelement_class = (GstElementClass *) klass;
  GstBaseTransformClass *gstbasetransform_class =
      (GstBaseTransformClass *) klass;
  const GParamFlags rw_ready = (GParamFlags) (G_PARAM_READWRITE |
      G_PARAM_STATIC_STRINGS | GST_PARAM_MUTABLE_READY);
  const GParamFlags rw_playing = (GParamFlags) (G_PARAM_READWRITE |
      G_PARAM_STATIC_STRINGS | GST_PARAM_MUTABLE_PLAYING);

  GST_DEBUG_CATEGORY_INIT (gst_nvdsevihealth_debug, "nvdsevihealth", 0,
      "Adaptive EVI camera health");

  /* Indicates we want to use DS buf api */
  g_setenv ("DS_NEW_BUFAPI", "1", TRUE);

  gobject_class->set_property =
      GST_DEBUG_FUNCPTR (gst_nvdsevihealth_set_property);
  gobject_class->get_property =
      GST_DEBUG_FUNCPTR (gst_nvdsevihealth_get_property);
  gobject_class->finalize = GST_DEBUG_FUNCPTR (gst_nvdsevihealth_finalize);

  gstelement_class->change_state =
      GST_DEBUG_FUNCPTR (gst_nvdsevihealth_change_state);

  gstbasetransform_class->start = GST_DEBUG_FUNCPTR (gst_nvdsevihealth_start);
  gstbasetransform_class->stop = GST_DEBUG_FUNCPTR (gst_nvdsevihealth_stop);
  gstbasetransform_class->sink_event =
      GST_DEBUG_FUNCPTR (gst_nvdsevihealth_sink_event);
  gstbasetransform_class->generate_output =
      GST_DEBUG_FUNCPTR (gst_nvdsevihealth_generate_output);
  gstbasetransform_class->transform_ip =
      GST_DEBUG_FUNCPTR (gst_nvdsevihealth_transform_ip);

  g_object_class_install_property (gobject_class, PROP_UNIQUE_ID,
      g_param_spec_uint ("unique-id", "Unique ID",
          "Unique ID for the element, written to the metadata it attaches",
          0, G_MAXUINT, DEFAULT_UNIQUE_ID, rw_ready));

  g_object_class_install_property (gobject_class, PROP_GPU_DEVICE_ID,
      g_param_spec_uint ("gpu-id", "Set GPU Device ID",
          "Set GPU Device ID", 0, G_MAXUINT, DEFAULT_GPU_ID, rw_ready));

  g_object_class_install_property (gobject_class, PROP_ENABLE,
      g_param_spec_boolean ("enable", "Enable",
          "Enable the element. When disabled, buffers pass through untouched, "
          "no metadata is attached and reported problems end", DEFAULT_ENABLE,
          rw_playing));

  g_object_class_install_property (gobject_class, PROP_CONFIG_FILE,
      g_param_spec_string ("config-file", "Configuration file",
          "Path of a configuration file: YAML if it ends in .yml or .yaml, "
          "a key file otherwise. Its [property] group sets element "
          "properties and overrides the ones set on the element; [source-N] "
          "groups override them for the source with pad index N and list the "
          "areas of its picture to ignore. Setting it while playing reloads "
          "the file. It is not the file of nvdsevigate, which has other keys",
          NULL, rw_playing));

  g_object_class_install_property (gobject_class, PROP_INTERVAL_MS,
      g_param_spec_uint ("interval-ms", "Analysis interval",
          "Time in milliseconds between two analysed frames of a source. A "
          "source with a problem, or that may have one, is analysed on every "
          "frame. 0 analyses every frame of every source", 0, 60000,
          DEFAULT_INTERVAL_MS, rw_playing));

  g_object_class_install_property (gobject_class, PROP_MAX_SOURCES,
      g_param_spec_uint ("max-sources", "Maximum sources",
          "Number of sources (stream pad indexes) whose picture is analysed. "
          "Of the sources beyond it only the signal is watched",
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

  g_object_class_install_property (gobject_class, PROP_BLACK_LEVEL,
      g_param_spec_uint ("black-level", "Black level",
          "The picture is black when 98% of its cells have a mean luma below "
          "this level. Limited range video black is 16. 0 disables", 0, 255,
          DEFAULT_BLACK_LEVEL, rw_playing));

  g_object_class_install_property (gobject_class, PROP_BLACK_MS,
      g_param_spec_uint ("black-ms", "Black time",
          "Time in milliseconds the picture must be black to be reported. "
          "0 disables", 0, G_MAXUINT, DEFAULT_BLACK_MS, rw_playing));

  g_object_class_install_property (gobject_class, PROP_WHITE_LEVEL,
      g_param_spec_uint ("white-level", "White level",
          "The picture is white when 98% of its cells have a mean luma of at "
          "least this level. Limited range video white is 235. 0 disables", 0,
          255, DEFAULT_WHITE_LEVEL, rw_playing));

  g_object_class_install_property (gobject_class, PROP_WHITE_MS,
      g_param_spec_uint ("white-ms", "White time",
          "Time in milliseconds the picture must be white to be reported. "
          "0 disables", 0, G_MAXUINT, DEFAULT_WHITE_MS, rw_playing));

  g_object_class_install_property (gobject_class, PROP_COVERED_RATIO,
      g_param_spec_double ("covered-ratio", "Covered ratio",
          "The camera is covered when the sharpness of the picture drops "
          "within a few seconds below this fraction of what is usual for the "
          "camera. 0 disables", 0.0, 1.0, DEFAULT_COVERED_RATIO, rw_playing));

  g_object_class_install_property (gobject_class, PROP_COVERED_MS,
      g_param_spec_uint ("covered-ms", "Covered time",
          "Time in milliseconds the camera must be covered to be reported. "
          "0 disables", 0, G_MAXUINT, DEFAULT_COVERED_MS, rw_playing));

  g_object_class_install_property (gobject_class, PROP_FROZEN_MAX_CELLS,
      g_param_spec_uint ("frozen-max-cells", "Frozen maximum cells",
          "Cells that may differ between two pictures that count as the same "
          "one, for a clock drawn on a frozen picture. An exclude-<label> "
          "area in the configuration file is the better way", 0, G_MAXUINT,
          DEFAULT_FROZEN_MAX_CELLS, rw_playing));

  g_object_class_install_property (gobject_class, PROP_FROZEN_MS,
      g_param_spec_uint ("frozen-ms", "Frozen time",
          "Time in milliseconds the picture must stay exactly the same to be "
          "reported as frozen. The noise of a camera changes the picture even "
          "if nothing moves; a synthetic picture that repeats exactly is "
          "reported. 0 disables", 0, G_MAXUINT, DEFAULT_FROZEN_MS,
          rw_playing));

  g_object_class_install_property (gobject_class, PROP_SIGNAL_TIMEOUT_MS,
      g_param_spec_uint ("signal-timeout-ms", "Signal timeout",
          "Time in milliseconds without frames after which a source that was "
          "delivering them is reported as without signal, measured with the "
          "timestamps of the other sources, or with the wall clock when no "
          "source delivers anything. A source that ends or is removed is not "
          "reported. 0 disables", 0, G_MAXUINT, DEFAULT_SIGNAL_TIMEOUT_MS,
          rw_playing));

  g_object_class_install_property (gobject_class, PROP_CLEAR_MS,
      g_param_spec_uint ("clear-ms", "Clear time",
          "Time in milliseconds without the condition after which a problem "
          "ends", 0, G_MAXUINT, DEFAULT_CLEAR_MS, rw_playing));

  g_object_class_install_property (gobject_class, PROP_LEARN_MS,
      g_param_spec_uint ("learn-ms", "Learning time",
          "Time in milliseconds a new source is observed to learn its usual "
          "sharpness, before it can be reported as covered", 0, G_MAXUINT,
          DEFAULT_LEARN_MS, rw_playing));

  g_object_class_install_property (gobject_class, PROP_BASELINE_TAU_MS,
      g_param_spec_uint ("baseline-tau-ms", "Baseline time constant",
          "Time constant in milliseconds with which the usual sharpness "
          "follows the scene", 1, G_MAXUINT, DEFAULT_BASELINE_TAU_MS,
          rw_playing));

  g_object_class_install_property (gobject_class, PROP_HEALTH_EVENTS,
      g_param_spec_boolean ("health-events", "Health events",
          "Post an \"nvdsevi-health\" element message when a problem of a "
          "source starts and when it ends. Can be set per source in the "
          "configuration file", DEFAULT_HEALTH_EVENTS, rw_playing));

  g_object_class_install_property (gobject_class, PROP_DEBUG_OVERLAY,
      g_param_spec_boolean ("debug-overlay", "Debug overlay",
          "Attach display metadata with the problems and the measurements of "
          "the source, to be drawn by nvdsosd", DEFAULT_DEBUG_OVERLAY,
          rw_playing));

  g_object_class_install_property (gobject_class, PROP_STATS_INTERVAL,
      g_param_spec_uint ("stats-interval", "Statistics interval",
          "Interval in seconds between \"nvdsevi-health-stats\" element "
          "messages on the bus. 0 disables the messages", 0, G_MAXUINT,
          DEFAULT_STATS_INTERVAL, rw_playing));

  g_object_class_install_property (gobject_class, PROP_SOURCE_STATS,
      g_param_spec_boolean ("source-stats", "Statistics per source",
          "Post an \"nvdsevi-health-source-stats\" element message for every "
          "source each stats-interval seconds and when the source ends: "
          "its measurements, and how often and for how long it had each "
          "problem", DEFAULT_SOURCE_STATS, rw_playing));

  g_object_class_install_property (gobject_class, PROP_STATS,
      g_param_spec_boxed ("stats", "Statistics",
          "Counters since start: batches, batches-analysed, frames, "
          "frames-analysed, frames-failed, config-reloads, health-us-avg, "
          "health-us-max, analysis-us-avg; and sources, "
          "sources-with-problems at present",
          GST_TYPE_STRUCTURE,
          (GParamFlags) (G_PARAM_READABLE | G_PARAM_STATIC_STRINGS)));

  /**
   * GstNvDsEviHealth::reload-config:
   *
   * Reads the configuration file again on the next buffer. Per-source
   * settings and excluded areas are replaced; what was learned and the
   * problems of the sources are kept. If the file is invalid a warning is
   * posted and the previous settings stay in effect.
   */
  gst_nvdsevihealth_signals[SIGNAL_RELOAD_CONFIG] =
      g_signal_new_class_handler ("reload-config", G_TYPE_FROM_CLASS (klass),
      (GSignalFlags) (G_SIGNAL_RUN_LAST | G_SIGNAL_ACTION),
      G_CALLBACK (gst_nvdsevihealth_request_reload), NULL, NULL, NULL,
      G_TYPE_NONE, 0);

  /**
   * GstNvDsEviHealth::reset-baseline:
   * @source_id: pad index of the source; G_MAXUINT for all of them
   *
   * Learns the usual sharpness of the source again, after the camera was
   * pointed somewhere else on purpose.
   */
  gst_nvdsevihealth_signals[SIGNAL_RESET_BASELINE] =
      g_signal_new_class_handler ("reset-baseline", G_TYPE_FROM_CLASS (klass),
      (GSignalFlags) (G_SIGNAL_RUN_LAST | G_SIGNAL_ACTION),
      G_CALLBACK (gst_nvdsevihealth_reset_baseline), NULL, NULL, NULL,
      G_TYPE_NONE, 1, G_TYPE_UINT);

  gst_element_class_add_pad_template (gstelement_class,
      gst_static_pad_template_get (&gst_nvdsevihealth_src_template));
  gst_element_class_add_pad_template (gstelement_class,
      gst_static_pad_template_get (&gst_nvdsevihealth_sink_template));

  gst_element_class_set_details_simple (gstelement_class,
      "Adaptive EVI camera health",
      "Filter/Analyzer/Video",
      "Reports black, white, covered and frozen pictures and sources without "
      "signal",
      "Levi Pereira");
}

static void
gst_nvdsevihealth_init (GstNvDsEviHealth * self)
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
  self->stats_interval = DEFAULT_STATS_INTERVAL;
  self->source_stats = DEFAULT_SOURCE_STATS;
  self->health_events = DEFAULT_HEALTH_EVENTS;
  self->debug_overlay = DEFAULT_DEBUG_OVERLAY;
  self->config_file = NULL;
  new (&self->health_config) evi::HealthConfig ();
  self->health_config.interval_ms = DEFAULT_INTERVAL_MS;
  self->health_config.black_level = DEFAULT_BLACK_LEVEL;
  self->health_config.black_ms = DEFAULT_BLACK_MS;
  self->health_config.white_level = DEFAULT_WHITE_LEVEL;
  self->health_config.white_ms = DEFAULT_WHITE_MS;
  self->health_config.covered_ratio = DEFAULT_COVERED_RATIO;
  self->health_config.covered_ms = DEFAULT_COVERED_MS;
  self->health_config.frozen_max_cells = DEFAULT_FROZEN_MAX_CELLS;
  self->health_config.frozen_ms = DEFAULT_FROZEN_MS;
  self->health_config.signal_timeout_ms = DEFAULT_SIGNAL_TIMEOUT_MS;
  self->health_config.clear_ms = DEFAULT_CLEAR_MS;
  self->health_config.learn_ms = DEFAULT_LEARN_MS;
  self->health_config.baseline_tau_ms = DEFAULT_BASELINE_TAU_MS;

  g_mutex_init (&self->lock);
  g_cond_init (&self->watchdog_cond);
  self->core = new std::unique_ptr<evi::HealthCore> ();
  self->sources = new std::map<guint, GstNvDsEviHealthSource> ();
  self->watch = new evi::SignalWatch ();
  self->inputs = new std::vector<evi::HealthInput> ();
  self->results = new std::vector<evi::HealthResult> ();
  self->input_index = new std::vector<gint> ();
  self->config = new GstNvDsEviHealthConfig ();
  self->core_config = new evi::CoreConfig ();
  self->zone_grid = new std::unordered_map<guint, guint64> ();
  self->zone_scratch = new std::vector<guint8> ();
  self->stats_pending = new std::vector<guint> ();
  self->watchdog = NULL;
  self->playing = FALSE;
  self->running = FALSE;
  self->reload_config = FALSE;
  memset (&self->stats, 0, sizeof (self->stats));
}

static void
gst_nvdsevihealth_finalize (GObject * object)
{
  GstNvDsEviHealth *self = GST_NVDSEVIHEALTH (object);

  delete self->core;
  delete self->sources;
  delete self->watch;
  delete self->inputs;
  delete self->results;
  delete self->input_index;
  delete self->config;
  delete self->core_config;
  delete self->zone_grid;
  delete self->zone_scratch;
  delete self->stats_pending;
  g_free (self->config_file);
  g_cond_clear (&self->watchdog_cond);
  g_mutex_clear (&self->lock);

  G_OBJECT_CLASS (parent_class)->finalize (object);
}

/* Posts and clears @a msgs. Never called with the element lock held. */
static void
gst_nvdsevihealth_post (GstNvDsEviHealth * self, Messages & msgs)
{
  for (GstStructure * st : msgs)
    gst_element_post_message (GST_ELEMENT (self),
        gst_message_new_element (GST_OBJECT (self), st));
  msgs.clear ();
}

static GstStructure *
gst_nvdsevihealth_stats_structure (GstNvDsEviHealth * self)
{
  const GstNvDsEviHealthStats *s = &self->stats;
  guint with_problems = 0;

  for (const auto & kv : *self->sources)
    with_problems += kv.second.state.problems () != 0;

  return gst_structure_new ("nvdsevi-health-stats",
      "unique-id", G_TYPE_UINT, self->unique_id,
      "batches", G_TYPE_UINT64, s->batches,
      "batches-analysed", G_TYPE_UINT64, s->batches_analysed,
      "frames", G_TYPE_UINT64, s->frames,
      "frames-analysed", G_TYPE_UINT64, s->frames_analysed,
      "frames-failed", G_TYPE_UINT64, s->frames_failed,
      "config-reloads", G_TYPE_UINT64, s->config_reloads,
      "sources", G_TYPE_UINT, (guint) self->sources->size (),
      "sources-with-problems", G_TYPE_UINT, with_problems,
      "health-us-avg", G_TYPE_DOUBLE,
      s->batches ? s->health_us_sum / s->batches : 0.0,
      "health-us-max", G_TYPE_DOUBLE, s->health_us_max,
      "analysis-us-avg", G_TYPE_DOUBLE,
      s->batches_analysed ? s->analysis_us_sum / s->batches_analysed : 0.0,
      NULL);
}

static GstStructure *
gst_nvdsevihealth_source_stats_structure (GstNvDsEviHealth * self,
    guint pad_index, const GstNvDsEviHealthSource & src)
{
  const evi::HealthMeasures & m = src.state.measures ();
  GstStructure *st = gst_structure_new ("nvdsevi-health-source-stats",
      "unique-id", G_TYPE_UINT, self->unique_id,
      "source-id", G_TYPE_UINT, src.source_id,
      "pad-index", G_TYPE_UINT, pad_index,
      "frames", G_TYPE_UINT64, src.frames,
      "frames-analysed", G_TYPE_UINT64, src.frames_analysed,
      "problems", G_TYPE_UINT, src.state.problems (),
      "brightness", G_TYPE_UINT, m.brightness,
      "contrast", G_TYPE_UINT, m.contrast,
      "sharpness-ratio", G_TYPE_DOUBLE, m.sharpness_ratio,
      "baseline-ready", G_TYPE_BOOLEAN, m.baseline_ready, NULL);

  for (evi::Problem p : all_problems) {
    const std::string name = evi::problem_name (p);

    gst_structure_set (st, (name + "-count").c_str (), G_TYPE_UINT64,
        src.state.count (p), (name + "-active-ms").c_str (), G_TYPE_UINT64,
        src.state.active_ms (p), NULL);
  }
  return st;
}

static void
gst_nvdsevihealth_set_property (GObject * object, guint prop_id,
    const GValue * value, GParamSpec * pspec)
{
  GstNvDsEviHealth *self = GST_NVDSEVIHEALTH (object);
  evi::HealthConfig & cfg = self->health_config;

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
    case PROP_INTERVAL_MS:
      cfg.interval_ms = g_value_get_uint (value);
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
    case PROP_BLACK_LEVEL:
      cfg.black_level = g_value_get_uint (value);
      break;
    case PROP_BLACK_MS:
      cfg.black_ms = g_value_get_uint (value);
      break;
    case PROP_WHITE_LEVEL:
      cfg.white_level = g_value_get_uint (value);
      break;
    case PROP_WHITE_MS:
      cfg.white_ms = g_value_get_uint (value);
      break;
    case PROP_COVERED_RATIO:
      cfg.covered_ratio = g_value_get_double (value);
      break;
    case PROP_COVERED_MS:
      cfg.covered_ms = g_value_get_uint (value);
      break;
    case PROP_FROZEN_MAX_CELLS:
      cfg.frozen_max_cells = g_value_get_uint (value);
      break;
    case PROP_FROZEN_MS:
      cfg.frozen_ms = g_value_get_uint (value);
      break;
    case PROP_SIGNAL_TIMEOUT_MS:
      cfg.signal_timeout_ms = g_value_get_uint (value);
      break;
    case PROP_CLEAR_MS:
      cfg.clear_ms = g_value_get_uint (value);
      break;
    case PROP_LEARN_MS:
      cfg.learn_ms = g_value_get_uint (value);
      break;
    case PROP_BASELINE_TAU_MS:
      cfg.baseline_tau_ms = g_value_get_uint (value);
      break;
    case PROP_HEALTH_EVENTS:
      self->health_events = g_value_get_boolean (value);
      break;
    case PROP_DEBUG_OVERLAY:
      self->debug_overlay = g_value_get_boolean (value);
      break;
    case PROP_STATS_INTERVAL:
      self->stats_interval = g_value_get_uint (value);
      break;
    case PROP_SOURCE_STATS:
      self->source_stats = g_value_get_boolean (value);
      break;
    default:
      G_OBJECT_WARN_INVALID_PROPERTY_ID (object, prop_id, pspec);
      break;
  }
  g_mutex_unlock (&self->lock);
}

static void
gst_nvdsevihealth_get_property (GObject * object, guint prop_id,
    GValue * value, GParamSpec * pspec)
{
  GstNvDsEviHealth *self = GST_NVDSEVIHEALTH (object);
  const evi::HealthConfig & cfg = self->health_config;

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
    case PROP_INTERVAL_MS:
      g_value_set_uint (value, (guint) cfg.interval_ms);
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
    case PROP_BLACK_LEVEL:
      g_value_set_uint (value, cfg.black_level);
      break;
    case PROP_BLACK_MS:
      g_value_set_uint (value, (guint) cfg.black_ms);
      break;
    case PROP_WHITE_LEVEL:
      g_value_set_uint (value, cfg.white_level);
      break;
    case PROP_WHITE_MS:
      g_value_set_uint (value, (guint) cfg.white_ms);
      break;
    case PROP_COVERED_RATIO:
      g_value_set_double (value, cfg.covered_ratio);
      break;
    case PROP_COVERED_MS:
      g_value_set_uint (value, (guint) cfg.covered_ms);
      break;
    case PROP_FROZEN_MAX_CELLS:
      g_value_set_uint (value, cfg.frozen_max_cells);
      break;
    case PROP_FROZEN_MS:
      g_value_set_uint (value, (guint) cfg.frozen_ms);
      break;
    case PROP_SIGNAL_TIMEOUT_MS:
      g_value_set_uint (value, (guint) cfg.signal_timeout_ms);
      break;
    case PROP_CLEAR_MS:
      g_value_set_uint (value, (guint) cfg.clear_ms);
      break;
    case PROP_LEARN_MS:
      g_value_set_uint (value, (guint) cfg.learn_ms);
      break;
    case PROP_BASELINE_TAU_MS:
      g_value_set_uint (value, (guint) cfg.baseline_tau_ms);
      break;
    case PROP_HEALTH_EVENTS:
      g_value_set_boolean (value, self->health_events);
      break;
    case PROP_DEBUG_OVERLAY:
      g_value_set_boolean (value, self->debug_overlay);
      break;
    case PROP_STATS_INTERVAL:
      g_value_set_uint (value, self->stats_interval);
      break;
    case PROP_SOURCE_STATS:
      g_value_set_boolean (value, self->source_stats);
      break;
    case PROP_STATS:
      g_value_take_boxed (value, gst_nvdsevihealth_stats_structure (self));
      break;
    default:
      G_OBJECT_WARN_INVALID_PROPERTY_ID (object, prop_id, pspec);
      break;
  }
  g_mutex_unlock (&self->lock);
}

/* Settings in effect for a source: the element properties with the
 * [source-N] overrides applied. Called with the element lock held. */
static const GstNvDsEviHealthSourceConfig *
gst_nvdsevihealth_source_config (GstNvDsEviHealth * self, guint source,
    evi::HealthConfig * cfg)
{
  auto it = self->config->sources.find (source);

  *cfg = self->health_config;
  if (it == self->config->sources.end ())
    return NULL;

  const GstNvDsEviHealthSourceConfig & src = it->second;
  const evi::HealthConfig & own = src.health;

  if (src.set & NVDSEVI_HEALTH_SET_INTERVAL_MS)
    cfg->interval_ms = own.interval_ms;
  if (src.set & NVDSEVI_HEALTH_SET_BLACK_LEVEL)
    cfg->black_level = own.black_level;
  if (src.set & NVDSEVI_HEALTH_SET_BLACK_MS)
    cfg->black_ms = own.black_ms;
  if (src.set & NVDSEVI_HEALTH_SET_WHITE_LEVEL)
    cfg->white_level = own.white_level;
  if (src.set & NVDSEVI_HEALTH_SET_WHITE_MS)
    cfg->white_ms = own.white_ms;
  if (src.set & NVDSEVI_HEALTH_SET_COVERED_RATIO)
    cfg->covered_ratio = own.covered_ratio;
  if (src.set & NVDSEVI_HEALTH_SET_COVERED_MS)
    cfg->covered_ms = own.covered_ms;
  if (src.set & NVDSEVI_HEALTH_SET_FROZEN_MAX_CELLS)
    cfg->frozen_max_cells = own.frozen_max_cells;
  if (src.set & NVDSEVI_HEALTH_SET_FROZEN_MS)
    cfg->frozen_ms = own.frozen_ms;
  if (src.set & NVDSEVI_HEALTH_SET_SIGNAL_TIMEOUT_MS)
    cfg->signal_timeout_ms = own.signal_timeout_ms;
  if (src.set & NVDSEVI_HEALTH_SET_CLEAR_MS)
    cfg->clear_ms = own.clear_ms;
  if (src.set & NVDSEVI_HEALTH_SET_LEARN_MS)
    cfg->learn_ms = own.learn_ms;
  if (src.set & NVDSEVI_HEALTH_SET_BASELINE_TAU_MS)
    cfg->baseline_tau_ms = own.baseline_tau_ms;
  return &src;
}

/* Turns events of a source into messages, if it is to post them. Called with
 * the element lock held; the messages are posted without it. */
static void
gst_nvdsevihealth_report (GstNvDsEviHealth * self, guint pad_index,
    const GstNvDsEviHealthSource & src, guint64 ntp_timestamp,
    std::vector<evi::HealthEvent> & events, Messages & msgs)
{
  if (events.empty ())
    return;

  auto it = self->config->sources.find (pad_index);
  const gboolean post = (it != self->config->sources.end () &&
      (it->second.set & NVDSEVI_HEALTH_SET_HEALTH_EVENTS)) ?
      it->second.health_events : self->health_events;

  for (const evi::HealthEvent & e : events) {
    const char *name = evi::problem_name (e.problem);

    GST_INFO_OBJECT (self, "source %u: %s %s (%.3f, threshold %.3f)",
        pad_index, name, e.active ? "starts" : "ends", e.value, e.threshold);
    if (!post)
      continue;

    GstStructure *st = gst_structure_new (GST_NVDSEVI_MESSAGE_HEALTH,
        "unique-id", G_TYPE_UINT, self->unique_id,
        "source-id", G_TYPE_UINT, src.source_id,
        "pad-index", G_TYPE_UINT, pad_index,
        "problem", G_TYPE_STRING, name,
        "active", G_TYPE_BOOLEAN, (gboolean) e.active,
        "value", G_TYPE_DOUBLE, e.value,
        "threshold", G_TYPE_DOUBLE, e.threshold,
        "timestamp-ms", G_TYPE_UINT64, (guint64) e.t_ms,
        "ntp-timestamp", G_TYPE_UINT64, ntp_timestamp, NULL);
    if (!e.active)
      gst_structure_set (st, "duration-ms", G_TYPE_UINT64,
          (guint64) e.duration_ms, NULL);
    msgs.push_back (st);
  }
  events.clear ();
}

/* Checks every source for frames that do not come. Called with the element
 * lock held. */
static void
gst_nvdsevihealth_check_signal (GstNvDsEviHealth * self, Messages & msgs)
{
  std::vector<evi::HealthEvent> events;

  for (auto & kv : *self->sources) {
    evi::HealthConfig cfg;
    const GstNvDsEviHealthSourceConfig *src =
        gst_nvdsevihealth_source_config (self, kv.first, &cfg);

    if (src && !src->enable)
      continue;
    kv.second.state.signal (cfg, self->watch->absent_ms (kv.first),
        self->watch->clock_ms (), events);
    gst_nvdsevihealth_report (self, kv.first, kv.second, 0, events, msgs);
  }
}

/* Drops everything known about the sources, ending what was reported. Called
 * with the element lock held. */
static void
gst_nvdsevihealth_forget_sources (GstNvDsEviHealth * self, Messages & msgs)
{
  std::vector<evi::HealthEvent> events;

  for (auto & kv : *self->sources) {
    kv.second.state.reset (false, events);
    gst_nvdsevihealth_report (self, kv.first, kv.second, 0, events, msgs);
  }
  self->sources->clear ();
  self->watch->clear ();
}

/* Looks after the case in which no source at all delivers frames: there is no
 * buffer to work on, and no timestamp, so the wall clock is used. */
static gpointer
gst_nvdsevihealth_watchdog (gpointer data)
{
  GstNvDsEviHealth *self = GST_NVDSEVIHEALTH (data);
  Messages msgs;

  g_mutex_lock (&self->lock);
  while (!self->watchdog_stop) {
    const gint64 now = g_get_monotonic_time ();
    const guint64 idle_ms = self->last_buffer_time > 0 &&
        now > self->last_buffer_time ?
        (guint64) (now - self->last_buffer_time) / 1000 : 0;

    if (self->playing && self->enable && !self->eos && !self->pushing &&
        idle_ms >= WATCHDOG_IDLE_MS) {
      gboolean expired = FALSE;

      /* The wall clock is left out until it makes a difference, so that a
       * pipeline that merely stalls decides as one that does not. */
      for (const auto & kv : *self->sources) {
        evi::HealthConfig cfg;
        const GstNvDsEviHealthSourceConfig *src =
            gst_nvdsevihealth_source_config (self, kv.first, &cfg);

        if ((src && !src->enable) || cfg.signal_timeout_ms == 0)
          continue;
        if ((kv.second.state.problems () &
                evi::problem_bit (evi::Problem::NO_SIGNAL)) ||
            self->watch->absent_ms (kv.first) + idle_ms >=
            cfg.signal_timeout_ms) {
          expired = TRUE;
          break;
        }
      }
      if (expired) {
        self->watch->idle (idle_ms);
        self->last_buffer_time = now;
        self->on_wall_clock = TRUE;
        gst_nvdsevihealth_check_signal (self, msgs);
      }
    }

    if (!msgs.empty ()) {
      g_mutex_unlock (&self->lock);
      gst_nvdsevihealth_post (self, msgs);
      g_mutex_lock (&self->lock);
      continue;
    }
    g_cond_wait_until (&self->watchdog_cond, &self->lock,
        now + WATCHDOG_PERIOD_US);
  }
  g_mutex_unlock (&self->lock);
  return NULL;
}

static GstStateChangeReturn
gst_nvdsevihealth_change_state (GstElement * element,
    GstStateChange transition)
{
  GstNvDsEviHealth *self = GST_NVDSEVIHEALTH (element);

  /* Sources that are paused deliver nothing, and nothing is wrong. */
  if (transition == GST_STATE_CHANGE_PAUSED_TO_PLAYING ||
      transition == GST_STATE_CHANGE_PLAYING_TO_PAUSED) {
    g_mutex_lock (&self->lock);
    self->playing = transition == GST_STATE_CHANGE_PAUSED_TO_PLAYING;
    if (self->last_buffer_time > 0)
      self->last_buffer_time = g_get_monotonic_time ();
    g_mutex_unlock (&self->lock);
  }
  return GST_ELEMENT_CLASS (parent_class)->change_state (element, transition);
}

static gboolean
gst_nvdsevihealth_start (GstBaseTransform * btrans)
{
  GstNvDsEviHealth *self = GST_NVDSEVIHEALTH (btrans);
  evi::CoreConfig cfg;
  std::string err;

  /* The [property] group sets element properties, so parse it first. */
  *self->config = GstNvDsEviHealthConfig ();
  if (self->config_file && self->config_file[0] &&
      !nvdsevi_parse_config_file (GST_ELEMENT (self), self->config_file,
          self->config, FALSE))
    return FALSE;

  cfg.gpu_id = (int) self->gpu_id;
  cfg.max_sources = self->max_sources;
  cfg.max_cells = self->max_cells;
  cfg.max_batch = self->max_sources;
  cfg.cell_size = self->cell_size;
  *self->core_config = cfg;

  *self->core = evi::create_cuda_health_core (cfg, err);
  if (!*self->core) {
    GST_ELEMENT_ERROR (self, RESOURCE, FAILED,
        ("Failed to create the picture analysis on gpu-id %u", self->gpu_id),
        ("%s", err.c_str ()));
    return FALSE;
  }

  self->sources->clear ();
  *self->watch = evi::SignalWatch ();
  self->zone_grid->clear ();
  self->zone_scratch->resize (cfg.max_cells);
  self->stats_pending->clear ();
  memset (&self->stats, 0, sizeof (self->stats));
  self->last_stats_time = g_get_monotonic_time ();
  self->last_buffer_time = 0;
  self->on_wall_clock = FALSE;
  self->pushing = FALSE;
  self->eos = FALSE;
  self->warned_unsupported = FALSE;
  self->warned_core = FALSE;
  self->reload_config = FALSE;
  self->running = TRUE;
  self->watchdog_stop = FALSE;
  self->watchdog = g_thread_new ("nvdsevihealth", gst_nvdsevihealth_watchdog,
      self);
  return TRUE;
}

static gboolean
gst_nvdsevihealth_stop (GstBaseTransform * btrans)
{
  GstNvDsEviHealth *self = GST_NVDSEVIHEALTH (btrans);

  g_mutex_lock (&self->lock);
  self->running = FALSE;
  self->watchdog_stop = TRUE;
  g_cond_signal (&self->watchdog_cond);
  g_mutex_unlock (&self->lock);
  if (self->watchdog) {
    g_thread_join (self->watchdog);
    self->watchdog = NULL;
  }
  self->core->reset ();
  self->sources->clear ();
  self->watch->clear ();
  return TRUE;
}

static gboolean
gst_nvdsevihealth_sink_event (GstBaseTransform * btrans, GstEvent * event)
{
  GstNvDsEviHealth *self = GST_NVDSEVIHEALTH (btrans);
  const guint type = (guint) GST_EVENT_TYPE (event);
  guint source = G_MAXUINT;
  gboolean gone = TRUE;
  Messages msgs;

  /* A source that appears, disappears or ends starts over. */
  if (type == (guint) GST_NVEVENT_PAD_ADDED) {
    gst_nvevent_parse_pad_added (event, &source);
  } else if (type == (guint) GST_NVEVENT_PAD_DELETED) {
    gst_nvevent_parse_pad_deleted (event, &source);
  } else if (type == (guint) GST_NVEVENT_STREAM_EOS) {
    gst_nvevent_parse_stream_eos (event, &source);
  } else if (type == (guint) GST_NVEVENT_STREAM_RESET) {
    /* Sent on each attempt to connect to a camera again, whether or not it
     * works: the source is still expected to deliver. */
    gst_nvevent_parse_stream_reset (event, &source);
    gone = FALSE;
  }

  g_mutex_lock (&self->lock);
  if (source != G_MAXUINT) {
    auto it = self->sources->find (source);

    if (it != self->sources->end ()) {
      std::vector<evi::HealthEvent> events;

      GST_DEBUG_OBJECT (self, "resetting source %u", source);
      /* Its last word, before it is forgotten. */
      if (gone && self->source_stats)
        msgs.push_back (gst_nvdsevihealth_source_stats_structure (self,
                source, it->second));
      it->second.state.reset (!gone, events);
      gst_nvdsevihealth_report (self, source, it->second, 0, events, msgs);
      if (gone)
        self->sources->erase (it);
    }
    if (gone)
      self->watch->forget (source);
  }
  if (type == (guint) GST_EVENT_EOS) {
    /* No source is expected to deliver any more. */
    self->eos = TRUE;
    if (self->source_stats)
      for (const auto & kv : *self->sources)
        msgs.push_back (gst_nvdsevihealth_source_stats_structure (self,
                kv.first, kv.second));
    self->stats_pending->clear ();
  } else if (type == (guint) GST_EVENT_STREAM_START ||
      type == (guint) GST_EVENT_FLUSH_STOP) {
    /* The time after the end, or while downstream was busy, does not count.
     * Other time does: a source that fails to connect again may flush at each
     * attempt. */
    if ((self->eos || self->pushing) && self->last_buffer_time > 0)
      self->last_buffer_time = g_get_monotonic_time ();
    self->eos = FALSE;
    self->pushing = FALSE;
  }
  g_mutex_unlock (&self->lock);
  gst_nvdsevihealth_post (self, msgs);

  if (type == (guint) GST_EVENT_CUSTOM_DOWNSTREAM) {
    const gchar *path =
        gst_structure_get_string (gst_event_get_structure (event),
        "config-file");

    if (gst_event_has_name (event, GST_NVDSEVIHEALTH_RELOAD_EVENT) && path)
      g_object_set (self, "config-file", path, NULL);
    else if (gst_event_has_name (event, GST_NVDSEVIHEALTH_RELOAD_EVENT) ||
        (gst_event_has_name (event, GST_NVDSEVI_RELOAD_EVENT) && !path))
      gst_nvdsevihealth_request_reload (self);
  }

  return GST_BASE_TRANSFORM_CLASS (parent_class)->sink_event (btrans, event);
}

/* The base class calls this when a buffer arrives, pushes the buffer it
 * returns and calls it again: that tells when the buffer has left. */
static GstFlowReturn
gst_nvdsevihealth_generate_output (GstBaseTransform * btrans,
    GstBuffer ** outbuf)
{
  GstNvDsEviHealth *self = GST_NVDSEVIHEALTH (btrans);
  GstFlowReturn ret;
  gint64 now;

  g_mutex_lock (&self->lock);
  now = g_get_monotonic_time ();
  if (self->on_wall_clock) {
    /* A source is back after all were absent: the time that the watchdog did
     * not account for yet. */
    self->watch->idle ((guint64) (now - self->last_buffer_time) / 1000);
    self->on_wall_clock = FALSE;
  }
  self->pushing = FALSE;
  self->last_buffer_time = now;
  g_mutex_unlock (&self->lock);

  ret = GST_BASE_TRANSFORM_CLASS (parent_class)->generate_output (btrans,
      outbuf);

  if (*outbuf) {
    g_mutex_lock (&self->lock);
    self->pushing = TRUE;
    g_mutex_unlock (&self->lock);
  }
  return ret;
}

static gpointer
gst_nvdsevihealth_meta_copy (gpointer data, gpointer user_data)
{
  NvDsUserMeta *user_meta = (NvDsUserMeta *) data;

  return g_memdup2 (user_meta->user_meta_data, sizeof (NvDsEviHealthMeta));
}

static void
gst_nvdsevihealth_meta_release (gpointer data, gpointer user_data)
{
  NvDsUserMeta *user_meta = (NvDsUserMeta *) data;

  g_free (user_meta->user_meta_data);
  user_meta->user_meta_data = NULL;
}

/* Builds the cell map of a source from its excluded areas when the source is
 * first seen or its frame size changes. Returns FALSE if the map cannot be
 * set. */
static gboolean
gst_nvdsevihealth_update_zones (GstNvDsEviHealth * self, guint source,
    const GstNvDsEviHealthSourceConfig * src, guint width, guint height)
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
        "whole frame (%ux%u, cell %u); its picture is not analysed", source,
        width, height, cell);
  if (!(*self->core)->set_zone_map (source, self->zone_scratch->data (), gw,
          gh)) {
    GST_WARNING_OBJECT (self, "failed to set the excluded areas of source %u "
        "(%s)", source, (*self->core)->error ().c_str ());
    return FALSE;
  }
  (*self->zone_grid)[source] = key;
  GST_INFO_OBJECT (self, "source %u: %u of %u cells analysed, %zu excluded "
      "area(s)", source, enabled, gw * gh, src->excludes.size ());
  return TRUE;
}

static void
gst_nvdsevihealth_request_reload (GstNvDsEviHealth * self)
{
  g_mutex_lock (&self->lock);
  if (self->running)
    self->reload_config = TRUE;
  g_mutex_unlock (&self->lock);
}

static void
gst_nvdsevihealth_reset_baseline (GstNvDsEviHealth * self, guint source)
{
  g_mutex_lock (&self->lock);
  for (auto & kv : *self->sources) {
    if (source == G_MAXUINT || kv.first == source)
      kv.second.state.reset_baseline ();
  }
  g_mutex_unlock (&self->lock);
}

/* Reads the configuration file again. Called from the streaming thread,
 * without the element lock: the [property] group sets properties. */
static void
gst_nvdsevihealth_reload_config (GstNvDsEviHealth * self)
{
  GstNvDsEviHealthConfig config;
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
    /* Every source goes back to the whole frame; the areas excluded by the
     * new file are set on its next analysed frame. */
    std::fill (self->zone_scratch->begin (), self->zone_scratch->end (), 1);
    for (const auto & z : *self->zone_grid)
      (*self->core)->set_zone_map (z.first, self->zone_scratch->data (),
          (guint) (z.second >> 32), (guint) (z.second & 0xFFFFFFFFu));
    self->zone_grid->clear ();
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

static NvDsEviHealthMeta *
gst_nvdsevihealth_attach_meta (GstNvDsEviHealth * self,
    NvDsBatchMeta * batch_meta, NvDsFrameMeta * frame_meta,
    const evi::HealthState & state, gboolean analysed, guint64 timestamp_ms)
{
  NvDsEviHealthMeta *meta =
      (NvDsEviHealthMeta *) g_malloc0 (sizeof (NvDsEviHealthMeta));
  NvDsUserMeta *user_meta = nvds_acquire_user_meta_from_pool (batch_meta);
  const evi::HealthMeasures & m = state.measures ();

  meta->version = NVDS_EVI_HEALTH_META_VERSION;
  meta->unique_id = self->unique_id;
  meta->problems = state.problems ();
  meta->suspects = state.suspects ();
  meta->analysed = analysed;
  meta->baseline_ready = m.baseline_ready;
  meta->brightness = m.brightness;
  meta->contrast = m.contrast;
  meta->sharpness_ratio = (gfloat) m.sharpness_ratio;
  meta->frozen_ms = m.frozen_ms;
  meta->timestamp_ms = timestamp_ms;

  user_meta->user_meta_data = meta;
  user_meta->base_meta.meta_type = NVDS_EVI_HEALTH_FRAME_META;
  user_meta->base_meta.copy_func = gst_nvdsevihealth_meta_copy;
  user_meta->base_meta.release_func = gst_nvdsevihealth_meta_release;
  nvds_add_user_meta_to_frame (frame_meta, user_meta);
  return meta;
}

/* Display metadata with the problems, for recordings and tuning. */
static void
gst_nvdsevihealth_attach_overlay (NvDsBatchMeta * batch_meta,
    NvDsFrameMeta * frame_meta, const NvDsEviHealthMeta * meta)
{
  NvDsDisplayMeta *display_meta =
      nvds_acquire_display_meta_from_pool (batch_meta);
  NvOSD_TextParams *text = &display_meta->text_params[0];
  std::string names;

  for (evi::Problem p : all_problems) {
    if (meta->problems & evi::problem_bit (p)) {
      if (!names.empty ())
        names += ", ";
      names += evi::problem_name (p);
    }
  }

  display_meta->num_labels = 1;
  text->display_text = g_strdup_printf ("HEALTH %s | brightness %u | "
      "contrast %u | sharpness %.2f%s", names.empty () ? "ok" :
      names.c_str (), meta->brightness, meta->contrast,
      meta->sharpness_ratio, meta->baseline_ready ? "" : " (not judged)");
  text->x_offset = 10;
  text->y_offset = OVERLAY_Y;
  text->font_params.font_name = (gchar *) "Serif";
  text->font_params.font_size = 12;
  text->font_params.font_color = names.empty () ?
      (NvOSD_ColorParams) { 0.2, 1.0, 0.2, 1.0 } :
      (NvOSD_ColorParams) { 1.0, 0.2, 0.2, 1.0 };
  text->set_bg_clr = 1;
  text->text_bg_clr = (NvOSD_ColorParams) { 0.0, 0.0, 0.0, 0.7 };
  nvds_add_display_meta_to_frame (frame_meta, display_meta);
}

static GstFlowReturn
gst_nvdsevihealth_transform_ip (GstBaseTransform * btrans, GstBuffer * inbuf)
{
  GstNvDsEviHealth *self = GST_NVDSEVIHEALTH (btrans);
  GstMapInfo map;
  NvBufSurface *surf;
  NvDsBatchMeta *batch_meta;
  NvDsMetaList *l;
  Messages msgs;
  std::vector<evi::HealthEvent> events;
  std::vector<guint64> times;
  gboolean core_ok = TRUE;
  gint64 t0, now;
  size_t n = 0;

  if (self->reload_config)
    gst_nvdsevihealth_reload_config (self);

  if (!self->enable) {
    g_mutex_lock (&self->lock);
    gst_nvdsevihealth_forget_sources (self, msgs);
    g_mutex_unlock (&self->lock);
    gst_nvdsevihealth_post (self, msgs);
    return GST_FLOW_OK;
  }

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

  /* Pass 1: collect the frames that are due and can be analysed. */
  self->inputs->clear ();
  self->input_index->clear ();
  for (l = batch_meta->frame_meta_list; l != NULL; l = l->next) {
    NvDsFrameMeta *frame_meta = (NvDsFrameMeta *) l->data;
    const guint source = frame_meta->pad_index;
    const guint64 t_ms = GST_CLOCK_TIME_IS_VALID (frame_meta->buf_pts) ?
        frame_meta->buf_pts / GST_MSECOND : (guint64) (t0 / 1000);
    GstNvDsEviHealthSource & src = (*self->sources)[source];
    evi::HealthConfig cfg;
    const GstNvDsEviHealthSourceConfig *src_cfg =
        gst_nvdsevihealth_source_config (self, source, &cfg);
    gint index = INDEX_NOT_ANALYSED;

    times.push_back (t_ms);
    src.source_id = frame_meta->source_id;
    src.frames++;
    self->stats.frames++;

    if (src_cfg && !src_cfg->enable) {
      src.state.reset (false, events);
      gst_nvdsevihealth_report (self, source, src, 0, events, msgs);
      self->watch->forget (source);
      self->input_index->push_back (index);
      continue;
    }
    self->watch->frame (source, t_ms);

    const evi::HealthPlan plan = src.state.prepare (cfg, t_ms);
    if (plan.analyse) {
      const NvBufSurfaceParams *params =
          frame_meta->batch_id < surf->numFilled ?
          &surf->surfaceList[frame_meta->batch_id] : NULL;

      if (params && source < self->max_sources &&
          self->inputs->size () < self->max_sources &&
          gst_nvdsevi_surface_supported (surf, params, self->gpu_id) &&
          (!src_cfg || src_cfg->excludes.empty () ||
              gst_nvdsevihealth_update_zones (self, source, src_cfg,
                  params->planeParams.width[0],
                  params->planeParams.height[0]))) {
        evi::HealthInput in;

        in.luma = (const uint8_t *) params->dataPtr +
            params->planeParams.offset[0];
        in.pitch = params->planeParams.pitch[0];
        in.width = params->planeParams.width[0];
        in.height = params->planeParams.height[0];
        in.slot = source;
        in.alpha_q16 = plan.alpha_q16;
        in.black_level = cfg.black_level;
        in.white_level = cfg.white_level;
        in.flags = plan.flags;
        index = (gint) self->inputs->size ();
        self->inputs->push_back (in);
      } else {
        self->stats.frames_failed++;
        if (!self->warned_unsupported) {
          self->warned_unsupported = TRUE;
          GST_WARNING_OBJECT (self, "the picture of source %u cannot be "
              "analysed (memory type %d, gpu-id %u, pad index beyond "
              "max-sources, or unsupported format); only its signal is "
              "watched", source, (int) surf->memType, surf->gpuId);
        }
      }
    }
    self->input_index->push_back (index);
  }

  /* Analyse the frames of the whole batch that are due. */
  self->results->resize (self->inputs->size ());
  if (!self->inputs->empty ()) {
    if (!(*self->core)->process (self->inputs->data (),
            (uint32_t) self->inputs->size (), self->results->data ())) {
      core_ok = FALSE;
      self->stats.frames_failed += self->inputs->size ();
      if (!self->warned_core) {
        self->warned_core = TRUE;
        GST_WARNING_OBJECT (self, "the picture analysis failed (%s); problems "
            "of the picture are not noticed while it does",
            (*self->core)->error ().c_str ());
      }
      /* The state of every slot is in doubt. */
      for (auto & kv : *self->sources)
        kv.second.state.analysis_failed ();
    } else {
      self->warned_core = FALSE;
      self->stats.batches_analysed++;
      self->stats.frames_analysed += self->inputs->size ();
      self->stats.analysis_us_sum += (*self->core)->last_process_us ();
    }
  }

  /* Sources that did not deliver, by the clock of those that did. */
  gst_nvdsevihealth_check_signal (self, msgs);

  /* Pass 2: decide and attach the metadata. */
  for (l = batch_meta->frame_meta_list; l != NULL; l = l->next, n++) {
    NvDsFrameMeta *frame_meta = (NvDsFrameMeta *) l->data;
    const guint source = frame_meta->pad_index;
    GstNvDsEviHealthSource & src = (*self->sources)[source];
    const gint index = (*self->input_index)[n];
    const gboolean analysed = index >= 0 && core_ok;

    if (analysed) {
      evi::HealthConfig cfg;

      gst_nvdsevihealth_source_config (self, source, &cfg);
      src.state.update (cfg, (*self->results)[index], events);
      src.frames_analysed++;
      gst_nvdsevihealth_report (self, source, src,
          (guint64) frame_meta->ntp_timestamp, events, msgs);
    }

    const NvDsEviHealthMeta *meta = gst_nvdsevihealth_attach_meta (self,
        batch_meta, frame_meta, src.state, analysed, times[n]);
    if (self->debug_overlay)
      gst_nvdsevihealth_attach_overlay (batch_meta, frame_meta, meta);

    GST_LOG_OBJECT (self, "source %u frame %d: analysed=%d problems=0x%x "
        "suspects=0x%x brightness=%u contrast=%u sharpness=%.3f frozen=%"
        G_GUINT64_FORMAT " ms pts=%" GST_TIME_FORMAT, source,
        frame_meta->frame_num, analysed, meta->problems, meta->suspects,
        meta->brightness, meta->contrast, meta->sharpness_ratio,
        meta->frozen_ms, GST_TIME_ARGS (frame_meta->buf_pts));
  }

  now = g_get_monotonic_time ();
  self->stats.batches++;
  self->stats.health_us_sum += (gdouble) (now - t0);
  self->stats.health_us_max = MAX (self->stats.health_us_max,
      (gdouble) (now - t0));
  if (self->stats_interval > 0 &&
      now - self->last_stats_time >=
      (gint64) self->stats_interval * G_USEC_PER_SEC) {
    self->last_stats_time = now;
    msgs.push_back (gst_nvdsevihealth_stats_structure (self));
    if (self->source_stats) {
      self->stats_pending->clear ();
      for (const auto & kv : *self->sources)
        self->stats_pending->push_back (kv.first);
    }
  }
  /* A limited number per buffer; the rest goes with the next buffers. */
  for (guint i = 0; i < MAX_SOURCE_MESSAGES && !self->stats_pending->empty ();
      i++) {
    auto it = self->sources->find (self->stats_pending->back ());

    self->stats_pending->pop_back ();
    if (it != self->sources->end ())
      msgs.push_back (gst_nvdsevihealth_source_stats_structure (self,
              it->first, it->second));
  }
  g_mutex_unlock (&self->lock);

  nvds_set_output_system_timestamp (inbuf, GST_ELEMENT_NAME (self));
  gst_buffer_unmap (inbuf, &map);

  gst_nvdsevihealth_post (self, msgs);
  return GST_FLOW_OK;
}
