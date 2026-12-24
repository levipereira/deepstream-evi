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
#ifndef __NVDSEVI_PROPERTY_PARSER_H__
#define __NVDSEVI_PROPERTY_PARSER_H__

#include <gst/gst.h>

#include <unordered_map>
#include <utility>
#include <vector>

#include "evi_health_state.h"
#include "evi_state.h"

/** Bits of GstNvDsEviSourceConfig::set, one per overridable key. */
enum
{
  NVDSEVI_SET_THRESHOLD = 1 << 0,
  NVDSEVI_SET_NOISE_FACTOR = 1 << 1,
  NVDSEVI_SET_MIN_CELLS = 1 << 2,
  NVDSEVI_SET_GLOBAL_CHANGE_RATIO = 1 << 3,
  NVDSEVI_SET_WARMUP_MS = 1 << 4,
  NVDSEVI_SET_HOLD_MS = 1 << 5,
  NVDSEVI_SET_HEARTBEAT_MS = 1 << 6,
  NVDSEVI_SET_BACKGROUND_TAU_MS = 1 << 7,
  NVDSEVI_SET_OBJECT_HOLD_MS = 1 << 8,
  NVDSEVI_SET_FEEDBACK_TIMEOUT_MS = 1 << 9,
  NVDSEVI_SET_EXCLUSION_AS_EXIT = 1 << 10,
  NVDSEVI_SET_HEARTBEAT_MIN_MS = 1 << 11,
  NVDSEVI_SET_HEARTBEAT_MAX_MS = 1 << 12,
  NVDSEVI_SET_ACTIVITY_EVENTS = 1 << 13,
  NVDSEVI_SET_STATIC_OBJECT_INTERVAL = 1 << 14,
  NVDSEVI_SET_STATIC_OBJECT_DELAY_MS = 1 << 15
};

/** Bits of GstNvDsEviHealthSourceConfig::set, one per overridable key. */
enum
{
  NVDSEVI_HEALTH_SET_INTERVAL_MS = 1 << 0,
  NVDSEVI_HEALTH_SET_BLACK_LEVEL = 1 << 1,
  NVDSEVI_HEALTH_SET_BLACK_MS = 1 << 2,
  NVDSEVI_HEALTH_SET_WHITE_LEVEL = 1 << 3,
  NVDSEVI_HEALTH_SET_WHITE_MS = 1 << 4,
  NVDSEVI_HEALTH_SET_COVERED_RATIO = 1 << 5,
  NVDSEVI_HEALTH_SET_COVERED_MS = 1 << 6,
  NVDSEVI_HEALTH_SET_FROZEN_MAX_CELLS = 1 << 7,
  NVDSEVI_HEALTH_SET_FROZEN_MS = 1 << 8,
  NVDSEVI_HEALTH_SET_SIGNAL_TIMEOUT_MS = 1 << 9,
  NVDSEVI_HEALTH_SET_CLEAR_MS = 1 << 10,
  NVDSEVI_HEALTH_SET_LEARN_MS = 1 << 11,
  NVDSEVI_HEALTH_SET_BASELINE_TAU_MS = 1 << 12,
  NVDSEVI_HEALTH_SET_HEALTH_EVENTS = 1 << 13
};

typedef std::vector<std::pair<gdouble, gdouble>> GstNvDsEviPolygon;

/** Settings of a [source-N] group of nvdsevigate. Only the keys in @a set are
 * overridden. */
struct GstNvDsEviSourceConfig
{
  gboolean enable = TRUE;
  guint set = 0;
  guint threshold = 0;
  guint noise_factor = 0;
  gboolean exclusion_as_exit = FALSE;
  gboolean activity_events = FALSE;
  evi::StateConfig state;
  /** Areas to ignore (clock, camera name, a street in the background), in
   * config-width x config-height coordinates. */
  std::vector<GstNvDsEviPolygon> excludes;
};

/** Settings of a [source-N] group of nvdsevihealth. Only the keys in @a set
 * are overridden. */
struct GstNvDsEviHealthSourceConfig
{
  gboolean enable = TRUE;
  guint set = 0;
  gboolean health_events = TRUE;
  evi::HealthConfig health;
  /** Areas to ignore, as for nvdsevigate. */
  std::vector<GstNvDsEviPolygon> excludes;
};

/** Result of parsing a configuration file, for one of the elements. */
template <typename Source>
struct GstNvDsEviConfigOf
{
  /** Coordinate space of the ROI points; 0 means frame pixels. */
  guint config_width = 0;
  guint config_height = 0;
  std::unordered_map<guint, Source> sources;
};

typedef GstNvDsEviConfigOf<GstNvDsEviSourceConfig> GstNvDsEviConfig;
typedef GstNvDsEviConfigOf<GstNvDsEviHealthSourceConfig> GstNvDsEviHealthConfig;

/**
 * Parses an Adaptive EVI configuration file: YAML if its name ends in .yml or
 * .yaml, a key file otherwise. Both have the same groups and keys.
 *
 * Keys of the [property] group other than config-width and config-height are
 * element properties and are applied to @a element. [source-N] groups are
 * returned in @a config.
 *
 * With @a runtime set (the element is running), a failure is reported as a
 * warning instead of an error, and [property] keys of properties that cannot
 * change while playing are skipped.
 *
 * @return TRUE on success. On failure an error or a warning is posted on
 *         @a element.
 */
gboolean nvdsevi_parse_config_file (GstElement * element,
    const gchar * cfg_file_path, GstNvDsEviConfig * config, gboolean runtime);

/** The same for nvdsevihealth: the same format, with its own keys. */
gboolean nvdsevi_parse_config_file (GstElement * element,
    const gchar * cfg_file_path, GstNvDsEviHealthConfig * config,
    gboolean runtime);

/**
 * Fills @a zone (grid_w x grid_h bytes) with 0 for every cell that touches a
 * polygon of @a excludes and 1 for the others. Polygon points are scaled from
 * the configuration space to the frame.
 *
 * @return The number of cells left to analyse.
 */
guint nvdsevi_rasterize_excludes (
    const std::vector<GstNvDsEviPolygon> & excludes, guint config_width,
    guint config_height, guint frame_width, guint frame_height, guint cell,
    guint grid_w, guint grid_h, guint8 * zone);

#endif /* __NVDSEVI_PROPERTY_PARSER_H__ */
