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
 * @file nvdsevi_property_parser.cpp
 * @brief Parser of the Adaptive EVI configuration file.
 *
 * The file is a key file with a [property] group of element-wide settings
 * and optional [source-N] groups that override them for the source with mux
 * pad index N and list the areas of its picture to ignore. A YAML file with
 * the same groups and keys is first read into a key file, so everything below
 * applies to both formats.
 *
 * nvdsevigate and nvdsevihealth have a file each, read by the same code; only
 * the keys of the [source-N] groups differ.
 */

#include <cstring>
#include <string>

#include "nvdsevi_property_parser.h"
#include "nvdsevi_property_yaml_parser.h"

GST_DEBUG_CATEGORY_STATIC (nvdsevi_config_debug);
#define GST_CAT_DEFAULT nvdsevi_config_debug

#define CONFIG_GROUP_PROPERTY "property"
#define CONFIG_GROUP_SOURCE "source-"
#define CONFIG_KEY_CONFIG_WIDTH "config-width"
#define CONFIG_KEY_CONFIG_HEIGHT "config-height"
#define CONFIG_KEY_ENABLE "enable"
#define CONFIG_KEY_EXCLUSION_AS_EXIT "exclusion-as-exit"
#define CONFIG_KEY_ACTIVITY_EVENTS "activity-events"
#define CONFIG_KEY_HEALTH_EVENTS "health-events"
#define CONFIG_KEY_EXCLUDE "exclude-"

/* Set on the element while a file is parsed with the pipeline running. */
#define RUNTIME_KEY "nvdsevi-parse-runtime"

/* A broken file stops the element at start, and is refused with a warning
 * when reloaded at run time. */
#define PARSE_ERROR(element, ...) \
  G_STMT_START { \
    gchar *_msg = g_strdup_printf (__VA_ARGS__); \
    if (g_object_get_data (G_OBJECT (element), RUNTIME_KEY)) \
      GST_ELEMENT_WARNING (element, LIBRARY, SETTINGS, \
          ("Configuration file not reloaded; keeping the previous settings"), \
          ("%s", _msg)); \
    else \
      GST_ELEMENT_ERROR (element, LIBRARY, SETTINGS, \
          ("Failed to parse the configuration file"), ("%s", _msg)); \
    g_free (_msg); \
  } G_STMT_END

/* A key of a [source-N] group and its bit in the set field. */
struct SourceKey
{
  const gchar *name;
  guint bit;
};

struct SourceKeys
{
  const SourceKey *keys;
  gsize count;

  const SourceKey *find (const gchar * name) const
  {
    for (gsize i = 0; i < count; i++) {
      if (!g_strcmp0 (keys[i].name, name))
        return &keys[i];
    }
    return NULL;
  }
};

/* Numbers have the range of the element property of the same name; switches
 * are 0 or 1. Each element has a table of both, and functions to store
 * them. */
static const SourceKey source_keys[] = {
  { "threshold", NVDSEVI_SET_THRESHOLD },
  { "noise-factor", NVDSEVI_SET_NOISE_FACTOR },
  { "min-cells", NVDSEVI_SET_MIN_CELLS },
  { "global-change-ratio", NVDSEVI_SET_GLOBAL_CHANGE_RATIO },
  { "warmup-ms", NVDSEVI_SET_WARMUP_MS },
  { "hold-ms", NVDSEVI_SET_HOLD_MS },
  { "heartbeat-ms", NVDSEVI_SET_HEARTBEAT_MS },
  { "heartbeat-min-ms", NVDSEVI_SET_HEARTBEAT_MIN_MS },
  { "heartbeat-max-ms", NVDSEVI_SET_HEARTBEAT_MAX_MS },
  { "background-tau-ms", NVDSEVI_SET_BACKGROUND_TAU_MS },
  { "object-hold-ms", NVDSEVI_SET_OBJECT_HOLD_MS },
  { "feedback-timeout-ms", NVDSEVI_SET_FEEDBACK_TIMEOUT_MS },
  { "static-object-interval", NVDSEVI_SET_STATIC_OBJECT_INTERVAL },
  { "static-object-delay-ms", NVDSEVI_SET_STATIC_OBJECT_DELAY_MS }
};

static const SourceKey source_switches[] = {
  { CONFIG_KEY_EXCLUSION_AS_EXIT, NVDSEVI_SET_EXCLUSION_AS_EXIT },
  { CONFIG_KEY_ACTIVITY_EVENTS, NVDSEVI_SET_ACTIVITY_EVENTS }
};

static const SourceKey health_source_keys[] = {
  { "interval-ms", NVDSEVI_HEALTH_SET_INTERVAL_MS },
  { "black-level", NVDSEVI_HEALTH_SET_BLACK_LEVEL },
  { "black-ms", NVDSEVI_HEALTH_SET_BLACK_MS },
  { "white-level", NVDSEVI_HEALTH_SET_WHITE_LEVEL },
  { "white-ms", NVDSEVI_HEALTH_SET_WHITE_MS },
  { "covered-ratio", NVDSEVI_HEALTH_SET_COVERED_RATIO },
  { "covered-ms", NVDSEVI_HEALTH_SET_COVERED_MS },
  { "frozen-max-cells", NVDSEVI_HEALTH_SET_FROZEN_MAX_CELLS },
  { "frozen-ms", NVDSEVI_HEALTH_SET_FROZEN_MS },
  { "signal-timeout-ms", NVDSEVI_HEALTH_SET_SIGNAL_TIMEOUT_MS },
  { "clear-ms", NVDSEVI_HEALTH_SET_CLEAR_MS },
  { "learn-ms", NVDSEVI_HEALTH_SET_LEARN_MS },
  { "baseline-tau-ms", NVDSEVI_HEALTH_SET_BASELINE_TAU_MS }
};

static const SourceKey health_source_switches[] = {
  { CONFIG_KEY_HEALTH_EVENTS, NVDSEVI_HEALTH_SET_HEALTH_EVENTS }
};

static SourceKeys
number_keys (const GstNvDsEviSourceConfig *)
{
  return { source_keys, G_N_ELEMENTS (source_keys) };
}

static SourceKeys
switch_keys (const GstNvDsEviSourceConfig *)
{
  return { source_switches, G_N_ELEMENTS (source_switches) };
}

static SourceKeys
number_keys (const GstNvDsEviHealthSourceConfig *)
{
  return { health_source_keys, G_N_ELEMENTS (health_source_keys) };
}

static SourceKeys
switch_keys (const GstNvDsEviHealthSourceConfig *)
{
  return { health_source_switches, G_N_ELEMENTS (health_source_switches) };
}

/* Reads a number and checks it against the range of the element property of
 * the same name, an unsigned integer or a double. */
static gboolean
parse_number (GstElement * element, GKeyFile * key_file, const gchar * group,
    const gchar * key, GParamSpec * pspec, gdouble * value)
{
  GError *error = NULL;
  gdouble minimum, maximum;

  if (G_IS_PARAM_SPEC_DOUBLE (pspec)) {
    *value = g_key_file_get_double (key_file, group, key, &error);
    minimum = G_PARAM_SPEC_DOUBLE (pspec)->minimum;
    maximum = G_PARAM_SPEC_DOUBLE (pspec)->maximum;
  } else {
    *value = (gdouble) g_key_file_get_int64 (key_file, group, key, &error);
    minimum = G_PARAM_SPEC_UINT (pspec)->minimum;
    maximum = G_PARAM_SPEC_UINT (pspec)->maximum;
  }
  if (error) {
    PARSE_ERROR (element, "[%s] %s: %s", group, key, error->message);
    g_error_free (error);
    return FALSE;
  }
  /* Written so that NaN is out of range. */
  if (!(*value >= minimum && *value <= maximum)) {
    PARSE_ERROR (element, "[%s] %s is out of range", group, key);
    return FALSE;
  }
  return TRUE;
}

static void
store_number (GstNvDsEviSourceConfig * src, guint bit, gdouble value)
{
  switch (bit) {
    case NVDSEVI_SET_THRESHOLD:
      src->threshold = (guint) value;
      break;
    case NVDSEVI_SET_NOISE_FACTOR:
      src->noise_factor = (guint) value;
      break;
    case NVDSEVI_SET_MIN_CELLS:
      src->state.min_cells = (guint) value;
      break;
    case NVDSEVI_SET_GLOBAL_CHANGE_RATIO:
      src->state.global_change_ratio = value;
      break;
    case NVDSEVI_SET_WARMUP_MS:
      src->state.warmup_ms = (guint64) value;
      break;
    case NVDSEVI_SET_HOLD_MS:
      src->state.hold_ms = (guint64) value;
      break;
    case NVDSEVI_SET_HEARTBEAT_MS:
      src->state.heartbeat_ms = (guint64) value;
      break;
    case NVDSEVI_SET_HEARTBEAT_MIN_MS:
      src->state.heartbeat_min_ms = (guint64) value;
      break;
    case NVDSEVI_SET_HEARTBEAT_MAX_MS:
      src->state.heartbeat_max_ms = (guint64) value;
      break;
    case NVDSEVI_SET_BACKGROUND_TAU_MS:
      src->state.background_tau_ms = (guint64) value;
      break;
    case NVDSEVI_SET_OBJECT_HOLD_MS:
      src->state.object_hold_ms = (guint64) value;
      break;
    case NVDSEVI_SET_FEEDBACK_TIMEOUT_MS:
      src->state.feedback_timeout_ms = (guint64) value;
      break;
    case NVDSEVI_SET_STATIC_OBJECT_INTERVAL:
      src->state.static_interval = (guint) value;
      break;
    case NVDSEVI_SET_STATIC_OBJECT_DELAY_MS:
      src->state.static_delay_ms = (guint64) value;
      break;
    default:
      break;
  }
}

static void
store_switch (GstNvDsEviSourceConfig * src, guint bit, gboolean value)
{
  if (bit == NVDSEVI_SET_ACTIVITY_EVENTS)
    src->activity_events = value;
  else
    src->exclusion_as_exit = value;
}

static void
store_number (GstNvDsEviHealthSourceConfig * src, guint bit, gdouble value)
{
  switch (bit) {
    case NVDSEVI_HEALTH_SET_INTERVAL_MS:
      src->health.interval_ms = (guint64) value;
      break;
    case NVDSEVI_HEALTH_SET_BLACK_LEVEL:
      src->health.black_level = (guint) value;
      break;
    case NVDSEVI_HEALTH_SET_BLACK_MS:
      src->health.black_ms = (guint64) value;
      break;
    case NVDSEVI_HEALTH_SET_WHITE_LEVEL:
      src->health.white_level = (guint) value;
      break;
    case NVDSEVI_HEALTH_SET_WHITE_MS:
      src->health.white_ms = (guint64) value;
      break;
    case NVDSEVI_HEALTH_SET_COVERED_RATIO:
      src->health.covered_ratio = value;
      break;
    case NVDSEVI_HEALTH_SET_COVERED_MS:
      src->health.covered_ms = (guint64) value;
      break;
    case NVDSEVI_HEALTH_SET_FROZEN_MAX_CELLS:
      src->health.frozen_max_cells = (guint) value;
      break;
    case NVDSEVI_HEALTH_SET_FROZEN_MS:
      src->health.frozen_ms = (guint64) value;
      break;
    case NVDSEVI_HEALTH_SET_SIGNAL_TIMEOUT_MS:
      src->health.signal_timeout_ms = (guint64) value;
      break;
    case NVDSEVI_HEALTH_SET_CLEAR_MS:
      src->health.clear_ms = (guint64) value;
      break;
    case NVDSEVI_HEALTH_SET_LEARN_MS:
      src->health.learn_ms = (guint64) value;
      break;
    case NVDSEVI_HEALTH_SET_BASELINE_TAU_MS:
      src->health.baseline_tau_ms = (guint64) value;
      break;
    default:
      break;
  }
}

static void
store_switch (GstNvDsEviHealthSourceConfig * src, guint, gboolean value)
{
  src->health_events = value;
}

static gboolean
parse_polygon (GstElement * element, GKeyFile * key_file, const gchar * group,
    const gchar * key, std::vector<GstNvDsEviPolygon> * polygons)
{
  GError *error = NULL;
  gsize length = 0;
  gdouble *list =
      g_key_file_get_double_list (key_file, group, key, &length, &error);
  GstNvDsEviPolygon polygon;

  if (error) {
    PARSE_ERROR (element, "[%s] %s: %s", group, key, error->message);
    g_error_free (error);
    return FALSE;
  }
  if (length < 6 || (length & 1)) {
    PARSE_ERROR (element, "[%s] %s needs at least 3 points as x;y pairs",
        group, key);
    g_free (list);
    return FALSE;
  }
  for (gsize i = 0; i < length; i += 2) {
    if (list[i] < 0 || list[i + 1] < 0) {
      PARSE_ERROR (element, "[%s] %s has a negative coordinate", group, key);
      g_free (list);
      return FALSE;
    }
    polygon.push_back (std::make_pair (list[i], list[i + 1]));
  }
  g_free (list);
  polygons->push_back (polygon);
  return TRUE;
}

typedef std::vector<std::pair<std::string, GValue>> PendingProperties;

/* Validates the [property] group. The values are returned in @a pending and
 * applied by the caller once the whole file is known to be valid. */
static gboolean
parse_property_group (GstElement * element, GKeyFile * key_file,
    guint * config_width, guint * config_height, PendingProperties & pending)
{
  gboolean ret = FALSE;
  GError *error = NULL;
  gchar **keys =
      g_key_file_get_keys (key_file, CONFIG_GROUP_PROPERTY, NULL, &error);

  if (error) {
    PARSE_ERROR (element, "%s", error->message);
    g_error_free (error);
    return FALSE;
  }

  for (gchar ** key = keys; *key; key++) {
    if (!g_strcmp0 (*key, CONFIG_KEY_CONFIG_WIDTH) ||
        !g_strcmp0 (*key, CONFIG_KEY_CONFIG_HEIGHT)) {
      gint v = g_key_file_get_integer (key_file, CONFIG_GROUP_PROPERTY, *key,
          &error);
      if (error || v <= 0) {
        PARSE_ERROR (element, "[property] %s must be a positive integer",
            *key);
        g_clear_error (&error);
        goto done;
      }
      if (!g_strcmp0 (*key, CONFIG_KEY_CONFIG_WIDTH))
        *config_width = (guint) v;
      else
        *config_height = (guint) v;
      continue;
    }

    GParamSpec *pspec =
        g_object_class_find_property (G_OBJECT_GET_CLASS (element), *key);
    if (!pspec || !(pspec->flags & G_PARAM_WRITABLE) ||
        !g_strcmp0 (*key, "config-file") || !g_strcmp0 (*key, "name") ||
        !g_strcmp0 (*key, "parent")) {
      PARSE_ERROR (element, "Unknown key '%s' in group [property]", *key);
      goto done;
    }

    gchar *str = g_key_file_get_value (key_file, CONFIG_GROUP_PROPERTY, *key,
        NULL);
    GValue value = G_VALUE_INIT;
    g_value_init (&value, G_PARAM_SPEC_VALUE_TYPE (pspec));
    g_strstrip (str);
    if (G_IS_PARAM_SPEC_UINT (pspec) || G_IS_PARAM_SPEC_DOUBLE (pspec)) {
      /* gst_value_deserialize() reads an empty value as 0 and wraps a number
       * that does not fit. */
      gdouble number;
      g_key_file_set_value (key_file, CONFIG_GROUP_PROPERTY, *key, str);
      g_free (str);
      if (!parse_number (element, key_file, CONFIG_GROUP_PROPERTY, *key, pspec,
              &number)) {
        g_value_unset (&value);
        goto done;
      }
      if (G_IS_PARAM_SPEC_UINT (pspec))
        g_value_set_uint (&value, (guint) number);
      else
        g_value_set_double (&value, number);
    } else {
      const gboolean ok = gst_value_deserialize (&value, str) &&
          !g_param_value_validate (pspec, &value);
      g_free (str);
      if (!ok) {
        PARSE_ERROR (element, "[property] %s has an invalid value", *key);
        g_value_unset (&value);
        goto done;
      }
    }
    if (g_object_get_data (G_OBJECT (element), RUNTIME_KEY) &&
        !(pspec->flags & GST_PARAM_MUTABLE_PLAYING)) {
      /* Cannot change while playing: keep the running value. */
      GValue current = G_VALUE_INIT;
      g_value_init (&current, G_PARAM_SPEC_VALUE_TYPE (pspec));
      g_object_get_property (G_OBJECT (element), *key, &current);
      if (gst_value_compare (&current, &value) != GST_VALUE_EQUAL)
        GST_WARNING_OBJECT (element, "[property] %s cannot change while "
            "playing; the new value is ignored", *key);
      g_value_unset (&current);
      g_value_unset (&value);
      continue;
    }
    pending.push_back (std::make_pair (std::string (*key), value));
  }

  if ((*config_width == 0) != (*config_height == 0)) {
    PARSE_ERROR (element,
        "[property] config-width and config-height must be set together");
    goto done;
  }
  ret = TRUE;

done:
  g_strfreev (keys);
  return ret;
}

template <typename Source>
static gboolean
parse_source_group (GstElement * element, GKeyFile * key_file,
    const gchar * group, GstNvDsEviConfigOf<Source> * config)
{
  gboolean ret = FALSE;
  GError *error = NULL;
  gchar *end = NULL;
  const gchar *id_str = group + strlen (CONFIG_GROUP_SOURCE);
  guint64 id = g_ascii_strtoull (id_str, &end, 10);
  gchar **keys;

  if (!*id_str || *end || id > G_MAXUINT) {
    PARSE_ERROR (element, "Invalid group [%s]: expected [source-<index>]",
        group);
    return FALSE;
  }

  Source src;
  keys = g_key_file_get_keys (key_file, group, NULL, &error);
  if (error) {
    PARSE_ERROR (element, "%s", error->message);
    g_error_free (error);
    return FALSE;
  }

  for (gchar ** key = keys; *key; key++) {
    const SourceKey *number = number_keys (&src).find (*key);
    const SourceKey *on_off = switch_keys (&src).find (*key);

    if (on_off || !g_strcmp0 (*key, CONFIG_KEY_ENABLE)) {
      gboolean value = g_key_file_get_boolean (key_file, group, *key, &error);
      if (error) {
        /* Accept 0 and 1 as in the DeepStream configuration files. */
        g_clear_error (&error);
        gint v = g_key_file_get_integer (key_file, group, *key, &error);
        if (error || (v != 0 && v != 1)) {
          PARSE_ERROR (element, "[%s] %s must be 0 or 1", group, *key);
          g_clear_error (&error);
          goto done;
        }
        value = v;
      }
      if (on_off) {
        store_switch (&src, on_off->bit, value);
        src.set |= on_off->bit;
      } else {
        src.enable = value;
      }
      continue;
    }
    if (g_str_has_prefix (*key, CONFIG_KEY_EXCLUDE)) {
      if (!parse_polygon (element, key_file, group, *key, &src.excludes))
        goto done;
      continue;
    }
    if (!number) {
      PARSE_ERROR (element, "Unknown key '%s' in group [%s]", *key, group);
      goto done;
    }

    gdouble value;
    if (!parse_number (element, key_file, group, *key,
            g_object_class_find_property (G_OBJECT_GET_CLASS (element), *key),
            &value))
      goto done;
    store_number (&src, number->bit, value);
    src.set |= number->bit;
  }

  config->sources[(guint) id] = src;
  ret = TRUE;

done:
  g_strfreev (keys);
  return ret;
}

/* The extension selects the format, as in the DeepStream plugins. */
static gboolean
load_config_file (GKeyFile * key_file, const gchar * cfg_file_path,
    GError ** error)
{
  if (g_str_has_suffix (cfg_file_path, ".yml") ||
      g_str_has_suffix (cfg_file_path, ".yaml"))
    return nvdsevi_load_yaml_config_file (key_file, cfg_file_path, error);
  return g_key_file_load_from_file (key_file, cfg_file_path, G_KEY_FILE_NONE,
      error);
}

template <typename Source>
static gboolean
parse_config_file (GstElement * element, const gchar * cfg_file_path,
    GstNvDsEviConfigOf<Source> * config, gboolean runtime)
{
  gboolean ret = FALSE;
  GError *error = NULL;
  GKeyFile *key_file = g_key_file_new ();
  gchar **groups = NULL;
  GstNvDsEviConfigOf<Source> parsed;
  PendingProperties pending;

  if (!nvdsevi_config_debug)
    GST_DEBUG_CATEGORY_INIT (nvdsevi_config_debug, "nvdsevi-config", 0,
        "Adaptive EVI configuration file");

  g_object_set_data (G_OBJECT (element), RUNTIME_KEY,
      GINT_TO_POINTER (runtime ? 1 : 0));

  g_key_file_set_list_separator (key_file, ';');
  if (!load_config_file (key_file, cfg_file_path, &error)) {
    PARSE_ERROR (element, "%s: %s", cfg_file_path, error->message);
    g_error_free (error);
    goto done;
  }
  if (!g_key_file_has_group (key_file, CONFIG_GROUP_PROPERTY)) {
    PARSE_ERROR (element, "%s: group [property] not found", cfg_file_path);
    goto done;
  }
  if (!parse_property_group (element, key_file, &parsed.config_width,
          &parsed.config_height, pending))
    goto done;

  groups = g_key_file_get_groups (key_file, NULL);
  for (gchar ** group = groups; *group; group++) {
    if (!g_strcmp0 (*group, CONFIG_GROUP_PROPERTY))
      continue;
    if (!g_str_has_prefix (*group, CONFIG_GROUP_SOURCE)) {
      PARSE_ERROR (element, "Unknown group [%s]", *group);
      goto done;
    }
    if (!parse_source_group (element, key_file, *group, &parsed))
      goto done;
  }
  /* The whole file is valid: apply it. */
  for (auto & p : pending)
    g_object_set_property (G_OBJECT (element), p.first.c_str (), &p.second);
  *config = parsed;
  ret = TRUE;

done:
  for (auto & p : pending)
    g_value_unset (&p.second);
  g_object_set_data (G_OBJECT (element), RUNTIME_KEY, NULL);
  g_strfreev (groups);
  g_key_file_free (key_file);
  return ret;
}

gboolean
nvdsevi_parse_config_file (GstElement * element, const gchar * cfg_file_path,
    GstNvDsEviConfig * config, gboolean runtime)
{
  return parse_config_file (element, cfg_file_path, config, runtime);
}

gboolean
nvdsevi_parse_config_file (GstElement * element, const gchar * cfg_file_path,
    GstNvDsEviHealthConfig * config, gboolean runtime)
{
  return parse_config_file (element, cfg_file_path, config, runtime);
}

/* Even-odd point in polygon test, with the polygon scaled by sx, sy. */
static gboolean
point_in_polygon (const GstNvDsEviPolygon & poly, gdouble sx, gdouble sy,
    gdouble px, gdouble py)
{
  gboolean in = FALSE;

  for (gsize i = 0, j = poly.size () - 1; i < poly.size (); j = i++) {
    const gdouble xi = poly[i].first * sx, yi = poly[i].second * sy;
    const gdouble xj = poly[j].first * sx, yj = poly[j].second * sy;
    if (((yi > py) != (yj > py)) &&
        (px < (xj - xi) * (py - yi) / (yj - yi) + xi))
      in = !in;
  }
  return in;
}

/* TRUE if the cell [x0, x1) x [y0, y1) touches the polygon: one of its
 * corners or its centre is inside the polygon, or a vertex of the polygon is
 * inside the cell. */
static gboolean
cell_touches_polygon (const GstNvDsEviPolygon & poly, gdouble sx, gdouble sy,
    gdouble x0, gdouble y0, gdouble x1, gdouble y1)
{
  const gdouble e = 0.01;

  if (point_in_polygon (poly, sx, sy, (x0 + x1) / 2, (y0 + y1) / 2) ||
      point_in_polygon (poly, sx, sy, x0 + e, y0 + e) ||
      point_in_polygon (poly, sx, sy, x1 - e, y0 + e) ||
      point_in_polygon (poly, sx, sy, x0 + e, y1 - e) ||
      point_in_polygon (poly, sx, sy, x1 - e, y1 - e))
    return TRUE;
  for (const auto & p : poly) {
    const gdouble x = p.first * sx, y = p.second * sy;
    if (x >= x0 && x < x1 && y >= y0 && y < y1)
      return TRUE;
  }
  return FALSE;
}

guint
nvdsevi_rasterize_excludes (const std::vector<GstNvDsEviPolygon> & excludes,
    guint config_width, guint config_height, guint frame_width,
    guint frame_height, guint cell, guint grid_w, guint grid_h, guint8 * zone)
{
  const gdouble sx = config_width ? (gdouble) frame_width / config_width : 1.0;
  const gdouble sy =
      config_height ? (gdouble) frame_height / config_height : 1.0;
  guint enabled = 0;

  for (guint cy = 0; cy < grid_h; cy++) {
    for (guint cx = 0; cx < grid_w; cx++) {
      const gdouble x0 = (gdouble) cx * cell, y0 = (gdouble) cy * cell;
      guint8 analysed = 1;

      /* An excluded area must be ignored entirely, so it removes every cell
       * it touches. */
      for (const GstNvDsEviPolygon & poly : excludes) {
        if (cell_touches_polygon (poly, sx, sy, x0, y0, x0 + cell,
                y0 + cell)) {
          analysed = 0;
          break;
        }
      }
      zone[cy * grid_w + cx] = analysed;
      enabled += analysed;
    }
  }
  return enabled;
}
