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
 * @file nvdsevi_property_yaml_parser.cpp
 * @brief Reader of the Adaptive EVI configuration file in YAML.
 *
 * The file has the groups and keys of the key file format, each group as a
 * map of single values:
 *
 *   property:
 *     hold-ms: 2000
 *   source-0:
 *     exclude-clock: 1500;1000;1900;1000;1900;1060;1500;1060
 */

#include <string>
#include <vector>

#include <yaml-cpp/yaml.h>

#include "nvdsevi_property_yaml_parser.h"

#define YAML_ERROR(error, node, fmt, ...) \
  g_set_error (error, G_KEY_FILE_ERROR, G_KEY_FILE_ERROR_PARSE, \
      "line %d: " fmt, (node).Mark ().line + 1, __VA_ARGS__)

/* GKeyFile ignores a group or key with a name it cannot hold, so such a name
 * has to be refused here. */
static gboolean
is_valid_name (const YAML::Node & node)
{
  if (!node.IsScalar ())
    return FALSE;

  const std::string & name = node.Scalar ();
  if (name.empty () || name.front () == ' ' || name.back () == ' ')
    return FALSE;
  for (const char c : name) {
    if (c == '[' || c == ']' || c == '=' || g_ascii_iscntrl (c))
      return FALSE;
  }
  return TRUE;
}

static gboolean
load_group (GKeyFile * key_file, const gchar * group, const YAML::Node & keys,
    GError ** error)
{
  /* Create the group even if it has no keys, as [group] does in a key file. */
  g_key_file_set_value (key_file, group, "key", "");
  g_key_file_remove_key (key_file, group, "key", NULL);

  if (keys.IsNull ())
    return TRUE;
  if (!keys.IsMap ()) {
    YAML_ERROR (error, keys, "'%s' must be a group of indented 'key: value' "
        "lines", group);
    return FALSE;
  }

  for (const auto & entry : keys) {
    if (!is_valid_name (entry.first)) {
      YAML_ERROR (error, entry.first, "invalid key name in group [%s]", group);
      return FALSE;
    }
    const gchar *key = entry.first.Scalar ().c_str ();

    if (g_key_file_has_key (key_file, group, key, NULL)) {
      YAML_ERROR (error, entry.first, "duplicate key '%s' in group [%s]", key,
          group);
      return FALSE;
    }
    /* The value goes on as text: YAML types (yes, 0x10, 1e3) have no meaning
     * here, so that both formats accept the same values. */
    if (entry.second.IsNull () ||
        (entry.second.IsScalar () && entry.second.Scalar ().empty ())) {
      YAML_ERROR (error, entry.first, "[%s] %s has no value", group, key);
      return FALSE;
    }
    if (!entry.second.IsScalar () ||
        entry.second.Scalar ().find ('\0') != std::string::npos) {
      YAML_ERROR (error, entry.first, "[%s] %s must be a single value; lists "
          "are written as x;y;x;y;...", group, key);
      return FALSE;
    }
    g_key_file_set_value (key_file, group, key,
        entry.second.Scalar ().c_str ());
  }
  return TRUE;
}

gboolean
nvdsevi_load_yaml_config_file (GKeyFile * key_file,
    const gchar * cfg_file_path, GError ** error)
{
  gchar *contents = NULL;
  gsize length = 0;
  std::string text;

  /* Not YAML::LoadFile(), which does not say why a file cannot be read. */
  if (!g_file_get_contents (cfg_file_path, &contents, &length, error))
    return FALSE;
  text.assign (contents, length);
  g_free (contents);
  /* yaml-cpp 0.8 accepts a quote that is never closed when a line break ends
   * the file, and refuses it otherwise. */
  text.erase (text.find_last_not_of (" \t\r\n") + 1);

  /* yaml-cpp reports errors with exceptions, which must not reach GStreamer. */
  try {
    const std::vector<YAML::Node> docs = YAML::LoadAll (text);

    if (docs.empty () || (docs.size () == 1 && docs[0].IsNull ()))
      return TRUE;
    if (!docs[0].IsMap ()) {
      YAML_ERROR (error, docs[0], "%s", "expected groups as 'name:' lines");
      return FALSE;
    }
    if (docs.size () > 1) {
      g_set_error_literal (error, G_KEY_FILE_ERROR, G_KEY_FILE_ERROR_PARSE,
          "more than one YAML document in the file");
      return FALSE;
    }

    for (const auto & entry : docs[0]) {
      if (!is_valid_name (entry.first)) {
        YAML_ERROR (error, entry.first, "%s", "invalid group name");
        return FALSE;
      }
      const gchar *group = entry.first.Scalar ().c_str ();

      if (g_key_file_has_group (key_file, group)) {
        YAML_ERROR (error, entry.first, "duplicate group [%s]", group);
        return FALSE;
      }
      if (!load_group (key_file, group, entry.second, error))
        return FALSE;
    }
  } catch (const YAML::Exception & e) {
    g_set_error_literal (error, G_KEY_FILE_ERROR, G_KEY_FILE_ERROR_PARSE,
        e.what ());
    return FALSE;
  }
  return TRUE;
}
