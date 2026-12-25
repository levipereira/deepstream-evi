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
 * @file test_evi_config.cpp
 * @brief Test of the configuration file parser: a YAML file and a key file
 *        with the same settings must give the same configuration and the same
 *        errors.
 *
 * Needs GStreamer and yaml-cpp, but no GPU: the parser runs on a stand-in
 * element with the properties the files use, not on nvdsevigate, and no
 * GStreamer plugin is loaded.
 */

#include <gst/gst.h>
#include <glib/gstdio.h>

#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

#include "nvdsevi_property_parser.h"

GST_DEBUG_CATEGORY (gst_nvdsevigate_debug);

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf ("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)

/* Stand-in element. All properties but the first two are unsigned integers. */
enum
{
  PROP_0,
  PROP_ENABLE,
  PROP_GLOBAL_CHANGE_RATIO,
  PROP_FIRST_UINT
};

struct UintProperty
{
  const gchar *name;
  guint max;
  gint mutability;
};

static const UintProperty uint_properties[] = {
  { "cell-size", 64, GST_PARAM_MUTABLE_READY },
  { "mode", 1, GST_PARAM_MUTABLE_PLAYING },
  { "threshold", 255, GST_PARAM_MUTABLE_PLAYING },
  { "noise-factor", 255, GST_PARAM_MUTABLE_PLAYING },
  { "min-cells", G_MAXUINT, GST_PARAM_MUTABLE_PLAYING },
  { "warmup-ms", G_MAXUINT, GST_PARAM_MUTABLE_PLAYING },
  { "hold-ms", G_MAXUINT, GST_PARAM_MUTABLE_PLAYING },
  { "object-hold-ms", G_MAXUINT, GST_PARAM_MUTABLE_PLAYING },
  { "heartbeat-ms", G_MAXUINT, GST_PARAM_MUTABLE_PLAYING },
  { "heartbeat-min-ms", G_MAXUINT, GST_PARAM_MUTABLE_PLAYING },
  { "heartbeat-max-ms", 600000, GST_PARAM_MUTABLE_PLAYING },
  { "feedback-timeout-ms", G_MAXUINT, GST_PARAM_MUTABLE_PLAYING },
  { "static-object-interval", 60, GST_PARAM_MUTABLE_PLAYING },
  { "static-object-delay-ms", G_MAXUINT, GST_PARAM_MUTABLE_PLAYING },
  { "background-tau-ms", G_MAXUINT, GST_PARAM_MUTABLE_PLAYING },
  { "stats-interval", G_MAXUINT, GST_PARAM_MUTABLE_PLAYING }
};

struct TestElement
{
  GstElement parent;
  gboolean enable;
  gdouble ratio;
  guint values[G_N_ELEMENTS (uint_properties)];
};

struct TestElementClass
{
  GstElementClass parent_class;
};

G_DEFINE_TYPE (TestElement, test_element, GST_TYPE_ELEMENT);

static void
test_element_set_property (GObject * object, guint id, const GValue * value,
    GParamSpec *)
{
  TestElement *self = (TestElement *) object;

  if (id == PROP_ENABLE)
    self->enable = g_value_get_boolean (value);
  else if (id == PROP_GLOBAL_CHANGE_RATIO)
    self->ratio = g_value_get_double (value);
  else
    self->values[id - PROP_FIRST_UINT] = g_value_get_uint (value);
}

static void
test_element_get_property (GObject * object, guint id, GValue * value,
    GParamSpec *)
{
  TestElement *self = (TestElement *) object;

  if (id == PROP_ENABLE)
    g_value_set_boolean (value, self->enable);
  else if (id == PROP_GLOBAL_CHANGE_RATIO)
    g_value_set_double (value, self->ratio);
  else
    g_value_set_uint (value, self->values[id - PROP_FIRST_UINT]);
}

static void
test_element_class_init (TestElementClass * klass)
{
  GObjectClass *gobject_class = G_OBJECT_CLASS (klass);
  const GParamFlags rw = (GParamFlags) (G_PARAM_READWRITE |
      G_PARAM_STATIC_STRINGS | GST_PARAM_MUTABLE_PLAYING);

  gobject_class->set_property = test_element_set_property;
  gobject_class->get_property = test_element_get_property;
  g_object_class_install_property (gobject_class, PROP_ENABLE,
      g_param_spec_boolean ("enable", "", "", FALSE, rw));
  g_object_class_install_property (gobject_class, PROP_GLOBAL_CHANGE_RATIO,
      g_param_spec_double ("global-change-ratio", "", "", 0.0, 1.0, 0.0, rw));
  for (guint i = 0; i < G_N_ELEMENTS (uint_properties); i++)
    g_object_class_install_property (gobject_class, PROP_FIRST_UINT + i,
        g_param_spec_uint (uint_properties[i].name, "", "", 0,
            uint_properties[i].max, 0, (GParamFlags) (G_PARAM_READWRITE |
                G_PARAM_STATIC_STRINGS | uint_properties[i].mutability)));
}

static void
test_element_init (TestElement *)
{
}

/** What parsing a file did. */
struct Result
{
  gboolean ok = FALSE;
  GstNvDsEviConfig config;
  gboolean enable = FALSE;
  gdouble ratio = 0;
  guint values[G_N_ELEMENTS (uint_properties)] = { 0 };
  guint errors = 0;
  guint warnings = 0;
  /** Reason given in the message, without the path of the file. */
  std::string reason;

  guint value (const gchar * name) const
  {
    for (guint i = 0; i < G_N_ELEMENTS (uint_properties); i++) {
      if (!g_strcmp0 (uint_properties[i].name, name))
        return values[i];
    }
    return G_MAXUINT;
  }
};

static Result
parse (const gchar * path, gboolean runtime = FALSE)
{
  Result r;
  GstElement *element =
      GST_ELEMENT (g_object_new (test_element_get_type (), NULL));
  GstBus *bus = gst_bus_new ();
  GstMessage *msg;

  gst_object_ref_sink (element);
  gst_element_set_bus (element, bus);
  /* A failure must leave the configuration it was given alone. */
  r.config.config_width = 12345;
  r.ok = nvdsevi_parse_config_file (element, path, &r.config, runtime);
  r.enable = ((TestElement *) element)->enable;
  r.ratio = ((TestElement *) element)->ratio;
  std::memcpy (r.values, ((TestElement *) element)->values, sizeof (r.values));

  while ((msg = gst_bus_pop (bus))) {
    GError *error = NULL;
    gchar *debug = NULL;

    if (GST_MESSAGE_TYPE (msg) == GST_MESSAGE_ERROR) {
      gst_message_parse_error (msg, &error, &debug);
      r.errors++;
    } else if (GST_MESSAGE_TYPE (msg) == GST_MESSAGE_WARNING) {
      gst_message_parse_warning (msg, &error, &debug);
      r.warnings++;
    }
    if (debug) {
      /* "file(line): function (): /element:\nreason" */
      const gchar *text = std::strstr (debug, ":\n");
      r.reason = text ? text + 2 : debug;
      const size_t at = r.reason.find (path);
      if (at != std::string::npos)
        r.reason.replace (at, std::strlen (path), "<file>");
    }
    g_clear_error (&error);
    g_free (debug);
    gst_message_unref (msg);
  }

  if (r.ok) {
    CHECK (r.errors == 0 && r.warnings == 0);
  } else {
    CHECK (r.errors == (runtime ? 0u : 1u) && r.warnings == (runtime ? 1u : 0u));
    CHECK (r.config.config_width == 12345 && r.config.sources.empty ());
    CHECK (!r.enable && r.ratio == 0);
    for (const guint v : r.values)
      CHECK (v == 0);
  }
  gst_element_set_bus (element, NULL);
  gst_object_unref (bus);
  gst_object_unref (element);
  return r;
}

static std::string tmp_dir;

/** Parses @a text written to a file with the given extension. */
static Result
parse_text (const std::string & text, const char *extension,
    gboolean runtime = FALSE)
{
  const std::string path = tmp_dir + "/config" + extension;

  CHECK (g_file_set_contents (path.c_str (), text.data (),
          (gssize) text.size (), NULL));
  Result r = parse (path.c_str (), runtime);
  g_unlink (path.c_str ());
  return r;
}

static bool
same (const Result & a, const Result & b)
{
  if (a.ok != b.ok || a.reason != b.reason || a.enable != b.enable ||
      a.ratio != b.ratio || std::memcmp (a.values, b.values,
          sizeof (a.values)) ||
      a.config.config_width != b.config.config_width ||
      a.config.config_height != b.config.config_height ||
      a.config.sources.size () != b.config.sources.size ()) {
    std::printf ("  key file: ok=%d %s\n  YAML:     ok=%d %s\n", a.ok,
        a.reason.c_str (), b.ok, b.reason.c_str ());
    return false;
  }
  for (const auto & s : a.config.sources) {
    auto it = b.config.sources.find (s.first);
    if (it == b.config.sources.end ())
      return false;
    const GstNvDsEviSourceConfig & x = s.second, & y = it->second;
    if (x.enable != y.enable || x.set != y.set ||
        x.threshold != y.threshold || x.noise_factor != y.noise_factor ||
        x.exclusion_as_exit != y.exclusion_as_exit ||
        x.activity_events != y.activity_events || x.excludes != y.excludes ||
        x.state.warmup_ms != y.state.warmup_ms ||
        x.state.hold_ms != y.state.hold_ms ||
        x.state.heartbeat_ms != y.state.heartbeat_ms ||
        x.state.heartbeat_min_ms != y.state.heartbeat_min_ms ||
        x.state.heartbeat_max_ms != y.state.heartbeat_max_ms ||
        x.state.background_tau_ms != y.state.background_tau_ms ||
        x.state.min_cells != y.state.min_cells ||
        x.state.global_change_ratio != y.state.global_change_ratio ||
        x.state.object_hold_ms != y.state.object_hold_ms ||
        x.state.static_interval != y.state.static_interval ||
        x.state.static_delay_ms != y.state.static_delay_ms ||
        x.state.feedback_timeout_ms != y.state.feedback_timeout_ms)
      return false;
  }
  return true;
}

int
main (int argc, char **argv)
{
  gchar *dir = g_dir_make_tmp ("test_evi_config_XXXXXX", NULL);

  if (!dir) {
    std::printf ("FAIL: no temporary directory\n");
    return 1;
  }
  tmp_dir = dir;
  g_free (dir);

  /* No plugins: scanning the DeepStream ones could touch the GPU. */
  const std::string registry = tmp_dir + "/registry.bin";
  for (const char *name : { "GST_PLUGIN_PATH", "GST_PLUGIN_PATH_1_0",
        "GST_PLUGIN_SYSTEM_PATH", "GST_PLUGIN_SYSTEM_PATH_1_0" })
    g_setenv (name, "", TRUE);
  g_setenv ("GST_REGISTRY", registry.c_str (), TRUE);
  g_setenv ("GST_REGISTRY_1_0", registry.c_str (), TRUE);
  gst_init (&argc, &argv);
  GST_DEBUG_CATEGORY_INIT (gst_nvdsevigate_debug, "nvdsevigate", 0,
      "test_evi_config");

  /* The files of the repository that exist in both formats. */
  for (const std::string name : { "../configs/config_nvdsevi",
        "configs/config_test_sources", "configs/config_test_reload_b",
        "configs/config_test_bad_key", "configs/config_test_bad_value",
        "configs/does_not_exist" }) {
    const Result ini = parse ((name + ".txt").c_str ());
    const Result yaml = parse ((name + ".yml").c_str ());
    const bool valid = name.find ("bad") == std::string::npos &&
        name.find ("not_exist") == std::string::npos;

    CHECK (ini.ok == valid && yaml.ok == valid);
    if (name.find ("not_exist") == std::string::npos)
      CHECK (same (ini, yaml));
    else
      /* Only the wording of the system error differs. */
      CHECK (yaml.reason.find ("No such file") != std::string::npos);
    std::printf ("%s.yml: %s\n", name.c_str (),
        yaml.ok ? "ok" : yaml.reason.c_str ());
  }

  /* Every file of the repository, but the broken ones, is accepted. */
  for (const std::string dir : { "../configs", "../configs/demo", "configs" }) {
    GDir *d = g_dir_open (dir.c_str (), 0, NULL);
    const gchar *name;
    guint files = 0;

    CHECK (d);
    while (d && (name = g_dir_read_name (d))) {
      const std::string path = dir + "/" + name;
      if (g_file_test (path.c_str (), G_FILE_TEST_IS_DIR))
        continue;
      const bool broken = std::strstr (name, "_bad_") ||
          std::strstr (name, "_malformed");
      const Result r = parse (path.c_str ());
      if (r.ok == broken) {
        std::printf ("FAIL: %s: ok=%d %s\n", path.c_str (), r.ok,
            r.reason.c_str ());
        g_fail++;
      }
      files++;
    }
    CHECK (files > 0);
    std::printf ("%s: %u files checked\n", dir.c_str (), files);
    if (d)
      g_dir_close (d);
  }

  /* The sample file, value by value: both formats could be wrong alike. */
  {
    const Result r = parse ("../configs/config_nvdsevi.yml");

    CHECK (r.ok && r.enable && r.value ("hold-ms") == 2000);
    CHECK (r.value ("heartbeat-ms") == 10000 && r.value ("cell-size") == 16);
    CHECK (r.config.config_width == 1920 && r.config.config_height == 1080);
    CHECK (r.config.sources.size () == 3);
    CHECK (r.config.sources.at (0).excludes.size () == 2);
    CHECK (r.config.sources.at (0).excludes[0].size () == 4);
    CHECK (r.config.sources.at (0).excludes[0][1] ==
        std::make_pair (1900.0, 1000.0));
    CHECK (r.config.sources.at (0).state.hold_ms == 5000);
    CHECK (r.config.sources.at (1).threshold == 6);
    CHECK (r.config.sources.at (1).set == (NVDSEVI_SET_THRESHOLD |
            NVDSEVI_SET_MIN_CELLS | NVDSEVI_SET_HEARTBEAT_MS));
    CHECK (!r.config.sources.at (2).enable);
  }

  /* The comments of the sample files list every key a [source-N] group
   * accepts. */
  {
    std::vector<std::string> keys = { "enable", "exclusion-as-exit",
      "activity-events", "global-change-ratio", "exclude-<label>" };
    guint listed = 0;

    for (const UintProperty & p : uint_properties)
      if (parse_text (std::string ("[property]\n[source-0]\n") + p.name +
              "=1\n", ".txt").ok)
        keys.push_back (p.name);
    for (const char *path : { "../configs/config_nvdsevi.txt",
          "../configs/config_nvdsevi.yml" }) {
      gchar *text = NULL;
      CHECK (g_file_get_contents (path, &text, NULL, NULL));
      const std::string whole = text ? text : "";
      const size_t from = whole.find ("# Keys accepted in a ");
      const size_t to = whole.find ("# A source without a group");
      g_free (text);
      CHECK (from != std::string::npos && to != std::string::npos);
      const std::string list = whole.substr (from, to - from);
      for (const std::string & key : keys) {
        bool found = false;
        for (size_t at = list.find (key); at != std::string::npos;
            at = list.find (key, at + 1))
          found |= list[at - 1] == ' ' &&
              strchr (" ,\n", list[at + key.size ()]) != NULL;
        if (!found)
          std::printf ("%s does not list %s\n", path, key.c_str ());
        CHECK (found);
        listed += found;
      }
    }
    std::printf ("sample files: %u keys listed\n", listed);
    CHECK (keys.size () == 18);
  }

  /* The same settings, right or wrong, in both formats. */
  static const struct
  {
    bool ok;
    const char *ini;
    const char *yaml;
  } pairs[] = {
    { true, "[property]\n", "property:\n" },
    { true, "[property]\n[source-3]\n", "property:\nsource-3:\n" },
    { true, "[property]\n[source-0]\nenable=true\nexclusion-as-exit=1\n"
      "activity-events=0\nglobal-change-ratio=0.25\nheartbeat-min-ms=500\n"
      "heartbeat-max-ms=60000\nwarmup-ms=1\nobject-hold-ms=2\n"
      "feedback-timeout-ms=3\nbackground-tau-ms=4\nnoise-factor=5\n",
      "property:\nsource-0:\n  enable: true\n  exclusion-as-exit: 1\n"
      "  activity-events: 0\n  global-change-ratio: 0.25\n"
      "  heartbeat-min-ms: 500\n  heartbeat-max-ms: 60000\n  warmup-ms: 1\n"
      "  object-hold-ms: 2\n  feedback-timeout-ms: 3\n"
      "  background-tau-ms: 4\n  noise-factor: 5\n" },
    { true, "[property]\nglobal-change-ratio=0.5\n[source-0]\n"
      "exclude-a=1;2;3;4;5;6\n",
      "---\nproperty: { global-change-ratio: 0.5 }\nsource-0:\n"
      "  exclude-a: \"1;2;3;4;5;6\"   # quoted, with a comment\n...\n" },
    { false, "", "" },
    { false, "# nothing\n", "# nothing\n" },
    { false, "[source-0]\nenable=1\n", "source-0:\n  enable: 1\n" },
    { false, "[property]\n[camera-0]\n", "property:\ncamera-0:\n" },
    { false, "[property]\n[source-]\n", "property:\nsource-:\n" },
    { false, "[property]\n[source-1a]\n", "property:\nsource-1a:\n" },
    { false, "[property]\nno-such-key=1\n", "property:\n  no-such-key: 1\n" },
    { false, "[property]\nname=x\n", "property:\n  name: x\n" },
    { true, "[property]\nhold-ms=4294967295\n",
      "property:\n  hold-ms: 4294967295\n" },
    { false, "[property]\nhold-ms=-1\n", "property:\n  hold-ms: -1\n" },
    { false, "[property]\nhold-ms=4294967296\n",
      "property:\n  hold-ms: 4294967296\n" },
    { false, "[property]\nhold-ms=99999999999999999999\n",
      "property:\n  hold-ms: 99999999999999999999\n" },
    { false, "[property]\nhold-ms=1.5\n", "property:\n  hold-ms: 1.5\n" },
    { false, "[property]\nhold-ms=0x10\n", "property:\n  hold-ms: 0x10\n" },
    { false, "[property]\nthreshold=256\n",
      "property:\n  threshold: 256\n" },
    { false, "[property]\nglobal-change-ratio=1.5\n",
      "property:\n  global-change-ratio: 1.5\n" },
    { false, "[property]\nglobal-change-ratio=-0.1\n",
      "property:\n  global-change-ratio: -0.1\n" },
    { false, "[property]\nglobal-change-ratio=nan\n",
      "property:\n  global-change-ratio: nan\n" },
    { false, "[property]\nenable=2\n", "property:\n  enable: 2\n" },
    { false, "[property]\nhold-ms=soon\n", "property:\n  hold-ms: soon\n" },
    { false, "[property]\nconfig-width=0\n", "property:\n  config-width: 0\n" },
    { false, "[property]\nconfig-width=640\n",
      "property:\n  config-width: 640\n" },
    { false, "[property]\n[source-0]\nenable=2\n",
      "property:\nsource-0:\n  enable: 2\n" },
    { false, "[property]\n[source-0]\nenable=yes\n",
      "property:\nsource-0:\n  enable: yes\n" },
    { false, "[property]\n[source-0]\nthreshold=256\n",
      "property:\nsource-0:\n  threshold: 256\n" },
    { false, "[property]\n[source-0]\nthreshold=1.5\n",
      "property:\nsource-0:\n  threshold: 1.5\n" },
    { false, "[property]\n[source-0]\nhold-ms=99999999999\n",
      "property:\nsource-0:\n  hold-ms: 99999999999\n" },
    { false, "[property]\n[source-0]\nglobal-change-ratio=nan\n",
      "property:\nsource-0:\n  global-change-ratio: nan\n" },
    { false, "[property]\n[source-0]\nglobal-change-ratio=1.5\n",
      "property:\nsource-0:\n  global-change-ratio: 1.5\n" },
    { false, "[property]\n[source-0]\nexclude-a=1;2;3;4\n",
      "property:\nsource-0:\n  exclude-a: 1;2;3;4\n" },
    { false, "[property]\n[source-0]\nexclude-a=1;2;3;4;5\n",
      "property:\nsource-0:\n  exclude-a: 1;2;3;4;5\n" },
    { false, "[property]\n[source-0]\nexclude-a=1;2;3;4;5;-6\n",
      "property:\nsource-0:\n  exclude-a: 1;2;3;4;5;-6\n" },
    { false, "[property]\n[source-0]\nexclude-a=1;2;3;4;5;x\n",
      "property:\nsource-0:\n  exclude-a: 1;2;3;4;5;x\n" },
    /* Nothing is applied when the mistake is at the end. */
    { false, "[property]\nhold-ms=7\n[source-0]\nenable=0\nhold=1\n",
      "property:\n  hold-ms: 7\nsource-0:\n  enable: 0\n  hold: 1\n" }
  };
  for (const auto & p : pairs) {
    const Result ini = parse_text (p.ini, ".txt");
    const Result yaml = parse_text (p.yaml, ".yaml");

    if (ini.ok != p.ok || !same (ini, yaml)) {
      std::printf ("FAIL: the formats differ, or the result is wrong, for:\n"
          "%s\n%s\n", p.ini, p.yaml);
      g_fail++;
    }
    /* Reloaded while playing: the same outcome, as a warning. */
    CHECK (same (parse_text (p.ini, ".txt", TRUE),
            parse_text (p.yaml, ".yaml", TRUE)));
  }

  /* An empty value is refused in both formats, with their own message. */
  for (const char *key : { "hold-ms", "global-change-ratio", "enable" }) {
    for (const char *group : { "property", "source-0" }) {
      for (const bool runtime : { false, true }) {
        const std::string ini = std::string ("[property]\n[") + group + "]\n" +
            key + "=\n";
        const std::string yaml = (g_strcmp0 (group, "property") ?
            std::string ("property:\n") : std::string ()) + group + ":\n  " +
            key + ":\n";

        CHECK (!parse_text (ini, ".txt", runtime).ok);
        CHECK (!parse_text (yaml, ".yml", runtime).ok);
      }
    }
  }

  /* Numbers are decimal, and blanks around them do not matter. */
  CHECK (parse_text ("[property]\nhold-ms= 010 \n", ".txt").value (
          "hold-ms") == 10);
  CHECK (parse_text ("property:\n  hold-ms:  010 \n", ".yml").value (
          "hold-ms") == 10);

  /* A key file merges what is given twice; YAML refuses it (below). */
  {
    const Result r = parse_text ("[property]\nhold-ms=7\nhold-ms=8\n"
        "[source-0]\nhold-ms=1\n[source-0]\nwarmup-ms=2\n", ".txt");
    CHECK (r.ok && r.value ("hold-ms") == 8);
    CHECK (r.config.sources.at (0).set ==
        (NVDSEVI_SET_HOLD_MS | NVDSEVI_SET_WARMUP_MS));
  }

  /* Mistakes only a YAML file can have. */
  static const struct
  {
    const char *yaml;
    const char *reason;
  } broken[] = {
    { "property:\n  hold-ms: \"7\n", "yaml-cpp: error" },
    { "property:\n  hold-ms: '7\n\n", "yaml-cpp: error" },
    { "property:\n  hold-ms: 7\n heartbeat-ms: 7\n", "yaml-cpp: error" },
    { "property:\n\thold-ms: 7\n", "yaml-cpp: error" },
    { "property:\n  hold-ms:7\n  heartbeat-ms: 7\n", "yaml-cpp: error" },
    { "property:\n  hold-ms:7\n", "'property' must be a group" },
    { "property:\nhold-ms: 7\n", "'hold-ms' must be a group" },
    { "property: 7\n", "'property' must be a group" },
    { "property:\n  - hold-ms: 7\n", "'property' must be a group" },
    { "- property\n", "expected groups" },
    { "property\n", "expected groups" },
    { "[property]\nhold-ms=7\n", "expected groups" },
    { "property:\n  hold-ms:\n", "hold-ms has no value" },
    { "property:\n  hold-ms: ~\n", "hold-ms has no value" },
    { "property:\n  hold-ms: \"\"\n", "hold-ms has no value" },
    { "property:\nsource-0:\n  exclude-a: # 1;2;3;4;5;6\n",
      "exclude-a has no value" },
    { "property:\n  hold-ms: 7\n---\nsource-0:\n  enable: 0\n",
      "more than one YAML document" },
    { "property:\n  hold-ms: 7\n  hold-ms: 8\n", "duplicate key 'hold-ms'" },
    { "property:\nsource-0:\n  enable: 0\nsource-0:\n  hold-ms: 8\n",
      "duplicate group [source-0]" },
    { "property:\nsource-0:\n  exclude-a: [1, 2, 3, 4, 5, 6]\n",
      "exclude-a must be a single value" },
    { "property:\nsource-0:\n  exclude-a:\n    - 1;2;3;4;5;6\n",
      "exclude-a must be a single value" },
    { "property:\nsource-0:\n  hold-ms: { a: 1 }\n",
      "hold-ms must be a single value" },
    { "property:\n  hold-ms: \"7\\0 8\"\n", "hold-ms must be a single value" },
    { "property:\n  \"hold-ms[a]\": 7\n", "invalid key name" },
    { "property:\n  \"\": 7\n", "invalid key name" },
    { "property:\n  [hold-ms]: 7\n", "invalid key name" },
    { "property:\n\"source-0]\":\n  enable: 0\n", "invalid group name" },
    { "property: &a { hold-ms: 7 }\nsource-0:\n  <<: *a\n",
      "<< must be a single value" }
  };
  for (const auto & b : broken) {
    for (const bool runtime : { false, true }) {
      const Result r = parse_text (b.yaml, ".yml", runtime);

      if (r.ok || r.reason.find (b.reason) == std::string::npos) {
        std::printf ("FAIL: ok=%d reason=%s for:\n%s\n", r.ok,
            r.reason.c_str (), b.yaml);
        g_fail++;
      } else if (!runtime) {
        std::printf ("refused: %s\n", r.reason.c_str ());
      }
    }
  }

  {
    const Result r = parse ("configs/config_test_malformed.yml");
    CHECK (!r.ok && r.reason.find ("yaml-cpp: error") != std::string::npos);
  }

  /* A file cut anywhere is parsed or refused, without a crash. */
  {
    gchar *text = NULL;
    guint refused = 0;

    CHECK (g_file_get_contents ("../configs/config_nvdsevi.yml", &text, NULL,
            NULL));
    const std::string whole = text ? text : "";
    g_free (text);
    for (size_t n = 0; n < whole.size (); n++)
      refused += !parse_text (whole.substr (0, n), ".yml").ok;
    std::printf ("cut files: %u of %zu refused\n", refused, whole.size ());
    CHECK (refused > 0);
  }

  /* A path that cannot be read as a file. */
  {
    const std::string path = tmp_dir + "/directory.yml";
    g_mkdir (path.c_str (), 0700);
    CHECK (!parse (path.c_str ()).ok);
    g_rmdir (path.c_str ());
  }

  /* While playing, a property that cannot change is left alone. */
  for (const char *path : { "configs/config_test_reload_b.txt",
        "configs/config_test_reload_b.yml" }) {
    const Result r = parse (path, TRUE);
    CHECK (r.ok && r.value ("hold-ms") == 400 && r.value ("cell-size") == 0);
    CHECK (r.config.sources.at (0).excludes.size () == 1);
  }

  /* The extension selects the format. */
  CHECK (parse_text ("property:\n", ".yml").ok);
  CHECK (parse_text ("property:\n", ".yaml").ok);
  CHECK (!parse_text ("property:\n", ".txt").ok);
  CHECK (parse_text ("[property]\n", "").ok);
  CHECK (parse_text ("[property]\n", ".yml.txt").ok);

  g_unlink (registry.c_str ());
  g_rmdir (tmp_dir.c_str ());
  std::printf ("test_evi_config: %s\n", g_fail ? "FAILED" : "PASSED");
  return g_fail ? 1 : 0;
}
