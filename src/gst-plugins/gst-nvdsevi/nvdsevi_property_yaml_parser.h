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
#ifndef __NVDSEVI_PROPERTY_YAML_PARSER_H__
#define __NVDSEVI_PROPERTY_YAML_PARSER_H__

#include <glib.h>

/**
 * Reads an Adaptive EVI configuration file in YAML into @a key_file, one
 * group per top-level entry, with the values as they are written in the file.
 *
 * Only the syntax is checked here. Groups, keys and values are validated by
 * nvdsevi_parse_config_file(), the same way for both formats.
 *
 * @param[in] key_file An empty key file.
 *
 * @return TRUE on success. On failure @a error is set.
 */
gboolean nvdsevi_load_yaml_config_file (GKeyFile * key_file,
    const gchar * cfg_file_path, GError ** error);

#endif /* __NVDSEVI_PROPERTY_YAML_PARSER_H__ */
