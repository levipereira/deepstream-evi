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
 * @file gstnvdsevi.cpp
 * @brief Adaptive EVI (Efficient Video Inference) plugin entry point.
 */

#include <gst/gst.h>

#include "gstnvdsevigate.h"
#include "gstnvdsevihealth.h"
#include "gstnvdseviungate.h"

#ifndef PACKAGE
#define PACKAGE "nvdsevi"
#endif

#define PACKAGE_DESCRIPTION \
    "Adaptive EVI (Efficient Video Inference) plugin for DeepStream"
#define PACKAGE_LICENSE "Apache 2.0"
#define PACKAGE_NAME "Adaptive EVI"
#define PACKAGE_URL "https://github.com/levipereira/deepstream-evi"

static gboolean
nvdsevi_plugin_init (GstPlugin * plugin)
{
  return gst_element_register (plugin, "nvdsevigate", GST_RANK_PRIMARY,
      GST_TYPE_NVDSEVIGATE) &&
      gst_element_register (plugin, "nvdseviungate", GST_RANK_PRIMARY,
      GST_TYPE_NVDSEVIUNGATE) &&
      gst_element_register (plugin, "nvdsevihealth", GST_RANK_PRIMARY,
      GST_TYPE_NVDSEVIHEALTH);
}

GST_PLUGIN_DEFINE (GST_VERSION_MAJOR,
    GST_VERSION_MINOR,
    nvdsgst_evi,
    PACKAGE_DESCRIPTION,
    nvdsevi_plugin_init, EVI_VERSION, PACKAGE_LICENSE, PACKAGE_NAME,
    PACKAGE_URL)
