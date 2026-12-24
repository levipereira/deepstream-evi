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
 * @file gstnvdsevi_surface.h
 * @brief Which surfaces the EVI elements can analyse.
 */

#ifndef __GST_NVDSEVI_SURFACE_H__
#define __GST_NVDSEVI_SURFACE_H__

#include <glib.h>

#include "nvbufsurface.h"

/** Returns TRUE if the luma plane of a surface of the batch @a surf can be
 * read by a kernel running on @a gpu_id. */
gboolean gst_nvdsevi_surface_supported (const NvBufSurface * surf,
    const NvBufSurfaceParams * params, guint gpu_id);

#endif /* __GST_NVDSEVI_SURFACE_H__ */
