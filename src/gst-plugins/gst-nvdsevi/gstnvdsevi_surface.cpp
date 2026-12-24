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
 * @file gstnvdsevi_surface.cpp
 * @brief Which surfaces the EVI elements can analyse.
 */

#include "gstnvdsevi_surface.h"

gboolean
gst_nvdsevi_surface_supported (const NvBufSurface * surf,
    const NvBufSurfaceParams * params, guint gpu_id)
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
  if (!mem_ok || surf->gpuId != gpu_id || !params->dataPtr)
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
