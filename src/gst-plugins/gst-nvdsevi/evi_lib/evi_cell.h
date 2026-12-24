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
 * @file evi_cell.h
 * @brief Mean luma of a cell on the GPU, shared by the kernels of the change
 *        detector and of the health statistics.
 */

#ifndef __EVI_CELL_H__
#define __EVI_CELL_H__

#include <cstddef>
#include <cstdint>

namespace evi {

/** Mean of the @a w x (@a y1 - @a y0) cell whose first column is @a x0, in
 * Q4, reading one row out of @a row_step. Integer only: the host references
 * compute the same value. */
__device__ __forceinline__ uint16_t
cell_mean_q4 (const uint8_t * luma, uint32_t pitch, uint32_t x0, uint32_t w,
    uint32_t y0, uint32_t y1, uint32_t row_step)
{
  uint32_t sum = 0, cnt = 0;

  const bool words = ((((size_t) luma + x0) | pitch | w) & 3u) == 0;
  for (uint32_t y = y0; y < y1; y += row_step) {
    const uint8_t *row = luma + (size_t) y * pitch + x0;
    if (words) {
      const uint32_t *row32 = (const uint32_t *) row;
      uint32_t acc = 0;
      for (uint32_t k = 0; k < w / 4; k++) {
        uint32_t v = row32[k];
        acc += (v & 0x00FF00FFu) + ((v >> 8) & 0x00FF00FFu);
        if ((k & 15u) == 15u) {
          sum += (acc & 0xFFFFu) + (acc >> 16);
          acc = 0;
        }
      }
      sum += (acc & 0xFFFFu) + (acc >> 16);
    } else {
      for (uint32_t x = 0; x < w; x++)
        sum += row[x];
    }
    cnt += w;
  }
  return (uint16_t) ((sum * 16u + cnt / 2u) / cnt);
}

} // namespace evi

#endif /* __EVI_CELL_H__ */
