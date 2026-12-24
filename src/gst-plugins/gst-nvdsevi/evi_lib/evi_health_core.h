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
 * @file evi_health_core.h
 * @brief Picture statistics for the health of a camera: dark, bright and
 *        repeated cells, and the sharpness of each cell against a slowly
 *        learned reference.
 *
 * Independent of GStreamer and DeepStream, like evi_core.h, with the same two
 * implementations that must give bit-identical results:
 *   - CudaHealthCore: frames live in CUDA device (or unified) memory.
 *   - RefHealthCore:  frames live in host memory (reference for tests).
 *
 * The core only measures. What the numbers mean is decided by HealthState,
 * in evi_health_state.h.
 *
 * Fixed point: cell means are Q4 grey levels, the sharpness of a cell is Q8
 * grey levels (mean difference between horizontal neighbours) and its
 * reference is Q16.
 */

#ifndef __EVI_HEALTH_CORE_H__
#define __EVI_HEALTH_CORE_H__

#include <cstdint>
#include <memory>
#include <string>

#include "evi_core.h"

#ifdef __CUDACC__
#define EVI_HOST_DEVICE __host__ __device__
#else
#define EVI_HOST_DEVICE
#endif

namespace evi {

/** Frame flag: forget the slot; the previous picture and the sharpness
 * reference are taken from this frame. */
constexpr uint32_t kHealthReset = 1u << 0;

/** Result flag: the slot was started, or started again, by this frame.
 * There was nothing to compare with: every cell counts as different and no
 * cell as textured. */
constexpr uint32_t kHealthResultReset = 1u << 0;

/** Rows of a cell used to measure its sharpness: one out of this many. */
constexpr uint32_t kSharpnessRowStep = 4;

/** A cell has texture when its sharpness reference is at least this, Q16. */
constexpr uint32_t kTextureFloorQ16 = 2u << 16;

/** One frame to analyse. */
struct HealthInput
{
  /** First byte of the 8-bit luma plane. */
  const uint8_t *luma = nullptr;
  uint32_t pitch = 0;
  uint32_t width = 0;
  uint32_t height = 0;
  /** State slot (stable per source), < max_sources. */
  uint32_t slot = 0;
  /** Learning rate of the sharpness reference for this frame, Q16 in
   * [0, 65536]. 0 leaves the reference as it is. */
  uint32_t alpha_q16 = 0;
  /** A cell is dark when its mean is below this many grey levels. */
  uint32_t black_level = 24;
  /** A cell is bright when its mean is at least this many grey levels. */
  uint32_t white_level = 230;
  /** kHealth* frame flags. */
  uint32_t flags = 0;
};

/** Statistics of one frame, over the cells enabled by the zone map. Layout is
 * shared with the CUDA kernels; it has no padding. */
struct HealthResult
{
  /** Sum of the squares of the cell means, Q8. */
  uint64_t luma_sq_sum;
  /** Sharpness of the textured cells: sum in this frame, Q8, and sum of
   * their references as they were before this frame, Q16. */
  uint64_t sharp_sum;
  uint64_t sharp_ref;
  /** Sum of the cell means, Q4. */
  uint32_t luma_sum;
  uint32_t zone_cells;
  uint32_t dark_cells;
  uint32_t bright_cells;
  /** Cells whose mean is not exactly that of the previous analysed frame. */
  uint32_t diff_cells;
  /** Cells with a reference of kTextureFloorQ16 or more. */
  uint32_t textured_cells;
  /** Grid geometry used for this frame. */
  uint32_t grid_w, grid_h, cell;
  /** kHealthResult* flags. */
  uint32_t flags;
};

/** Sharpness of a cell in Q8 from the sum of the differences between the
 * horizontal neighbours of @a pairs pairs of pixels. */
EVI_HOST_DEVICE inline uint32_t
sharpness_q8 (uint32_t sum, uint32_t pairs)
{
  if (pairs == 0)
    return 0;
  /* 255 * 256 * pairs fits 32 bits up to cells of 512 pixels. */
  if (pairs <= 65536)
    return (sum * 256u + pairs / 2u) / pairs;
  return (uint32_t) (((uint64_t) sum * 256u + pairs / 2u) / pairs);
}

/** Reference of a cell after learning @a sharp_q8 at rate @a alpha_q16. */
EVI_HOST_DEVICE inline uint32_t
learn_sharpness (uint32_t ref_q16, uint32_t sharp_q8, uint32_t alpha_q16)
{
  const int64_t d = (int64_t) (sharp_q8 << 8) - (int64_t) ref_q16;

  /* Rounded, so that a slow rate does not pull the reference down. */
  return (uint32_t) ((int64_t) ref_q16 + ((d * alpha_q16 + 32768) >> 16));
}

class HealthCore
{
public:
  virtual ~HealthCore () = default;

  /**
   * Analyses @a n frames. Frames of the same slot are applied in the order
   * given. Returns false on error (see error()); the results and the state of
   * the slots are then undefined.
   */
  virtual bool process (const HealthInput * frames, uint32_t n,
      HealthResult * results) = 0;

  /** Sets the zone map of a slot, as Core::set_zone_map(). Cells that are not
   * enabled are not counted, but their state is kept up to date. */
  virtual bool set_zone_map (uint32_t slot, const uint8_t * zone,
      uint32_t grid_w, uint32_t grid_h) = 0;

  /** Wall time of the last process() call in microseconds. */
  virtual double last_process_us () const = 0;

  virtual const std::string & error () const = 0;
};

/* Of CoreConfig, row_step and min_neighbors are not used: the test for a
 * repeated picture needs every row. */
std::unique_ptr<HealthCore> create_ref_health_core (const CoreConfig & cfg,
    std::string & err);
std::unique_ptr<HealthCore> create_cuda_health_core (const CoreConfig & cfg,
    std::string & err);

} // namespace evi

#endif /* __EVI_HEALTH_CORE_H__ */
