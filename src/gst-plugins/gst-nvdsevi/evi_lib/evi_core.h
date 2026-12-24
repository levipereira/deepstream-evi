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
 * @file evi_core.h
 * @brief Adaptive EVI change detector: per-source cell statistics computed
 *        directly on the luma plane of batched frames.
 *
 * The detector is independent of GStreamer and DeepStream. Two implementations
 * share this interface and produce bit-identical results:
 *   - CudaCore: frames live in CUDA device (or unified) memory.
 *   - RefCore:  frames live in host memory (reference for tests).
 *
 * Fixed point: cell means and the background model are Q16 grey levels.
 */

#ifndef __EVI_CORE_H__
#define __EVI_CORE_H__

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace evi {

/** Frame flag: re-initialise the background model of the slot from this frame. */
constexpr uint32_t kFrameReset = 1u << 0;

/** Frame flag: changed cells learn the background at the full rate. */
constexpr uint32_t kFrameLearnAll = 1u << 1;

/** Frame flag, experimental: the illumination offset is the median over the
 * cells enabled by the zone map instead of over all cells. */
constexpr uint32_t kFrameOffsetZoneOnly = 1u << 2;

/** A changed cell whose difference is within this many thresholds is a weak
 * change (a shadow creeping, light drifting): it keeps learning, slowly. A
 * stronger change is an object: the cell does not learn at all. */
constexpr uint32_t kStrongChangeFactor = 2;

/** Weakly changed cells learn 2^kWeakChangeShift times slower. */
constexpr uint32_t kWeakChangeShift = 2;

/** Result flag: the background model was (re)initialised by this frame. */
constexpr uint32_t kResultReset = 1u << 0;

struct CoreConfig
{
  int gpu_id = 0;
  /** Number of per-source state slots. */
  uint32_t max_sources = 256;
  /** Maximum number of cells per source. */
  uint32_t max_cells = 8192;
  /** Maximum number of frames per process() call. */
  uint32_t max_batch = 256;
  /** Cell edge in pixels; doubled per source until the grid fits max_cells. */
  uint32_t cell_size = 16;
  /** Read one luma row out of row_step. */
  uint32_t row_step = 1;
  /** Changed 8-neighbours required to confirm a changed cell. */
  uint32_t min_neighbors = 1;
};

/** One frame of a batch, as handed to process(). */
struct FrameInput
{
  /** First byte of the 8-bit luma plane. */
  const uint8_t *luma = nullptr;
  uint32_t pitch = 0;
  uint32_t width = 0;
  uint32_t height = 0;
  /** State slot (stable per source), < max_sources. */
  uint32_t slot = 0;
  /** Background learning rate for this frame, Q16 in [0, 65536]. */
  uint32_t alpha_q16 = 0;
  /** Time since the previous frame of the slot, in milliseconds. */
  uint32_t dt_ms = 33;
  /** A cell that stays strongly changed for this long is absorbed into the
   * background. Until then its background is left untouched, so that an
   * object passing through leaves no trace in the model. */
  uint32_t absorb_ms = 40000;
  /** kFrame* flags. */
  uint32_t flags = 0;
  /** A cell changes when |diff| > max(noise_factor * noise, threshold). */
  uint32_t noise_factor = 4;
  /** Minimum threshold in grey levels. */
  uint32_t threshold = 3;
};

/** Per-frame result. Layout is shared with the CUDA kernels. */
struct FrameResult
{
  /** Cells changed, confirmed in space and time, inside the zone map. */
  uint32_t changed_cells;
  /** Cells over threshold inside the zone map, before confirmation. */
  uint32_t raw_cells;
  /** Cells enabled by the zone map. */
  uint32_t zone_cells;
  /** Global illumination offset removed, in grey levels. With
   * kFrameOffsetZoneOnly and no cell enabled it is 0. */
  int32_t offset;
  /** Inclusive bounding box of confirmed cells, in cells. Empty if x1 < x0. */
  uint32_t x0, y0, x1, y1;
  /** Grid geometry used for this frame. */
  uint32_t grid_w, grid_h, cell;
  /** kResult* flags. */
  uint32_t flags;
  /** Mean luma of the cells enabled by the zone map, 0 to 255, rounded; 0 if
   * none is. Every cell counts the same, also the smaller ones at the right
   * and bottom edges. */
  uint32_t brightness;
};

/** FrameResult.brightness from the sum of @a cells cell means in Q4. The sum
 * fits 32 bits up to 2^20 cells. */
#ifdef __CUDACC__
__host__ __device__
#endif
inline uint32_t
mean_brightness (uint32_t sum_q4, uint32_t cells)
{
  return cells ? (sum_q4 + cells * 8) / (cells * 16) : 0;
}

class Core
{
public:
  virtual ~Core () = default;

  /**
   * Processes @a n frames. Frames of the same slot are applied in the order
   * given. Returns false on error (see error()); results are then undefined
   * and the caller must treat every frame as changed.
   */
  virtual bool process (const FrameInput * frames, uint32_t n,
      FrameResult * results) = 0;

  /**
   * Sets the zone map of a slot: one byte per cell for a @a grid_w x @a grid_h
   * grid, 0 disables the cell. The map is dropped when the grid geometry of
   * the slot changes.
   */
  virtual bool set_zone_map (uint32_t slot, const uint8_t * zone,
      uint32_t grid_w, uint32_t grid_h) = 0;

  /** Wall time of the last process() call in microseconds. */
  virtual double last_process_us () const = 0;

  virtual const std::string & error () const = 0;
};

/** Grid geometry for a frame size under a configuration. */
inline void
compute_grid (const CoreConfig & cfg, uint32_t width, uint32_t height,
    uint32_t & cell, uint32_t & grid_w, uint32_t & grid_h)
{
  cell = cfg.cell_size ? cfg.cell_size : 1;
  for (;;) {
    grid_w = (width + cell - 1) / cell;
    grid_h = (height + cell - 1) / cell;
    if ((uint64_t) grid_w * grid_h <= cfg.max_cells)
      break;
    cell *= 2;
  }
}

std::unique_ptr<Core> create_ref_core (const CoreConfig & cfg,
    std::string & err);
std::unique_ptr<Core> create_cuda_core (const CoreConfig & cfg,
    std::string & err);

} // namespace evi

#endif /* __EVI_CORE_H__ */
