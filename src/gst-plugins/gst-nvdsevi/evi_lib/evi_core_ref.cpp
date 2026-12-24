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
 * @file evi_core_ref.cpp
 * @brief Host reference implementation of the Adaptive EVI change detector.
 */

#include "evi_core.h"

#include <algorithm>
#include <chrono>
#include <cstring>

namespace evi {

namespace {

struct Slot
{
  uint32_t grid_w = 0, grid_h = 0, cell = 0;
  uint32_t parity = 0;
  bool valid = false;
  std::vector<uint32_t> bg;
  std::vector<uint32_t> noise;
  /* Time each cell has been changed without a break, in milliseconds. */
  std::vector<uint32_t> age;
  std::vector<uint8_t> mask[2];
  std::vector<uint8_t> zone;
};

class RefCore : public Core
{
public:
  explicit RefCore (const CoreConfig & cfg) : m_cfg (cfg),
      m_slots (cfg.max_sources)
  {
  }

  bool process (const FrameInput * frames, uint32_t n,
      FrameResult * results) override
  {
    auto t0 = std::chrono::steady_clock::now ();
    if (n > m_cfg.max_batch) {
      m_err = "batch larger than max_batch";
      return false;
    }
    for (uint32_t f = 0; f < n; f++) {
      if (!process_frame (frames[f], results[f]))
        return false;
    }
    m_last_us = std::chrono::duration<double, std::micro> (
        std::chrono::steady_clock::now () - t0).count ();
    return true;
  }

  bool set_zone_map (uint32_t slot, const uint8_t * zone, uint32_t grid_w,
      uint32_t grid_h) override
  {
    if (slot >= m_cfg.max_sources || (uint64_t) grid_w * grid_h > m_cfg.max_cells) {
      m_err = "invalid zone map";
      return false;
    }
    Slot & s = m_slots[slot];
    if (!s.valid || s.grid_w != grid_w || s.grid_h != grid_h)
      resize (s, grid_w, grid_h, 0);
    std::memcpy (s.zone.data (), zone, (size_t) grid_w * grid_h);
    return true;
  }

  double last_process_us () const override { return m_last_us; }
  const std::string & error () const override { return m_err; }

private:
  void resize (Slot & s, uint32_t gw, uint32_t gh, uint32_t cell)
  {
    size_t n = (size_t) gw * gh;
    s.grid_w = gw;
    s.grid_h = gh;
    s.cell = cell;
    s.bg.assign (n, 0);
    s.noise.assign (n, 0);
    s.age.assign (n, 0);
    s.mask[0].assign (n, 0);
    s.mask[1].assign (n, 0);
    s.zone.assign (n, 1);
    s.valid = false;
  }

  bool process_frame (const FrameInput & in, FrameResult & r)
  {
    if (in.slot >= m_cfg.max_sources || !in.luma || !in.width || !in.height) {
      m_err = "invalid frame input";
      return false;
    }
    uint32_t cell, gw, gh;
    compute_grid (m_cfg, in.width, in.height, cell, gw, gh);
    Slot & s = m_slots[in.slot];
    bool reset = (in.flags & kFrameReset) || !s.valid;
    if (s.grid_w != gw || s.grid_h != gh) {
      resize (s, gw, gh, cell);
      reset = true;
    }
    s.cell = cell;

    const uint32_t ncells = gw * gh;
    const uint32_t step = std::max (m_cfg.row_step, 1u);
    std::vector<uint32_t> cur (ncells);

    for (uint32_t cy = 0; cy < gh; cy++) {
      for (uint32_t cx = 0; cx < gw; cx++) {
        uint32_t x0 = cx * cell, x1 = std::min (x0 + cell, in.width);
        uint32_t y0 = cy * cell, y1 = std::min (y0 + cell, in.height);
        uint32_t sum = 0, cnt = 0;
        for (uint32_t y = y0; y < y1; y += step) {
          const uint8_t *row = in.luma + (size_t) y * in.pitch;
          for (uint32_t x = x0; x < x1; x++)
            sum += row[x];
          cnt += x1 - x0;
        }
        uint32_t mean_q4 = (sum * 16 + cnt / 2) / cnt;
        cur[cy * gw + cx] = mean_q4 << 12;
      }
    }

    std::memset (&r, 0, sizeof (r));
    r.grid_w = gw;
    r.grid_h = gh;
    r.cell = cell;
    r.x0 = gw;
    r.y0 = gh;

    uint8_t *mcur = s.mask[s.parity].data ();
    const uint8_t *mprev = s.mask[s.parity ^ 1].data ();

    uint32_t luma = 0;
    for (uint32_t i = 0; i < ncells; i++) {
      if (s.zone[i]) {
        r.zone_cells++;
        luma += cur[i] >> 12;
      }
    }
    r.brightness = mean_brightness (luma, r.zone_cells);

    if (reset) {
      for (uint32_t i = 0; i < ncells; i++) {
        s.bg[i] = cur[i];
        s.noise[i] = 0;
        s.age[i] = 0;
        mcur[i] = 0;
      }
      s.valid = true;
      r.flags |= kResultReset;
      s.parity ^= 1;
      return true;
    }

    /* Global illumination offset: median of the per-cell differences. */
    const bool zone_only = (in.flags & kFrameOffsetZoneOnly) != 0;
    uint32_t hist[511];
    std::memset (hist, 0, sizeof (hist));
    for (uint32_t i = 0; i < ncells; i++) {
      if (zone_only && !s.zone[i])
        continue;
      int32_t d = (int32_t) cur[i] - (int32_t) s.bg[i];
      int32_t level = d >> 16;
      level = std::max (-255, std::min (255, level));
      hist[level + 255]++;
    }
    uint32_t half = ((zone_only ? r.zone_cells : ncells) + 1) / 2, acc = 0;
    int32_t offset = 0;
    for (int32_t b = 0; b < 511; b++) {
      acc += hist[b];
      /* half is 0 when no cell is counted: the offset stays 0. */
      if (acc && acc >= half) {
        offset = b - 255;
        break;
      }
    }
    r.offset = offset;
    const int32_t offset_q16 = offset * 65536;
    const uint64_t thr_min = (uint64_t) in.threshold << 16;

    for (uint32_t i = 0; i < ncells; i++) {
      int32_t d = (int32_t) cur[i] - (int32_t) s.bg[i];
      int32_t a = d - offset_q16;
      uint32_t ad = (uint32_t) (a < 0 ? -a : a);
      uint64_t thr = std::max ((uint64_t) in.noise_factor * s.noise[i],
          thr_min);
      uint8_t raw = ad > thr ? 1 : 0;
      mcur[i] = raw;

      const bool strong = raw && ad > kStrongChangeFactor * thr;
      if (strong && !(in.flags & kFrameLearnAll)) {
        /* A strongly changed cell does not learn: whatever passes through
         * leaves the background as it was. If the change stays, the cell is
         * absorbed. */
        uint64_t age = (uint64_t) s.age[i] + in.dt_ms;
        if (age >= in.absorb_ms) {
          s.bg[i] = cur[i];
          age = 0;
        }
        s.age[i] = (uint32_t) std::min (age, (uint64_t) 0xFFFFFFFFu);
      } else {
        /* Unchanged cells follow the scene; weakly changed ones too, slowly,
         * so that gradual changes do not pile up. */
        const uint32_t alpha = (raw && !(in.flags & kFrameLearnAll)) ?
            (in.alpha_q16 >> kWeakChangeShift) : in.alpha_q16;
        int64_t bg = (int64_t) s.bg[i] + (((int64_t) d * alpha) >> 16);
        bg = std::max ((int64_t) 0, std::min ((int64_t) 0xFFFFFF, bg));
        s.bg[i] = (uint32_t) bg;
        s.age[i] = 0;
      }
      if (!raw) {
        int64_t nz = (int64_t) s.noise[i] +
            ((((int64_t) ad - (int64_t) s.noise[i]) * in.alpha_q16) >> 16);
        s.noise[i] = (uint32_t) std::max ((int64_t) 0, nz);
      }
    }

    for (uint32_t cy = 0; cy < gh; cy++) {
      for (uint32_t cx = 0; cx < gw; cx++) {
        uint32_t i = cy * gw + cx;
        if (!mcur[i] || !s.zone[i])
          continue;
        r.raw_cells++;
        uint32_t nb = 0, pv = 0;
        for (int dy = -1; dy <= 1; dy++) {
          for (int dx = -1; dx <= 1; dx++) {
            int x = (int) cx + dx, y = (int) cy + dy;
            if (x < 0 || y < 0 || x >= (int) gw || y >= (int) gh)
              continue;
            uint32_t j = (uint32_t) y * gw + (uint32_t) x;
            if ((dx || dy) && mcur[j])
              nb++;
            if (mprev[j])
              pv = 1;
          }
        }
        if (nb >= m_cfg.min_neighbors && pv) {
          r.changed_cells++;
          r.x0 = std::min (r.x0, cx);
          r.y0 = std::min (r.y0, cy);
          r.x1 = std::max (r.x1, cx);
          r.y1 = std::max (r.y1, cy);
        }
      }
    }
    s.parity ^= 1;
    return true;
  }

  CoreConfig m_cfg;
  std::vector<Slot> m_slots;
  std::string m_err;
  double m_last_us = 0;
};

} // namespace

std::unique_ptr<Core>
create_ref_core (const CoreConfig & cfg, std::string & err)
{
  if (!cfg.max_sources || !cfg.max_cells || !cfg.max_batch) {
    err = "invalid core configuration";
    return nullptr;
  }
  return std::unique_ptr<Core> (new RefCore (cfg));
}

} // namespace evi
