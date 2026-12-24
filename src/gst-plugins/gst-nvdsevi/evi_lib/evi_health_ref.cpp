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
 * @file evi_health_ref.cpp
 * @brief Host reference implementation of the health statistics.
 */

#include "evi_health_core.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <vector>

namespace evi {

namespace {

struct Slot
{
  uint32_t grid_w = 0, grid_h = 0;
  bool valid = false;
  std::vector<uint16_t> prev;
  std::vector<uint32_t> ref;
  std::vector<uint8_t> zone;
};

class RefHealthCore : public HealthCore
{
public:
  explicit RefHealthCore (const CoreConfig & cfg) : m_cfg (cfg),
      m_slots (cfg.max_sources)
  {
  }

  bool process (const HealthInput * frames, uint32_t n,
      HealthResult * results) override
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
    if (slot >= m_cfg.max_sources || !zone ||
        (uint64_t) grid_w * grid_h > m_cfg.max_cells) {
      m_err = "invalid zone map";
      return false;
    }
    Slot & s = m_slots[slot];
    if (s.grid_w != grid_w || s.grid_h != grid_h)
      resize (s, grid_w, grid_h);
    std::memcpy (s.zone.data (), zone, (size_t) grid_w * grid_h);
    return true;
  }

  double last_process_us () const override { return m_last_us; }
  const std::string & error () const override { return m_err; }

private:
  void resize (Slot & s, uint32_t gw, uint32_t gh)
  {
    const size_t n = (size_t) gw * gh;

    s.grid_w = gw;
    s.grid_h = gh;
    s.prev.assign (n, 0);
    s.ref.assign (n, 0);
    s.zone.assign (n, 1);
    s.valid = false;
  }

  bool process_frame (const HealthInput & in, HealthResult & r)
  {
    if (in.slot >= m_cfg.max_sources || !in.luma || !in.width || !in.height) {
      m_err = "invalid frame input";
      return false;
    }
    uint32_t cell, gw, gh;
    compute_grid (m_cfg, in.width, in.height, cell, gw, gh);
    Slot & s = m_slots[in.slot];
    if (s.grid_w != gw || s.grid_h != gh)
      resize (s, gw, gh);
    const bool reset = (in.flags & kHealthReset) || !s.valid;
    s.valid = true;

    std::memset (&r, 0, sizeof (r));
    r.grid_w = gw;
    r.grid_h = gh;
    r.cell = cell;
    r.flags = reset ? kHealthResultReset : 0;

    for (uint32_t cy = 0; cy < gh; cy++) {
      for (uint32_t cx = 0; cx < gw; cx++) {
        const uint32_t i = cy * gw + cx;
        const uint32_t x0 = cx * cell, x1 = std::min (x0 + cell, in.width);
        const uint32_t y0 = cy * cell, y1 = std::min (y0 + cell, in.height);
        uint32_t sum = 0, cnt = 0, diffs = 0, pairs = 0;

        for (uint32_t y = y0; y < y1; y++) {
          const uint8_t *row = in.luma + (size_t) y * in.pitch;
          for (uint32_t x = x0; x < x1; x++)
            sum += row[x];
          cnt += x1 - x0;
          if ((y - y0) % kSharpnessRowStep == 0) {
            for (uint32_t x = x0; x + 1 < x1; x++)
              diffs += row[x + 1] > row[x] ? row[x + 1] - row[x] :
                  row[x] - row[x + 1];
            pairs += x1 - x0 - 1;
          }
        }
        const uint32_t mean = (sum * 16 + cnt / 2) / cnt;
        const uint32_t sharp = sharpness_q8 (diffs, pairs);

        if (s.zone[i]) {
          r.zone_cells++;
          r.luma_sum += mean;
          r.luma_sq_sum += (uint64_t) mean * mean;
          if (mean < in.black_level * 16)
            r.dark_cells++;
          if (mean >= in.white_level * 16)
            r.bright_cells++;
          if (reset || mean != s.prev[i])
            r.diff_cells++;
          if (!reset && s.ref[i] >= kTextureFloorQ16) {
            r.textured_cells++;
            r.sharp_sum += sharp;
            r.sharp_ref += s.ref[i];
          }
        }
        s.prev[i] = (uint16_t) mean;
        s.ref[i] = reset ? sharp << 8 :
            learn_sharpness (s.ref[i], sharp, in.alpha_q16);
      }
    }
    return true;
  }

  CoreConfig m_cfg;
  std::vector<Slot> m_slots;
  std::string m_err;
  double m_last_us = 0;
};

} // namespace

std::unique_ptr<HealthCore>
create_ref_health_core (const CoreConfig & cfg, std::string & err)
{
  if (!cfg.max_sources || !cfg.max_cells || !cfg.max_batch) {
    err = "invalid core configuration";
    return nullptr;
  }
  return std::unique_ptr<HealthCore> (new RefHealthCore (cfg));
}

} // namespace evi
