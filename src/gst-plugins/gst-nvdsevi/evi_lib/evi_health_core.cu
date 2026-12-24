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
 * @file evi_health_core.cu
 * @brief CUDA implementation of the health statistics.
 *
 * Two kernel launches per batch (plus one per extra frame of a source that
 * appears more than once in the batch):
 *   1. evi_health_reduce_kernel: luma plane -> mean and sharpness of each
 *      cell, one thread per cell.
 *   2. evi_health_stats_kernel: one block per frame; the sums and counts of
 *      the frame, and the update of the previous picture and the reference.
 *
 * All arithmetic is integer and order independent, so the results are
 * bit-identical to the host reference in evi_health_ref.cpp.
 */

#include "evi_health_core.h"
#include "evi_cell.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <vector>

namespace evi {

namespace {

constexpr int kThreads = 256;

struct DevFrame
{
  const uint8_t *luma;
  uint32_t pitch, width, height;
  uint32_t slot;
  uint32_t cell, gw, gh;
  uint32_t alpha_q16;
  uint32_t black_q4, white_q4;
  uint32_t flags;
};

/* Mean and sharpness of a cell, as the first kernel leaves them. */
struct CellStats
{
  uint16_t mean_q4;
  uint16_t sharp_q8;
};

/* Sharpness of a cell in Q8: differences between horizontal neighbours,
 * inside the cell only, since its border is also a block border of the video
 * encoder. */
__device__ __forceinline__ uint32_t
cell_sharpness_q8 (const uint8_t * luma, uint32_t pitch, uint32_t x0,
    uint32_t w, uint32_t y0, uint32_t y1)
{
  uint32_t sum = 0, rows = 0;

  const bool words = ((((size_t) luma + x0) | pitch | w) & 3u) == 0;
  for (uint32_t y = y0; y < y1; y += kSharpnessRowStep) {
    const uint8_t *row = luma + (size_t) y * pitch + x0;
    if (words) {
      const uint32_t *row32 = (const uint32_t *) row;
      uint32_t v = row32[0];
      for (uint32_t k = 1; k < w / 4; k++) {
        const uint32_t next = row32[k];
        sum += __vsadu4 (v, (v >> 8) | (next << 24));
        v = next;
      }
      /* The last pixel has no neighbour: compared with itself. */
      sum += __vsadu4 (v, (v >> 8) | (v & 0xFF000000u));
    } else {
      for (uint32_t x = 0; x + 1 < w; x++)
        sum += (uint32_t) abs ((int) row[x + 1] - (int) row[x]);
    }
    rows++;
  }
  return sharpness_q8 (sum, rows * (w - 1));
}

__global__ void
evi_health_reduce_kernel (const DevFrame * frames, CellStats * cells,
    uint32_t max_cells)
{
  const DevFrame f = frames[blockIdx.y];
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= f.gw * f.gh)
    return;

  const uint32_t cx = i % f.gw, cy = i / f.gw;
  const uint32_t x0 = cx * f.cell, x1 = min (x0 + f.cell, f.width);
  const uint32_t y0 = cy * f.cell, y1 = min (y0 + f.cell, f.height);
  CellStats c;

  c.mean_q4 = cell_mean_q4 (f.luma, f.pitch, x0, x1 - x0, y0, y1, 1);
  c.sharp_q8 = (uint16_t) cell_sharpness_q8 (f.luma, f.pitch, x0, x1 - x0, y0,
      y1);
  cells[(size_t) blockIdx.y * max_cells + i] = c;
}

__global__ void
evi_health_stats_kernel (const DevFrame * frames, const CellStats * cells,
    uint16_t * prev_all, uint32_t * ref_all, const uint8_t * zone_all,
    HealthResult * results, uint32_t first, uint32_t max_cells)
{
  __shared__ unsigned long long s_luma_sq, s_sharp, s_ref;
  __shared__ unsigned int s_luma, s_zone, s_dark, s_bright, s_diff,
      s_textured;

  const uint32_t fi = first + blockIdx.x;
  const DevFrame f = frames[fi];
  const uint32_t ncells = f.gw * f.gh;
  const uint32_t tid = threadIdx.x;
  const bool reset = (f.flags & kHealthReset) != 0;

  const CellStats *cur = cells + (size_t) fi * max_cells;
  uint16_t *prev = prev_all + (size_t) f.slot * max_cells;
  uint32_t *ref = ref_all + (size_t) f.slot * max_cells;
  const uint8_t *zone = zone_all + (size_t) f.slot * max_cells;

  if (tid == 0) {
    s_luma_sq = 0;
    s_sharp = 0;
    s_ref = 0;
    s_luma = 0;
    s_zone = 0;
    s_dark = 0;
    s_bright = 0;
    s_diff = 0;
    s_textured = 0;
  }
  __syncthreads ();

  unsigned long long luma_sq = 0, sharp_sum = 0, ref_sum = 0;
  unsigned int luma = 0, zcnt = 0, dark = 0, bright = 0, diff = 0,
      textured = 0;
  for (uint32_t i = tid; i < ncells; i += blockDim.x) {
    const uint32_t mean = cur[i].mean_q4, sharp = cur[i].sharp_q8;
    const uint32_t old_ref = ref[i];

    if (zone[i]) {
      zcnt++;
      luma += mean;
      luma_sq += mean * mean;
      if (mean < f.black_q4)
        dark++;
      if (mean >= f.white_q4)
        bright++;
      if (reset || mean != prev[i])
        diff++;
      if (!reset && old_ref >= kTextureFloorQ16) {
        textured++;
        sharp_sum += sharp;
        ref_sum += old_ref;
      }
    }
    prev[i] = (uint16_t) mean;
    ref[i] = reset ? sharp << 8 :
        learn_sharpness (old_ref, sharp, f.alpha_q16);
  }
  if (zcnt) {
    atomicAdd (&s_zone, zcnt);
    atomicAdd (&s_luma, luma);
    atomicAdd (&s_luma_sq, luma_sq);
    if (dark)
      atomicAdd (&s_dark, dark);
    if (bright)
      atomicAdd (&s_bright, bright);
    if (diff)
      atomicAdd (&s_diff, diff);
    if (textured) {
      atomicAdd (&s_textured, textured);
      atomicAdd (&s_sharp, sharp_sum);
      atomicAdd (&s_ref, ref_sum);
    }
  }
  __syncthreads ();

  if (tid == 0) {
    HealthResult r;
    r.luma_sq_sum = s_luma_sq;
    r.sharp_sum = s_sharp;
    r.sharp_ref = s_ref;
    r.luma_sum = s_luma;
    r.zone_cells = s_zone;
    r.dark_cells = s_dark;
    r.bright_cells = s_bright;
    r.diff_cells = s_diff;
    r.textured_cells = s_textured;
    r.grid_w = f.gw;
    r.grid_h = f.gh;
    r.cell = f.cell;
    r.flags = reset ? kHealthResultReset : 0;
    results[fi] = r;
  }
}

struct HostSlot
{
  uint32_t gw = 0, gh = 0;
  bool valid = false;
};

class CudaHealthCore : public HealthCore
{
public:
  explicit CudaHealthCore (const CoreConfig & cfg) : m_cfg (cfg),
      m_slots (cfg.max_sources), m_count (cfg.max_sources, 0),
      m_order (cfg.max_batch), m_wave (cfg.max_batch)
  {
  }

  ~CudaHealthCore () override
  {
    if (cudaSetDevice (m_cfg.gpu_id) != cudaSuccess)
      return;
    if (m_stream)
      cudaStreamSynchronize (m_stream);
    cudaFree (m_cells);
    cudaFree (m_prev);
    cudaFree (m_ref);
    cudaFree (m_zone);
    cudaFree (m_dframes);
    cudaFree (m_dresults);
    cudaFreeHost (m_hframes);
    cudaFreeHost (m_hresults);
    cudaFreeHost (m_hzone);
    if (m_stream)
      cudaStreamDestroy (m_stream);
  }

  bool init ()
  {
    const size_t cells = (size_t) m_cfg.max_sources * m_cfg.max_cells;
    const size_t batch = m_cfg.max_batch;

    if (!check (cudaSetDevice (m_cfg.gpu_id), "cudaSetDevice") ||
        !check (cudaStreamCreateWithFlags (&m_stream, cudaStreamNonBlocking),
            "cudaStreamCreate"))
      return false;
    if (!check (cudaMalloc (&m_cells,
                batch * m_cfg.max_cells * sizeof (CellStats)), "cudaMalloc") ||
        !check (cudaMalloc (&m_prev, cells * sizeof (uint16_t)),
            "cudaMalloc") ||
        !check (cudaMalloc (&m_ref, cells * sizeof (uint32_t)),
            "cudaMalloc") ||
        !check (cudaMalloc (&m_zone, cells), "cudaMalloc") ||
        !check (cudaMalloc (&m_dframes, batch * sizeof (DevFrame)),
            "cudaMalloc") ||
        !check (cudaMalloc (&m_dresults, batch * sizeof (HealthResult)),
            "cudaMalloc") ||
        !check (cudaMallocHost (&m_hframes, batch * sizeof (DevFrame)),
            "cudaMallocHost") ||
        !check (cudaMallocHost (&m_hresults, batch * sizeof (HealthResult)),
            "cudaMallocHost") ||
        !check (cudaMallocHost (&m_hzone, m_cfg.max_cells), "cudaMallocHost"))
      return false;
    /* The previous picture and the reference are written by the first frame
     * of each slot before they are used. */
    return check (cudaMemsetAsync (m_zone, 1, cells, m_stream),
        "cudaMemset") &&
        check (cudaMemsetAsync (m_prev, 0, cells * sizeof (uint16_t),
            m_stream), "cudaMemset") &&
        check (cudaMemsetAsync (m_ref, 0, cells * sizeof (uint32_t),
            m_stream), "cudaMemset") &&
        check (cudaStreamSynchronize (m_stream), "cudaStreamSynchronize");
  }

  bool process (const HealthInput * frames, uint32_t n,
      HealthResult * results) override
  {
    auto t0 = std::chrono::steady_clock::now ();
    if (n == 0)
      return true;
    if (n > m_cfg.max_batch) {
      m_err = "batch larger than max_batch";
      return false;
    }
    if (!check (cudaSetDevice (m_cfg.gpu_id), "cudaSetDevice"))
      return false;

    /* Frames of one slot must not run in the same launch: split in waves. */
    uint32_t waves = 0;
    for (uint32_t f = 0; f < n; f++) {
      if (frames[f].slot >= m_cfg.max_sources || !frames[f].luma ||
          !frames[f].width || !frames[f].height) {
        for (uint32_t k = 0; k < f; k++)
          m_count[frames[k].slot] = 0;
        m_err = "invalid frame input";
        return false;
      }
      m_wave[f] = m_count[frames[f].slot]++;
      waves = std::max (waves, m_wave[f] + 1);
    }
    for (uint32_t f = 0; f < n; f++)
      m_count[frames[f].slot] = 0;

    uint32_t k = 0, max_used = 0;
    for (uint32_t w = 0; w < waves; w++) {
      for (uint32_t f = 0; f < n; f++) {
        if (m_wave[f] != w)
          continue;
        const HealthInput & in = frames[f];
        HostSlot & s = m_slots[in.slot];
        DevFrame & d = m_hframes[k];

        compute_grid (m_cfg, in.width, in.height, d.cell, d.gw, d.gh);
        d.luma = in.luma;
        d.pitch = in.pitch;
        d.width = in.width;
        d.height = in.height;
        d.slot = in.slot;
        d.alpha_q16 = in.alpha_q16;
        d.black_q4 = in.black_level * 16;
        d.white_q4 = in.white_level * 16;
        d.flags = in.flags;
        if (s.gw != d.gw || s.gh != d.gh) {
          if (s.gw != 0 && !check (cudaMemsetAsync (
                      m_zone + (size_t) in.slot * m_cfg.max_cells, 1,
                      m_cfg.max_cells, m_stream), "cudaMemset"))
            return false;
          s.gw = d.gw;
          s.gh = d.gh;
          s.valid = false;
        }
        if (!s.valid)
          d.flags |= kHealthReset;
        s.valid = true;
        max_used = std::max (max_used, d.gw * d.gh);
        m_order[k++] = f;
      }
    }

    if (!check (cudaMemcpyAsync (m_dframes, m_hframes, n * sizeof (DevFrame),
                cudaMemcpyHostToDevice, m_stream), "cudaMemcpy"))
      return false;

    dim3 rgrid ((max_used + kThreads - 1) / kThreads, n);
    evi_health_reduce_kernel <<< rgrid, kThreads, 0, m_stream >>> (m_dframes,
        m_cells, m_cfg.max_cells);

    uint32_t first = 0;
    for (uint32_t w = 0; w < waves; w++) {
      uint32_t count = 0;
      for (uint32_t f = 0; f < n; f++)
        if (m_wave[f] == w)
          count++;
      evi_health_stats_kernel <<< count, kThreads, 0, m_stream >>> (m_dframes,
          m_cells, m_prev, m_ref, m_zone, m_dresults, first, m_cfg.max_cells);
      first += count;
    }
    if (!check (cudaGetLastError (), "kernel launch"))
      return false;

    if (!check (cudaMemcpyAsync (m_hresults, m_dresults,
                n * sizeof (HealthResult), cudaMemcpyDeviceToHost, m_stream),
            "cudaMemcpy") ||
        !check (cudaStreamSynchronize (m_stream), "cudaStreamSynchronize"))
      return false;

    for (uint32_t i = 0; i < n; i++)
      results[m_order[i]] = m_hresults[i];

    m_last_us = std::chrono::duration<double, std::micro> (
        std::chrono::steady_clock::now () - t0).count ();
    return true;
  }

  bool set_zone_map (uint32_t slot, const uint8_t * zone, uint32_t grid_w,
      uint32_t grid_h) override
  {
    const size_t n = (size_t) grid_w * grid_h;
    if (slot >= m_cfg.max_sources || n > m_cfg.max_cells || !zone) {
      m_err = "invalid zone map";
      return false;
    }
    if (!check (cudaSetDevice (m_cfg.gpu_id), "cudaSetDevice"))
      return false;
    HostSlot & s = m_slots[slot];
    if (s.gw != grid_w || s.gh != grid_h) {
      s.gw = grid_w;
      s.gh = grid_h;
      s.valid = false;
    }
    std::memcpy (m_hzone, zone, n);
    return check (cudaMemcpyAsync (m_zone + (size_t) slot * m_cfg.max_cells,
            m_hzone, n, cudaMemcpyHostToDevice, m_stream), "cudaMemcpy") &&
        check (cudaStreamSynchronize (m_stream), "cudaStreamSynchronize");
  }

  double last_process_us () const override { return m_last_us; }
  const std::string & error () const override { return m_err; }

private:
  bool check (cudaError_t e, const char *what)
  {
    if (e == cudaSuccess)
      return true;
    m_err = std::string (what) + ": " + cudaGetErrorString (e);
    return false;
  }

  CoreConfig m_cfg;
  std::vector<HostSlot> m_slots;
  std::vector<uint32_t> m_count;
  std::vector<uint32_t> m_order;
  std::vector<uint32_t> m_wave;
  std::string m_err;
  double m_last_us = 0;

  cudaStream_t m_stream = nullptr;
  CellStats *m_cells = nullptr;
  uint16_t *m_prev = nullptr;
  uint32_t *m_ref = nullptr;
  uint8_t *m_zone = nullptr;
  DevFrame *m_dframes = nullptr;
  HealthResult *m_dresults = nullptr;
  DevFrame *m_hframes = nullptr;
  HealthResult *m_hresults = nullptr;
  uint8_t *m_hzone = nullptr;
};

} // namespace

std::unique_ptr<HealthCore>
create_cuda_health_core (const CoreConfig & cfg, std::string & err)
{
  if (!cfg.max_sources || !cfg.max_cells || !cfg.max_batch) {
    err = "invalid core configuration";
    return nullptr;
  }
  std::unique_ptr<CudaHealthCore> core (new CudaHealthCore (cfg));
  if (!core->init ()) {
    err = core->error ();
    return nullptr;
  }
  return core;
}

} // namespace evi
