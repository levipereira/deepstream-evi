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
 * @file evi_core.cu
 * @brief CUDA implementation of the Adaptive EVI change detector.
 *
 * Two kernel launches per batch (plus one per extra frame of a source that
 * appears more than once in the batch):
 *   1. evi_reduce_kernel: luma plane -> per-cell mean, one thread per cell.
 *   2. evi_decide_kernel: one block per frame; illumination offset, adaptive
 *      threshold, background/noise update, spatial and temporal confirmation.
 *
 * All arithmetic is integer and order independent, so the results are
 * bit-identical to the host reference in evi_core_ref.cpp.
 */

#include "evi_core.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstring>

namespace evi {

namespace {

constexpr int kThreads = 256;
constexpr int kHistBins = 511;

struct DevFrame
{
  const uint8_t *luma;
  uint32_t pitch, width, height;
  uint32_t slot;
  uint32_t cell, gw, gh;
  uint32_t alpha_q16;
  uint32_t flags;
  uint32_t parity;
  uint32_t noise_factor;
  uint32_t threshold;
  uint32_t dt_ms;
  uint32_t absorb_ms;
};

struct DevParams
{
  uint32_t max_cells;
  uint32_t row_step;
  uint32_t min_neighbors;
};

__global__ void
evi_reduce_kernel (const DevFrame * frames, uint16_t * means, DevParams p)
{
  const DevFrame f = frames[blockIdx.y];
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= f.gw * f.gh)
    return;

  const uint32_t cx = i % f.gw, cy = i / f.gw;
  const uint32_t x0 = cx * f.cell, x1 = min (x0 + f.cell, f.width);
  const uint32_t y0 = cy * f.cell, y1 = min (y0 + f.cell, f.height);
  const uint32_t w = x1 - x0;
  uint32_t sum = 0, cnt = 0;

  const bool words = ((((size_t) f.luma + x0) | f.pitch | w) & 3u) == 0;
  for (uint32_t y = y0; y < y1; y += p.row_step) {
    const uint8_t *row = f.luma + (size_t) y * f.pitch + x0;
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
  means[(size_t) blockIdx.y * p.max_cells + i] =
      (uint16_t) ((sum * 16u + cnt / 2u) / cnt);
}

__global__ void
evi_decide_kernel (const DevFrame * frames, const uint16_t * means,
    uint32_t * bg_all, uint32_t * noise_all, uint32_t * age_all,
    uint8_t * mask_all,
    const uint8_t * zone_all, FrameResult * results, uint32_t first,
    DevParams p)
{
  __shared__ int s_hist[kHistBins];
  __shared__ int s_offset;
  __shared__ unsigned int s_changed, s_raw, s_zone, s_luma;
  __shared__ unsigned int s_x0, s_y0, s_x1, s_y1;

  const uint32_t fi = first + blockIdx.x;
  const DevFrame f = frames[fi];
  const uint32_t ncells = f.gw * f.gh;
  const uint32_t tid = threadIdx.x;

  const uint16_t *cur = means + (size_t) fi * p.max_cells;
  uint32_t *bg = bg_all + (size_t) f.slot * p.max_cells;
  uint32_t *noise = noise_all + (size_t) f.slot * p.max_cells;
  uint32_t *age = age_all + (size_t) f.slot * p.max_cells;
  uint8_t *mcur = mask_all + ((size_t) f.slot * 2 + f.parity) * p.max_cells;
  const uint8_t *mprev =
      mask_all + ((size_t) f.slot * 2 + (f.parity ^ 1u)) * p.max_cells;
  const uint8_t *zone = zone_all + (size_t) f.slot * p.max_cells;

  for (int b = tid; b < kHistBins; b += blockDim.x)
    s_hist[b] = 0;
  if (tid == 0) {
    s_offset = 0;
    s_changed = 0;
    s_raw = 0;
    s_zone = 0;
    s_luma = 0;
    s_x0 = f.gw;
    s_y0 = f.gh;
    s_x1 = 0;
    s_y1 = 0;
  }
  __syncthreads ();

  unsigned int zcnt = 0, luma = 0;
  for (uint32_t i = tid; i < ncells; i += blockDim.x) {
    if (zone[i]) {
      zcnt++;
      luma += cur[i];
    }
  }
  if (zcnt) {
    atomicAdd (&s_zone, zcnt);
    atomicAdd (&s_luma, luma);
  }

  if (f.flags & kFrameReset) {
    for (uint32_t i = tid; i < ncells; i += blockDim.x) {
      bg[i] = (uint32_t) cur[i] << 12;
      noise[i] = 0;
      age[i] = 0;
      mcur[i] = 0;
    }
    __syncthreads ();
    if (tid == 0) {
      FrameResult r;
      r.changed_cells = 0;
      r.raw_cells = 0;
      r.zone_cells = s_zone;
      r.offset = 0;
      r.x0 = f.gw;
      r.y0 = f.gh;
      r.x1 = 0;
      r.y1 = 0;
      r.grid_w = f.gw;
      r.grid_h = f.gh;
      r.cell = f.cell;
      r.flags = kResultReset;
      r.brightness = mean_brightness (s_luma, s_zone);
      results[fi] = r;
    }
    return;
  }

  /* Pass 1: histogram of per-cell differences, in grey levels. */
  const bool zone_only = (f.flags & kFrameOffsetZoneOnly) != 0;
  for (uint32_t i = tid; i < ncells; i += blockDim.x) {
    if (zone_only && !zone[i])
      continue;
    int d = (int) ((uint32_t) cur[i] << 12) - (int) bg[i];
    int level = d >> 16;
    level = max (-255, min (255, level));
    atomicAdd (&s_hist[level + 255], 1);
  }
  __syncthreads ();

  if (tid == 0) {
    const uint32_t half = ((zone_only ? s_zone : ncells) + 1) / 2;
    uint32_t acc = 0;
    for (int b = 0; b < kHistBins; b++) {
      acc += (uint32_t) s_hist[b];
      /* half is 0 when no cell is counted: the offset stays 0. */
      if (acc && acc >= half) {
        s_offset = b - 255;
        break;
      }
    }
  }
  __syncthreads ();

  /* Pass 2: threshold and model update. */
  const int offset_q16 = s_offset * 65536;
  const unsigned long long thr_min = (unsigned long long) f.threshold << 16;
  for (uint32_t i = tid; i < ncells; i += blockDim.x) {
    const uint32_t b = bg[i];
    const uint32_t nz = noise[i];
    const int d = (int) ((uint32_t) cur[i] << 12) - (int) b;
    const int a = d - offset_q16;
    const uint32_t ad = (uint32_t) (a < 0 ? -a : a);
    unsigned long long thr = (unsigned long long) f.noise_factor * nz;
    if (thr < thr_min)
      thr = thr_min;
    const uint8_t raw = ad > thr ? 1 : 0;
    mcur[i] = raw;

    const bool strong = raw && ad > kStrongChangeFactor * thr;
    if (strong && !(f.flags & kFrameLearnAll)) {
      /* A strongly changed cell does not learn: whatever passes through
       * leaves the background as it was. If the change stays, the cell is
       * absorbed. */
      unsigned long long a_ms = (unsigned long long) age[i] + f.dt_ms;
      if (a_ms >= f.absorb_ms) {
        bg[i] = (uint32_t) cur[i] << 12;
        a_ms = 0;
      }
      age[i] = (uint32_t) (a_ms > 0xFFFFFFFFull ? 0xFFFFFFFFull : a_ms);
    } else {
      /* Unchanged cells follow the scene; weakly changed ones too, slowly,
       * so that gradual changes do not pile up. */
      const uint32_t alpha = (raw && !(f.flags & kFrameLearnAll)) ?
          (f.alpha_q16 >> kWeakChangeShift) : f.alpha_q16;
      long long nb = (long long) b + (((long long) d * alpha) >> 16);
      if (nb < 0)
        nb = 0;
      if (nb > 0xFFFFFF)
        nb = 0xFFFFFF;
      bg[i] = (uint32_t) nb;
      age[i] = 0;
    }
    if (!raw) {
      long long nn = (long long) nz +
          ((((long long) ad - (long long) nz) * f.alpha_q16) >> 16);
      noise[i] = (uint32_t) (nn < 0 ? 0 : nn);
    }
  }
  __syncthreads ();

  /* Pass 3: spatial and temporal confirmation. */
  unsigned int changed = 0, rawc = 0;
  unsigned int x0 = f.gw, y0 = f.gh, x1 = 0, y1 = 0;
  for (uint32_t i = tid; i < ncells; i += blockDim.x) {
    if (!mcur[i] || !zone[i])
      continue;
    rawc++;
    const int cx = (int) (i % f.gw), cy = (int) (i / f.gw);
    unsigned int nbr = 0, pv = 0;
    for (int dy = -1; dy <= 1; dy++) {
      for (int dx = -1; dx <= 1; dx++) {
        const int x = cx + dx, y = cy + dy;
        if (x < 0 || y < 0 || x >= (int) f.gw || y >= (int) f.gh)
          continue;
        const uint32_t j = (uint32_t) y * f.gw + (uint32_t) x;
        if ((dx || dy) && mcur[j])
          nbr++;
        if (mprev[j])
          pv = 1;
      }
    }
    if (nbr >= p.min_neighbors && pv) {
      changed++;
      x0 = min (x0, (unsigned int) cx);
      y0 = min (y0, (unsigned int) cy);
      x1 = max (x1, (unsigned int) cx);
      y1 = max (y1, (unsigned int) cy);
    }
  }
  if (rawc)
    atomicAdd (&s_raw, rawc);
  if (changed) {
    atomicAdd (&s_changed, changed);
    atomicMin (&s_x0, x0);
    atomicMin (&s_y0, y0);
    atomicMax (&s_x1, x1);
    atomicMax (&s_y1, y1);
  }
  __syncthreads ();

  if (tid == 0) {
    FrameResult r;
    r.changed_cells = s_changed;
    r.raw_cells = s_raw;
    r.zone_cells = s_zone;
    r.offset = s_offset;
    r.x0 = s_x0;
    r.y0 = s_y0;
    r.x1 = s_x1;
    r.y1 = s_y1;
    r.grid_w = f.gw;
    r.grid_h = f.gh;
    r.cell = f.cell;
    r.flags = 0;
    r.brightness = mean_brightness (s_luma, s_zone);
    results[fi] = r;
  }
}

struct HostSlot
{
  uint32_t gw = 0, gh = 0;
  uint32_t parity = 0;
  bool valid = false;
};

class CudaCore : public Core
{
public:
  explicit CudaCore (const CoreConfig & cfg) : m_cfg (cfg),
      m_slots (cfg.max_sources), m_count (cfg.max_sources, 0),
      m_order (cfg.max_batch), m_wave (cfg.max_batch)
  {
  }

  ~CudaCore () override
  {
    if (cudaSetDevice (m_cfg.gpu_id) != cudaSuccess)
      return;
    if (m_stream)
      cudaStreamSynchronize (m_stream);
    cudaFree (m_means);
    cudaFree (m_bg);
    cudaFree (m_noise);
    cudaFree (m_age);
    cudaFree (m_mask);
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
    if (!check (cudaSetDevice (m_cfg.gpu_id), "cudaSetDevice"))
      return false;
    if (!check (cudaStreamCreateWithFlags (&m_stream, cudaStreamNonBlocking),
            "cudaStreamCreate"))
      return false;
    if (!check (cudaMalloc (&m_means,
                (size_t) m_cfg.max_batch * m_cfg.max_cells * sizeof (uint16_t)),
            "cudaMalloc") ||
        !check (cudaMalloc (&m_bg, cells * sizeof (uint32_t)), "cudaMalloc") ||
        !check (cudaMalloc (&m_noise, cells * sizeof (uint32_t)),
            "cudaMalloc") ||
        !check (cudaMalloc (&m_age, cells * sizeof (uint32_t)),
            "cudaMalloc") ||
        !check (cudaMalloc (&m_mask, cells * 2), "cudaMalloc") ||
        !check (cudaMalloc (&m_zone, cells), "cudaMalloc") ||
        !check (cudaMalloc (&m_dframes, m_cfg.max_batch * sizeof (DevFrame)),
            "cudaMalloc") ||
        !check (cudaMalloc (&m_dresults,
                m_cfg.max_batch * sizeof (FrameResult)), "cudaMalloc") ||
        !check (cudaMallocHost (&m_hframes,
                m_cfg.max_batch * sizeof (DevFrame)), "cudaMallocHost") ||
        !check (cudaMallocHost (&m_hresults,
                m_cfg.max_batch * sizeof (FrameResult)), "cudaMallocHost") ||
        !check (cudaMallocHost (&m_hzone, m_cfg.max_cells), "cudaMallocHost"))
      return false;
    if (!check (cudaMemsetAsync (m_mask, 0, cells * 2, m_stream),
            "cudaMemset") ||
        !check (cudaMemsetAsync (m_zone, 1, cells, m_stream), "cudaMemset") ||
        !check (cudaStreamSynchronize (m_stream), "cudaStreamSynchronize"))
      return false;
    return true;
  }

  bool process (const FrameInput * frames, uint32_t n,
      FrameResult * results) override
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
    DevParams p = { m_cfg.max_cells, std::max (m_cfg.row_step, 1u),
      m_cfg.min_neighbors };

    for (uint32_t w = 0; w < waves; w++) {
      for (uint32_t f = 0; f < n; f++) {
        if (m_wave[f] != w)
          continue;
        const FrameInput & in = frames[f];
        HostSlot & s = m_slots[in.slot];
        DevFrame & d = m_hframes[k];
        compute_grid (m_cfg, in.width, in.height, d.cell, d.gw, d.gh);
        d.luma = in.luma;
        d.pitch = in.pitch;
        d.width = in.width;
        d.height = in.height;
        d.slot = in.slot;
        d.alpha_q16 = in.alpha_q16;
        d.flags = in.flags;
        d.noise_factor = in.noise_factor;
        d.threshold = in.threshold;
        d.dt_ms = in.dt_ms;
        d.absorb_ms = in.absorb_ms;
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
          d.flags |= kFrameReset;
        s.valid = true;
        d.parity = s.parity;
        s.parity ^= 1;
        max_used = std::max (max_used, d.gw * d.gh);
        m_order[k++] = f;
      }
    }

    if (!check (cudaMemcpyAsync (m_dframes, m_hframes, n * sizeof (DevFrame),
                cudaMemcpyHostToDevice, m_stream), "cudaMemcpy"))
      return false;

    dim3 rgrid ((max_used + kThreads - 1) / kThreads, n);
    evi_reduce_kernel <<< rgrid, kThreads, 0, m_stream >>> (m_dframes, m_means,
        p);

    uint32_t first = 0;
    for (uint32_t w = 0; w < waves; w++) {
      uint32_t count = 0;
      for (uint32_t f = 0; f < n; f++)
        if (m_wave[f] == w)
          count++;
      evi_decide_kernel <<< count, kThreads, 0, m_stream >>> (m_dframes,
          m_means, m_bg, m_noise, m_age, m_mask, m_zone, m_dresults, first, p);
      first += count;
    }
    if (!check (cudaGetLastError (), "kernel launch"))
      return false;

    if (!check (cudaMemcpyAsync (m_hresults, m_dresults,
                n * sizeof (FrameResult), cudaMemcpyDeviceToHost, m_stream),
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
  uint16_t *m_means = nullptr;
  uint32_t *m_bg = nullptr;
  uint32_t *m_noise = nullptr;
  uint32_t *m_age = nullptr;
  uint8_t *m_mask = nullptr;
  uint8_t *m_zone = nullptr;
  DevFrame *m_dframes = nullptr;
  FrameResult *m_dresults = nullptr;
  DevFrame *m_hframes = nullptr;
  FrameResult *m_hresults = nullptr;
  uint8_t *m_hzone = nullptr;
};

} // namespace

std::unique_ptr<Core>
create_cuda_core (const CoreConfig & cfg, std::string & err)
{
  if (!cfg.max_sources || !cfg.max_cells || !cfg.max_batch) {
    err = "invalid core configuration";
    return nullptr;
  }
  std::unique_ptr<CudaCore> core (new CudaCore (cfg));
  if (!core->init ()) {
    err = core->error ();
    return nullptr;
  }
  return core;
}

} // namespace evi
