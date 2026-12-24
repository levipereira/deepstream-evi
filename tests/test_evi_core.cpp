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
 * @file test_evi_core.cpp
 * @brief Tests of the Adaptive EVI change detector: the CUDA implementation
 *        must match the host reference bit for bit on synthetic frames, and
 *        both must behave as specified. Also reports the detector timing.
 *
 * Usage: test_evi_core [--bench]
 */

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "evi_core.h"

using namespace evi;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf ("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)

struct Rng
{
  uint32_t s;
  uint32_t next () { s = s * 1664525u + 1013904223u; return s >> 8; }
};

/* A synthetic camera: textured static scene, sensor noise, optional moving
 * square and optional global brightness offset. */
struct Camera
{
  uint32_t width, height, pitch, lead;
  std::vector<uint8_t> scene;
  std::vector<uint8_t> host;
  uint8_t *dev = nullptr;
  Rng rng;

  Camera (uint32_t w, uint32_t h, uint32_t pitch_pad, uint32_t lead_bytes,
      uint32_t seed) : width (w), height (h), pitch (w + pitch_pad),
      lead (lead_bytes), rng { seed }
  {
    scene.resize ((size_t) w * h);
    for (uint32_t y = 0; y < h; y++)
      for (uint32_t x = 0; x < w; x++)
        scene[(size_t) y * w + x] =
            (uint8_t) (60 + ((x / 37 + y / 23) % 5) * 20 + (rng.next () % 9));
    host.assign ((size_t) pitch * h + lead, 0);
    cudaMalloc (&dev, host.size ());
  }

  ~Camera () { cudaFree (dev); }

  void render (int noise, int brightness, int sq_x, int sq_y, int sq_size)
  {
    uint8_t *base = host.data () + lead;
    for (uint32_t y = 0; y < height; y++) {
      for (uint32_t x = 0; x < width; x++) {
        int v = scene[(size_t) y * width + x] + brightness;
        if (noise)
          v += (int) (rng.next () % (2 * noise + 1)) - noise;
        if (sq_size > 0 && (int) x >= sq_x && (int) x < sq_x + sq_size &&
            (int) y >= sq_y && (int) y < sq_y + sq_size)
          v = 230;
        base[(size_t) y * pitch + x] = (uint8_t) std::max (0, std::min (255, v));
      }
    }
    cudaMemcpy (dev, host.data (), host.size (), cudaMemcpyHostToDevice);
  }

  FrameInput input (bool device, uint32_t slot, uint32_t alpha,
      uint32_t flags = 0) const
  {
    FrameInput in;
    in.luma = (device ? dev : host.data ()) + lead;
    in.pitch = pitch;
    in.width = width;
    in.height = height;
    in.slot = slot;
    in.alpha_q16 = alpha;
    in.flags = flags;
    return in;
  }
};

static bool
same (const FrameResult & a, const FrameResult & b)
{
  return std::memcmp (&a, &b, sizeof (FrameResult)) == 0;
}

static void
run_both (Core & ref, Core & gpu, std::vector<FrameInput> host_in,
    std::vector<FrameInput> dev_in, std::vector<FrameResult> & out)
{
  std::vector<FrameResult> r (host_in.size ()), g (host_in.size ());
  CHECK (ref.process (host_in.data (), (uint32_t) host_in.size (), r.data ()));
  CHECK (gpu.process (dev_in.data (), (uint32_t) dev_in.size (), g.data ()));
  for (size_t i = 0; i < r.size (); i++) {
    if (!same (r[i], g[i])) {
      std::printf ("FAIL: frame %zu differs: ref changed=%u raw=%u off=%d "
          "brightness=%u gpu changed=%u raw=%u off=%d brightness=%u\n", i,
          r[i].changed_cells, r[i].raw_cells, r[i].offset, r[i].brightness,
          g[i].changed_cells, g[i].raw_cells, g[i].offset, g[i].brightness);
      g_fail++;
    }
  }
  out = r;
}

static void
test_behaviour (uint32_t row_step)
{
  CoreConfig cfg;
  cfg.max_sources = 8;
  cfg.max_batch = 8;
  cfg.row_step = row_step;
  std::string err;
  auto ref = create_ref_core (cfg, err);
  auto gpu = create_cuda_core (cfg, err);
  if (!ref || !gpu) {
    std::printf ("FAIL: core creation: %s\n", err.c_str ());
    g_fail++;
    return;
  }

  /* Aligned 1080p, unaligned 720p (odd pitch and base), 4K (cell doubles),
   * and a size that is not a multiple of the cell. */
  Camera cams[4] = {
    Camera (1920, 1080, 0, 0, 1), Camera (1280, 720, 5, 3, 2),
    Camera (3840, 2160, 0, 0, 3), Camera (650, 490, 2, 0, 4)
  };
  const uint32_t fast = 65536 / 8, slow = 216;
  std::vector<FrameResult> out;

  uint32_t cell, gw, gh;
  compute_grid (cfg, 1920, 1080, cell, gw, gh);
  CHECK (cell == 16 && gw == 120 && gh == 68);
  compute_grid (cfg, 3840, 2160, cell, gw, gh);
  CHECK (cell == 32 && gw == 120 && gh == 68);

  /* Zone map on slot 3: left half disabled. */
  compute_grid (cfg, 650, 490, cell, gw, gh);
  std::vector<uint8_t> zone ((size_t) gw * gh, 1);
  for (uint32_t y = 0; y < gh; y++)
    for (uint32_t x = 0; x < gw / 2; x++)
      zone[y * gw + x] = 0;
  CHECK (ref->set_zone_map (3, zone.data (), gw, gh));
  CHECK (gpu->set_zone_map (3, zone.data (), gw, gh));

  auto step = [&] (uint32_t alpha, int noise, int bright, int sq, int size) {
    std::vector<FrameInput> h, d;
    for (uint32_t c = 0; c < 4; c++) {
      /* The square of camera 3 stays in the disabled left half. */
      int sx = c == 3 ? 20 : sq, sy = c == 3 ? 100 + sq / 8 : 200;
      cams[c].render (noise, bright, sx, sy, size);
      h.push_back (cams[c].input (false, c, alpha));
      d.push_back (cams[c].input (true, c, alpha));
    }
    run_both (*ref, *gpu, h, d, out);
  };

  /* Static noisy scene: first frame resets, then nothing changes. */
  step (fast, 2, 0, 0, 0);
  for (uint32_t c = 0; c < 4; c++)
    CHECK (out[c].flags & kResultReset);
  CHECK (out[3].zone_cells == gw * gh - gh * (gw / 2));
  for (int i = 0; i < 40; i++) {
    step (fast, 2, 0, 0, 0);
    if (i > 10)
      for (uint32_t c = 0; c < 4; c++)
        CHECK (out[c].changed_cells == 0 && !(out[c].flags & kResultReset));
  }

  /* Moving 96 px square: seen from its second frame, bbox around it. */
  for (int i = 0; i < 12; i++) {
    int sq = 300 + i * 24;
    step (slow, 2, 0, sq, 96);
    if (i == 0)
      CHECK (out[0].changed_cells == 0 && out[0].raw_cells >= 25);
    if (i >= 1) {
      CHECK (out[0].changed_cells >= 20 && out[1].changed_cells >= 20);
      CHECK (out[0].x0 * 16 <= (uint32_t) sq + 16 &&
          out[0].x1 * 16 + 16 >= (uint32_t) sq + 80);
      CHECK (out[0].y0 * 16 <= 216 && out[0].y1 * 16 + 16 >= 280);
      CHECK (out[2].changed_cells >= 4);
      /* Camera 3 moves only inside its disabled zone. */
      CHECK (out[3].changed_cells == 0 && out[3].raw_cells == 0);
    }
  }

  /* Square gone: quiet again after the temporal confirmation window. */
  for (int i = 0; i < 6; i++)
    step (slow, 2, 0, 0, 0);
  CHECK (out[0].changed_cells == 0);

  /* Global brightness step is removed as an offset, not reported as change;
   * the mean luma follows it. */
  const std::vector<FrameResult> before = out;
  step (slow, 2, 12, 0, 0);
  for (uint32_t c = 0; c < 4; c++) {
    CHECK (out[c].brightness >= before[c].brightness + 11 &&
        out[c].brightness <= before[c].brightness + 13);
    CHECK (out[c].offset >= 11 && out[c].offset <= 13);
    CHECK (out[c].changed_cells == 0);
  }

  /* Same source twice in one batch: applied in order, equal to two calls. */
  cams[0].render (2, 12, 500, 300, 96);
  cams[1].render (2, 12, 0, 0, 0);
  {
    std::vector<FrameInput> h = { cams[0].input (false, 0, slow),
      cams[1].input (false, 1, slow), cams[0].input (false, 0, slow) };
    std::vector<FrameInput> d = { cams[0].input (true, 0, slow),
      cams[1].input (true, 1, slow), cams[0].input (true, 0, slow) };
    run_both (*ref, *gpu, h, d, out);
    CHECK (out[0].changed_cells == 0 && out[2].changed_cells >= 20);
  }

  /* Explicit reset flag and a resolution change on a slot both reset. */
  {
    std::vector<FrameInput> h = { cams[0].input (false, 0, slow, kFrameReset),
      cams[3].input (false, 1, slow) };
    std::vector<FrameInput> d = { cams[0].input (true, 0, slow, kFrameReset),
      cams[3].input (true, 1, slow) };
    run_both (*ref, *gpu, h, d, out);
    CHECK ((out[0].flags & kResultReset) && (out[1].flags & kResultReset));
    CHECK (out[1].grid_w == gw && out[1].zone_cells == gw * gh);
  }

  /* Threshold is per frame: a 6-level step on half of the picture is a
   * change at threshold 3 and none at threshold 20. */
  {
    Camera a (640, 480, 0, 0, 9), b (640, 480, 0, 0, 9);
    std::vector<FrameResult> o;
    for (int i = 0; i < 12; i++) {
      a.render (0, 0, 0, 0, 0);
      b.render (0, 0, 0, 0, 0);
      if (i >= 10) {
        for (Camera * c : { &a, &b }) {
          for (uint32_t y = 0; y < 480; y++)
            for (uint32_t x = 0; x < 240; x++)
              c->host[(size_t) y * c->pitch + x] += 6;
          cudaMemcpy (c->dev, c->host.data (), c->host.size (),
              cudaMemcpyHostToDevice);
        }
      }
      FrameInput ha = a.input (false, 4, slow), hb = b.input (false, 5, slow);
      FrameInput da = a.input (true, 4, slow), db = b.input (true, 5, slow);
      hb.threshold = db.threshold = 20;
      run_both (*ref, *gpu, { ha, hb }, { da, db }, o);
    }
    CHECK (o[0].changed_cells >= 300 && o[1].changed_cells == 0);
  }

  /* An object that stays over the same cells for a while and then leaves
   * must leave no trace: the background under it was not touched. */
  {
    Camera a (640, 480, 0, 0, 11);
    std::vector<FrameResult> o;
    for (int i = 0; i < 20; i++) {
      a.render (1, 0, 0, 0, 0);
      run_both (*ref, *gpu, { a.input (false, 6, fast) },
          { a.input (true, 6, fast) }, o);
    }
    CHECK (o[0].changed_cells == 0);
    for (int i = 0; i < 150; i++) {   /* 5 s standing in the same place */
      a.render (1, 0, 200, 150, 120);
      run_both (*ref, *gpu, { a.input (false, 6, slow) },
          { a.input (true, 6, slow) }, o);
    }
    CHECK (o[0].changed_cells >= 40);
    for (int i = 0; i < 3; i++) {
      a.render (1, 0, 0, 0, 0);
      run_both (*ref, *gpu, { a.input (false, 6, slow) },
          { a.input (true, 6, slow) }, o);
    }
    CHECK (o[0].changed_cells == 0 && o[0].raw_cells == 0);
  }

  /* An object that stays longer than absorb_ms becomes background; taking it
   * away is then a change, absorbed in turn. */
  {
    Camera a (640, 480, 0, 0, 12);
    std::vector<FrameResult> o;
    auto feed = [&] (int frames, int size) {
      for (int i = 0; i < frames; i++) {
        a.render (1, 0, 200, 150, size);
        FrameInput h = a.input (false, 7, slow), d = a.input (true, 7, slow);
        h.absorb_ms = d.absorb_ms = 1000;
        run_both (*ref, *gpu, { h }, { d }, o);
      }
    };
    feed (20, 0);
    CHECK (o[0].changed_cells == 0);
    feed (25, 120);                   /* 0.8 s: still a change */
    CHECK (o[0].changed_cells >= 40);
    feed (10, 120);                   /* past 1 s: absorbed */
    CHECK (o[0].changed_cells == 0 && o[0].raw_cells == 0);
    feed (5, 0);                      /* removed: a change again */
    CHECK (o[0].changed_cells >= 40);
    feed (35, 0);                     /* and absorbed after 1 s */
    CHECK (o[0].changed_cells == 0 && o[0].raw_cells == 0);
  }

  /* Invalid input is rejected. */
  FrameInput bad = cams[0].input (true, cfg.max_sources, slow);
  FrameResult r;
  CHECK (!gpu->process (&bad, 1, &r));
  bad = cams[0].input (true, 0, slow);
  CHECK (gpu->process (&bad, 1, &r));
}

/* Mean luma of the cells that are analysed. */
static void
test_brightness ()
{
  CoreConfig cfg;
  cfg.max_sources = 2;
  cfg.max_batch = 2;
  std::string err;
  auto ref = create_ref_core (cfg, err);
  auto gpu = create_cuda_core (cfg, err);
  if (!ref || !gpu) {
    std::printf ("FAIL: core creation: %s\n", err.c_str ());
    g_fail++;
    return;
  }

  /* 650x490: the last column of cells is 10 pixels wide, the last row 10
   * pixels high. */
  Camera cam (650, 490, 6, 0, 21);
  const uint32_t slow = 216;
  uint32_t cell, gw, gh;
  std::vector<FrameResult> o;
  compute_grid (cfg, 650, 490, cell, gw, gh);
  CHECK (gw == 41 && gh == 31);

  /* Left 20 columns of cells at one level, the rest at another. */
  auto show = [&] (int left, int right) {
    for (uint32_t y = 0; y < cam.height; y++)
      for (uint32_t x = 0; x < cam.width; x++)
        cam.host[(size_t) y * cam.pitch + x] =
            (uint8_t) (x < 20 * cell ? left : right);
    cudaMemcpy (cam.dev, cam.host.data (), cam.host.size (),
        cudaMemcpyHostToDevice);
    run_both (*ref, *gpu, { cam.input (false, 0, slow),
          cam.input (false, 1, slow) }, { cam.input (true, 0, slow),
          cam.input (true, 1, slow) }, o);
  };
  auto zone = [&] (bool left, bool right) {
    std::vector<uint8_t> map ((size_t) gw * gh);
    for (uint32_t i = 0; i < gw * gh; i++)
      map[i] = i % gw < 20 ? left : right;
    CHECK (ref->set_zone_map (1, map.data (), gw, gh));
    CHECK (gpu->set_zone_map (1, map.data (), gw, gh));
  };

  /* Whole frame: exact on a flat picture, on the first frame as on others. */
  for (int level : { 77, 77, 0, 255, 16, 235 }) {
    show (level, level);
    CHECK (o[0].brightness == (uint32_t) level);
    CHECK (o[1].brightness == (uint32_t) level);
  }
  /* 20 of 41 columns at 200, 21 at 41: (20 * 200 + 21 * 41) / 41 = 118.6. */
  show (200, 41);
  CHECK (o[0].brightness == 119);

  /* Source 1 analyses one side only: the other does not count. */
  zone (false, true);
  show (200, 41);
  CHECK (o[0].brightness == 119 && o[1].brightness == 41);
  zone (true, false);
  show (200, 41);
  CHECK (o[1].brightness == 200);
  /* Nothing is analysed. */
  zone (false, false);
  show (200, 41);
  CHECK (o[1].zone_cells == 0 && o[1].brightness == 0);
}

/* Illumination offset over all cells or over the analysed ones only, with an
 * excluded area that covers three quarters of the picture. Slots 0 and 1 have
 * it, slots 2 and 3 analyse everything, in slot 4 nothing is analysed; the odd
 * slots and slot 4 use kFrameOffsetZoneOnly. */
static void
test_offset_zone_only ()
{
  CoreConfig cfg;
  cfg.max_sources = 5;
  cfg.max_batch = 5;
  std::string err;
  auto ref = create_ref_core (cfg, err);
  auto gpu = create_cuda_core (cfg, err);
  if (!ref || !gpu) {
    std::printf ("FAIL: core creation: %s\n", err.c_str ());
    g_fail++;
    return;
  }

  Camera cam (640, 480, 0, 0, 31);
  const uint32_t slow = 216, masked = 30;
  uint32_t cell, gw, gh;
  std::vector<FrameResult> o;
  compute_grid (cfg, 640, 480, cell, gw, gh);
  CHECK (gw == 40 && gh == 30);
  std::vector<uint8_t> map ((size_t) gw * gh), none ((size_t) gw * gh, 0);
  for (uint32_t i = 0; i < gw * gh; i++)
    map[i] = i % gw >= masked;
  for (Core * core : { ref.get (), gpu.get () }) {
    CHECK (core->set_zone_map (0, map.data (), gw, gh));
    CHECK (core->set_zone_map (1, map.data (), gw, gh));
    CHECK (core->set_zone_map (4, none.data (), gw, gh));
  }

  /* Brightness added to the excluded part and to the analysed one, and a
   * square of that size in the analysed part. */
  auto feed = [&] (int frames, int excluded, int analysed, int square) {
    for (int i = 0; i < frames; i++) {
      cam.render (1, 0, 530, 200, square);
      for (uint32_t y = 0; y < cam.height; y++)
        for (uint32_t x = 0; x < cam.width; x++)
          cam.host[(size_t) y * cam.pitch + x] +=
              x < masked * cell ? excluded : analysed;
      cudaMemcpy (cam.dev, cam.host.data (), cam.host.size (),
          cudaMemcpyHostToDevice);
      std::vector<FrameInput> h, d;
      for (uint32_t s = 0; s < 5; s++) {
        const uint32_t flags = s & 1 || s == 4 ? kFrameOffsetZoneOnly : 0;
        h.push_back (cam.input (false, s, slow, flags));
        d.push_back (cam.input (true, s, slow, flags));
      }
      run_both (*ref, *gpu, h, d, o);
      /* Without excluded areas the flag changes nothing. */
      CHECK (same (o[2], o[3]));
      CHECK (o[4].offset == 0 && o[4].raw_cells == 0);
    }
  };

  feed (12, 0, 0, 0);
  for (uint32_t s = 0; s < 5; s++)
    CHECK (o[s].offset >= -1 && o[s].offset <= 0 && o[s].raw_cells == 0);

  /* Only the excluded area gets brighter. Over all cells the offset follows
   * it and every analysed cell appears to change. */
  feed (3, 40, 0, 0);
  CHECK (o[0].offset >= 39 && o[0].offset <= 41);
  CHECK (o[0].changed_cells == (gw - masked) * gh);
  CHECK (o[1].offset >= -1 && o[1].offset <= 1);
  CHECK (o[1].raw_cells == 0 && o[1].changed_cells == 0);

  /* An object in the analysed area is still seen. */
  feed (3, 40, 0, 64);
  CHECK (o[1].offset >= -1 && o[1].offset <= 1);
  CHECK (o[1].changed_cells >= 9 && o[1].changed_cells <= 25);

  /* A brightness shift of the analysed area is removed, and only that one.
   * In slot 0 the background has started to follow the excluded area. */
  feed (3, 40, 12, 0);
  CHECK (o[0].offset >= 36 && o[0].offset <= 41);
  CHECK (o[1].offset >= 11 && o[1].offset <= 13);
  CHECK (o[1].changed_cells == 0);
}

static void
bench (uint32_t streams, uint32_t w, uint32_t h, uint32_t row_step)
{
  CoreConfig cfg;
  cfg.max_sources = streams;
  cfg.max_batch = streams;
  cfg.row_step = row_step;
  std::string err;
  auto gpu = create_cuda_core (cfg, err);
  if (!gpu) {
    std::printf ("bench: %s\n", err.c_str ());
    return;
  }
  /* Two frame sets so that consecutive batches read different memory. */
  const size_t bytes = (size_t) w * h;
  std::vector<uint8_t *> mem (2 * streams, nullptr);
  std::vector<uint8_t> host (bytes);
  Rng rng { 7 };
  for (auto & m : mem) {
    for (auto & v : host)
      v = (uint8_t) (100 + rng.next () % 5);
    if (cudaMalloc (&m, bytes) != cudaSuccess) {
      std::printf ("bench: out of GPU memory for %u streams\n", streams);
      for (auto p : mem)
        cudaFree (p);
      return;
    }
    cudaMemcpy (m, host.data (), bytes, cudaMemcpyHostToDevice);
  }
  std::vector<FrameInput> in (streams);
  std::vector<FrameResult> out (streams);
  std::vector<double> us;
  for (int it = 0; it < 220; it++) {
    for (uint32_t s = 0; s < streams; s++) {
      in[s].luma = mem[(it & 1) * streams + s];
      in[s].pitch = w;
      in[s].width = w;
      in[s].height = h;
      in[s].slot = s;
      in[s].alpha_q16 = 216;
    }
    gpu->process (in.data (), streams, out.data ());
    if (it >= 20)
      us.push_back (gpu->last_process_us ());
  }
  std::sort (us.begin (), us.end ());
  std::printf ("bench: %3u x %ux%u row-step=%u  median %.0f us  p99 %.0f us  "
      "(%.2f us/frame)\n", streams, w, h, row_step, us[us.size () / 2],
      us[us.size () * 99 / 100], us[us.size () / 2] / streams);
  for (auto p : mem)
    cudaFree (p);
}

int
main (int argc, char **argv)
{
  test_behaviour (1);
  test_behaviour (4);
  test_brightness ();
  test_offset_zone_only ();
  std::printf ("test_evi_core: %s\n", g_fail ? "FAILED" : "PASSED");

  if (argc > 1 && !std::strcmp (argv[1], "--bench")) {
    bench (32, 1920, 1080, 1);
    bench (64, 1920, 1080, 1);
    bench (32, 1920, 1080, 4);
    bench (64, 1920, 1080, 4);
    bench (16, 3840, 2160, 1);
  }
  return g_fail ? 1 : 0;
}
