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
 * @file test_evi_health_core.cpp
 * @brief Tests of the camera health statistics: the CUDA implementation must
 *        match the host reference bit for bit on synthetic frames, and both
 *        must behave as specified. Also reports the timing.
 *
 * Usage: test_evi_health_core [--bench]
 */

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <vector>

#include "evi_health_core.h"

using namespace evi;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf ("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)

struct Rng
{
  uint32_t s;
  uint32_t next () { s = s * 1664525u + 1013904223u; return s >> 8; }
};

/* A luma plane in host and GPU memory. */
struct Plane
{
  uint32_t width, height, pitch, lead;
  std::vector<uint8_t> host;
  uint8_t *dev = nullptr;

  Plane (uint32_t w, uint32_t h, uint32_t pitch_pad, uint32_t lead_bytes) :
      width (w), height (h), pitch (w + pitch_pad), lead (lead_bytes)
  {
    /* What is outside the picture must not matter. */
    host.assign ((size_t) pitch * h + lead, 77);
    CHECK (cudaMalloc (&dev, host.size ()) == cudaSuccess);
  }
  Plane (const Plane &) = delete;
  ~Plane () { cudaFree (dev); }

  void fill (const std::function<int (uint32_t, uint32_t)> & pixel)
  {
    for (uint32_t y = 0; y < height; y++)
      for (uint32_t x = 0; x < width; x++)
        host[lead + (size_t) y * pitch + x] =
            (uint8_t) std::max (0, std::min (255, pixel (x, y)));
    upload ();
  }

  void upload ()
  {
    CHECK (cudaMemcpy (dev, host.data (), host.size (),
            cudaMemcpyHostToDevice) == cudaSuccess);
  }

  HealthInput input (uint32_t slot, uint32_t alpha, uint32_t flags = 0) const
  {
    HealthInput in;
    in.luma = host.data () + lead;
    in.pitch = pitch;
    in.width = width;
    in.height = height;
    in.slot = slot;
    in.alpha_q16 = alpha;
    in.flags = flags;
    return in;
  }
};

/* The two implementations, fed with the same frames. */
struct Pair
{
  CoreConfig cfg;
  std::unique_ptr<HealthCore> ref, gpu;
  std::vector<HealthResult> out;

  explicit Pair (const CoreConfig & c) : cfg (c)
  {
    std::string err;
    ref = create_ref_health_core (cfg, err);
    gpu = create_cuda_health_core (cfg, err);
    if (!ref || !gpu) {
      std::printf ("FAIL: core creation: %s\n", err.c_str ());
      std::exit (1);
    }
  }

  void zone (uint32_t slot, const std::vector<uint8_t> & map, uint32_t gw,
      uint32_t gh)
  {
    CHECK (ref->set_zone_map (slot, map.data (), gw, gh));
    CHECK (gpu->set_zone_map (slot, map.data (), gw, gh));
  }

  void run (const std::vector<const Plane *> & planes,
      const std::vector<HealthInput> & in, const char *what)
  {
    const uint32_t n = (uint32_t) in.size ();
    std::vector<HealthInput> d = in;
    std::vector<HealthResult> g (n);

    out.assign (n, HealthResult ());
    for (uint32_t i = 0; i < n; i++)
      d[i].luma = planes[i]->dev + planes[i]->lead;
    CHECK (ref->process (in.data (), n, out.data ()));
    if (!gpu->process (d.data (), n, g.data ())) {
      std::printf ("FAIL: %s: %s\n", what, gpu->error ().c_str ());
      g_fail++;
      return;
    }
    for (uint32_t i = 0; i < n; i++) {
      if (!std::memcmp (&out[i], &g[i], sizeof (HealthResult)))
        continue;
      g_fail++;
      std::printf ("FAIL: %s: frame %u differs\n", what, i);
      for (const HealthResult * r : { &out[i], &g[i] })
        std::printf ("  %s: luma %u/%llu zone %u dark %u bright %u diff %u "
            "textured %u sharp %llu/%llu grid %ux%u cell %u flags %u\n",
            r == &out[i] ? "ref" : "gpu", r->luma_sum,
            (unsigned long long) r->luma_sq_sum, r->zone_cells, r->dark_cells,
            r->bright_cells, r->diff_cells, r->textured_cells,
            (unsigned long long) r->sharp_sum,
            (unsigned long long) r->sharp_ref, r->grid_w, r->grid_h, r->cell,
            r->flags);
    }
  }

  const HealthResult & one (const Plane & p, uint32_t alpha,
      const char *what, uint32_t flags = 0)
  {
    run ({ &p }, { p.input (0, alpha, flags) }, what);
    return out[0];
  }
};

/* Random pictures of awkward sizes, pitches and addresses. */
static void
test_random ()
{
  Rng rng { 11 };

  for (const uint32_t cell : { 8u, 16u, 32u, 12u }) {
    CoreConfig cfg;
    cfg.max_sources = 8;
    cfg.max_batch = 8;
    cfg.cell_size = cell;
    Pair p (cfg);
    const uint32_t shapes[8][4] = {
      { 1920, 1080, 128, 0 }, { 1280, 720, 5, 3 }, { 3840, 2160, 0, 0 },
      { 650, 490, 2, 0 }, { 641, 361, 3, 1 }, { 705, 97, 0, 2 },
      { 7, 5, 1, 0 }, { 1, 300, 63, 0 }
    };
    std::vector<std::unique_ptr<Plane>> planes;
    std::vector<const Plane *> ptrs;
    for (const auto & s : shapes) {
      planes.emplace_back (new Plane (s[0], s[1], s[2], s[3]));
      ptrs.push_back (planes.back ().get ());
    }
    uint32_t c, gw, gh;
    compute_grid (cfg, 650, 490, c, gw, gh);
    std::vector<uint8_t> map ((size_t) gw * gh);
    for (uint8_t & v : map)
      v = rng.next () % 3 > 0;
    p.zone (3, map, gw, gh);

    for (int i = 0; i < 6; i++) {
      std::vector<HealthInput> in;
      for (uint32_t s = 0; s < 8; s++) {
        /* Every contrast from flat to full range; one frame repeated. */
        const int range = 1 << ((s + i) % 9);
        const int base = (int) (rng.next () % (uint32_t) (257 - range));
        if (i != 3)
          planes[s]->fill ([&] (uint32_t, uint32_t) {
                return base + (int) (rng.next () % range);
              });
        const uint32_t alphas[6] = { 65536, 32768, 8, 0, 216, 65535 };
        HealthInput f = planes[s]->input (s, alphas[i],
            i == 4 && s == 2 ? kHealthReset : 0);
        f.black_level = 24 + 30 * i;
        f.white_level = 230 - 30 * i;
        in.push_back (f);
      }
      p.run (ptrs, in, "random");
      for (uint32_t s = 0; s < 8; s++) {
        const bool reset = i == 0 || (i == 4 && s == 2);
        CHECK ((p.out[s].flags == kHealthResultReset) == reset);
        if (reset)
          CHECK (p.out[s].diff_cells == p.out[s].zone_cells &&
              p.out[s].textured_cells == 0);
        else if (i == 3)
          CHECK (p.out[s].diff_cells == 0);
      }
    }
  }
}

static void
test_behaviour ()
{
  CoreConfig cfg;
  cfg.max_sources = 4;
  cfg.max_batch = 8;
  Pair p (cfg);
  Rng rng { 3 };
  Plane cam (1280, 720, 0, 0);
  const uint32_t cells = 80 * 45;

  /* A flat picture. */
  auto flat = [&] (int v) {
    cam.fill ([v] (uint32_t, uint32_t) { return v; });
  };
  flat (16);
  p.one (cam, 65536, "black");
  CHECK (p.out[0].grid_w == 80 && p.out[0].grid_h == 45 &&
      p.out[0].cell == 16 && p.out[0].zone_cells == cells);
  CHECK (p.out[0].dark_cells == cells && p.out[0].bright_cells == 0);
  CHECK (p.out[0].luma_sum == cells * 256 &&
      p.out[0].luma_sq_sum == (uint64_t) cells * 65536);
  flat (24);
  p.one (cam, 0, "at the black level");
  CHECK (p.out[0].dark_cells == 0 && p.out[0].diff_cells == cells);
  flat (230);
  p.one (cam, 0, "at the white level");
  CHECK (p.out[0].bright_cells == cells);
  flat (229);
  p.one (cam, 0, "below the white level");
  CHECK (p.out[0].bright_cells == 0 && p.out[0].textured_cells == 0);

  /* Columns that alternate between two values: the sharpness is their
   * difference, and texture is counted from two levels on. */
  auto comb = [&] (int d) {
    cam.fill ([d] (uint32_t x, uint32_t) { return 100 + (x & 1) * d; });
  };
  comb (1);
  p.one (cam, 65536, "comb", kHealthReset);
  p.one (cam, 0, "comb of one level");
  CHECK (p.out[0].textured_cells == 0 && p.out[0].diff_cells == 0);
  comb (2);
  p.one (cam, 65536, "comb", kHealthReset);
  p.one (cam, 0, "comb of two levels");
  CHECK (p.out[0].textured_cells == cells);
  comb (40);
  p.one (cam, 65536, "comb", kHealthReset);
  p.one (cam, 0, "comb of forty levels");
  CHECK (p.out[0].sharp_sum == (uint64_t) cells * 40 * 256 &&
      p.out[0].sharp_ref == (uint64_t) cells * 40 * 65536);
  /* Half of the difference is half of the sharpness, whatever the level. */
  cam.fill ([] (uint32_t x, uint32_t) { return 30 + (int) (x & 1) * 20; });
  p.one (cam, 0, "half the contrast");
  CHECK (p.out[0].sharp_sum * 256 * 2 == p.out[0].sharp_ref);

  /* One pixel that changes enough to move the mean of its cell by a sixteenth
   * of a level is seen; it is in one cell. */
  cam.host[300 * 1280 + 700] += 16;
  cam.upload ();
  p.one (cam, 0, "one pixel");
  CHECK (p.out[0].diff_cells == 1);
  p.one (cam, 0, "the same again");
  CHECK (p.out[0].diff_cells == 0);

  /* The reference follows at the rate given, without bias. */
  comb (40);
  p.one (cam, 65536, "comb", kHealthReset);
  comb (20);
  uint64_t last = ~0ull;
  for (int i = 0; i < 400; i++) {
    p.one (cam, 655, "learning");
    CHECK (p.out[0].sharp_ref <= last);
    last = p.out[0].sharp_ref;
  }
  CHECK (last > (uint64_t) cells * 20 * 65536 &&
      last < (uint64_t) cells * 21 * 65536);

  /* The same source more than once in a batch: in order, as separate
   * batches would do. */
  Plane other (1280, 720, 0, 0);
  other.fill ([&rng] (uint32_t, uint32_t) { return rng.next () % 256; });
  p.run ({ &cam, &other, &other, &cam, &other },
      { cam.input (0, 100), other.input (1, 100), other.input (0, 100),
          cam.input (0, 100), other.input (1, 100) }, "repeated source");
  CHECK (p.out[0].diff_cells == 0 && p.out[2].diff_cells > 0 &&
      p.out[3].diff_cells == p.out[2].diff_cells &&
      p.out[1].flags == kHealthResultReset && p.out[4].diff_cells == 0);

  /* A new resolution starts the slot again, also back to the first one. */
  Plane small (640, 480, 0, 0);
  small.fill ([&rng] (uint32_t, uint32_t) { return rng.next () % 256; });
  for (const Plane * plane : { &small, &cam }) {
    p.one (*plane, 100, "resolution");
    CHECK (p.out[0].flags == kHealthResultReset);
    p.one (*plane, 100, "resolution, second frame");
    CHECK (p.out[0].flags == 0 && p.out[0].diff_cells == 0);
  }

  /* Excluded cells are not counted; nothing at all when all are. */
  std::vector<uint8_t> map (cells);
  for (uint32_t i = 0; i < cells; i++)
    map[i] = i % 80 >= 40;
  p.zone (0, map, 80, 45);
  cam.fill ([] (uint32_t x, uint32_t) { return x < 640 ? 16 : 235; });
  p.one (cam, 100, "half excluded");
  CHECK (p.out[0].zone_cells == cells / 2 && p.out[0].dark_cells == 0 &&
      p.out[0].bright_cells == cells / 2 && p.out[0].flags == 0);
  p.zone (0, std::vector<uint8_t> (cells, 0), 80, 45);
  p.one (cam, 100, "all excluded");
  CHECK (p.out[0].zone_cells == 0 && p.out[0].diff_cells == 0 &&
      p.out[0].luma_sum == 0);

  /* Errors. */
  HealthInput bad = cam.input (4, 0);
  HealthResult r;
  CHECK (!p.ref->process (&bad, 1, &r) && !p.gpu->process (&bad, 1, &r));
  CHECK (!p.gpu->error ().empty ());
  bad.slot = 0;
  bad.luma = nullptr;
  CHECK (!p.ref->process (&bad, 1, &r) && !p.gpu->process (&bad, 1, &r));
  std::vector<HealthInput> many (9, cam.input (0, 0));
  CHECK (!p.ref->process (many.data (), 9, &r) &&
      !p.gpu->process (many.data (), 9, &r));
  /* And it still works. */
  p.one (cam, 100, "after an error", kHealthReset);
}

static void
bench (uint32_t streams, uint32_t w, uint32_t h)
{
  CoreConfig cfg;
  cfg.max_sources = streams;
  cfg.max_batch = streams;
  std::string err;
  auto gpu = create_cuda_health_core (cfg, err);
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
  std::vector<HealthInput> in (streams);
  std::vector<HealthResult> out (streams);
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
  std::printf ("bench: health %3u x %ux%u  median %.0f us  p99 %.0f us  "
      "(%.2f us/frame)\n", streams, w, h, us[us.size () / 2],
      us[us.size () * 99 / 100], us[us.size () / 2] / streams);
  for (auto p : mem)
    cudaFree (p);
}

int
main (int argc, char **argv)
{
  test_random ();
  test_behaviour ();
  std::printf ("test_evi_health_core: %s\n", g_fail ? "FAILED" : "PASSED");

  if (argc > 1 && !std::strcmp (argv[1], "--bench")) {
    /* All the sources in one batch, and one at a time as with staggered
     * analyses. */
    bench (32, 1920, 1080);
    bench (64, 1920, 1080);
    bench (1, 1920, 1080);
    bench (16, 3840, 2160);
  }
  return g_fail ? 1 : 0;
}
