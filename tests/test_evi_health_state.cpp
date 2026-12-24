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
 * @file test_evi_health_state.cpp
 * @brief Unit tests of the camera health decisions, without a GPU: the state
 *        of a source on scripted statistics, the watch for sources without
 *        frames, and both together with the host reference of the statistics
 *        on synthetic pictures.
 */

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <vector>

#include "evi_health_core.h"
#include "evi_health_state.h"

using namespace evi;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf ("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)

constexpr uint32_t kZone = 1000;

/* Statistics of a frame of a live, healthy camera; the tests change what they
 * need. */
static HealthResult
healthy (double ratio = 1.0)
{
  HealthResult r;

  std::memset (&r, 0, sizeof (r));
  r.zone_cells = kZone;
  r.luma_sum = kZone * 120 * 16;
  r.luma_sq_sum = (uint64_t) kZone * (120 * 16) * (120 * 16);
  r.diff_cells = 700;
  r.textured_cells = 500;
  r.sharp_ref = (uint64_t) 500 * (10 << 16);
  r.sharp_sum = (uint64_t) (500 * (10 << 8) * ratio);
  return r;
}

static HealthResult
black (uint32_t dark_cells = kZone)
{
  HealthResult r = healthy (0);
  r.dark_cells = dark_cells;
  r.luma_sum = kZone * 16 * 16;
  r.luma_sq_sum = (uint64_t) kZone * (16 * 16) * (16 * 16);
  return r;
}

static HealthResult
white (uint32_t bright_cells = kZone)
{
  HealthResult r = healthy (0);
  r.bright_cells = bright_cells;
  r.luma_sum = kZone * 235 * 16;
  r.luma_sq_sum = (uint64_t) kZone * (235 * 16) * (235 * 16);
  return r;
}

static HealthResult
frozen (uint32_t diff = 0)
{
  HealthResult r = healthy ();
  r.diff_cells = diff;
  return r;
}

/* A source at 25 frames per second fed with scripted statistics. */
struct Source
{
  static constexpr uint64_t dt = 40;
  HealthConfig cfg;
  HealthState state;
  uint64_t t = 100000;
  uint64_t analysed = 0;
  std::vector<HealthEvent> events;

  /* One frame. Returns whether it was analysed. */
  bool step (const HealthResult & result)
  {
    t += dt;
    const HealthPlan plan = state.prepare (cfg, t);
    if (!plan.analyse)
      return false;
    HealthResult r = result;
    if (plan.flags & kHealthReset) {
      r.flags |= kHealthResultReset;
      r.diff_cells = r.zone_cells;
      r.textured_cells = 0;
      r.sharp_sum = r.sharp_ref = 0;
    }
    state.update (cfg, r, events);
    analysed++;
    return true;
  }

  void run (uint64_t ms, const HealthResult & r)
  {
    for (const uint64_t end = t + ms; t < end;)
      step (r);
  }

  /* Takes the only event expected; its fields are checked by the caller. */
  HealthEvent take ()
  {
    HealthEvent e = { Problem::BLACK, false, -1, -1, 0, 0 };
    CHECK (events.size () == 1);
    if (!events.empty ())
      e = events[0];
    events.clear ();
    return e;
  }

  bool has (Problem p) const { return state.problems () & problem_bit (p); }
  bool suspect (Problem p) const { return state.suspects () & problem_bit (p); }
};

static bool
between (uint64_t v, uint64_t lo, uint64_t hi)
{
  if (v < lo || v > hi)
    std::printf ("  %llu is not in [%llu, %llu]\n", (unsigned long long) v,
        (unsigned long long) lo, (unsigned long long) hi);
  return v >= lo && v <= hi;
}

/* Nothing is wrong: no events, and two analysed frames per second. */
static void
test_healthy ()
{
  Source s;

  s.run (300000, healthy ());
  CHECK (s.events.empty () && s.state.problems () == 0 &&
      s.state.suspects () == 0);
  CHECK (between (s.analysed, 560, 640));
  CHECK (s.state.measures ().brightness == 120);
  CHECK (s.state.measures ().contrast == 0);
  CHECK (s.state.measures ().baseline_ready);
  CHECK (std::fabs (s.state.measures ().sharpness_ratio - 1.0) < 0.01);

  Source every;
  every.cfg.interval_ms = 0;
  every.run (10000, healthy ());
  CHECK (every.analysed == 10000 / Source::dt);
}

/* Black and white: the same rules with their own settings. */
static void
test_blank (Problem p)
{
  const bool dark = p == Problem::BLACK;
  auto bad = [dark] (uint32_t cells) {
    return dark ? black (cells) : white (cells);
  };
  Source s;

  s.cfg.covered_ms = 0;
  s.run (20000, healthy ());
  uint64_t from = s.t;
  s.run (4500, bad (kZone));
  CHECK (s.events.empty () && s.suspect (p));
  s.run (1500, bad (kZone));
  HealthEvent e = s.take ();
  CHECK (e.problem == p && e.active && s.has (p) && e.duration_ms == 0);
  /* The confirmation time counts from the first analysed frame. */
  CHECK (between (e.t_ms, from + 5000, from + 5000 + 600));
  CHECK (e.value == (dark ? 16 : 235) && e.threshold == (dark ? 24 : 230));
  s.run (60000, bad (kZone));
  CHECK (s.events.empty ());

  /* The condition goes on the first frame, the problem after clear_ms. */
  const uint64_t started = e.t_ms;
  from = s.t;
  CHECK (s.step (healthy ()) && !s.suspect (p) && s.has (p));
  s.run (4800, healthy ());
  CHECK (s.events.empty () && s.has (p));
  s.run (400, healthy ());
  e = s.take ();
  CHECK (e.problem == p && !e.active && !s.has (p));
  CHECK (between (e.t_ms, from + 5000, from + 5200));
  CHECK (e.duration_ms == e.t_ms - started);
  CHECK (s.state.count (p) == 1 && s.state.active_ms (p) == e.duration_ms);

  /* Shorter than the confirmation time, again and again: never. */
  for (int i = 0; i < 10; i++) {
    s.run (4000, bad (kZone));
    s.run (1000, healthy ());
  }
  CHECK (s.events.empty ());
  /* Interruptions shorter than clear_ms do not end it. */
  s.run (6000, bad (kZone));
  s.take ();
  for (int i = 0; i < 10; i++) {
    s.run (4000, healthy ());
    s.run (1000, bad (kZone));
  }
  CHECK (s.events.empty () && s.has (p));
  s.run (6000, healthy ());
  s.take ();

  /* 97% of the cells is not the whole picture: a night with lights. */
  s.run (20000, bad (kZone * 97 / 100));
  CHECK (s.events.empty ());

  /* The two ways of turning the detector off; while it is on, turning it off
   * ends the problem at once. */
  for (const bool level : { false, true }) {
    Source off;
    off.run (6000, bad (kZone));
    CHECK (off.take ().active);
    HealthConfig on = off.cfg;
    if (level)
      (dark ? off.cfg.black_level : off.cfg.white_level) = 0;
    else
      (dark ? off.cfg.black_ms : off.cfg.white_ms) = 0;
    off.step (bad (kZone));
    CHECK (!off.take ().active && !off.has (p) && !off.suspect (p));
    off.run (20000, bad (kZone));
    CHECK (off.events.empty ());
    off.cfg = on;
    off.run (6000, bad (kZone));
    CHECK (off.take ().active);
  }
}

static void
test_covered ()
{
  const Problem p = Problem::COVERED;

  /* Before the usual sharpness is known nothing is reported. */
  {
    Source s;
    s.run (30000, healthy ());
    CHECK (!s.state.measures ().baseline_ready);
    s.run (25000, healthy (0.05));
    CHECK (s.events.empty ());
  }

  Source s;
  s.run (61000, healthy ());
  CHECK (s.state.measures ().baseline_ready);
  uint64_t from = s.t;
  s.run (4000, healthy (0.1));
  HealthEvent e = s.take ();
  CHECK (e.problem == p && e.active && s.has (p));
  CHECK (between (e.t_ms, from + 3000, from + 3600));
  CHECK (std::fabs (e.value - 0.1) < 0.01 && e.threshold == 0.25);
  /* It lasts as long as the cover, however long. */
  s.run (600000, healthy (0.1));
  CHECK (s.events.empty ());
  /* Some detail is not enough to end it; half of the usual one is. */
  s.run (20000, healthy (0.45));
  CHECK (s.events.empty () && s.suspect (p));
  s.run (5200, healthy (0.55));
  CHECK (!s.take ().active);
  /* Covered again without having been sharp in between. */
  s.run (4000, healthy (0.1));
  CHECK (s.take ().active);
  s.run (6000, healthy ());
  CHECK (!s.take ().active);

  /* A loss that takes longer than a cover does: fog, nightfall. */
  for (double ratio = 1.0; ratio > 0.05; ratio -= 0.001)
    s.step (healthy (ratio));
  s.run (60000, healthy (0.05));
  CHECK (s.events.empty () && !s.suspect (p));
  s.run (10000, healthy ());
  /* The same loss at once is a cover. */
  s.run (4000, healthy (0.05));
  CHECK (s.take ().active);

  /* A black picture is black, not covered, and ends a cover. */
  s.run (5500, black ());
  CHECK (s.events.size () == 2);
  if (s.events.size () == 2) {
    CHECK (s.events[0].problem != s.events[1].problem);
    for (const HealthEvent & ev : s.events)
      CHECK (ev.active == (ev.problem == Problem::BLACK) &&
          (ev.problem == Problem::BLACK || ev.problem == p));
  }
  s.events.clear ();
  s.run (10000, healthy ());
  CHECK (!s.take ().active);
  s.run (10000, white ());
  CHECK (s.take ().problem == Problem::WHITE);
  s.run (10000, healthy ());
  s.take ();
  /* A picture that goes dark slowly after it was black is not a cover. */
  s.run (10000, black ());
  s.take ();
  s.run (20000, healthy (0.1));
  CHECK (!s.take ().active);
  s.run (10000, healthy ());
  CHECK (s.events.empty ());

  /* A smooth scene cannot be judged. */
  HealthResult smooth = healthy (0.1);
  smooth.textured_cells = kZone * 4 / 100;
  s.run (20000, smooth);
  CHECK (s.events.empty () && !s.state.measures ().baseline_ready &&
      s.state.measures ().sharpness_ratio == 0);
  s.run (10000, healthy ());

  /* Turned off in both ways. */
  for (const bool ratio : { false, true }) {
    HealthConfig on = s.cfg;
    if (ratio)
      s.cfg.covered_ratio = 0;
    else
      s.cfg.covered_ms = 0;
    s.run (20000, healthy (0.1));
    CHECK (s.events.empty () && !s.suspect (p));
    s.run (1000, healthy ());
    s.cfg = on;
  }

  /* The camera was turned to a smooth wall on purpose. */
  s.run (4000, healthy (0.1));
  CHECK (s.take ().active);
  s.state.reset_baseline ();
  s.run (5400, healthy (0.1));
  CHECK (!s.take ().active);
  s.run (50000, healthy (0.1));
  CHECK (s.events.empty () && !s.state.measures ().baseline_ready);

  /* Analysed once a minute, a cover is still told from a slow loss. */
  Source slow;
  slow.cfg.interval_ms = 60000;
  slow.run (300000, healthy ());
  slow.run (70000, healthy (0.1));
  CHECK (slow.take ().problem == p);
}

static void
test_frozen ()
{
  const Problem p = Problem::FROZEN;
  Source s;

  s.run (20000, healthy ());
  uint64_t from = s.t;
  s.run (9000, frozen ());
  CHECK (s.events.empty () && s.suspect (p));
  s.run (1600, frozen ());
  HealthEvent e = s.take ();
  CHECK (e.problem == p && e.active);
  /* Counted from the last picture that was different. */
  CHECK (between (e.t_ms, from + 9400, from + 10100));
  CHECK (e.value >= 10000 && e.value <= 10100 && e.threshold == 10000);
  CHECK (s.state.measures ().frozen_ms >= 10000);
  s.run (30000, frozen ());
  CHECK (s.events.empty ());
  CHECK (s.step (healthy ()) && !s.suspect (p) && s.has (p));
  CHECK (s.state.measures ().frozen_ms == 0);
  s.run (6100, healthy ());
  CHECK (!s.take ().active);

  /* A camera whose picture hardly changes: one cell now and then. */
  for (int i = 0; i < 60; i++) {
    s.run (5000, frozen ());
    s.step (frozen (1));
  }
  CHECK (s.events.empty ());

  /* Every frame delivered twice, before and after being frozen. */
  auto twice = [&s] (uint64_t ms) {
    for (const uint64_t end = s.t + ms; s.t < end;) {
      s.step (healthy ());
      s.step (frozen ());
    }
  };
  twice (30000);
  CHECK (s.events.empty ());
  s.run (11000, frozen ());
  CHECK (s.take ().active);
  twice (6500);
  CHECK (!s.take ().active);

  /* The digits of a clock change on a frozen picture. */
  auto clock = [&s] (uint64_t ms) {
    for (const uint64_t end = s.t + ms; s.t < end;) {
      s.run (960, frozen ());
      s.step (frozen (3));
    }
  };
  clock (30000);
  CHECK (s.events.empty ());
  s.cfg.frozen_max_cells = 3;
  clock (12000);
  CHECK (s.take ().active);
  s.run (10000, healthy ());
  CHECK (!s.take ().active);

  /* Independent of the others: a black picture without noise is both. */
  HealthResult r = black ();
  r.diff_cells = 0;
  s.run (11000, r);
  CHECK (s.events.size () == 2 && s.has (Problem::BLACK) && s.has (p));
  s.events.clear ();
  s.cfg.frozen_ms = 0;
  s.step (r);
  CHECK (s.take ().problem == p && s.has (Problem::BLACK) && !s.has (p));

  /* Everything excluded: nothing is known, nothing is reported. */
  Source none;
  std::memset (&r, 0, sizeof (r));
  none.run (60000, r);
  CHECK (none.events.empty () && none.state.suspects () == 0);
}

/* Timestamps that jump, and sources that start over. */
static void
test_time ()
{
  /* A gap: nobody knows what happened in between. */
  Source s;
  s.run (20000, healthy ());
  s.run (4000, black ());
  s.t += 30000;
  s.run (4000, black ());
  CHECK (s.events.empty ());
  s.run (1500, black ());
  CHECK (s.take ().active);
  /* The same picture before and after a gap was not frozen in it. */
  s.run (10000, healthy ());
  s.events.clear ();
  s.run (2000, frozen ());
  s.t += 30000;
  s.run (9000, frozen ());
  CHECK (s.events.empty ());
  s.run (1500, frozen ());
  CHECK (s.take ().problem == Problem::FROZEN);

  /* Timestamps that start again do not disturb a problem. */
  s.t = 0;
  s.run (30000, frozen ());
  CHECK (s.events.empty () && s.has (Problem::FROZEN));
  s.run (6500, healthy ());
  HealthEvent e = s.take ();
  CHECK (!e.active && between (e.duration_ms, 35000, 37000));

  /* A source that starts over: what was reported ends. */
  s.run (6000, black ());
  CHECK (s.take ().active);
  s.state.reset (true, s.events);
  CHECK (!s.take ().active && s.state.problems () == 0 &&
      s.state.suspects () == 0);
  s.state.reset (true, s.events);
  CHECK (s.events.empty ());
  CHECK (s.step (healthy ()) && !s.state.measures ().baseline_ready);

  /* A failed analysis changes nothing that was reported, and the core is
   * started again. */
  s.run (61000, healthy ());
  s.run (6000, black ());
  CHECK (s.take ().active);
  s.state.analysis_failed ();
  CHECK (s.has (Problem::BLACK));
  CHECK (s.state.prepare (s.cfg, s.t + 1).flags & kHealthReset);
}

/* The decisions do not depend on the rate at which frames are delivered, as
 * all time comes from the timestamps: the same script gives the same events
 * twice. Settings are per source. */
static void
test_per_source ()
{
  Source a, b;

  b.cfg.black_ms = 1000;
  b.cfg.clear_ms = 500;
  b.cfg.frozen_ms = 0;
  a.run (20000, healthy ());
  b.run (20000, healthy ());
  HealthResult r = black ();
  r.diff_cells = 0;
  a.run (3000, r);
  b.run (3000, r);
  CHECK (a.events.empty ());
  CHECK (b.take ().active);
  a.run (1000, healthy ());
  b.run (1000, healthy ());
  CHECK (a.events.empty ());
  CHECK (!b.take ().active);
  a.run (12000, r);
  b.run (12000, r);
  CHECK (a.events.size () == 2 && b.events.size () == 1);
}

/* Learning rates handed to the core. */
static void
test_learning ()
{
  HealthConfig cfg;
  HealthState s;
  std::vector<HealthEvent> events;
  uint64_t t = 0, sum = 0;
  uint32_t n = 0;

  /* At first the mean of the frames, then the time constant. */
  for (; t <= 70000; t += 500) {
    const HealthPlan p = s.prepare (cfg, t);
    HealthResult r = healthy ();
    CHECK (p.analyse);
    n++;
    if (n == 1) {
      CHECK (p.flags == kHealthReset && p.alpha_q16 == 65536);
      r.flags = kHealthResultReset;
    } else if (t < 60000) {
      CHECK (p.flags == 0 && p.alpha_q16 == 65536 / n);
    } else if (t > 60500) {
      CHECK (p.alpha_q16 == 500 * 65536 / 3600000);
    }
    s.update (cfg, r, events);
  }
  /* Every frame analysed: the slow rate is kept by learning now and then. */
  cfg.interval_ms = 0;
  uint32_t learned = 0;
  const uint64_t from = t;
  for (; t < from + 3600000; t += 33) {
    const HealthPlan p = s.prepare (cfg, t);
    CHECK (p.alpha_q16 == 0 || p.alpha_q16 >= 8);
    sum += p.alpha_q16;
    learned += p.alpha_q16 > 0;
    s.update (cfg, healthy (), events);
  }
  CHECK (learned > 1000 && learned < 9000);
  CHECK (between (sum, 65536 * 85 / 100, 65536 * 105 / 100));
  /* Nothing is learned from a covered or black camera. */
  for (const HealthResult & r : { healthy (0.1), black () }) {
    for (int i = 0; i < 100; i++, t += 33) {
      const HealthPlan p = s.prepare (cfg, t);
      if (i > 0)
        CHECK (p.alpha_q16 == 0);
      s.update (cfg, r, events);
    }
    for (int i = 0; i < 100; i++, t += 33) {
      s.prepare (cfg, t);
      s.update (cfg, healthy (), events);
    }
  }
}

/* Several sources sharing a watch, on a common real time. */
struct Fleet
{
  struct Camera
  {
    uint64_t period;
    /* Its timestamps start here. */
    uint64_t origin;
    bool on;
    HealthState state;
    std::vector<HealthEvent> events;
  };

  HealthConfig cfg;
  SignalWatch watch;
  std::vector<Camera> cams;
  uint64_t now = 0;

  void add (uint64_t period, uint64_t origin)
  {
    cams.push_back ({ period, origin, true, HealthState (), {} });
  }

  void run (uint64_t ms)
  {
    for (const uint64_t end = now + ms; now < end;) {
      now++;
      bool batch = false;
      for (size_t i = 0; i < cams.size (); i++) {
        Camera & c = cams[i];
        if (!c.on || now % c.period)
          continue;
        batch = true;
        watch.frame ((uint32_t) i, c.origin + now);
        c.state.prepare (cfg, c.origin + now);
      }
      if (batch)
        check ();
    }
  }

  void check ()
  {
    for (size_t i = 0; i < cams.size (); i++)
      cams[i].state.signal (cfg, watch.absent_ms ((uint32_t) i),
          watch.clock_ms (), cams[i].events);
  }

  HealthEvent take (size_t i)
  {
    HealthEvent e = { Problem::BLACK, false, -1, -1, 0, 0 };
    CHECK (cams[i].events.size () == 1);
    if (!cams[i].events.empty ())
      e = cams[i].events[0];
    cams[i].events.clear ();
    return e;
  }

  bool quiet () const
  {
    for (const Camera & c : cams)
      if (!c.events.empty ())
        return false;
    return true;
  }
};

static void
test_signal ()
{
  Fleet f;

  /* Different rates and timestamps that have nothing to do with each other. */
  f.add (33, 0);
  f.add (40, 7000000);
  f.add (1000, 123);
  f.run (120000);
  CHECK (f.quiet ());

  /* One stops. */
  f.cams[1].on = false;
  const uint64_t from = f.now;
  f.run (9000);
  CHECK (f.quiet ());
  f.run (1500);
  HealthEvent e = f.take (1);
  CHECK (e.problem == Problem::NO_SIGNAL && e.active);
  CHECK (between (e.t_ms, 7000000 + from + 9900, 7000000 + from + 10200));
  CHECK (e.value >= 10000 && e.value < 10200 && e.threshold == 10000);
  CHECK (f.cams[1].state.problems () == problem_bit (Problem::NO_SIGNAL));
  CHECK (f.cams[1].state.suspects () == 0);
  f.run (600000);
  CHECK (f.quiet ());

  /* A few frames now and then are not a signal; steady ones are, after
   * clear_ms. */
  for (int i = 0; i < 5; i++) {
    f.cams[1].on = true;
    f.run (50);
    f.cams[1].on = false;
    f.run (11000);
  }
  CHECK (f.quiet ());
  f.cams[1].on = true;
  f.run (4500);
  CHECK (f.quiet ());
  f.run (600);
  e = f.take (1);
  CHECK (!e.active && between (e.duration_ms, 655000, 665000));
  CHECK (f.cams[1].state.count (Problem::NO_SIGNAL) == 1);

  /* It comes back with timestamps that start again. */
  f.cams[1].on = false;
  f.run (11000);
  CHECK (f.take (1).active);
  f.cams[1].origin = 0;
  f.cams[1].on = true;
  f.run (5100);
  CHECK (!f.take (1).active);

  /* A jump of one source is not time for the others, in either direction. */
  f.cams[0].origin += 3600000;
  f.run (20000);
  f.cams[0].origin -= 3600000;
  f.run (20000);
  CHECK (f.quiet ());

  /* The slowest source alone can tell that the others stopped. */
  f.cams[0].on = f.cams[1].on = false;
  f.run (12100);
  CHECK (f.take (0).active && f.take (1).active);
  CHECK (f.cams[2].events.empty ());
  f.cams[0].on = f.cams[1].on = true;
  f.run (6000);
  CHECK (!f.take (0).active && !f.take (1).active);

  /* A source that ended is not missed. */
  f.cams[1].on = false;
  f.watch.forget (1);
  f.run (60000);
  CHECK (f.quiet ());
  f.cams[1].on = true;
  f.run (1000);

  /* Everything stops: only the wall clock can tell. */
  f.cams[0].on = f.cams[1].on = f.cams[2].on = false;
  f.run (60000);
  CHECK (f.quiet ());
  f.watch.idle (9000);
  f.check ();
  CHECK (f.quiet ());
  f.watch.idle (2000);
  f.check ();
  for (size_t i = 0; i < 3; i++)
    CHECK (f.take (i).active);
  f.watch.idle (30000);
  f.check ();
  CHECK (f.quiet ());
  /* Two of them come back, after a jump that is that same time. */
  f.cams[0].on = f.cams[2].on = true;
  f.run (7000);
  e = f.take (0);
  CHECK (!e.active && between (e.duration_ms, 34000, 37000));
  CHECK (!f.take (2).active && f.quiet ());

  /* Turned off while there is no signal. */
  f.cfg.signal_timeout_ms = 0;
  f.run (100);
  CHECK (!f.take (1).active);
  f.run (60000);
  CHECK (f.quiet ());

  /* Read from files as fast as they go: one source is ten times faster than
   * the other in stream time, and is the one that ends. */
  Fleet files;
  HealthState fast, slow;
  std::vector<HealthEvent> events;
  uint64_t tf = 0, ts = 0;
  for (int i = 0; i < 5000; i++) {
    files.watch.frame (0, tf += 400);
    files.watch.frame (1, ts += 40);
    fast.signal (files.cfg, files.watch.absent_ms (0),
        files.watch.clock_ms (), events);
    slow.signal (files.cfg, files.watch.absent_ms (1),
        files.watch.clock_ms (), events);
  }
  files.watch.forget (0);
  for (int i = 0; i < 1000; i++) {
    files.watch.frame (1, ts += 40);
    files.watch.frame (2, 40 * i);
    slow.signal (files.cfg, files.watch.absent_ms (1),
        files.watch.clock_ms (), events);
  }
  CHECK (events.empty ());
  /* The clock goes on with the slow one: a third source that stops is
   * noticed, a few seconds late at most. */
  const uint64_t before = files.watch.clock_ms ();
  for (int i = 0; i < 1000; i++)
    files.watch.frame (1, ts += 40);
  CHECK (between (files.watch.clock_ms () - before, 34000, 40000));
}

/* Pictures of a synthetic camera through the host reference. */
struct Picture
{
  static constexpr uint32_t W = 640, H = 360;
  HealthConfig cfg;
  HealthState state;
  std::unique_ptr<HealthCore> core;
  std::vector<uint8_t> scene, frame;
  std::vector<HealthEvent> events;
  uint64_t t = 0;
  uint32_t rng = 5;
  uint32_t analysed = 0;
  HealthResult last;
  /* How the camera shows its scene. */
  double detail = 1.0;
  int level = 0;
  int noise = 2;
  int ball = -1;
  uint32_t ball_size = 48;
  bool clock = false;

  uint32_t next () { rng = rng * 1664525u + 1013904223u; return rng >> 8; }

  Picture ()
  {
    std::string err;
    CoreConfig cc;
    cc.max_sources = 1;
    cc.max_batch = 1;
    core = create_ref_health_core (cc, err);
    CHECK (core);
    scene.resize ((size_t) W * H);
    frame.resize ((size_t) W * H);
    /* Blocks of different brightness, with fine detail on two thirds of
     * them. */
    for (uint32_t y = 0; y < H; y++)
      for (uint32_t x = 0; x < W; x++) {
        const uint32_t block = x / 40 + y / 30 * 16;
        scene[(size_t) y * W + x] = (uint8_t) (80 + block * 37 % 80 +
            (block % 3 ? next () % 25 : 0));
      }
  }

  void render ()
  {
    for (uint32_t y = 0; y < H; y++)
      for (uint32_t x = 0; x < W; x++) {
        int v = (int) (120 + (scene[(size_t) y * W + x] - 120) * detail) +
            level;
        if (ball >= 0 && x >= (uint32_t) ball && x < ball + ball_size &&
            y >= 100 && y < 100 + ball_size)
          v = 220;
        if (clock && x >= 560 && y < 16)
          v = (t / 1000 + x / 16) % 2 ? 235 : 16;
        if (noise)
          v += (int) (next () % (2 * noise + 1)) - noise;
        frame[(size_t) y * W + x] = (uint8_t) std::max (0, std::min (255, v));
      }
  }

  /* Runs for @a ms at 10 frames per second. @a change is called before each
   * frame; without rendering the picture is repeated. */
  void run (uint64_t ms, bool rendering = true,
      const std::function<void (uint64_t)> & change = nullptr)
  {
    const uint64_t from = t;
    while (t < from + ms) {
      t += 100;
      if (change)
        change (t - from);
      const HealthPlan p = state.prepare (cfg, t);
      if (!p.analyse)
        continue;
      if (rendering)
        render ();
      HealthInput in;
      in.luma = frame.data ();
      in.pitch = in.width = W;
      in.height = H;
      in.alpha_q16 = p.alpha_q16;
      in.flags = p.flags;
      in.black_level = cfg.black_level;
      in.white_level = cfg.white_level;
      CHECK (core->process (&in, 1, &last));
      state.update (cfg, last, events);
      analysed++;
    }
  }

  void show (const char *what) const
  {
    const HealthMeasures & m = state.measures ();
    std::printf ("  %s: brightness %u, contrast %u, sharpness %.2f, %u of %u "
        "cells differ, %zu event(s)\n", what, m.brightness, m.contrast,
        m.sharpness_ratio, last.diff_cells, last.zone_cells, events.size ());
  }

  bool only (Problem p, bool active)
  {
    const bool ok = events.size () == 1 && events[0].problem == p &&
        events[0].active == active;
    for (const HealthEvent & e : events)
      if (!ok)
        std::printf ("  unexpected: %s %d\n", problem_name (e.problem),
            e.active);
    events.clear ();
    return ok;
  }
};

static void
test_pictures ()
{
  Picture c;

  /* A quiet scene, with the noise of a camera: nothing moves for minutes and
   * nothing is reported. */
  c.run (70000);
  c.show ("still scene with noise");
  CHECK (c.events.empty () && c.state.measures ().baseline_ready);
  CHECK (c.last.diff_cells > c.last.zone_cells / 2);
  CHECK (c.state.measures ().sharpness_ratio > 0.95 &&
      c.state.measures ().sharpness_ratio < 1.05);
  /* Even with the least noise there is: one level. */
  c.noise = 1;
  c.run (30000);
  c.show ("still scene with very little noise");
  CHECK (c.events.empty () && c.last.diff_cells > c.last.zone_cells / 4);
  c.noise = 2;

  /* A busy scene. */
  c.run (30000, true, [&c] (uint64_t ms) { c.ball = ms / 20 % 600; });
  c.show ("moving object");
  CHECK (c.events.empty ());
  c.ball = -1;

  /* Lights: darker, brighter, less contrast. */
  c.level = -50;
  c.run (20000);
  c.show ("darker");
  c.level = 60;
  c.run (20000);
  c.show ("brighter");
  c.level = 0;
  c.detail = 0.6;
  c.run (20000);
  c.show ("60% of the contrast");
  CHECK (c.events.empty ());
  c.detail = 1;
  c.run (10000);

  /* Fog that comes in over half a minute, and goes. */
  c.run (40000, true, [&c] (uint64_t ms) {
        c.detail = 1.0 - std::min (ms, (uint64_t) 30000) / 30000.0;
      });
  c.show ("fog");
  CHECK (c.events.empty () && c.state.measures ().sharpness_ratio < 0.25);
  c.detail = 1;
  c.run (10000);
  CHECK (c.events.empty ());

  /* Something put in front of the lens. */
  c.detail = 0;
  c.run (4000);
  c.show ("covered, grey");
  CHECK (c.only (Problem::COVERED, true));
  c.run (120000);
  CHECK (c.events.empty ());
  c.detail = 1;
  c.run (6000);
  CHECK (c.only (Problem::COVERED, false));

  /* A cap that lets no light in. */
  c.detail = 0;
  c.level = -104;
  c.run (6000);
  c.show ("covered, black");
  CHECK (c.only (Problem::BLACK, true));
  c.detail = 1;
  c.level = 0;
  c.run (6000);
  CHECK (c.only (Problem::BLACK, false));

  /* Night: everything black but a lit window, 4% of the picture. */
  c.ball_size = 96;
  c.ball = 200;
  c.run (80000, true, [&c] (uint64_t ms) {
        c.level = -(int) (std::min (ms, (uint64_t) 60000) * 160 / 60000);
      });
  c.show ("night with a light");
  CHECK (c.state.measures ().brightness < 24 && c.events.empty ());
  c.ball = -1;
  c.level = 0;
  c.run (10000);
  CHECK (c.events.empty ());

  /* Overexposed. Limited range white is 235; the sensor still has noise. */
  c.detail = 0;
  c.level = 115;
  c.run (6000);
  c.show ("overexposed");
  CHECK (c.only (Problem::WHITE, true));
  c.detail = 1;
  c.level = 0;
  c.run (6000);
  CHECK (c.only (Problem::WHITE, false));

  /* The same picture again and again. */
  c.run (11000, false);
  c.show ("repeated picture");
  CHECK (c.only (Problem::FROZEN, true));
  c.run (6500);
  CHECK (c.only (Problem::FROZEN, false));

  /* The clock goes on over a frozen picture: not noticed, unless the clock
   * is excluded. */
  c.clock = true;
  c.noise = 0;
  c.run (20000);
  c.show ("frozen under a clock");
  CHECK (c.events.empty ());
  std::vector<uint8_t> zone ((size_t) c.last.grid_w * c.last.grid_h, 1);
  for (uint32_t x = 560 / 16; x < c.last.grid_w; x++)
    zone[x] = 0;
  CHECK (c.core->set_zone_map (0, zone.data (), c.last.grid_w,
          c.last.grid_h));
  c.run (11000);
  c.show ("the clock excluded");
  CHECK (c.only (Problem::FROZEN, true));
}

int
main ()
{
  test_healthy ();
  test_blank (Problem::BLACK);
  test_blank (Problem::WHITE);
  test_covered ();
  test_frozen ();
  test_time ();
  test_per_source ();
  test_learning ();
  test_signal ();
  test_pictures ();
  std::printf ("test_evi_health_state: %s\n", g_fail ? "FAILED" : "PASSED");
  return g_fail ? 1 : 0;
}
