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
 * @file test_evi_state.cpp
 * @brief Unit tests of the Adaptive EVI decision state machine.
 */

#include <cstdio>
#include <initializer_list>
#include <vector>
#include <algorithm>
#include <cstring>
#include <deque>

#include "evi_state.h"

using namespace evi;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf ("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)

static FrameResult
result (uint32_t changed, uint32_t raw)
{
  FrameResult r;
  std::memset (&r, 0, sizeof (r));
  r.changed_cells = changed;
  r.raw_cells = raw;
  r.zone_cells = 8160;
  return r;
}

/* Hash of every decision over a scripted run that visits every state: noise
 * below the thresholds, motion, global changes, frames without a result,
 * objects that come and go, late, lost and not inferred reports, and time
 * jumps. The run depends on the decisions only through the reports. */
static uint64_t
decision_hash (const StateConfig & cfg)
{
  struct Pending
  {
    uint64_t due, t_ms;
    uint32_t epoch, objects;
    bool inferred;
  };
  SourceState s;
  std::deque<Pending> pending;
  uint64_t hash = 1469598103934665603ull, t = 5000;
  uint32_t rng = 12345, objects = 0;
  auto next = [&rng] (uint32_t n) {
    rng = rng * 1664525u + 1013904223u;
    return (rng >> 8) % n;
  };
  auto mix = [&hash] (uint64_t v) {
    hash = (hash ^ v) * 1099511628211ull;
  };

  for (int segment = 0; segment < 120; segment++) {
    /* Quiet scenes are the longest; objects appear in half the segments. */
    const uint32_t kind = next (8), frames = 40 + next (600);
    if (next (2))
      objects = next (4);
    if (next (20) == 0)
      t += 20000;
    for (uint32_t i = 0; i < frames; i++) {
      t += 30 + next (8);
      while (!pending.empty () && pending.front ().due <= t) {
        const Pending & p = pending.front ();
        s.report (p.epoch, p.t_ms, p.inferred, p.objects);
        pending.pop_front ();
      }
      FrameResult r = result (0, 0);
      if (kind == 0)
        r = result (next (60), 60 + next (40));
      else if (kind == 1)
        r = result (next (cfg.min_cells), next (6));
      else if (kind == 2 && i == 20)
        r = result (3000, 6000);
      const bool failed = kind == 3 && next (10) == 0;

      const Prepare p = s.prepare (cfg, t);
      const Decision d = s.update (cfg, failed ? nullptr : &r);
      mix (p.alpha_q16);
      mix (p.reset * 2 + p.learn_all);
      mix ((uint64_t) d.reason * 64 + (uint64_t) d.state * 4 + d.infer * 2 +
          d.wake);
      mix (s.frames_since_infer ());
      mix (s.heartbeat_ms (cfg));
      mix (s.epoch ());
      /* Reports are lost altogether in some segments. */
      if (d.infer && kind != 4)
        pending.push_back ({ t + 100, t, s.epoch (),
              next (12) ? objects : 0, next (15) != 0 });
    }
  }
  return hash;
}

int
main ()
{
  StateConfig cfg;
  SourceState s;
  uint64_t t = 1000;
  const uint64_t dt = 33;

  /* First frame rebuilds the model and starts the warm-up. */
  Prepare p = s.prepare (cfg, t);
  CHECK (p.reset && p.learn_all);
  FrameResult still = result (0, 0), moving = result (40, 60);
  Decision d = s.update (cfg, &still);
  CHECK (d.infer && d.reason == Reason::WARMUP);

  /* Warm-up infers every frame for warmup_ms, with a fast learning rate. */
  for (t += dt; t < 1000 + cfg.warmup_ms; t += dt) {
    p = s.prepare (cfg, t);
    CHECK (!p.reset);
    CHECK (p.alpha_q16 == (uint32_t) (dt * 65536 / (cfg.warmup_ms / 4)));
    d = s.update (cfg, &still);
    CHECK (d.infer && d.reason == Reason::WARMUP);
  }
  p = s.prepare (cfg, t);
  d = s.update (cfg, &still);
  CHECK (d.reason == Reason::WARMUP && d.state == State::ACTIVE);

  /* Hold tail, then idle. */
  uint64_t t_active = t;
  for (t += dt; t < t_active + cfg.hold_ms; t += dt) {
    p = s.prepare (cfg, t);
    CHECK (p.alpha_q16 == (uint32_t) (dt * 65536 / cfg.background_tau_ms));
    CHECK (!p.learn_all);
    CHECK (p.dt_ms == dt && p.absorb_ms == 4 * cfg.background_tau_ms);
    d = s.update (cfg, &still);
    CHECK (d.infer && d.reason == Reason::HOLD);
  }
  s.prepare (cfg, t);
  d = s.update (cfg, &still);
  CHECK (!d.infer && d.reason == Reason::NO_CHANGE && d.state == State::IDLE);
  CHECK (s.frames_since_infer () == 1);

  /* Heartbeat fires heartbeat_ms after the last inferred frame. */
  uint64_t t_last_infer = t - dt, skipped = 1;
  for (t += dt; t - t_last_infer < cfg.heartbeat_ms; t += dt) {
    s.prepare (cfg, t);
    d = s.update (cfg, &still);
    CHECK (!d.infer);
    skipped++;
  }
  CHECK (s.frames_since_infer () == skipped);
  s.prepare (cfg, t);
  d = s.update (cfg, &still);
  CHECK (d.infer && d.reason == Reason::HEARTBEAT && d.state == State::IDLE);
  CHECK (s.frames_since_infer () == 0);

  /* Below min_cells does not wake; at min_cells it wakes on that frame. */
  t += dt;
  s.prepare (cfg, t);
  FrameResult small = result (cfg.min_cells - 1, 5);
  d = s.update (cfg, &small);
  CHECK (!d.infer);
  t += dt;
  s.prepare (cfg, t);
  d = s.update (cfg, &moving);
  CHECK (d.infer && d.reason == Reason::MOTION && d.wake);
  CHECK (d.state == State::ACTIVE);
  t += dt;
  s.prepare (cfg, t);
  d = s.update (cfg, &moving);
  CHECK (d.infer && !d.wake);

  /* Frame that could not be analysed is inferred and keeps the state. */
  t += dt;
  s.prepare (cfg, t);
  d = s.update (cfg, nullptr);
  CHECK (d.infer && d.reason == Reason::FAILSAFE && d.state == State::ACTIVE);

  /* A busy scene that grows gradually is motion, not a global change. */
  FrameResult busy = result (3000, 3000);
  t += dt;
  s.prepare (cfg, t);
  d = s.update (cfg, &busy);
  CHECK (d.reason == Reason::MOTION);
  busy = result (5000, 5000);
  t += dt;
  s.prepare (cfg, t);
  d = s.update (cfg, &busy);
  CHECK (d.reason == Reason::MOTION);
  for (int i = 0; i < 3; i++) {
    t += dt;
    s.prepare (cfg, t);
    d = s.update (cfg, &moving);
    CHECK (d.reason == Reason::MOTION);
  }

  /* Global change infers and rebuilds the model on the next frame. */
  t += dt;
  s.prepare (cfg, t);
  FrameResult global = result (3000, 6000);
  d = s.update (cfg, &global);
  CHECK (d.infer && d.reason == Reason::GLOBAL_CHANGE);
  CHECK (d.state == State::WARMUP);
  t += dt;
  p = s.prepare (cfg, t);
  CHECK (p.reset);
  d = s.update (cfg, &still);
  CHECK (d.reason == Reason::WARMUP);

  /* Timestamps going backwards or jumping restart the warm-up. */
  p = s.prepare (cfg, t - 500);
  CHECK (p.reset);
  s.update (cfg, &still);
  p = s.prepare (cfg, t + 60000);
  CHECK (p.reset);
  s.update (cfg, &still);

  /* Heartbeat disabled: idle frames are never inferred. */
  StateConfig nohb = cfg;
  nohb.heartbeat_ms = 0;
  SourceState q;
  uint64_t inferred_idle = 0;
  for (t = 0; t < 120000; t += dt) {
    q.prepare (nohb, t);
    d = q.update (nohb, &still);
    if (d.state == State::IDLE && d.infer)
      inferred_idle++;
  }
  CHECK (q.state () == State::IDLE && inferred_idle == 0);

  /* ---- Feedback: objects keep a source active, acks gate the sleep. ---- */
  {
    StateConfig fb;
    fb.feedback = true;
    SourceState f;
    const uint64_t lag = 5 * dt;  /* reports arrive five frames late */
    uint64_t tt = 0;
    Decision dd;
    bool objects_in_scene = true;
    uint64_t first_idle = 0, last_object_frame = 0;

    /* A parked object: no motion at all, detector sees it on every frame
     * until it leaves (without visible motion) at 30 s. Every inferred frame
     * is reported back `lag` later. */
    std::deque<uint64_t> pending;
    auto deliver = [&] (uint64_t now_ms) {
      while (!pending.empty () && pending.front () + lag <= now_ms) {
        const uint64_t ft = pending.front ();
        pending.pop_front ();
        f.report (f.epoch (), ft, true, ft < 30000 ? 1 : 0);
        if (ft < 30000)
          last_object_frame = ft;
      }
    };
    for (tt = 0; tt < 60000; tt += dt) {
      objects_in_scene = tt < 30000;
      deliver (tt);
      f.prepare (fb, tt);
      dd = f.update (fb, &still);
      if (dd.infer)
        pending.push_back (tt);
      if (objects_in_scene && tt > fb.warmup_ms + 500)
        CHECK (dd.infer && dd.state == State::ACTIVE);
      if (objects_in_scene && tt > fb.warmup_ms + fb.hold_ms + 500)
        CHECK (dd.reason == Reason::OBJECT);
      CHECK (dd.reason != Reason::FAILSAFE);
      if (!dd.infer && first_idle == 0)
        first_idle = tt;
    }
    /* Sleeps only after object_hold_ms without objects, plus the lag. */
    CHECK (first_idle >= last_object_frame + fb.object_hold_ms);
    CHECK (first_idle <= last_object_frame + fb.object_hold_ms + lag + 2 * dt);

    /* Idle: a heartbeat frame that comes back with an object wakes it. */
    uint64_t hb = 0;
    for (; tt < 90000 && hb == 0; tt += dt) {
      deliver (tt);
      f.prepare (fb, tt);
      dd = f.update (fb, &still);
      if (dd.reason == Reason::HEARTBEAT)
        hb = tt;
      else if (dd.infer)
        pending.push_back (tt);
    }
    CHECK (hb != 0);
    f.report (f.epoch (), hb, true, 2);
    f.prepare (fb, tt);
    dd = f.update (fb, &still);
    CHECK (dd.infer && dd.reason == Reason::OBJECT && dd.wake);

    /* A report from a previous life of the source is ignored. */
    SourceState g;
    g.prepare (fb, 0);
    g.update (fb, &still);
    const uint32_t old_epoch = g.epoch ();
    g.reset ();
    CHECK (g.epoch () != old_epoch);
    for (tt = 0; tt < 20000; tt += dt) {
      g.prepare (fb, tt);
      dd = g.update (fb, &still);
      g.report (old_epoch, tt, true, 5);
      if (dd.infer)
        g.report (g.epoch (), tt, true, 0);
    }
    CHECK (g.state () == State::IDLE);
  }

  /* ---- Feedback lost: never sleep on missing data. ---- */
  {
    StateConfig fb;
    fb.feedback = true;
    SourceState f;
    uint64_t tt, skipped = 0, failsafe = 0;
    Decision dd;

    /* No report ever arrives. */
    for (tt = 0; tt < 60000; tt += dt) {
      f.prepare (fb, tt);
      dd = f.update (fb, &still);
      if (!dd.infer)
        skipped++;
      if (dd.reason == Reason::FAILSAFE)
        failsafe++;
    }
    CHECK (skipped == 0 && failsafe > 1000);

    /* Frames that come back not inferred are not acknowledgements. */
    SourceState h;
    skipped = 0;
    for (tt = 0; tt < 60000; tt += dt) {
      h.prepare (fb, tt);
      dd = h.update (fb, &still);
      h.report (h.epoch (), tt, false, 0);
      if (!dd.infer)
        skipped++;
    }
    CHECK (skipped == 0);

    /* Reports resume: the source recovers and can sleep again. */
    for (; tt < 90000; tt += dt) {
      h.prepare (fb, tt);
      dd = h.update (fb, &still);
      if (dd.infer)
        h.report (h.epoch (), tt, true, 0);
    }
    CHECK (h.state () == State::IDLE);

    /* Half of the frames inferred (detector interval): still acknowledged. */
    SourceState k;
    for (tt = 0; tt < 30000; tt += dt) {
      k.prepare (fb, tt);
      dd = k.update (fb, &still);
      if (dd.infer && (tt / dt) % 2 == 0)
        k.report (k.epoch (), tt, true, 0);
      CHECK (dd.reason != Reason::FAILSAFE);
    }
    CHECK (k.state () == State::IDLE);
  }

  /* ---- Adaptive heartbeat. ---- */
  {
    /* Runs a motionless scene from a fresh source, with motion on the
     * frames in [motion_from, motion_to), and returns the time between the
     * heartbeats of the idle period that follows `after`. Every inferred
     * frame is reported back empty at once when `ack` is set. */
    auto intervals = [&] (const StateConfig & c, bool ack, uint64_t until,
        uint64_t motion_from, uint64_t motion_to, uint64_t after) {
      SourceState h;
      std::vector<uint64_t> out;
      uint64_t last = 0;

      for (uint64_t tt = 0; tt < until; tt += 100) {
        const bool motion = tt >= motion_from && tt < motion_to;
        h.prepare (c, tt);
        Decision dd = h.update (c, motion ? &moving : &still);
        if (dd.infer && ack)
          h.report (h.epoch (), tt, true, 0);
        CHECK (dd.reason != Reason::FAILSAFE);
        if (dd.infer && tt >= after) {
          if (dd.reason == Reason::HEARTBEAT && last != 0)
            out.push_back (tt - last);
          last = tt;
        }
      }
      return out;
    };
    auto same = [] (const std::vector<uint64_t> & got,
        std::initializer_list<uint64_t> want) {
      if (got.size () < want.size ())
        return false;
      size_t i = 0;
      for (uint64_t w : want)
        if (got[i++] != w)
          return false;
      return true;
    };

    /* Defaults: every interval is heartbeat_ms. */
    StateConfig plain;
    CHECK (same (intervals (plain, false, 60000, 0, 0, 0),
            { 10000, 10000, 10000, 10000 }));

    /* A shortest interval: 2 s after going idle, doubling up to the base. */
    StateConfig shorter;
    shorter.heartbeat_min_ms = 2000;
    CHECK (same (intervals (shorter, false, 80000, 0, 0, 0),
            { 2000, 4000, 8000, 10000, 10000, 10000 }));

    /* A longest interval needs feedback; without it nothing lengthens. */
    StateConfig longer;
    longer.heartbeat_max_ms = 60000;
    CHECK (same (intervals (longer, false, 80000, 0, 0, 0),
            { 10000, 10000, 10000, 10000 }));
    longer.feedback = true;
    CHECK (same (intervals (longer, true, 400000, 0, 0, 0),
            { 10000, 20000, 40000, 60000, 60000 }));

    /* Both: from the shortest to the longest. */
    StateConfig both = longer;
    both.heartbeat_min_ms = 2000;
    CHECK (same (intervals (both, true, 400000, 0, 0, 0),
            { 2000, 4000, 8000, 16000, 32000, 60000, 60000 }));

    /* Motion starts the next idle period at the shortest interval again. */
    CHECK (same (intervals (both, true, 300000, 100000, 101000, 101000),
            { 2000, 4000, 8000, 16000 }));

    /* The interval in effect is reported, within its limits. */
    SourceState h;
    for (uint64_t tt = 0; tt < 200000; tt += 100) {
      h.prepare (both, tt);
      Decision dd = h.update (both, &still);
      if (dd.infer)
        h.report (h.epoch (), tt, true, 0);
      if (dd.state == State::IDLE)
        CHECK (h.heartbeat_ms (both) >= 2000 && h.heartbeat_ms (both) <= 60000);
    }
    CHECK (h.heartbeat_ms (both) == 60000);
    CHECK (h.heartbeat_ms (plain) == 10000);

    /* A heartbeat that did not come back does not lengthen the next one.
     * The fail-safe is put out of the way to see the heartbeats alone. */
    StateConfig lost = longer;
    lost.feedback_timeout_ms = 1000000000;
    SourceState lag;
    uint64_t longest = 0, last = 0, n = 0;
    for (uint64_t tt = 0; tt < 200000; tt += 100) {
      lag.prepare (lost, tt);
      Decision dd = lag.update (lost, &still);
      if (dd.reason == Reason::HEARTBEAT) {
        if (last)
          longest = std::max (longest, tt - last);
        last = tt;
        n++;
      } else if (dd.infer) {
        lag.report (lag.epoch (), tt, true, 0);
      }
    }
    CHECK (n >= 10 && longest == 10000);
  }

  /* ---- Decisions pinned: a change of behaviour must be on purpose. ---- */
  {
    StateConfig plain, fb, adaptive;
    fb.feedback = true;
    adaptive = fb;
    adaptive.heartbeat_min_ms = 2000;
    adaptive.heartbeat_max_ms = 60000;
    CHECK (decision_hash (plain) == 0x030cae57f57ef63aull);
    CHECK (decision_hash (fb) == 0xb3a62c45473142b0ull);
    CHECK (decision_hash (adaptive) == 0x43be578d03da4578ull);
  }

  std::printf ("test_evi_state: %s\n", g_fail ? "FAILED" : "PASSED");
  return g_fail ? 1 : 0;
}
