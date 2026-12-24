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
 * @file evi_health_state.cpp
 * @brief Health problems of a source: start, end and precedence.
 */

#include "evi_health_state.h"

#include <algorithm>
#include <cmath>

namespace evi {

namespace {

/* A longer step between two frames is not stream time. */
constexpr uint64_t kMaxFrameGapMs = 60000;
/* After a longer time without an analysed frame the timers start again. */
constexpr uint64_t kMaxAnalysisGapMs = 5000;
/* Per cent of the cells that make a picture black or white. */
constexpr uint64_t kBlankPercent = 98;
/* Per cent of the cells with texture needed to judge the sharpness. */
constexpr uint64_t kTexturedPercent = 5;
/* From this sharpness ratio on, a picture has its usual detail. */
constexpr double kSharpRatio = 0.5;
/* A cover arrives in less than this; fog and nightfall take longer. */
constexpr uint64_t kSuddenMs = 5000;
/* A frozen source is analysed on every frame. Two equal frames in a row do
 * not make it frozen still: a stream can repeat single frames. */
constexpr uint64_t kStillMs = 1000;
/* Slowest learning rate the integer arithmetic of the core follows well; the
 * time of the frames in between is added up. */
constexpr uint64_t kMinAlpha = 8;

/* A larger step in the timestamps of a source is a jump. */
constexpr uint64_t kMaxWatchStepMs = 2000;
/* A source that advances this much while the clock stands still is the one
 * that has to move it. */
constexpr uint64_t kMaxWatchStallMs = 5000;

constexpr uint32_t kPictureProblems = problem_bit (Problem::BLACK) |
    problem_bit (Problem::WHITE) | problem_bit (Problem::COVERED) |
    problem_bit (Problem::FROZEN);

} // namespace

const char *
problem_name (Problem p)
{
  switch (p) {
    case Problem::BLACK:
      return "black";
    case Problem::WHITE:
      return "white";
    case Problem::COVERED:
      return "covered";
    case Problem::FROZEN:
      return "frozen";
    case Problem::NO_SIGNAL:
      return "no-signal";
  }
  return "unknown";
}

HealthPlan
HealthState::prepare (const HealthConfig & cfg, uint64_t t_ms)
{
  HealthPlan plan = { false, 0, 0 };
  uint64_t dt = 0;

  if (m_started && t_ms > m_now)
    dt = std::min (t_ms - m_now, kMaxFrameGapMs);
  m_started = true;
  m_now = t_ms;
  m_clock += dt;

  /* Half a frame earlier rather than a whole one later. */
  plan.analyse = !m_analysed || m_suspects ||
      (m_problems & kPictureProblems) ||
      m_clock - m_last_analysis + dt / 2 >= cfg.interval_ms;
  if (!plan.analyse)
    return plan;

  m_gap = m_analysed && m_clock - m_last_analysis >
      std::max (kMaxAnalysisGapMs, 2 * cfg.interval_ms);

  if (m_pending_reset) {
    plan.flags = kHealthReset;
    plan.alpha_q16 = 65536;
  } else if (m_blank || m_covered) {
    /* The camera does not see its scene: nothing to learn. */
    m_last_learn = m_clock;
  } else {
    const uint64_t tau = std::max (cfg.baseline_tau_ms, (uint64_t) 1);
    uint64_t alpha = std::min ((m_clock - m_last_learn) * 65536 / tau,
        (uint64_t) 65536);

    if (alpha < kMinAlpha)
      alpha = 0;
    /* At first, the mean of all the frames. */
    if (m_learned_ms < cfg.learn_ms)
      alpha = std::max (alpha, (uint64_t) 65536 / (m_learned_frames + 1));
    plan.alpha_q16 = (uint32_t) alpha;
  }
  m_alpha = plan.alpha_q16;
  return plan;
}

void
HealthState::forget_reference ()
{
  m_learned_ms = 0;
  m_learned_frames = 0;
  m_sharp_seen = false;
  m_covered = false;
}

void
HealthState::analysis_failed ()
{
  m_pending_reset = true;
}

void
HealthState::reset_baseline ()
{
  m_pending_reset = true;
}

void
HealthState::reset (bool keep_signal, std::vector<HealthEvent> & events)
{
  for (Problem p : { Problem::BLACK, Problem::WHITE, Problem::COVERED,
        Problem::FROZEN, Problem::NO_SIGNAL }) {
    if (p == Problem::NO_SIGNAL && keep_signal)
      continue;
    Track & k = m_tracks[(uint32_t) p];
    if (k.active)
      set (p, false, k.last, m_now, 0, 0, events);
    k.pending = false;
  }
  m_suspects = 0;
  m_measures = HealthMeasures ();
  m_pending_reset = true;
  m_analysed = false;
  m_blank = false;
  m_covered = false;
}

void
HealthState::set (Problem p, bool active, uint64_t clock, uint64_t t_ms,
    double value, double threshold, std::vector<HealthEvent> & events)
{
  Track & k = m_tracks[(uint32_t) p];

  k.active = active;
  k.pending = false;
  if (active) {
    k.started = clock;
    k.count++;
    m_problems |= problem_bit (p);
  } else {
    m_problems &= ~problem_bit (p);
  }
  events.push_back ({ p, active, value, threshold, t_ms,
        active ? 0 : clock - k.started });
}

/* @a since is when the condition began, if it holds now and was not
 * reported. */
void
HealthState::step (Problem p, bool enabled, bool condition,
    uint64_t confirm_ms, uint64_t clear_ms, uint64_t clock, uint64_t since,
    uint64_t t_ms, double value, double threshold,
    std::vector<HealthEvent> & events)
{
  Track & k = m_tracks[(uint32_t) p];

  if (k.active)
    k.total_ms += clock - k.last;
  k.last = clock;

  if (!enabled) {
    if (k.active)
      set (p, false, clock, t_ms, value, threshold, events);
    k.pending = false;
    return;
  }
  if (condition == k.active) {
    k.pending = false;
    return;
  }
  if (!k.pending) {
    k.pending = true;
    k.since = k.active ? clock : since;
  }
  if (clock - k.since >= (k.active ? clear_ms : confirm_ms))
    set (p, !k.active, clock, t_ms, value, threshold, events);
}

/* The picture lost its detail from one moment to the next. A slow loss is
 * fog or nightfall, which the reference follows. */
bool
HealthState::judge_covered (const HealthConfig & cfg, bool blank)
{
  const double ratio = m_measures.sharpness_ratio;

  if (blank || !m_measures.baseline_ready)
    return false;
  if (ratio >= std::max (kSharpRatio, cfg.covered_ratio)) {
    m_sharp_seen = true;
    m_last_sharp = m_clock;
    return false;
  }
  if (m_covered)
    return true;
  return ratio < cfg.covered_ratio && m_sharp_seen &&
      m_clock - m_last_sharp <= std::max (kSuddenMs, 2 * cfg.interval_ms);
}

void
HealthState::update (const HealthConfig & cfg, const HealthResult & r,
    std::vector<HealthEvent> & events)
{
  const bool restarted = (r.flags & kHealthResultReset) != 0;
  const uint64_t zone = r.zone_cells;

  if (restarted)
    forget_reference ();
  m_pending_reset = false;

  const bool dark = zone > 0 &&
      (uint64_t) r.dark_cells * 100 >= kBlankPercent * zone;
  const bool bright = zone > 0 && cfg.white_level > 0 &&
      (uint64_t) r.bright_cells * 100 >= kBlankPercent * zone;
  const bool blank = dark || bright;

  /* Learning. */
  if (!blank && !m_covered) {
    if (m_analysed && !m_gap && !restarted)
      m_learned_ms += m_clock - m_last_analysis;
    if (m_alpha > 0) {
      m_learned_frames++;
      m_last_learn = m_clock;
    }
  }

  /* What the picture looks like. */
  m_measures.brightness = mean_brightness (r.luma_sum, r.zone_cells);
  m_measures.contrast = 0;
  if (zone > 0) {
    const double mean = (double) r.luma_sum / zone;
    const double var = (double) r.luma_sq_sum / zone - mean * mean;
    m_measures.contrast = (uint32_t) (std::sqrt (std::max (var, 0.0)) / 16 +
        0.5);
  }
  m_measures.baseline_ready = !restarted && zone > 0 &&
      m_learned_ms >= cfg.learn_ms &&
      (uint64_t) r.textured_cells * 100 >= kTexturedPercent * zone;
  m_measures.sharpness_ratio = m_measures.baseline_ready && r.sharp_ref > 0 ?
      (double) r.sharp_sum * 256 / (double) r.sharp_ref : 0;

  const bool same = !restarted && zone > 0 &&
      r.diff_cells <= cfg.frozen_max_cells;
  if (!same || m_gap)
    m_last_diff = m_clock;
  m_measures.frozen_ms = m_clock - m_last_diff;

  /* What happened in a gap is not known: the timers start again. */
  if (m_gap) {
    for (Track & k : m_tracks) {
      if (&k != &m_tracks[(uint32_t) Problem::NO_SIGNAL])
        k.pending = false;
    }
  }

  const bool black_on = cfg.black_ms > 0 && cfg.black_level > 0;
  const bool white_on = cfg.white_ms > 0 && cfg.white_level > 0;
  const bool covered_on = cfg.covered_ms > 0 && cfg.covered_ratio > 0;
  const bool frozen_on = cfg.frozen_ms > 0;

  m_blank = blank;
  m_covered = judge_covered (cfg, blank) && covered_on;

  m_suspects = 0;
  if (black_on && dark)
    m_suspects |= problem_bit (Problem::BLACK);
  if (white_on && bright)
    m_suspects |= problem_bit (Problem::WHITE);
  if (m_covered)
    m_suspects |= problem_bit (Problem::COVERED);
  if (frozen_on && same)
    m_suspects |= problem_bit (Problem::FROZEN);

  step (Problem::BLACK, black_on, dark, cfg.black_ms, cfg.clear_ms, m_clock,
      m_clock, m_now, m_measures.brightness, cfg.black_level, events);
  step (Problem::WHITE, white_on, bright, cfg.white_ms, cfg.clear_ms, m_clock,
      m_clock, m_now, m_measures.brightness, cfg.white_level, events);
  step (Problem::COVERED, covered_on, m_covered, cfg.covered_ms, cfg.clear_ms,
      m_clock, m_clock, m_now, m_measures.sharpness_ratio, cfg.covered_ratio,
      events);
  step (Problem::FROZEN, frozen_on,
      m_tracks[(uint32_t) Problem::FROZEN].active ?
      m_measures.frozen_ms >= kStillMs : same, cfg.frozen_ms, cfg.clear_ms,
      m_clock, m_last_diff, m_now, (double) m_measures.frozen_ms,
      (double) cfg.frozen_ms, events);

  m_analysed = true;
  m_last_analysis = m_clock;
}

void
HealthState::signal (const HealthConfig & cfg, uint64_t absent_ms,
    uint64_t clock_ms, std::vector<HealthEvent> & events)
{
  Track & k = m_tracks[(uint32_t) Problem::NO_SIGNAL];
  const uint64_t limit = cfg.signal_timeout_ms;

  /* It is back once its frames, none of them later than the limit, span the
   * time to clear. A single frame, as a camera that fails to reconnect may
   * send, says nothing about what follows. */
  if (k.active && absent_ms < limit) {
    const uint64_t seen = clock_ms - absent_ms;

    if (!k.pending) {
      k.pending = true;
      k.since = seen;
    }
    if (seen - k.since < cfg.clear_ms) {
      k.total_ms += clock_ms - k.last;
      k.last = clock_ms;
      return;
    }
  }
  /* The time without frames is the confirmation time. */
  step (Problem::NO_SIGNAL, limit > 0, absent_ms >= limit, 0, cfg.clear_ms,
      clock_ms, clock_ms, m_now + absent_ms, (double) absent_ms,
      (double) limit, events);
}

void
SignalWatch::clear ()
{
  m_sources.clear ();
}

void
SignalWatch::frame (uint32_t source, uint64_t t_ms)
{
  auto it = m_sources.find (source);
  const bool fresh = it == m_sources.end ();
  Entry & e = fresh ? m_sources[source] : it->second;

  if (fresh || e.anchor != m_anchor || t_ms < e.last_t)
    e.position = m_clock;
  else if (t_ms - e.last_t > kMaxWatchStepMs)
    /* A jump, or a source that is back: at most one step counts. */
    e.position = std::max (m_clock, e.position + kMaxWatchStepMs);
  else
    e.position += t_ms - e.last_t;
  e.anchor = m_anchor;
  e.last_t = t_ms;

  if (fresh || e.still_clock != m_clock || e.position < e.still_position) {
    e.still_clock = m_clock;
    e.still_position = e.position;
  } else if (e.position < m_clock &&
      e.position - e.still_position >= kMaxWatchStallMs) {
    e.position = m_clock;
    e.still_position = m_clock;
  }

  m_clock = std::max (m_clock, e.position);
  e.seen = m_clock;
}

uint64_t
SignalWatch::absent_ms (uint32_t source) const
{
  auto it = m_sources.find (source);

  return it == m_sources.end () ? 0 : m_clock - it->second.seen;
}

void
SignalWatch::idle (uint64_t wall_ms)
{
  m_clock += wall_ms;
  /* Timestamps say nothing about this time: align every source again. */
  m_anchor++;
}

} // namespace evi
