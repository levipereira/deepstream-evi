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
 * @file evi_state.cpp
 * @brief Per-source decision state machine of Adaptive EVI.
 */

#include "evi_state.h"

#include <algorithm>

namespace evi {

/* A cell that stays changed is absorbed into the background after this many
 * background time constants. */
static const uint64_t kAbsorbFactor = 4;

/* A timestamp jump larger than this restarts the warm-up. */
static const uint64_t kMaxGapMs = 5000;

/* Reports that must agree before frames of a still object are skipped. More
 * than the probation age of the sample tracker configurations (5 at most): a
 * target still in probation ends on its first frame without a detection. */
static const uint32_t kStaticMinAcks = 8;

/* Longest time without inference while objects are present. */
static const uint64_t kStaticMaxGapMs = 1000;

/* The longest frame interval is taken over this many frames, up to twice. */
static const uint32_t kIntervalFrames = 32;

void
SourceState::reset ()
{
  const uint32_t epoch = m_epoch + 1;

  *this = SourceState ();
  m_epoch = epoch;
}

void
SourceState::restart_static ()
{
  m_static_acks = 0;
  m_static_from = m_now;
}

void
SourceState::report (uint32_t epoch, uint64_t t_ms, bool inferred,
    uint32_t objects, uint32_t blind_objects)
{
  if (epoch != m_epoch || !inferred)
    return;

  if (!m_ack_seen || t_ms > m_last_ack)
    m_last_ack = t_ms;
  m_ack_seen = true;
  if (objects > 0) {
    if (!m_object_seen || t_ms > m_last_object)
      m_last_object = t_ms;
    m_object_seen = true;
    m_hb_object = true;
  }
  if (t_ms > m_last_change && t_ms > m_static_from) {
    if (objects == 0 || blind_objects > 0)
      m_static_acks = 0;
    else if (m_static_acks > 0 && objects != m_static_count)
      m_static_acks = 1;
    else
      m_static_acks++;
    m_static_count = objects;
  }
  /* Frames are reported in order: everything up to t_ms is acknowledged. */
  if (m_unacked) {
    if (t_ms >= m_last_infer)
      m_unacked = false;
    else if (t_ms >= m_unacked_since)
      m_unacked_since = t_ms;
  }
}

Prepare
SourceState::prepare (const StateConfig & cfg, uint64_t t_ms)
{
  if (m_started && (t_ms < m_last_t || t_ms - m_last_t > kMaxGapMs))
    reset ();

  uint64_t dt = m_started ? t_ms - m_last_t : 0;
  m_now = t_ms;
  m_last_t = t_ms;
  m_dt = dt;
  if (++m_dt_frames > kIntervalFrames) {
    m_dt_max_prev = m_dt_max;
    m_dt_max = 0;
    m_dt_frames = 1;
  }
  m_dt_max = std::max (m_dt_max, dt);

  Prepare p;
  p.reset = m_pending_reset;
  if (!m_started || m_pending_reset) {
    m_started = true;
    m_pending_reset = false;
    m_state = State::WARMUP;
    m_warm_start = t_ms;
    m_last_infer = t_ms;
  }

  uint64_t tau = cfg.background_tau_ms;
  if (m_state == State::WARMUP)
    tau = std::min (tau, cfg.warmup_ms / 4);
  tau = std::max<uint64_t> (tau, 1);
  p.alpha_q16 = (uint32_t) std::min<uint64_t> (dt * 65536 / tau, 65536);
  p.learn_all = m_state == State::WARMUP;
  p.dt_ms = (uint32_t) dt;
  p.absorb_ms = (uint32_t) std::min<uint64_t> (
      kAbsorbFactor * cfg.background_tau_ms, 0xFFFFFFFFu);
  return p;
}

/* Longest heartbeat interval the settings allow. Lengthening needs the
 * inference results: without them an empty heartbeat cannot be told from
 * one that never came back. */
static uint64_t
heartbeat_ceiling (const StateConfig & cfg)
{
  return (cfg.feedback && cfg.heartbeat_max_ms > cfg.heartbeat_ms) ?
      cfg.heartbeat_max_ms : cfg.heartbeat_ms;
}

/* Heartbeat interval an idle period starts with. */
static uint64_t
heartbeat_floor (const StateConfig & cfg)
{
  return cfg.heartbeat_min_ms > 0 ?
      std::min (cfg.heartbeat_min_ms, cfg.heartbeat_ms) : cfg.heartbeat_ms;
}

uint64_t
SourceState::heartbeat_ms (const StateConfig & cfg) const
{
  const uint64_t ceiling = heartbeat_ceiling (cfg);

  /* Not adaptive, or disabled: the configured interval. */
  if (cfg.heartbeat_ms == 0 ||
      (cfg.heartbeat_min_ms == 0 && ceiling == cfg.heartbeat_ms))
    return cfg.heartbeat_ms;
  return std::max<uint64_t> (std::min (m_hb_ms, ceiling), 1);
}

bool
SourceState::object_held (const StateConfig & cfg) const
{
  return cfg.feedback && m_object_seen &&
      m_now - m_last_object < cfg.object_hold_ms;
}

bool
SourceState::sleep_allowed (const StateConfig & cfg) const
{
  uint64_t required = m_last_change + cfg.hold_ms;

  if (m_object_seen)
    required = std::max (required, m_last_object + cfg.object_hold_ms);
  return m_ack_seen && m_last_ack >= required;
}

/* TRUE if the frame can be skipped although objects are detected: nothing has
 * moved for a while, the detector keeps reporting the same objects, change
 * detection sees all of them, and the last inferred frame came back. */
bool
SourceState::skip_static (const StateConfig & cfg, const FrameResult & r) const
{
  if (cfg.static_interval == 0 || !cfg.feedback || m_state != State::ACTIVE ||
      m_pending_reset)
    return false;
  if (m_now - m_last_change < std::max (cfg.static_delay_ms, cfg.hold_ms) ||
      m_static_acks < kStaticMinAcks)
    return false;

  /* Any cell over threshold, confirmed or not, may be an object starting to
   * move or a new one. */
  if (r.raw_cells > 0)
    return false;

  /* Frames are inferred often enough for the detections of a still object
   * never to run out of object_hold_ms. If this frame is skipped the next
   * chance is the next frame: it must not come later than max_gap, going by
   * the longest of the recent frame intervals. */
  const uint64_t max_gap = std::min (cfg.object_hold_ms / 3, kStaticMaxGapMs);
  const uint64_t gap = std::min ((cfg.static_interval + 1) * m_dt, max_gap);
  if (m_unacked && m_now - m_unacked_since > 2 * gap)
    return false;
  return m_frames_since_infer < cfg.static_interval &&
      m_now - m_last_infer + std::max (m_dt_max, m_dt_max_prev) <= max_gap;
}

Decision
SourceState::update (const StateConfig & cfg, const FrameResult * r)
{
  Decision d;
  d.wake = false;
  m_sequence++;

  /* A global change is a jump of the cells over threshold, not a busy scene. */
  const bool busy = r && r->zone_cells > 0 &&
      (double) r->raw_cells > cfg.global_change_ratio * r->zone_cells;
  const bool calm = r && r->zone_cells > 0 &&
      (double) r->raw_cells <= cfg.global_change_ratio * r->zone_cells / 2;
  const bool global = busy && m_prev_calm;
  if (r)
    m_prev_calm = calm;

  if (!r) {
    d.infer = true;
    d.reason = Reason::FAILSAFE;
  } else if (m_state == State::WARMUP) {
    d.infer = true;
    d.reason = Reason::WARMUP;
    if (m_now - m_warm_start >= cfg.warmup_ms) {
      m_state = State::ACTIVE;
      m_last_change = m_now;
    }
  } else if (global) {
    d.infer = true;
    d.reason = Reason::GLOBAL_CHANGE;
    d.wake = m_state == State::IDLE;
    m_pending_reset = true;
  } else if (r->changed_cells >= cfg.min_cells) {
    d.infer = true;
    d.reason = Reason::MOTION;
    d.wake = m_state == State::IDLE;
    m_state = State::ACTIVE;
    m_last_change = m_now;
  } else if (cfg.feedback && m_unacked &&
      m_now - m_unacked_since > cfg.feedback_timeout_ms) {
    /* Frames are not coming back inferred: never sleep on missing data. */
    d.infer = true;
    d.reason = Reason::FAILSAFE;
    d.wake = m_state == State::IDLE;
    m_state = State::ACTIVE;
  } else if (object_held (cfg)) {
    const bool skip = skip_static (cfg, *r);
    d.infer = !skip;
    d.reason = skip ? Reason::STATIC_OBJECT : Reason::OBJECT;
    d.wake = m_state == State::IDLE;
    m_state = State::ACTIVE;
  } else if (m_state == State::ACTIVE && m_now - m_last_change < cfg.hold_ms) {
    d.infer = true;
    d.reason = Reason::HOLD;
  } else if (m_state == State::ACTIVE && cfg.feedback && !sleep_allowed (cfg)) {
    /* Wait until the frames inferred after the last activity came back
     * without objects. */
    d.infer = true;
    d.reason = Reason::HOLD;
  } else {
    if (m_state != State::IDLE) {
      /* A new idle period starts with the shortest interval. */
      m_state = State::IDLE;
      m_hb_ms = heartbeat_floor (cfg);
      m_hb_grow = false;
      m_hb_object = false;
    }
    /* The interval grows after a heartbeat, but with feedback only once
     * that heartbeat came back, and without objects: an interval never grows
     * on results not seen. A heartbeat that found an object usually wakes the
     * source; it does not when object_hold_ms is shorter than the time the
     * result took to come back. The interval is then the shortest again. */
    if (m_hb_object) {
      m_hb_ms = heartbeat_floor (cfg);
      m_hb_grow = false;
      m_hb_object = false;
    } else if (m_hb_grow && (!cfg.feedback || !m_unacked)) {
      m_hb_ms = std::min (heartbeat_ms (cfg) * 2, heartbeat_ceiling (cfg));
      m_hb_grow = false;
    }
    if (cfg.heartbeat_ms > 0 && m_now - m_last_infer >= heartbeat_ms (cfg)) {
      d.infer = true;
      d.reason = Reason::HEARTBEAT;
      m_hb_grow = true;
    } else {
      d.infer = false;
      d.reason = Reason::NO_CHANGE;
    }
  }

  if (d.reason == Reason::WARMUP || d.reason == Reason::MOTION ||
      d.reason == Reason::GLOBAL_CHANGE || d.reason == Reason::FAILSAFE)
    m_static_acks = 0;
  if (d.infer && !m_unacked) {
    m_unacked = true;
    m_unacked_since = m_now;
  }
  if (d.infer) {
    m_last_infer = m_now;
    m_frames_since_infer = 0;
  } else {
    m_frames_since_infer++;
  }
  d.state = m_pending_reset ? State::WARMUP : m_state;
  return d;
}

const char *
state_name (State s)
{
  switch (s) {
    case State::WARMUP: return "warmup";
    case State::ACTIVE: return "active";
    case State::IDLE: return "idle";
  }
  return "unknown";
}

const char *
reason_name (Reason r)
{
  switch (r) {
    case Reason::WARMUP: return "warmup";
    case Reason::MOTION: return "motion";
    case Reason::HOLD: return "hold";
    case Reason::HEARTBEAT: return "heartbeat";
    case Reason::GLOBAL_CHANGE: return "global-change";
    case Reason::FAILSAFE: return "failsafe";
    case Reason::NO_CHANGE: return "no-change";
    case Reason::DISABLED: return "disabled";
    case Reason::OBJECT: return "object";
    case Reason::STATIC_OBJECT: return "static-object";
  }
  return "unknown";
}

} // namespace evi
