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
 * @file evi_state.h
 * @brief Per-source decision state machine of Adaptive EVI.
 *
 * Independent of GStreamer, DeepStream and CUDA. Time is in milliseconds on
 * the stream clock (buffer PTS).
 *
 * With feedback enabled, an element downstream of the detector reports, for
 * every frame that was sent for inference, whether it was really inferred and
 * how many objects were found. A source then stays ACTIVE while objects are
 * reported, and only goes IDLE once the frames inferred after its last
 * activity were all reported back without objects.
 *
 * With static_interval set, a source whose objects have been still for a
 * while is inferred on one frame out of static_interval + 1 instead of on
 * every frame. Anything unexpected returns it to every frame.
 */

#ifndef __EVI_STATE_H__
#define __EVI_STATE_H__

#include <cstdint>

#include "evi_core.h"

namespace evi {

enum class State : uint32_t
{
  WARMUP = 0,   /**< Background model is forming; every frame is inferred. */
  ACTIVE = 1,   /**< Change or objects seen recently; every frame is
                     inferred, except STATIC_OBJECT ones. */
  IDLE = 2      /**< No change; only heartbeat frames are inferred. */
};

enum class Reason : uint32_t
{
  WARMUP = 0,         /**< Background model is forming. */
  MOTION = 1,         /**< Confirmed change inside the zones. */
  HOLD = 2,           /**< Tail after the last change. */
  HEARTBEAT = 3,      /**< Periodic safety inference while idle. */
  GLOBAL_CHANGE = 4,  /**< Scene-wide change; the model is rebuilt. */
  FAILSAFE = 5,       /**< Frame could not be analysed. */
  NO_CHANGE = 6,      /**< Idle; the frame does not need inference. */
  DISABLED = 7,       /**< The gate is disabled for the source. */
  OBJECT = 8,         /**< Objects are detected in the source. */
  STATIC_OBJECT = 9   /**< Objects that do not move; the frame is one of
                           those skipped between two inferred ones. */
};

struct StateConfig
{
  uint64_t warmup_ms = 2000;
  uint64_t hold_ms = 2000;
  /** 0 disables the heartbeat. */
  uint64_t heartbeat_ms = 10000;
  /** Not 0: the first heartbeat after a source goes idle comes after this
   * long, and the interval doubles on each heartbeat up to heartbeat_ms. */
  uint64_t heartbeat_min_ms = 0;
  /** Above heartbeat_ms, and with feedback: the interval keeps doubling up
   * to this, as long as each heartbeat came back without objects. */
  uint64_t heartbeat_max_ms = 0;
  uint64_t background_tau_ms = 10000;
  /** Confirmed cells required to report a change. */
  uint32_t min_cells = 3;
  /** A jump to more than this fraction of the zone cells over threshold,
   * from less than half of it, counts as a global change. */
  double global_change_ratio = 0.5;
  /** Inference results are reported back with report(). */
  bool feedback = false;
  /** Time a source stays active after the last frame with objects. */
  uint64_t object_hold_ms = 3000;
  /** Frames sent for inference and not reported back for this long put the
   * source in fail-safe: every frame is inferred. */
  uint64_t feedback_timeout_ms = 5000;
  /** Frames skipped between two inferred ones while the objects of the
   * source do not move. 0 infers every frame. Needs feedback. */
  uint32_t static_interval = 0;
  /** Time without a confirmed change before frames are skipped; hold_ms if
   * that is longer. */
  uint64_t static_delay_ms = 3000;
};

struct Prepare
{
  /** Background learning rate for the frame, Q16. */
  uint32_t alpha_q16;
  /** The frame must rebuild the background model (kFrameReset). */
  bool reset;
  /** Changed cells learn at the full rate (kFrameLearnAll). */
  bool learn_all;
  /** Time since the previous frame of the source, in milliseconds. */
  uint32_t dt_ms;
  /** Time after which a cell that stays changed is absorbed. */
  uint32_t absorb_ms;
};

struct Decision
{
  bool infer;
  Reason reason;
  State state;
  /** The source left IDLE on this frame. */
  bool wake;
};

class SourceState
{
public:
  /** Call before the detector runs on a frame with timestamp @a t_ms. */
  Prepare prepare (const StateConfig & cfg, uint64_t t_ms);

  /**
   * Call after the detector ran. @a result is null when the frame could not
   * be analysed; the decision is then to infer.
   */
  Decision update (const StateConfig & cfg, const FrameResult * result);

  /**
   * Reports the inference result of a frame this source marked for inference.
   * @a epoch and @a t_ms are the values the frame was decided with. @a inferred
   * is false when the detector did not run on the frame. @a blind_objects is
   * how many of the @a objects the change detector cannot follow, because
   * most of their box is not analysed; any of them keeps static_interval
   * from taking effect.
   */
  void report (uint32_t epoch, uint64_t t_ms, bool inferred, uint32_t objects,
      uint32_t blind_objects);

  /**
   * Discards the reports static_interval relies on, up to the frame being
   * decided. Call when what counts as an object, or as a blind one, changes.
   */
  void restart_static ();

  /** Forgets everything; the next frame starts a warm-up. */
  void reset ();

  /** Identifies the life of the source between resets. */
  uint32_t epoch () const { return m_epoch; }
  /** Timestamp of the frame being decided. */
  uint64_t now () const { return m_now; }

  State state () const { return m_state; }
  /** An object was reported within object_hold_ms of the frame being decided:
   * what keeps, or makes, the source active with reason OBJECT. */
  bool object_held (const StateConfig & cfg) const;
  /** The result of a frame sent for inference was not reported back yet. */
  bool results_pending () const { return m_unacked; }
  /** Heartbeat interval in effect for the source, in milliseconds. */
  uint64_t heartbeat_ms (const StateConfig & cfg) const;
  uint64_t frames_since_infer () const { return m_frames_since_infer; }
  /** Frames seen since the last reset, including the current one. */
  uint64_t sequence () const { return m_sequence; }

private:
  bool sleep_allowed (const StateConfig & cfg) const;
  bool skip_static (const StateConfig & cfg, const FrameResult & r) const;

  bool m_started = false;
  bool m_pending_reset = true;
  State m_state = State::WARMUP;
  uint64_t m_now = 0;
  uint64_t m_last_t = 0;
  /* Time between the last two frames. */
  uint64_t m_dt = 0;
  /* Longest interval of the current block of frames and of the one before,
   * and the frames in the current block. */
  uint64_t m_dt_max = 0;
  uint64_t m_dt_max_prev = 0;
  uint32_t m_dt_frames = 0;
  uint64_t m_warm_start = 0;
  uint64_t m_last_change = 0;
  uint64_t m_last_infer = 0;
  uint64_t m_frames_since_infer = 0;
  uint64_t m_sequence = 0;
  bool m_prev_calm = true;
  /* Heartbeat interval of the current idle period. */
  uint64_t m_hb_ms = 0;
  /* A heartbeat was sent and the interval did not grow for it yet. */
  bool m_hb_grow = false;
  /* An object was reported since the interval was last looked at. */
  bool m_hb_object = false;

  uint32_t m_epoch = 0;
  bool m_ack_seen = false;
  uint64_t m_last_ack = 0;
  bool m_object_seen = false;
  uint64_t m_last_object = 0;
  /* Oldest frame sent for inference that was not reported back yet. */
  bool m_unacked = false;
  uint64_t m_unacked_since = 0;

  /* Consecutive reports with the same number of objects, all of them where
   * change is looked for, and that number. */
  uint32_t m_static_acks = 0;
  uint32_t m_static_count = 0;
  /* Reports of frames up to this one do not count. */
  uint64_t m_static_from = 0;
};

const char *state_name (State s);
const char *reason_name (Reason r);

} // namespace evi

#endif /* __EVI_STATE_H__ */
