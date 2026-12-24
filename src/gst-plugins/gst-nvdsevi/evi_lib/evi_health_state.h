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
 * @file evi_health_state.h
 * @brief Decides, for each source, which health problems its camera has.
 *
 * Independent of GStreamer, DeepStream and CUDA. HealthState turns the
 * statistics of HealthCore into problems that start and end; SignalWatch
 * tells for how long a source has not delivered a frame.
 *
 * Time is in milliseconds on the stream clock (buffer PTS). The exception is
 * a source without frames, which has no timestamps of its own: see
 * SignalWatch.
 *
 * A problem starts when its condition has held for its confirmation time and
 * ends when the condition has been absent for clear_ms. Whatever cannot be
 * judged is not a problem.
 */

#ifndef __EVI_HEALTH_STATE_H__
#define __EVI_HEALTH_STATE_H__

#include <cstdint>
#include <unordered_map>
#include <vector>

#include "evi_health_core.h"

namespace evi {

/** Problems, as bit numbers of the masks below. Values are public (they are
 * the bits of NvDsEviHealthProblem): 4 and 5 are kept for a camera that was
 * moved and for a picture out of focus. */
enum class Problem : uint32_t
{
  BLACK = 0,      /**< The whole picture is black. */
  WHITE = 1,      /**< The whole picture is white: overexposed. */
  COVERED = 2,    /**< The picture suddenly lost its detail. */
  FROZEN = 3,     /**< The same picture is repeated. */
  NO_SIGNAL = 6   /**< The source stopped delivering frames. */
};

constexpr uint32_t kNumProblems = 7;

constexpr uint32_t
problem_bit (Problem p)
{
  return 1u << (uint32_t) p;
}

/** Name of a problem, as used in messages: "black", "no-signal"... */
const char *problem_name (Problem p);

struct HealthConfig
{
  /** Time between two analysed frames of a source with nothing wrong. 0
   * analyses every frame. */
  uint64_t interval_ms = 500;
  /** A cell is black below this level, white from this level on. */
  uint32_t black_level = 24;
  uint32_t white_level = 230;
  /** Sharpness, as a fraction of what is usual for the camera, below which
   * the picture has lost its detail. */
  double covered_ratio = 0.25;
  /** Cells that may differ between two frames that count as the same. */
  uint32_t frozen_max_cells = 0;

  /** Time each condition must hold to be reported. 0 turns the detector
   * off. */
  uint64_t black_ms = 5000;
  uint64_t white_ms = 5000;
  uint64_t covered_ms = 3000;
  uint64_t frozen_ms = 10000;
  /** Time without a frame after which a source has no signal. 0: off. */
  uint64_t signal_timeout_ms = 10000;

  /** Time without the condition after which a problem ends. */
  uint64_t clear_ms = 5000;
  /** Time a new source is observed before its detail is judged. */
  uint64_t learn_ms = 60000;
  /** Time constant with which the usual sharpness follows the scene. */
  uint64_t baseline_tau_ms = 3600000;
};

/** A problem that started or ended. */
struct HealthEvent
{
  Problem problem;
  bool active;
  /** What was measured and the setting it is compared with: mean brightness,
   * sharpness ratio, or milliseconds with the same picture or no frame. */
  double value;
  double threshold;
  /** Stream time of the source. */
  uint64_t t_ms;
  /** At the end: time since the start was reported. */
  uint64_t duration_ms;
};

/** What to do with a frame. */
struct HealthPlan
{
  bool analyse;
  /** kHealth* frame flags and learning rate, for HealthInput. */
  uint32_t flags;
  uint32_t alpha_q16;
};

/** What is known of the picture of a source, from its last analysed frame. */
struct HealthMeasures
{
  uint32_t brightness = 0;
  /** Standard deviation of the cell means, in grey levels. */
  uint32_t contrast = 0;
  /** Sharpness over what is usual; 0 while it cannot be judged. */
  double sharpness_ratio = 0;
  /** The usual sharpness is known and the scene has enough detail. */
  bool baseline_ready = false;
  /** Time the picture has been the same. */
  uint64_t frozen_ms = 0;
};

class HealthState
{
public:
  /** Call for every frame of the source, before the analysis. */
  HealthPlan prepare (const HealthConfig & cfg, uint64_t t_ms);

  /** Call after the frame was analysed. Problems that start or end are
   * added to @a events. */
  void update (const HealthConfig & cfg, const HealthResult & r,
      std::vector<HealthEvent> & events);

  /** Call when the analysis of a frame failed: the statistics kept by the
   * core are not to be trusted. Problems stay as they are. */
  void analysis_failed ();

  /**
   * Call regularly, also while the source delivers nothing.
   * @a absent_ms is the time without a frame and @a clock_ms the time of the
   * watch, both from SignalWatch.
   */
  void signal (const HealthConfig & cfg, uint64_t absent_ms,
      uint64_t clock_ms, std::vector<HealthEvent> & events);

  /** Learns the usual sharpness of the camera again. Until it is known
   * COVERED is not judged; if it was reported, it ends after clear_ms. */
  void reset_baseline ();

  /**
   * Starts the source over: what was learned from the picture is forgotten
   * and problems that were reported end. With @a keep_signal, NO_SIGNAL is
   * left as it is.
   */
  void reset (bool keep_signal, std::vector<HealthEvent> & events);

  /** Bits (problem_bit()) of the problems reported and not ended. */
  uint32_t problems () const { return m_problems; }
  /** Bits of the conditions present in the last analysed frame. */
  uint32_t suspects () const { return m_suspects; }
  const HealthMeasures & measures () const { return m_measures; }
  /** Timestamp of the last frame. */
  uint64_t now () const { return m_now; }

  /** Times each problem was reported, and time it lasted so far. */
  uint64_t count (Problem p) const { return track (p).count; }
  uint64_t active_ms (Problem p) const { return track (p).total_ms; }

private:
  struct Track
  {
    bool active = false;
    /* The condition is not what was reported, since this time. */
    bool pending = false;
    uint64_t since = 0;
    uint64_t started = 0;
    uint64_t last = 0;
    uint64_t count = 0;
    uint64_t total_ms = 0;
  };

  const Track & track (Problem p) const { return m_tracks[(uint32_t) p]; }
  void step (Problem p, bool enabled, bool condition, uint64_t confirm_ms,
      uint64_t clear_ms, uint64_t clock, uint64_t since, uint64_t t_ms,
      double value, double threshold, std::vector<HealthEvent> & events);
  void set (Problem p, bool active, uint64_t clock, uint64_t t_ms,
      double value, double threshold, std::vector<HealthEvent> & events);
  void forget_reference ();
  bool judge_covered (const HealthConfig & cfg, bool blank);

  Track m_tracks[kNumProblems];
  uint32_t m_problems = 0;
  uint32_t m_suspects = 0;
  HealthMeasures m_measures;

  bool m_started = false;
  uint64_t m_now = 0;
  /* Time of the source: adds up the steps between frames, so that a
   * timestamp that goes back or jumps does not disturb the timers. */
  uint64_t m_clock = 0;

  /* The core must start the slot again on the next analysed frame. */
  bool m_pending_reset = true;
  bool m_analysed = false;
  uint64_t m_last_analysis = 0;
  /* Too long since the previous analysed frame to say what happened in
   * between. */
  bool m_gap = false;
  uint64_t m_last_diff = 0;

  /* The last analysed picture was all black or all white. */
  bool m_blank = false;

  /* Learning of the usual sharpness. */
  uint32_t m_alpha = 0;
  uint64_t m_learned_ms = 0;
  uint32_t m_learned_frames = 0;
  uint64_t m_last_learn = 0;
  /* Last time the picture had its usual detail. */
  bool m_sharp_seen = false;
  uint64_t m_last_sharp = 0;
  bool m_covered = false;
};

/**
 * Tells how long each source has been without frames.
 *
 * A source without frames has no timestamps, so its absence is measured with
 * the other sources: the clock of the watch advances with whichever source
 * delivers, and stops with them. Only when no source delivers anything does
 * the caller add wall clock time, with idle().
 *
 * The timestamps of each source may start anywhere and jump; each source is
 * aligned with the clock on its first frame and again after a jump.
 */
class SignalWatch
{
public:
  /** A frame of @a source with timestamp @a t_ms arrived. */
  void frame (uint32_t source, uint64_t t_ms);

  /** The source ended or was removed: it is not expected any more. */
  void forget (uint32_t source) { m_sources.erase (source); }
  void clear ();

  /** Time without a frame of @a source; 0 if it was never seen. */
  uint64_t absent_ms (uint32_t source) const;

  /** Adds wall clock time in which no source delivered anything. */
  void idle (uint64_t wall_ms);

  uint64_t clock_ms () const { return m_clock; }

private:
  struct Entry
  {
    uint64_t last_t = 0;
    /* Clock at its last frame, and where its own timestamps are on the
     * clock, which can be behind. */
    uint64_t seen = 0;
    uint64_t position = 0;
    /* m_anchor when the position was last aligned. */
    uint32_t anchor = 0;
    /* Clock and position when the clock last moved, to notice that this
     * source advances and the clock does not. */
    uint64_t still_clock = 0;
    uint64_t still_position = 0;
  };

  std::unordered_map<uint32_t, Entry> m_sources;
  uint64_t m_clock = 0;
  uint32_t m_anchor = 1;
};

} // namespace evi

#endif /* __EVI_HEALTH_STATE_H__ */
