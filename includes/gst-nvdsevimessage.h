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
 * @file gst-nvdsevimessage.h
 * @brief Element messages posted on the bus by the Adaptive EVI elements.
 *
 * "nvdsevi-activity" is posted by nvdsevigate, with activity-events set, when
 * a source starts or stops being active (a source is active while it is not
 * idle). Fields of the message structure:
 *
 *   unique-id, source-id, pad-index (uint)  the element and the source
 *   active (boolean)        TRUE at the start of the activity, FALSE at its end
 *   reason (string)         why the source is active, at the start: "motion",
 *                           "object", "global-change", "failsafe", "warmup".
 *                           Why it stopped, at the end: "idle"; "source-reset"
 *                           (it reconnected), "source-removed" or
 *                           "end-of-stream"; "disabled" (enable=0)
 *   frame-num (int)         frame number of the source; its last frame when it
 *                           was reset, removed or ended
 *   timestamp-ms (uint64)   stream time of the frame used by the gate
 *   ntp-timestamp (uint64)  NTP time of the frame, when the stream muxer has it
 *   At the end only:
 *   duration-ms (uint64)      stream time the source was active
 *   frames-inferred (uint64)  frames marked for inference in that time
 *   with-objects (boolean)    an object was detected in that time (needs
 *                             nvdseviungate; FALSE without it). When the
 *                             source was reset, removed or ended, the results
 *                             of its last frames may be missing
 *
 * "nvdsevi-health" is posted by nvdsevihealth, with health-events set, when a
 * problem of a camera starts or ends. Fields of the message structure:
 *
 *   unique-id, source-id, pad-index (uint)  the element and the source
 *   problem (string)        "black", "white", "covered", "frozen" or
 *                           "no-signal"; later versions may add others
 *   active (boolean)        TRUE when the problem starts, FALSE when it ends
 *   value (double)          what was measured: mean brightness (black, white),
 *                           sharpness over the usual one (covered),
 *                           milliseconds with the same picture (frozen) or
 *                           without a frame (no-signal)
 *   threshold (double)      the setting the value is compared with
 *   timestamp-ms (uint64)   stream time of the source
 *   ntp-timestamp (uint64)  NTP time of the frame, when the stream muxer has
 *                           it; 0 for no-signal
 *   duration-ms (uint64)    at the end only: time since the start message
 *
 * A problem also ends when its detector is turned off or the source ends, is
 * removed or starts again; in the last three cases value and threshold are 0.
 */

#ifndef __GST_NVDSEVIMESSAGE_H__
#define __GST_NVDSEVIMESSAGE_H__

#include <gst/gst.h>

#ifdef __cplusplus
extern "C"
{
#endif

#define GST_NVDSEVI_MESSAGE_ACTIVITY "nvdsevi-activity"
#define GST_NVDSEVI_MESSAGE_HEALTH "nvdsevi-health"

/**
 * Determines whether a message is an Adaptive EVI activity message.
 *
 * @param[in] message   A pointer to the message to be checked.
 *
 * @return  A boolean; true if the message is an activity message.
 */
static inline gboolean
gst_nvdsevi_message_is_activity (GstMessage * message)
{
  const GstStructure *s;

  if (message == NULL || GST_MESSAGE_TYPE (message) != GST_MESSAGE_ELEMENT)
    return FALSE;
  s = gst_message_get_structure (message);
  return s != NULL && gst_structure_has_name (s, GST_NVDSEVI_MESSAGE_ACTIVITY);
}

/**
 * Parses the source and the direction of an activity message. The other
 * fields are read from the message structure.
 *
 * @param[in] message     A pointer to the activity message.
 * @param[out] source_id  A pointer to the source ID of the stream.
 * @param[out] active     A pointer to a boolean; true at the start of the
 *                        activity, false at its end.
 *
 * @return  A boolean; true if the message was parsed successfully.
 */
static inline gboolean
gst_nvdsevi_message_parse_activity (GstMessage * message, guint * source_id,
    gboolean * active)
{
  const GstStructure *s;

  if (!gst_nvdsevi_message_is_activity (message))
    return FALSE;
  s = gst_message_get_structure (message);
  return gst_structure_get_uint (s, "source-id", source_id) &&
      gst_structure_get_boolean (s, "active", active);
}

/**
 * Determines whether a message is an Adaptive EVI health message.
 *
 * @param[in] message   A pointer to the message to be checked.
 *
 * @return  A boolean; true if the message is a health message.
 */
static inline gboolean
gst_nvdsevi_message_is_health (GstMessage * message)
{
  const GstStructure *s;

  if (message == NULL || GST_MESSAGE_TYPE (message) != GST_MESSAGE_ELEMENT)
    return FALSE;
  s = gst_message_get_structure (message);
  return s != NULL && gst_structure_has_name (s, GST_NVDSEVI_MESSAGE_HEALTH);
}

/**
 * Parses the source, the problem and the direction of a health message. The
 * other fields are read from the message structure.
 *
 * @param[in] message     A pointer to the health message.
 * @param[out] source_id  A pointer to the source ID of the stream.
 * @param[out] problem    A pointer to the name of the problem, which belongs
 *                        to the message.
 * @param[out] active     A pointer to a boolean; true when the problem
 *                        starts, false when it ends.
 *
 * @return  A boolean; true if the message was parsed successfully.
 */
static inline gboolean
gst_nvdsevi_message_parse_health (GstMessage * message, guint * source_id,
    const gchar ** problem, gboolean * active)
{
  const GstStructure *s;

  if (!gst_nvdsevi_message_is_health (message))
    return FALSE;
  s = gst_message_get_structure (message);
  *problem = gst_structure_get_string (s, "problem");
  return *problem != NULL &&
      gst_structure_get_uint (s, "source-id", source_id) &&
      gst_structure_get_boolean (s, "active", active);
}

#ifdef __cplusplus
}
#endif

#endif /* __GST_NVDSEVIMESSAGE_H__ */
