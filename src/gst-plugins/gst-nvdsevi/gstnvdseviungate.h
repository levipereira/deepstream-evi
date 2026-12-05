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
#ifndef __GST_NVDSEVIUNGATE_H__
#define __GST_NVDSEVIUNGATE_H__

#include <gst/gst.h>
#include <gst/base/gstbasetransform.h>

#include <set>
#include <vector>

#include "gstnvdsevi_link.h"

G_BEGIN_DECLS

#define GST_TYPE_NVDSEVIUNGATE (gst_nvdseviungate_get_type())
#define GST_NVDSEVIUNGATE(obj) \
    (G_TYPE_CHECK_INSTANCE_CAST((obj),GST_TYPE_NVDSEVIUNGATE,GstNvDsEviUngate))
#define GST_NVDSEVIUNGATE_CLASS(klass) \
    (G_TYPE_CHECK_CLASS_CAST((klass),GST_TYPE_NVDSEVIUNGATE,GstNvDsEviUngateClass))
#define GST_IS_NVDSEVIUNGATE(obj) \
    (G_TYPE_CHECK_INSTANCE_TYPE((obj),GST_TYPE_NVDSEVIUNGATE))
#define GST_IS_NVDSEVIUNGATE_CLASS(klass) \
    (G_TYPE_CHECK_CLASS_TYPE((klass),GST_TYPE_NVDSEVIUNGATE))

typedef struct _GstNvDsEviUngate GstNvDsEviUngate;
typedef struct _GstNvDsEviUngateClass GstNvDsEviUngateClass;

/** Counters exported through the "stats" property. */
typedef struct
{
  guint64 batches;
  guint64 batches_restored;
  guint64 frames;
  guint64 frames_restored;
  guint64 frames_inferred;
  guint64 frames_not_inferred;
  guint64 frames_with_objects;
  guint64 objects_excluded;
  guint64 frames_marked_empty;
  guint64 violations;
} GstNvDsEviUngateStats;

struct _GstNvDsEviUngate
{
  GstBaseTransform base_trans;

  /* Properties. */
  gint operate_on_gie_id;
  gchar *operate_on_class_ids_str;
  std::set<gint> *operate_on_class_ids;

  /* Guards link, stats and the properties. */
  GMutex lock;
  GstNvDsEviLinkPtr *link;
  std::vector<NvDsFrameMeta *> *hidden;
  std::vector<GstNvDsEviReport> *reports;

  GstNvDsEviUngateStats stats;
  gboolean warned_violation;
};

struct _GstNvDsEviUngateClass
{
  GstBaseTransformClass parent_class;
};

GType gst_nvdseviungate_get_type (void);

G_END_DECLS

#endif /* __GST_NVDSEVIUNGATE_H__ */
