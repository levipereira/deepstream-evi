#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 Levi Pereira. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Runs nvdsevigate on a few single-stream scenarios and prints how many frames
# got each decision. Run inside a DeepStream container after `make`.

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export GST_PLUGIN_PATH="$REPO/src/gst-plugins/gst-nvdsevi${GST_PLUGIN_PATH:+:$GST_PLUGIN_PATH}"
STREAMS=/opt/nvidia/deepstream/deepstream/samples/streams
NV12="video/x-raw(memory:NVMM),format=NV12"

run() {
  echo "=== $1"
  shift
  GST_DEBUG=nvdsevigate:6 gst-launch-1.0 "$@" 2>&1 |
    grep -o "reason=[a-z-]* state=[a-z]*" | sort | uniq -c
}

run "static test pattern, 40 s" \
  nvstreammux name=m batch-size=1 width=1920 height=1080 ! nvdsevigate ! fakesink \
  videotestsrc pattern=smpte100 num-buffers=1200 ! nvvideoconvert ! \
  "$NV12,width=1920,height=1080,framerate=30/1" ! m.sink_0

run "moving ball, 20 s" \
  nvstreammux name=m batch-size=1 width=1920 height=1080 ! nvdsevigate ! fakesink \
  videotestsrc pattern=ball num-buffers=600 ! nvvideoconvert ! \
  "$NV12,width=1920,height=1080,framerate=30/1" ! m.sink_0

run "still image through H.264 encode and decode, 40 s" \
  nvstreammux name=m batch-size=1 width=1280 height=720 ! nvdsevigate ! fakesink \
  filesrc location=$STREAMS/sample_720p.jpg ! jpegdec ! imagefreeze num-buffers=1200 ! \
  video/x-raw,framerate=30/1 ! nvvideoconvert ! "$NV12" ! \
  nvv4l2h264enc bitrate=2000000 iframeinterval=30 ! h264parse ! nvv4l2decoder ! m.sink_0

run "traffic sample (busy scene)" \
  nvstreammux name=m batch-size=1 width=1920 height=1080 ! nvdsevigate ! fakesink \
  filesrc location=$STREAMS/sample_1080p_h264.mp4 ! qtdemux ! h264parse ! \
  nvv4l2decoder ! m.sink_0
