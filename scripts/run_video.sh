#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 Levi Pereira. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Runs one or more video files through
#   nvstreammux -> nvdsevigate -> nvinfer -> nvdseviungate -> tiler -> nvdsosd
# and writes, for analysis:
#   <out>/recording.mp4   the streams with detections and the gate overlay
#                         (INFER/SKIP, state, reason, changed cells, area)
#   <out>/decisions.csv   one line per frame with the gate decision
#   <out>/detections.csv  one line per frame sent for inference
#   <out>/objects.csv     one line per object counted as presence
#   <out>/summary.txt     frames inferred and skipped per source and reason
#
# Run inside a DeepStream container after `make`. The detector is the
# DeepStream sample detector (vehicles, people, bicycles, road signs).
#
# Usage: scripts/run_video.sh [options] VIDEO [VIDEO...]
#   -o DIR    output directory (default: out/<timestamp>)
#   -c FILE   nvdsevigate configuration file (per-source settings, zones)
#   -m MODE   0 = measure only, 1 = gate (default 1)
#   -p PROPS  extra nvdsevigate properties, e.g. -p "hold-ms=5000 threshold=5"
#   -u PROPS  nvdseviungate properties, e.g. -u "operate-on-class-ids=0;1;2"
#   -i FILE   nvinfer configuration file (default: the sample detector)
#   -t FILE   add nvtracker after nvdseviungate with this low-level tracker
#             configuration; "nvdcf", "iou" and "nvsort" select the sample
#             configurations shipped with DeepStream
#   -W, -H    stream muxer width and height (default 1920x1080)

set -e
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT=""
EVI_CONFIG=""
MODE=1
PROPS=""
UNGATE_PROPS=""
INFER_CONFIG=""
TRACKER=""
WIDTH=1920
HEIGHT=1080

while getopts "o:c:m:p:u:i:t:W:H:" opt; do
  case $opt in
    o) OUT="$OPTARG" ;;
    c) EVI_CONFIG="$OPTARG" ;;
    m) MODE="$OPTARG" ;;
    p) PROPS="$OPTARG" ;;
    u) UNGATE_PROPS="$OPTARG" ;;
    i) INFER_CONFIG="$OPTARG" ;;
    t) TRACKER="$OPTARG" ;;
    W) WIDTH="$OPTARG" ;;
    H) HEIGHT="$OPTARG" ;;
    *) sed -n '5,31p' "$0"; exit 1 ;;
  esac
done
shift $((OPTIND - 1))
if [ $# -lt 1 ]; then
  sed -n '5,31p' "$0"
  exit 1
fi

N=$#
OUT="${OUT:-$REPO/out/$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT"
: > "$OUT/summary.txt"

if [ -z "$INFER_CONFIG" ]; then
  export EVI_TEST_BATCH=$(( N > 4 ? N : 4 ))
  "$REPO/scripts/prepare_test_media.sh" > /dev/null
  INFER_CONFIG="$(realpath -m "${EVI_MEDIA:-$REPO/tests/media}")/config_infer_primary.txt"
fi

SOURCES=""
i=0
for video in "$@"; do
  path="$(realpath "$video")"
  [ -f "$path" ] || { echo "not found: $video" >&2; exit 1; }
  SOURCES="$SOURCES uridecodebin uri=file://$path ! m.sink_$i"
  echo "source $i: $path" >> "$OUT/summary.txt"
  i=$((i + 1))
done

ROWS=1; COLS=1
while [ $((ROWS * COLS)) -lt $N ]; do
  if [ $COLS -le $ROWS ]; then COLS=$((COLS + 1)); else ROWS=$((ROWS + 1)); fi
done

# One source keeps its own size in the recording; several share 1920x1080.
TILE_W=1920; TILE_H=1080
if [ $N -eq 1 ]; then TILE_W=$WIDTH; TILE_H=$HEIGHT; fi

TRACK=""
if [ -n "$TRACKER" ]; then
  SAMPLES=/opt/nvidia/deepstream/deepstream/samples/configs/deepstream-app
  case "$TRACKER" in
    nvdcf) TRACKER=$SAMPLES/config_tracker_NvDCF_perf.yml ;;
    iou) TRACKER=$SAMPLES/config_tracker_IOU.yml ;;
    nvsort) TRACKER=$SAMPLES/config_tracker_NvSORT.yml ;;
  esac
  TRACK="nvtracker tracker-width=960 tracker-height=544 ll-lib-file=/opt/nvidia/deepstream/deepstream/lib/libnvds_nvmultiobjecttracker.so ll-config-file=$(realpath "$TRACKER") !"
fi

GATE="nvdsevigate name=gate mode=$MODE debug-overlay=1 $PROPS"
[ -n "$EVI_CONFIG" ] && GATE="$GATE config-file=$(realpath "$EVI_CONFIG")"

export GST_PLUGIN_PATH="$REPO/src/gst-plugins/gst-nvdsevi${GST_PLUGIN_PATH:+:$GST_PLUGIN_PATH}"
export GST_DEBUG_NO_COLOR=1
export GST_DEBUG=nvdsevigate:6,nvdseviungate:6

echo "running $N source(s); the first run builds the TensorRT engine and takes minutes"
START=$(date +%s%N)
# shellcheck disable=SC2086
gst-launch-1.0 -e \
  nvstreammux name=m batch-size=$N width=$WIDTH height=$HEIGHT batched-push-timeout=40000 ! \
  $GATE ! nvinfer config-file-path="$INFER_CONFIG" batch-size=$N ! \
  nvdseviungate name=ungate $UNGATE_PROPS ! $TRACK \
  nvmultistreamtiler rows=$ROWS columns=$COLS width=$TILE_W height=$TILE_H ! \
  nvvideoconvert ! nvdsosd ! nvvideoconvert ! "video/x-raw(memory:NVMM),format=NV12" ! \
  nvv4l2h264enc bitrate=8000000 ! h264parse ! qtmux ! \
  filesink location="$OUT/recording.mp4" sync=0 \
  $SOURCES > "$OUT/gst.log" 2>&1 || { tail -20 "$OUT/gst.log"; exit 1; }
END=$(date +%s%N)

# Per-frame tables from the element logs.
echo "source,frame,infer,reason,state,changed_cells,raw_cells,offset,pts" > "$OUT/decisions.csv"
grep "nvdsevigate " "$OUT/gst.log" | grep -o "source [0-9]* frame [0-9]*: infer=.*" |
  sed -E 's/source ([0-9]+) frame ([0-9]+): infer=([01]) reason=([a-z-]+) state=([a-z]+) changed=([0-9]+) raw=([0-9]+) offset=(-?[0-9]+) pts=(.*)/\1,\2,\3,\4,\5,\6,\7,\8,\9/' \
  >> "$OUT/decisions.csv"
echo "source,frame,class,confidence,left,top,width,height" > "$OUT/objects.csv"
grep "nvdseviungate " "$OUT/gst.log" | grep -o "source [0-9]* frame [0-9]* object: .*" |
  sed -E 's/source ([0-9]+) frame ([0-9]+) object: class=([0-9]+) confidence=([0-9.-]+) left=([0-9-]+) top=([0-9-]+) width=([0-9]+) height=([0-9]+)/\1,\2,\3,\4,\5,\6,\7,\8/' \
  >> "$OUT/objects.csv"
echo "source,frame,inferred,objects" > "$OUT/detections.csv"
grep "nvdseviungate " "$OUT/gst.log" | grep -o "source [0-9]* frame [0-9]*: inferred=.*" |
  sed -E 's/source ([0-9]+) frame ([0-9]+): inferred=([01]) objects=([0-9]+)/\1,\2,\3,\4/' \
  >> "$OUT/detections.csv"

{
  echo "mode: $MODE   gate properties: ${PROPS:-defaults}   ungate properties: ${UNGATE_PROPS:-defaults}   config: ${EVI_CONFIG:-none}   tracker: ${TRACKER:-none}"
  awk -v a="$START" -v b="$END" 'BEGIN { printf "wall time: %.1f s (includes engine load)\n\n", (b - a) / 1e9 }'
  awk -F, 'NR > 1 {
      n[$1]++; if ($3 == 1) inf[$1]++; r[$1 "," $4]++; reasons[$4] = 1
    }
    END {
      for (s in n) {
        printf "source %s: %d frames, %d inferred, %d skipped (%.1f%% of inference saved)\n",
          s, n[s], inf[s], n[s] - inf[s], 100 * (n[s] - inf[s]) / n[s]
        for (k in reasons) if (r[s "," k]) printf "    %-14s %d\n", k, r[s "," k]
        total += n[s]; tinf += inf[s]
      }
      if (total) printf "\nall sources: %d frames, %d inferred, %d skipped (%.1f%% of inference saved)\n",
        total, tinf, total - tinf, 100 * (total - tinf) / total
    }' "$OUT/decisions.csv"
  awk -F, 'NR > 1 { n[$1]++; if ($4 > 0) o[$1]++ }
    END { print ""; for (s in n) printf "source %s: %d frames sent for inference, %d with objects\n", s, n[s], o[s] }' \
    "$OUT/detections.csv"
} >> "$OUT/summary.txt"

cat "$OUT/summary.txt"
echo
echo "results in $OUT"
