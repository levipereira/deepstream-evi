#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 Levi Pereira. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Measures the GPU load of a pipeline, and how many streams it sustains, with
# and without the Adaptive EVI elements. For each number of sources it runs
#   reference:  mux ! nvinfer ! [nvtracker !] fakesink
#   measure:    the same with nvdsevigate mode=0 and nvdseviungate
#   gate:       the same with nvdsevigate mode=1 and nvdseviungate
# one process at a time, while nvidia-smi samples the GPU, and prints a table.
#
#   realtime   the videos play at their frame rate: the GPU load of that many
#              cameras. "Speed" below 1 means the pipeline fell behind.
#   saturated  the videos play as fast as possible: "Streams" is how many
#              real-time streams the frame rate reached is worth.
#
# The figures are for the whole card, so run it on a GPU nothing else is
# using; the load found before the first run is printed for reference. They
# depend on the detector, the tracker and above all on how much happens in
# the videos: use recordings of your own cameras.
#
# Usage: scripts/measure_gpu_load.sh [options] VIDEO [VIDEO...]
#   -n LIST   numbers of sources, e.g. -n "4 8 16" (default "4 8"); the
#             videos are repeated in order to fill the batch
#   -s SEC    length of each run in seconds (default 60)
#   -r LIST   "realtime", "saturated" or both (default "saturated");
#             "realtime" does not work yet: pacing the sources before the
#             stream muxer stalls the pipeline
#   -o DIR    output directory (default: out/gpu_load_<timestamp>)
#   -c FILE   nvdsevigate configuration file
#   -p PROPS  extra nvdsevigate properties
#   -u PROPS  nvdseviungate properties, e.g. -u "operate-on-class-ids=0;1;2"
#   -i FILE   nvinfer configuration file (default: the sample detector); its
#             engine must accept the largest number of sources
#   -t FILE   nvtracker low-level configuration; "nvdcf", "iou" and "nvsort"
#             select the sample configurations shipped with DeepStream
#             (default: no tracker)
#   -W, -H    stream muxer width and height (default 1280x720)
#
# Run inside a DeepStream container after `make` and
# `make -C tests evi_capacity`.

set -e
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SOURCES="4 8"
SECONDS_RUN=60
RUNS="saturated"
OUT=""
EVI_CONFIG=""
PROPS=""
UNGATE_PROPS=""
INFER_CONFIG=""
TRACKER="none"
WIDTH=1280
HEIGHT=720

usage() { sed -n '5,41p' "$0"; exit 1; }
while getopts "n:s:r:o:c:p:u:i:t:W:H:" opt; do
  case $opt in
    n) SOURCES="$OPTARG" ;;
    s) SECONDS_RUN="$OPTARG" ;;
    r) RUNS="$OPTARG" ;;
    o) OUT="$OPTARG" ;;
    c) EVI_CONFIG="$OPTARG" ;;
    p) PROPS="$OPTARG" ;;
    u) UNGATE_PROPS="$OPTARG" ;;
    i) INFER_CONFIG="$OPTARG" ;;
    t) TRACKER="$OPTARG" ;;
    W) WIDTH="$OPTARG" ;;
    H) HEIGHT="$OPTARG" ;;
    *) usage ;;
  esac
done
shift $((OPTIND - 1))
[ $# -ge 1 ] || usage

TOOL="$REPO/tests/evi_capacity"
[ -x "$TOOL" ] || { echo "build it first: make -C tests evi_capacity"; exit 1; }
command -v nvidia-smi > /dev/null || { echo "nvidia-smi not found"; exit 1; }

VIDEOS=()
for v in "$@"; do
  [ -f "$v" ] || { echo "no such file: $v"; exit 1; }
  VIDEOS+=("$(realpath "$v")")
done

MAX=0
for n in $SOURCES; do [ "$n" -gt "$MAX" ] && MAX=$n; done
if [ -z "$INFER_CONFIG" ]; then
  # One engine for the largest batch serves the smaller ones too.
  export EVI_MEDIA="${EVI_MEDIA:-$REPO/tests/media-gpu-load}"
  EVI_TEST_BATCH=$MAX "$REPO/scripts/prepare_test_media.sh" > /dev/null
  INFER_CONFIG="$EVI_MEDIA/config_infer_primary.txt"
fi
DS_TRACKER=/opt/nvidia/deepstream/deepstream/samples/configs/deepstream-app
case "$TRACKER" in
  nvdcf) TRACKER="$DS_TRACKER/config_tracker_NvDCF_perf.yml" ;;
  iou) TRACKER="$DS_TRACKER/config_tracker_IOU.yml" ;;
  nvsort) TRACKER="$DS_TRACKER/config_tracker_NvSORT.yml" ;;
esac
[ -n "$EVI_CONFIG" ] && PROPS="config-file=$(realpath "$EVI_CONFIG") $PROPS"

OUT="${OUT:-$REPO/out/gpu_load_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT"
export GST_PLUGIN_PATH="$REPO/src/gst-plugins/gst-nvdsevi${GST_PLUGIN_PATH:+:$GST_PLUGIN_PATH}"
export EVI_MUX_WIDTH=$WIDTH EVI_MUX_HEIGHT=$HEIGHT

QUERY="utilization.gpu,utilization.decoder,memory.used,power.draw"
# Prints "epoch_ms, gpu %, decoder %, memory MiB, power W" twice a second.
sample() {
  nvidia-smi --query-gpu=$QUERY --format=csv,noheader,nounits -lms 500 |
    while IFS= read -r line; do echo "$(date +%s%3N), $line"; done
}
# mean_between FILE COLUMN START_MS END_MS [max]
mean_between() {
  awk -F', *' -v c="$2" -v a="$3" -v b="$4" -v how="${5:-mean}" '
    $1 >= a && $1 <= b && $c ~ /^[0-9.]+$/ {
      s += $c; n++; if ($c > m) m = $c }
    END { if (!n) print "n/a"; else if (how == "max") printf "%.0f", m;
          else printf "%.1f", s / n }' "$1"
}

GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
sample > "$OUT/idle.csv" &
SAMPLER=$!
sleep 5
kill $SAMPLER 2> /dev/null || true
wait $SAMPLER 2> /dev/null || true
NOW=$(date +%s%3N)
IDLE_GPU=$(mean_between "$OUT/idle.csv" 2 0 "$NOW")
IDLE_MEM=$(mean_between "$OUT/idle.csv" 4 0 "$NOW" max)

REPORT="$OUT/report.md"
{
  echo "GPU: $GPU_NAME. Before the first run: $IDLE_GPU% used," \
    "$IDLE_MEM MiB in use."
  echo "Runs of $SECONDS_RUN s, muxer ${WIDTH}x${HEIGHT}," \
    "tracker: $(basename "$TRACKER"), videos: $(basename -a "${VIDEOS[@]}" | tr '\n' ' ')"
  echo
  echo "| Sources | Playback | Pipeline | Frames inferred | Frames/s | Speed (min) | Streams | GPU | Decoder | Memory (max) | Power |"
  echo "|---|---|---|---|---|---|---|---|---|---|---|"
} > "$REPORT"

for n in $SOURCES; do
  for run in $RUNS; do
    case "$run" in
      realtime) SYNC=1 ;;
      saturated) SYNC=0 ;;
      *) echo "unknown run: $run"; exit 1 ;;
    esac
    for mode in reference measure gate; do
      tag="n${n}_${run}_${mode}"
      echo "== $n sources, $run, $mode" >&2
      sample > "$OUT/$tag.gpu.csv" &
      SAMPLER=$!
      "$TOOL" "$mode" "$n" "$SECONDS_RUN" "$SYNC" "$INFER_CONFIG" "$TRACKER" \
        "$PROPS" "$UNGATE_PROPS" "${VIDEOS[@]}" > "$OUT/$tag.log" 2>&1 || true
      kill $SAMPLER 2> /dev/null || true
      wait $SAMPLER 2> /dev/null || true
      result="$(grep '^RESULT' "$OUT/$tag.log" | tail -1)"
      if [ -z "$result" ]; then
        echo "| $n | $run | $mode | failed, see $tag.log | | | | | | | |" >> "$REPORT"
        continue
      fi
      get() { echo "$result" | tr ' ' '\n' | sed -n "s/^$1=//p"; }
      a=$(get window_start_ms); b=$(get window_end_ms)
      streams="-"
      [ "$SYNC" = 0 ] && streams=$(awk -v n="$n" -v s="$(get mean_speed)" \
        'BEGIN { printf "%.1f", n * s }')
      echo "| $n | $run | $mode | $(get inferred_pct)% | $(get total_fps) |" \
        "$(get min_speed) | $streams |" \
        "$(mean_between "$OUT/$tag.gpu.csv" 2 "$a" "$b")% |" \
        "$(mean_between "$OUT/$tag.gpu.csv" 3 "$a" "$b")% |" \
        "$(mean_between "$OUT/$tag.gpu.csv" 4 "$a" "$b" max) MiB |" \
        "$(mean_between "$OUT/$tag.gpu.csv" 5 "$a" "$b") W |" >> "$REPORT"
      # Let the GPU settle before the next process.
      sleep 3
    done
  done
done

cat "$REPORT"
echo
echo "logs and GPU samples: $OUT"
