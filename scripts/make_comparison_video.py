#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 Levi Pereira. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Builds a side-by-side clip: the same camera without and with Adaptive EVI.

Left: a recording of a run with the gate disabled, where every frame is
inferred. Right: a recording of a gated run. Each side gets a title and a
running count of the frames sent to the detector; the right side also shows
whether the camera is inferring or idle, and the share of inference saved.

Both recordings come from scripts/run_video.sh on one video:
  baseline:  -p "enable=0"
  gated:     -p "debug-overlay=0" -c CONFIG

Needs ffmpeg with libass on the host. Frame N of both recordings is frame N
of decisions.csv of the gated run.

Usage:
  scripts/make_comparison_video.py BASELINE_DIR GATED_DIR OUTPUT
      [--start SECONDS --end SECONDS] [--area "x,y;x,y;..."]
      [--width 1000] [--speed 2] [--fps 12] [--out-fps 6] [--colors 64]
OUTPUT ending in .gif is written as a GIF, anything else as H.264.
"""

import argparse
import csv
import os
import subprocess
import sys
import tempfile


def seconds(pts):
    h, m, s = pts.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def ass_time(t):
    cs = max(0, int(round(t * 100)))
    return "%d:%02d:%02d.%02d" % (cs // 360000, cs // 6000 % 60,
                                  cs // 100 % 60, cs % 100)


def probe_size(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height", "-of", "csv=p=0", path],
        capture_output=True, text=True, check=True).stdout.strip().split(",")
    return int(out[0]), int(out[1])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("baseline_dir")
    ap.add_argument("gated_dir")
    ap.add_argument("output")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=1e9)
    ap.add_argument("--area", help="polygon of the analysed area, in pixels "
                    "of the recording, drawn on the gated side")
    ap.add_argument("--width", type=int, default=1000)
    ap.add_argument("--speed", type=int, default=2)
    ap.add_argument("--fps", type=float, default=12.0,
                    help="frame rate of the recordings")
    ap.add_argument("--out-fps", type=float, default=6.0,
                    help="frame rate of the output")
    ap.add_argument("--colors", type=int, default=64,
                    help="palette size of a GIF output")
    args = ap.parse_args()

    rows = list(csv.DictReader(
        open(os.path.join(args.gated_dir, "decisions.csv"))))
    clip = [r for r in rows if args.start <= seconds(r["pts"]) <= args.end]
    if not clip:
        sys.exit("no frame between --start and --end")
    first, last = int(clip[0]["frame"]), int(clip[-1]["frame"])

    base = os.path.join(args.baseline_dir, "recording.mp4")
    gated = os.path.join(args.gated_dir, "recording.mp4")
    w, h = probe_size(gated)
    # Each side keeps its aspect ratio; the pair is `width` pixels wide.
    side_w = args.width // 2 // 2 * 2
    side_h = int(h * side_w / w) // 2 * 2
    total_w = side_w * 2
    sx, sy = side_w / w, side_h / h

    big, small = max(16, side_w // 22), max(13, side_w // 30)
    ass = tempfile.NamedTemporaryFile("w", suffix=".ass", delete=False)
    ass.write(
        "[Script Info]\nScriptType: v4.00+\nPlayResX: %d\nPlayResY: %d\n\n"
        "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, "
        "OutlineColour, BackColour, Bold, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV\n"
        "Style: T,DejaVu Sans,%d,&H00FFFFFF,&H00000000,&H60000000,1,3,3,0,"
        "7,0,0,0\n"
        "Style: S,DejaVu Sans,%d,&H00FFFFFF,&H00000000,&H60000000,1,3,3,0,"
        "7,0,0,0\n"
        "Style: A,DejaVu Sans,10,&HFF000000,&H0000E0FF,&H00000000,0,1,2,0,"
        "7,0,0,0\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Text\n"
        % (total_w, side_h, big, small))

    step = 1.0 / args.fps
    n = len(clip)
    end_all = ass_time(n * step)
    left, right = 8, side_w + 8
    ass.write("Dialogue: 0,0:00:00.00,%s,T,{\\pos(%d,8)}WITHOUT ADAPTIVE EVI\n"
              % (end_all, left))
    ass.write("Dialogue: 0,0:00:00.00,%s,T,{\\pos(%d,8)}WITH ADAPTIVE EVI\n"
              % (end_all, right))
    if args.area:
        pts = [tuple(float(v) for v in p.split(","))
               for p in args.area.split(";")]
        path = " l ".join("%d %d" % (side_w + x * sx, y * sy) for x, y in pts)
        ass.write("Dialogue: 0,0:00:00.00,%s,A,{\\an7\\pos(0,0)\\p1}m %s{\\p0}\n"
                  % (end_all, path))

    line2, line3 = 8 + int(big * 1.5), 8 + int(big * 1.5) + int(small * 1.5)
    inferred = 0
    for i, r in enumerate(clip):
        start, end = ass_time(i * step - 0.01), ass_time((i + 1) * step - 0.01)
        infer = r["infer"] == "1"
        inferred += infer
        saved = 100.0 * (i + 1 - inferred) / (i + 1)
        ass.write("Dialogue: 1,%s,%s,S,{\\pos(%d,%d)\\1c&H3333FF&}"
                  "● INFERRING every frame\n" % (start, end, left, line2))
        ass.write("Dialogue: 1,%s,%s,S,{\\pos(%d,%d)}frames inferred: "
                  "%d of %d\n" % (start, end, left, line3, i + 1, i + 1))
        if infer:
            ass.write("Dialogue: 1,%s,%s,S,{\\pos(%d,%d)\\1c&H3333FF&}"
                      "● INFERRING (%s)\n"
                      % (start, end, right, line2, r["reason"]))
        else:
            ass.write("Dialogue: 1,%s,%s,S,{\\pos(%d,%d)\\1c&H33DD33&}"
                      "○ IDLE, inference skipped\n"
                      % (start, end, right, line2))
        ass.write("Dialogue: 1,%s,%s,S,{\\pos(%d,%d)}frames inferred: "
                  "%d of %d   saved: %.0f%%\n"
                  % (start, end, right, line3, inferred, i + 1, saved))
    ass.close()

    select = "select='between(n,%d,%d)',setpts=N/%g/TB,scale=%d:%d" % (
        first, last, args.fps, side_w, side_h)
    graph = ("[0:v]%s[l];[1:v]%s[r];[l][r]hstack=inputs=2,ass=%s,"
             "setpts=PTS/%d" % (select, select, ass.name, args.speed))
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", base, "-i", gated]
    if args.output.endswith(".gif"):
        graph += (",fps=%g,split[a][b];[a]palettegen=max_colors=%d[p];"
                  "[b][p]paletteuse=dither=bayer:bayer_scale=4"
                  % (args.out_fps, args.colors))
        cmd += ["-filter_complex", graph, "-loop", "0", args.output]
    else:
        cmd += ["-filter_complex", graph, "-r", "%g" % args.out_fps, "-c:v",
                "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt",
                "yuv420p", args.output]
    subprocess.run(cmd, check=True)
    os.unlink(ass.name)

    print("%s: frames %d..%d of the recordings (%d frames, %.0f s of video "
          "at %gx)" % (args.output, first, last, n, n * step, args.speed))
    print("in this clip: %d of %d frames inferred with Adaptive EVI, %.0f%% "
          "of inference saved" % (inferred, n, 100.0 * (n - inferred) / n))
    whole = sum(r["infer"] == "1" for r in rows)
    print("whole recording: %d of %d frames inferred, %.1f%% saved"
          % (whole, len(rows), 100.0 * (len(rows) - whole) / len(rows)))


if __name__ == "__main__":
    main()
