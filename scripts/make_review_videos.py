#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 Levi Pereira. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Splits a source video into the frames the gate skipped and the frames it
sent for inference, for review.

Reads decisions.csv of a scripts/run_video.sh run and writes, for one source:

  <out>/source<N>_skipped.mp4    frames not sent to the detector
  <out>/source<N>_inferred.mp4   frames sent to the detector

Every frame is labelled with its frame number, the decision, the reason and
the number of changed cells. With --reference, the objects a reference run
(every frame inferred) found on that frame are drawn as boxes, so a skipped
frame that had a detection stands out.

Needs ffmpeg with libass on the host. Frame N of the video file is frame N of
decisions.csv.

Usage:
  scripts/make_review_videos.py RUN_DIR SOURCE VIDEO [--reference REF_DIR]
                                [--out DIR] [--fps 15]
"""

import argparse
import csv
import os
import subprocess
import sys
import tempfile

CLASS_COLOURS = ["&H0000FF&", "&H00A5FF&", "&HFF00FF&", "&HFFFF00&"]


def ass_time(seconds):
    cs = max(0, int(round(seconds * 100)))
    return "%d:%02d:%02d.%02d" % (cs // 360000, cs // 6000 % 60,
                                  cs // 100 % 60, cs % 100)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("source", type=int)
    ap.add_argument("video")
    ap.add_argument("--reference")
    ap.add_argument("--out")
    ap.add_argument("--fps", type=float, default=15.0)
    args = ap.parse_args()

    out_dir = args.out or os.path.join(args.run_dir, "review")
    os.makedirs(out_dir, exist_ok=True)

    decisions = {}
    with open(os.path.join(args.run_dir, "decisions.csv")) as f:
        for row in csv.DictReader(f):
            if int(row["source"]) == args.source:
                decisions[int(row["frame"])] = row
    if not decisions:
        sys.exit("no decisions for source %d in %s" % (args.source,
                                                       args.run_dir))

    objects = {}
    if args.reference:
        with open(os.path.join(args.reference, "objects.csv")) as f:
            for row in csv.DictReader(f):
                if int(row["source"]) == args.source:
                    objects.setdefault(int(row["frame"]), []).append(row)

    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height", "-of", "csv=p=0", args.video],
        capture_output=True, text=True, check=True).stdout.strip().split(",")
    width, height = int(probe[0]), int(probe[1])

    # One subtitle event per frame: label and reference boxes.
    ass = tempfile.NamedTemporaryFile("w", suffix=".ass", delete=False)
    ass.write("[Script Info]\nScriptType: v4.00+\nPlayResX: %d\nPlayResY: %d\n"
              "\n[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour,"
              " OutlineColour, BackColour, Bold, BorderStyle, Outline, Shadow,"
              " Alignment, MarginL, MarginR, MarginV\n"
              "Style: L,DejaVu Sans Mono,%d,&H00FFFFFF,&H00000000,&H80000000,"
              "1,3,2,0,7,10,10,10\n"
              "Style: B,DejaVu Sans Mono,10,&HFF000000,&H000000FF,&H00000000,"
              "0,1,2,0,7,0,0,0\n"
              "\n[Events]\nFormat: Layer, Start, End, Style, Text\n"
              % (width, height, max(14, height // 36)))
    step = 1.0 / args.fps
    for n in sorted(decisions):
        d = decisions[n]
        start = ass_time(n * step - 0.02)
        end = ass_time((n + 1) * step - 0.02)
        skipped = d["infer"] == "0"
        colour = "&H0099FF&" if skipped else "&H33FF33&"
        found = objects.get(n, [])
        text = "frame %d  %s  %s  cells %s%s" % (
            n, "SKIPPED" if skipped else "INFERRED", d["reason"],
            d["changed_cells"],
            "  REFERENCE: %d object(s)" % len(found) if found else "")
        ass.write("Dialogue: 0,%s,%s,L,{\\1c%s}%s\n" % (start, end, colour,
                                                       text))
        for o in found:
            x, y = int(o["left"]), int(o["top"])
            w, h = int(o["width"]), int(o["height"])
            c = CLASS_COLOURS[int(o["class"]) % len(CLASS_COLOURS)]
            ass.write("Dialogue: 1,%s,%s,B,{\\an7\\pos(0,0)\\3c%s\\p1}"
                      "m %d %d l %d %d %d %d %d %d{\\p0}\n"
                      % (start, end, c, x, y, x + w, y, x + w, y + h, x,
                         y + h))
    ass.close()

    # Decode with constant frame timing, burn the labels, split by decision.
    decode = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", args.video, "-fps_mode", "passthrough",
         "-vf", "setpts=N/%g/TB,ass=%s" % (args.fps, ass.name),
         "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
        stdout=subprocess.PIPE)

    def encoder(path):
        return subprocess.Popen(
            ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt",
             "yuv420p", "-s", "%dx%d" % (width, height), "-r", "%g" % args.fps,
             "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
             "-pix_fmt", "yuv420p", path],
            stdin=subprocess.PIPE)

    paths = {
        True: os.path.join(out_dir, "source%d_skipped.mp4" % args.source),
        False: os.path.join(out_dir, "source%d_inferred.mp4" % args.source),
    }
    encoders = {k: encoder(p) for k, p in paths.items()}
    counts = {True: 0, False: 0}
    with_reference = {True: 0, False: 0}
    size = width * height * 3 // 2
    n = 0
    while True:
        frame = decode.stdout.read(size)
        if len(frame) < size:
            break
        d = decisions.get(n)
        if d is not None:
            skipped = d["infer"] == "0"
            encoders[skipped].stdin.write(frame)
            counts[skipped] += 1
            if n in objects:
                with_reference[skipped] += 1
        n += 1
    decode.wait()
    for e in encoders.values():
        e.stdin.close()
        e.wait()
    os.unlink(ass.name)

    for skipped in (True, False):
        print("%s: %d frames (%.1f s at %g fps)%s" % (
            paths[skipped], counts[skipped], counts[skipped] / args.fps,
            args.fps,
            ", %d with objects in the reference run" % with_reference[skipped]
            if args.reference else ""))
    if n != len(decisions):
        print("warning: the video has %d frames, decisions.csv has %d for "
              "this source" % (n, len(decisions)))


if __name__ == "__main__":
    main()
