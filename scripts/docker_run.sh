#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 Levi Pereira. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Runs a command inside a DeepStream development container with this
# repository mounted at /workspace/deepstream-evi.
#
# Usage: scripts/docker_run.sh [command...]
#   DS_IMAGE=nvcr.io/nvidia/deepstream:9.0-triton-multiarch scripts/docker_run.sh make
#   EVI_VIDEOS=~/videos scripts/docker_run.sh scripts/run_video.sh /videos/a.mp4

set -e
DS_IMAGE="${DS_IMAGE:-nvcr.io/nvidia/deepstream:9.1-triton-multiarch}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TTY=""
[ -t 0 ] && TTY="-it"
# EVI_VIDEOS: a directory with videos, mounted read-only at /videos.
VIDEOS=()
[ -n "$EVI_VIDEOS" ] && VIDEOS=(-v "$(realpath "$EVI_VIDEOS")":/videos:ro)
exec docker run --rm $TTY --gpus all --entrypoint "" \
  -u "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$REPO":/workspace/deepstream-evi -w /workspace/deepstream-evi \
  "${VIDEOS[@]}" "$DS_IMAGE" "${@:-bash}"
