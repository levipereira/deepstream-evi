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
#   EVI_DOCKER_NETWORK=bridge scripts/docker_run.sh ...   (default: no network)

set -e
DS_IMAGE="${DS_IMAGE:-nvcr.io/nvidia/deepstream:9.1-triton-multiarch}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TTY=""
[ -t 0 ] && TTY="-it"
# EVI_VIDEOS: a directory with videos, mounted read-only at /videos.
VIDEOS=()
[ -n "$EVI_VIDEOS" ] && VIDEOS=(-v "$(realpath "$EVI_VIDEOS")":/videos:ro)
# Containers get a recognisable name and, by default, no network: the builds
# and tests need none, and a container joining and leaving the default Docker
# network disturbs other work on a shared machine. Set EVI_DOCKER_NETWORK
# (e.g. "bridge" or a network of your own) for runs that read an RTSP camera.
NAME="evi-$(date +%H%M%S)-$$"
NETWORK="${EVI_DOCKER_NETWORK:-none}"
exec docker run --rm $TTY --gpus all --entrypoint "" \
  --name "$NAME" --network "$NETWORK" \
  -u "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$REPO":/workspace/deepstream-evi -w /workspace/deepstream-evi \
  "${VIDEOS[@]}" "$DS_IMAGE" "${@:-bash}"
