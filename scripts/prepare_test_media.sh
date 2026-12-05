#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 Levi Pereira. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Prepares tests/media (or $EVI_MEDIA) for the gating tests, from the
# DeepStream samples:
#   - a private copy of the sample detector and an nvinfer configuration
#     (the TensorRT engine is built on the first run and kept there)
#   - a still picture with vehicles taken from the traffic sample
# Run inside a DeepStream container.

set -e
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SAMPLES=/opt/nvidia/deepstream/deepstream/samples
MEDIA="$(realpath -m "${EVI_MEDIA:-$REPO/tests/media}")"
BATCH="${EVI_TEST_BATCH:-4}"

mkdir -p "$MEDIA/model"
for f in resnet18_trafficcamnet_pruned.onnx labels.txt cal_trt.bin; do
  [ -f "$MEDIA/model/$f" ] || cp "$SAMPLES/models/Primary_Detector/$f" "$MEDIA/model/"
done

cat > "$MEDIA/config_infer_primary.txt" <<CFG
[property]
gpu-id=0
net-scale-factor=0.00392156862745098
onnx-file=$MEDIA/model/resnet18_trafficcamnet_pruned.onnx
model-engine-file=$MEDIA/model/resnet18_trafficcamnet_pruned.onnx_b${BATCH}_gpu0_fp16.engine
labelfile-path=$MEDIA/model/labels.txt
int8-calib-file=$MEDIA/model/cal_trt.bin
batch-size=$BATCH
process-mode=1
model-color-format=0
network-mode=2
num-detected-classes=4
interval=0
gie-unique-id=1
cluster-mode=2

[class-attrs-all]
topk=20
nms-iou-threshold=0.5
pre-cluster-threshold=0.2

[class-attrs-0]
topk=20
nms-iou-threshold=0.5
pre-cluster-threshold=0.4
CFG

if [ ! -f "$MEDIA/traffic_still.jpg" ]; then
  TMP="$(mktemp -d)"
  gst-launch-1.0 -q filesrc location=$SAMPLES/streams/sample_1080p_h264.mp4 ! \
    qtdemux ! h264parse ! nvv4l2decoder ! nvvideoconvert ! \
    video/x-raw,format=I420 ! identity eos-after=202 ! jpegenc ! \
    multifilesink location="$TMP/f_%04d.jpg" > /dev/null 2>&1
  cp "$TMP/f_0200.jpg" "$MEDIA/traffic_still.jpg"
  rm -rf "$TMP"
fi

echo "test media ready in $MEDIA"
