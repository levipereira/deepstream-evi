################################################################################
# SPDX-FileCopyrightText: Copyright (c) 2026 Levi Pereira. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
################################################################################

# Unit tests of the Adaptive EVI detector, health statistics and state
# machines. They need CUDA and a GPU, but neither GStreamer nor DeepStream.

CUDA_VER?=
ifeq ($(CUDA_VER),)
  $(error "CUDA_VER is not set")
endif

CXX:= g++
NVCC:= /usr/local/cuda-$(CUDA_VER)/bin/nvcc
LIB_DIR:= ../src/gst-plugins/gst-nvdsevi/evi_lib

CXXFLAGS:= -std=c++17 -O2 -Wall -Werror -I$(LIB_DIR) \
  -I/usr/local/cuda-$(CUDA_VER)/include
NVCC_FLAGS:= -std=c++17 -O2 -I$(LIB_DIR)
LIBS:= -L/usr/local/cuda-$(CUDA_VER)/lib64 -lcudart \
  -Wl,-rpath,/usr/local/cuda-$(CUDA_VER)/lib64

TESTS:= test_evi_state test_evi_core test_evi_health_state \
  test_evi_health_core

all: $(TESTS)

evi_core_cuda.o: $(LIB_DIR)/evi_core.cu $(LIB_DIR)/evi_core.h \
    $(LIB_DIR)/evi_cell.h
	$(NVCC) -c -o $@ $(NVCC_FLAGS) --compiler-options '-fPIC' $<

evi_health_core_cuda.o: $(LIB_DIR)/evi_health_core.cu $(LIB_DIR)/evi_core.h \
    $(LIB_DIR)/evi_health_core.h $(LIB_DIR)/evi_cell.h
	$(NVCC) -c -o $@ $(NVCC_FLAGS) --compiler-options '-fPIC' $<

test_evi_state: test_evi_state.cpp $(LIB_DIR)/evi_state.cpp $(LIB_DIR)/evi_state.h
	$(CXX) -o $@ $(CXXFLAGS) test_evi_state.cpp $(LIB_DIR)/evi_state.cpp

test_evi_core: test_evi_core.cpp $(LIB_DIR)/evi_core_ref.cpp evi_core_cuda.o
	$(CXX) -o $@ $(CXXFLAGS) test_evi_core.cpp $(LIB_DIR)/evi_core_ref.cpp \
	  evi_core_cuda.o $(LIBS)

HEALTH_SRCS:= $(LIB_DIR)/evi_health_state.cpp $(LIB_DIR)/evi_health_ref.cpp
HEALTH_HDRS:= $(LIB_DIR)/evi_health_state.h $(LIB_DIR)/evi_health_core.h \
  $(LIB_DIR)/evi_core.h

# Needs neither CUDA nor a GPU.
test_evi_health_state: test_evi_health_state.cpp $(HEALTH_SRCS) $(HEALTH_HDRS)
	$(CXX) -o $@ -std=c++17 -O2 -Wall -Werror -I$(LIB_DIR) \
	  test_evi_health_state.cpp $(HEALTH_SRCS)

test_evi_health_core: test_evi_health_core.cpp $(LIB_DIR)/evi_health_ref.cpp \
    evi_health_core_cuda.o
	$(CXX) -o $@ $(CXXFLAGS) test_evi_health_core.cpp \
	  $(LIB_DIR)/evi_health_ref.cpp evi_health_core_cuda.o $(LIBS)

check: $(TESTS)
	./test_evi_state
	./test_evi_core
	./test_evi_health_state
	./test_evi_health_core

# Camera health decisions only: no GPU.
check-health: test_evi_health_state
	./test_evi_health_state

bench: test_evi_core test_evi_health_core
	./test_evi_core --bench
	./test_evi_health_core --bench

# Configuration file test: needs GStreamer and yaml-cpp, but no GPU.
CONFIG_DIR:= ../src/gst-plugins/gst-nvdsevi

test_evi_config: test_evi_config.cpp $(wildcard $(CONFIG_DIR)/*parser.cpp) \
    $(wildcard $(CONFIG_DIR)/*parser.h) $(LIB_DIR)/evi_state.h
	$(CXX) -o $@ -std=c++17 -O2 -Wall -Werror -I$(CONFIG_DIR) -I$(LIB_DIR) \
	  $(shell pkg-config --cflags gstreamer-1.0) test_evi_config.cpp \
	  $(wildcard $(CONFIG_DIR)/*parser.cpp) \
	  $(shell pkg-config --libs gstreamer-1.0) -lyaml-cpp

check-config: test_evi_config
	./test_evi_config

# Pipeline test: needs DeepStream and the built plugin.
NVDS_ROOT?=/opt/nvidia/deepstream/deepstream
ifneq ($(wildcard $(NVDS_ROOT)/includes/nvdsmeta.h),)
  NVDS_INC_DIR?=$(NVDS_ROOT)/includes
else
  NVDS_INC_DIR?=$(NVDS_ROOT)/sources/includes
endif
PLUGIN_DIR:= $(abspath ../src/gst-plugins/gst-nvdsevi)

test_evi_pipeline: test_evi_pipeline.cpp ../includes/nvds_evi_meta.h
	$(CXX) -o $@ -std=c++17 -O2 -Wall -Werror -I../includes -I$(NVDS_INC_DIR) \
	  $(shell pkg-config --cflags gstreamer-1.0) test_evi_pipeline.cpp \
	  $(shell pkg-config --libs gstreamer-1.0) \
	  -L$(NVDS_ROOT)/lib -lnvdsgst_helper -lnvdsgst_meta -lnvds_meta -Wl,-rpath,$(NVDS_ROOT)/lib

check-pipeline: test_evi_pipeline
	GST_PLUGIN_PATH=$(PLUGIN_DIR) ./test_evi_pipeline

# Camera health test: needs DeepStream and the built plugin.
test_evi_health_pipeline: test_evi_health_pipeline.cpp \
    ../includes/nvds_evi_meta.h ../includes/gst-nvdsevimessage.h
	$(CXX) -o $@ -std=c++17 -O2 -Wall -Werror -I../includes -I$(NVDS_INC_DIR) \
	  $(shell pkg-config --cflags gstreamer-1.0) test_evi_health_pipeline.cpp \
	  $(shell pkg-config --libs gstreamer-1.0) \
	  -L$(NVDS_ROOT)/lib -lnvdsgst_helper -lnvdsgst_meta -lnvds_meta -Wl,-rpath,$(NVDS_ROOT)/lib

check-health-pipeline: test_evi_health_pipeline
	GST_PLUGIN_PATH=$(PLUGIN_DIR) ./test_evi_health_pipeline

# Gating test: needs DeepStream, the built plugin and the sample detector.
test_evi_gating: test_evi_gating.cpp ../includes/nvds_evi_meta.h
	$(CXX) -o $@ -std=c++17 -O2 -Wall -Werror -I../includes -I$(NVDS_INC_DIR) \
	  $(shell pkg-config --cflags gstreamer-1.0) test_evi_gating.cpp \
	  $(shell pkg-config --libs gstreamer-1.0) \
	  -L$(NVDS_ROOT)/lib -lnvdsgst_meta -lnvds_meta -Wl,-rpath,$(NVDS_ROOT)/lib

# TensorRT engines are tied to the DeepStream release: use one directory per
# release, e.g. `make check-gating MEDIA=media-9.0`.
MEDIA?=media

check-gating: test_evi_gating
	EVI_MEDIA=$(abspath $(MEDIA)) ../scripts/prepare_test_media.sh
	GST_PLUGIN_PATH=$(PLUGIN_DIR) ./test_evi_gating $(MEDIA)

# Tool: compares tracking with and without gating on given videos.
evi_tracker_compare: evi_tracker_compare.cpp ../includes/nvds_evi_meta.h
	$(CXX) -o $@ -std=c++17 -O2 -Wall -Werror -I../includes -I$(NVDS_INC_DIR) \
	  $(shell pkg-config --cflags gstreamer-1.0) evi_tracker_compare.cpp \
	  $(shell pkg-config --libs gstreamer-1.0) \
	  -L$(NVDS_ROOT)/lib -lnvdsgst_meta -lnvds_meta -Wl,-rpath,$(NVDS_ROOT)/lib

# Tool: per-element latency with and without the EVI elements.
evi_latency: evi_latency.cpp
	$(CXX) -o $@ -std=c++17 -O2 -Wall -Werror -I../includes -I$(NVDS_INC_DIR) \
	  $(shell pkg-config --cflags gstreamer-1.0) evi_latency.cpp \
	  $(shell pkg-config --libs gstreamer-1.0) \
	  -L$(NVDS_ROOT)/lib -lnvdsgst_meta -lnvds_meta -Wl,-rpath,$(NVDS_ROOT)/lib

# Tool: frames per second delivered with and without the EVI elements; see
# scripts/measure_gpu_load.sh.
evi_capacity: evi_capacity.cpp ../includes/nvds_evi_meta.h
	$(CXX) -o $@ -std=c++17 -O2 -Wall -Werror -I../includes -I$(NVDS_INC_DIR) \
	  $(shell pkg-config --cflags gstreamer-1.0) evi_capacity.cpp \
	  $(shell pkg-config --libs gstreamer-1.0) \
	  -L$(NVDS_ROOT)/lib -lnvdsgst_meta -lnvds_meta -Wl,-rpath,$(NVDS_ROOT)/lib

clean:
	rm -f $(TESTS) test_evi_config test_evi_pipeline test_evi_gating \
	  test_evi_health_pipeline evi_tracker_compare evi_latency evi_capacity *.o

.PHONY: all check check-config check-health check-pipeline \
  check-health-pipeline check-gating bench clean
