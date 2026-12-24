################################################################################
# SPDX-FileCopyrightText: Copyright (c) 2026 Levi Pereira. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
################################################################################

CUDA_VER?=
ifeq ($(CUDA_VER),)
  $(error "CUDA_VER is not set")
endif

CXX:= g++
NVCC:= /usr/local/cuda-$(CUDA_VER)/bin/nvcc
TARGET_DEVICE = $(shell gcc -dumpmachine | cut -f1 -d -)

EVI_VERSION:=0.4.0

# DeepStream install to build against. The default follows the
# /opt/nvidia/deepstream/deepstream symlink of the installed SDK.
NVDS_ROOT?=/opt/nvidia/deepstream/deepstream
GST_INSTALL_DIR?=$(NVDS_ROOT)/lib/gst-plugins/
LIB_INSTALL_DIR?=$(NVDS_ROOT)/lib/

# DeepStream 9.2 installs the public headers in includes/, earlier releases
# in sources/includes/.
ifneq ($(wildcard $(NVDS_ROOT)/includes/nvdsmeta.h),)
  NVDS_INC_DIR?=$(NVDS_ROOT)/includes
else
  NVDS_INC_DIR?=$(NVDS_ROOT)/sources/includes
endif

SRCS:= gstnvdsevi.cpp gstnvdsevigate.cpp gstnvdseviungate.cpp \
  gstnvdsevihealth.cpp gstnvdsevi_link.cpp gstnvdsevi_surface.cpp \
  nvdsevi_property_parser.cpp nvdsevi_property_yaml_parser.cpp \
  evi_lib/evi_state.cpp evi_lib/evi_health_state.cpp
CU_SRCS:= evi_lib/evi_core.cu evi_lib/evi_health_core.cu
INCS:= $(wildcard *.h) $(wildcard evi_lib/*.h) $(wildcard ../../../includes/*.h)
LIB:= libnvdsgst_evi.so

PKGS:= gstreamer-1.0 gstreamer-base-1.0 gstreamer-video-1.0

CFLAGS+= -fPIC -std=c++17 -O2 -Wall -Werror \
  -DEVI_VERSION=\"$(EVI_VERSION)\" \
  -I evi_lib -I ../../../includes -I $(NVDS_INC_DIR) \
  -I /usr/local/cuda-$(CUDA_VER)/include
CFLAGS+= $(shell pkg-config --cflags $(PKGS))

# Volta/Turing through Blackwell on dGPU; PTX as forward-compatible fallback.
ifeq ($(TARGET_DEVICE),aarch64)
  NVCC_ARCH?= -gencode arch=compute_87,code=sm_87 \
    -gencode arch=compute_87,code=compute_87
else
  NVCC_ARCH?= -gencode arch=compute_75,code=sm_75 \
    -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 \
    -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120 \
    -gencode arch=compute_75,code=compute_75
endif
NVCC_CFLAGS:= -std=c++17 -O2 -I evi_lib $(NVCC_ARCH)

LIBS:= -shared -Wl,-no-undefined \
  -L/usr/local/cuda-$(CUDA_VER)/lib64/ -lcudart \
  -L$(LIB_INSTALL_DIR) -lnvdsgst_helper -lnvdsgst_meta -lnvds_meta \
  -lnvbufsurface -lyaml-cpp \
  -Wl,-rpath,$(LIB_INSTALL_DIR)
LIBS+= $(shell pkg-config --libs $(PKGS))

OBJS:= $(SRCS:.cpp=.o) $(CU_SRCS:.cu=.o)

all: $(LIB)

%.o: %.cpp $(INCS) Makefile
	$(CXX) -c -o $@ $(CFLAGS) $<

%.o: %.cu $(INCS) Makefile
	$(NVCC) -c -o $@ $(NVCC_CFLAGS) --compiler-options '-fPIC' $<

$(LIB): $(OBJS) Makefile
	$(CXX) -o $@ $(OBJS) $(LIBS)

install: $(LIB)
	cp -rv $(LIB) $(GST_INSTALL_DIR)
	cp -v ../../../includes/nvds_evi_meta.h $(NVDS_INC_DIR)

clean:
	rm -rf $(OBJS) $(LIB)

.PHONY: all install clean
