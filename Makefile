################################################################################
# SPDX-FileCopyrightText: Copyright (c) 2026 Levi Pereira. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
################################################################################

# Top-level driver. CUDA_VER is required, e.g. `make CUDA_VER=13.2`.

PLUGIN_DIR:= src/gst-plugins/gst-nvdsevi

all:
	$(MAKE) -C $(PLUGIN_DIR)

install:
	$(MAKE) -C $(PLUGIN_DIR) install

check:
	$(MAKE) -C tests check

check-config:
	$(MAKE) -C tests check-config

check-health:
	$(MAKE) -C tests check-health

check-pipeline: all
	$(MAKE) -C tests check-pipeline

check-health-pipeline: all
	$(MAKE) -C tests check-health-pipeline

check-gating: all
	$(MAKE) -C tests check-gating

bench:
	$(MAKE) -C tests bench

clean:
	$(MAKE) -C $(PLUGIN_DIR) clean
	$(MAKE) -C tests clean

.PHONY: all install check check-config check-health check-pipeline \
  check-health-pipeline check-gating bench clean
