<!--
SPDX-FileCopyrightText: Copyright (c) 2026 Levi Pereira. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Security

Please do not report security problems in public issues. Use GitHub's
private vulnerability reporting for this repository ("Security" tab, "Report
a vulnerability").

The plugin runs inside a media pipeline and parses one input it does not
control, the configuration file given in `config-file`. Reports about memory
safety in the configuration parser, in the handling of batch metadata, or in
the CUDA kernels are the most relevant.

Only the latest release is supported.
