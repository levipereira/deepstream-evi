<!--
SPDX-FileCopyrightText: Copyright (c) 2026 Levi Pereira. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# DeepStream plugin conventions used in this repository

These follow the conventions of the DeepStream SDK source tree
(`src/gst-plugins/` in github.com/NVIDIA/DeepStream) so the plugin reads like
an SDK plugin.

## Layout and names

| Item | Convention | Here |
|---|---|---|
| Plugin directory | `src/gst-plugins/gst-<name>/` | `gst-nvdsevi` |
| Element name | `nvds<name>` | `nvdsevigate` |
| GObject type | `GstNvDs<Name>` | `GstNvDsEviGate` |
| Library | `libnvdsgst_<short>.so` | `libnvdsgst_evi.so` |
| Plugin name in `GST_PLUGIN_DEFINE` | `nvdsgst_<short>` | `nvdsgst_evi` |
| Algorithm library | sub-directory next to the element | `evi_lib/` |
| Public header | `includes/nvds_<name>_meta.h` | `includes/nvds_evi_meta.h` |
| Install directory | `$(NVDS_ROOT)/lib/gst-plugins/` | same |

`GST_PLUGIN_DEFINE` only accepts licence strings GStreamer knows. Use
`"Apache 2.0"` exactly; an unknown string makes GStreamer refuse the plugin.

## Source header

```c
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Levi Pereira. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * ... standard Apache-2.0 notice ...
 */
```

Makefiles, shell scripts and plain-text READMEs use `#` comments with the same
two SPDX lines. `scripts/header.txt` holds the C/C++/CUDA header.

## Code style

- C++17, GLib/GObject C idiom in the element (`G_DEFINE_TYPE`, `g_object_class_install_property`).
- GStreamer/GNU formatting: 2-space indent, space before `(`, return type on
  its own line for function definitions, 80 columns.
- `-Wall -Werror`.
- Errors that stop the pipeline: `GST_ELEMENT_ERROR`. Recoverable problems:
  `GST_WARNING_OBJECT`. Per-frame traces: `GST_LOG_OBJECT`. Never `printf` in
  the plugin.
- Doxygen comments on public headers.

## Makefile

- `CUDA_VER` is mandatory and has no default (`$(error "CUDA_VER is not set")`).
- `NVCC:= /usr/local/cuda-$(CUDA_VER)/bin/nvcc`; `.cu` files are compiled with
  `$(NVCC) -c -o $@ $(NVCC_CFLAGS) --compiler-options '-fPIC'` and linked by `g++`.
- `TARGET_DEVICE = $(shell gcc -dumpmachine | cut -f1 -d -)` selects x86_64 or aarch64.
- `NVDS_ROOT?=/opt/nvidia/deepstream/deepstream`, `GST_INSTALL_DIR?=`, `LIB_INSTALL_DIR?=`.
- Headers: `$(NVDS_ROOT)/includes` on 9.2, `$(NVDS_ROOT)/sources/includes` on
  9.0 and 9.1. The Makefile probes for `nvdsmeta.h`.
- `pkg-config` packages: `gstreamer-1.0 gstreamer-base-1.0 gstreamer-video-1.0`.
- Link: `-lnvdsgst_helper -lnvdsgst_meta -lnvds_meta -lnvbufsurface
  -lyaml-cpp`, plus
  `-Wl,-no-undefined` so a missing symbol fails at build time, not at load.
- `install` is `cp -rv $(LIB) $(GST_INSTALL_DIR)`.
- No CMake: the SDK does not use it for GStreamer plugins.

## Element boilerplate

- Subclass `GstBaseTransform`; call `gst_base_transform_set_in_place (TRUE)` and
  `gst_base_transform_set_passthrough (TRUE)`; implement `transform_ip`.
- `g_setenv ("DS_NEW_BUFAPI", "1", TRUE)` in `class_init`.
- Pads: `video/x-raw(memory:NVMM)` with `{ NV12, I420, RGBA }`.
- `GST_DEBUG_CATEGORY_INIT` in `class_init`, category named after the element.
- Map the buffer with `GST_MAP_READ`; `map.data` is the `NvBufSurface *`.
- Call `nvds_set_input_system_timestamp` on entry and
  `nvds_set_output_system_timestamp` before returning, with the element name,
  so the element shows up in DeepStream component latency.
- Handle `GST_NVEVENT_PAD_ADDED`, `PAD_DELETED`, `STREAM_EOS` and
  `STREAM_RESET` in `sink_event` and chain up to the parent.

## Properties

- `gpu-id` (uint) and `unique-id` (uint) exist on every element that owns GPU
  state or attaches metadata.
- Properties that size GPU memory are `GST_PARAM_MUTABLE_READY`; tuning
  properties are `GST_PARAM_MUTABLE_PLAYING` and guarded by the element mutex.
- Durations are in milliseconds with an `-ms` suffix.
- Every property is documented in the README table with type, range and
  default.

## Configuration file

- Key file with `;` as list separator, parsed with `GKeyFile` in `start()`.
- A file ending in `.yml` or `.yaml` is YAML, as in `nvinfer` and
  `nvdsanalytics`. The SDK plugins repeat the whole parser for YAML; here
  `nvdsevi_load_yaml_config_file` only copies the groups, keys and values as
  text into a `GKeyFile`, and the same code validates and stores both
  formats. Add a key in `nvdsevi_property_parser.cpp` only, and never read a
  value with a YAML type.
- `nvdsevigate` and `nvdsevihealth` have a file each. The parser is a template
  on the type of the `[source-N]` settings; each type has its table of keys
  and its `store_number` and `store_switch`.
- `yaml-cpp` reports errors with exceptions. The SDK parsers do not catch
  them; the reader does, since an exception must not leave the parser and
  bring the application down.
- `[property]` is mandatory; its keys are element properties, set through
  `g_object_set_property`. Ranges come from the property definition. Numbers
  of both groups go through `parse_number`, never `gst_value_deserialize`,
  which reads an empty value as 0 and wraps a number that does not fit.
- `[source-N]` groups hold per-source overrides; N is the mux pad index.
- `exclude-<label>=x;y;x;y;...` polygons, scaled from `config-width` x
  `config-height` to the frame, with the point format of `nvdsanalytics`.
  There are no areas of interest: only areas to ignore.
- Unknown groups or keys and invalid values are errors: report with
  `GST_ELEMENT_ERROR (element, LIBRARY, SETTINGS, ...)` and fail `start()`.
  Do not post bus messages while holding the element mutex.
- Runtime reload follows `nvdsanalytics`: setting `config-file` while playing,
  or the `reload-config` action signal, raises a flag and the file is read in
  the streaming thread on the next buffer. Parse into a temporary
  configuration and apply only if the whole file is valid; never call the
  parser with the element mutex held, because the `[property]` group sets
  properties. A failed reload is a warning, not an error.

## User metadata

```c
NvDsUserMeta *user_meta = nvds_acquire_user_meta_from_pool (batch_meta);
user_meta->user_meta_data = data;                     /* heap copy */
user_meta->base_meta.meta_type = NVDS_EVI_FRAME_META; /* nvds_get_user_meta_type */
user_meta->base_meta.copy_func = copy;                /* required */
user_meta->base_meta.release_func = release;          /* required */
nvds_add_user_meta_to_frame (frame_meta, user_meta);
```

The copy and release functions receive the `NvDsUserMeta *`, not the payload.
Add fields to `NvDsEviMeta` only at the end and bump `NVDS_EVI_META_VERSION`.

## Documentation

- Root `README.md`: description, how it works, requirements, build, sample
  pipeline, Gst properties table, metadata table, limitations.
- Per-plugin `README` (plain text): prerequisites, build, test command.
