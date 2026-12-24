<!--
SPDX-FileCopyrightText: Copyright (c) 2026 Levi Pereira. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Contributing to Adaptive EVI

Contributions are welcome: bug reports, field reports from real cameras,
documentation and code.

## Field reports

The most useful contribution right now is a report of how the plugin behaves
on your cameras. It has been tested on few scenes, and that is what keeps it
from being called production-ready. Use the "Field report" issue template.

## Building and testing

You need an NVIDIA GPU and a DeepStream 9.x development container.

```bash
git config core.hooksPath .githooks
scripts/docker_run.sh make CUDA_VER=13.2
scripts/docker_run.sh make CUDA_VER=13.2 check
scripts/docker_run.sh make CUDA_VER=13.2 check-config
scripts/docker_run.sh make CUDA_VER=13.2 check-health
scripts/docker_run.sh bash -c 'GST_REGISTRY=/tmp/reg.bin make CUDA_VER=13.2 check-pipeline'
scripts/docker_run.sh bash -c 'GST_REGISTRY=/tmp/reg.bin make CUDA_VER=13.2 check-health-pipeline'
scripts/docker_run.sh bash -c 'GST_REGISTRY=/tmp/reg.bin make CUDA_VER=13.2 check-gating'
scripts/check_repo.sh
```

Run all of them before opening a pull request, and say in it which
DeepStream versions you ran. `README.md` describes each suite.

## Rules the code follows

These are explained in `skills/deepstream-evi-dev/SKILL.md`. The ones a
change most often touches:

- **Fail open.** A frame the gate cannot judge is inferred. A bug must cost
  GPU, never detections.
- **Never drop buffers, and leave the batch as it entered.**
- **A source never goes idle on results it has not seen.**
- **The CUDA detector and the host reference stay bit-identical.** Change both
  in the same commit.
- **State is keyed by the stream muxer pad index**, never by batch position.

## Style

- C++17, GStreamer/GNU formatting (2-space indent, space before `(`), GLib
  and GObject idiom in the elements, `-Wall -Werror`.
- SPDX header on every source file; `scripts/header.txt` has the C/C++ one.
- Errors that stop the pipeline use `GST_ELEMENT_ERROR`; no `printf` in the
  plugin.
- When a property, a metadata field or a limitation changes, update
  `README.md` and `CHANGELOG.md` in the same commit.

## Commits and pull requests

- Conventional commit titles (`feat:`, `fix:`, `docs:`, `test:`,
  `refactor:`), with a body that says why.
- Commits are authored by people. The repository hooks remove AI co-author
  trailers and refuse AI author identities.
- Open pull requests against `master`.

## Licence

By contributing you agree that your contribution is licensed under the
Apache License 2.0, the licence of the project.
