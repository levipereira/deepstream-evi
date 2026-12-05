#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 Levi Pereira. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Checks that need neither a GPU nor DeepStream: licence headers on every
# source file, shell and Python syntax. Used by the CI workflow.

set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.."
fail=0

while IFS= read -r f; do
  if ! head -n 8 "$f" | grep -q "SPDX-License-Identifier: Apache-2.0"; then
    echo "missing SPDX header: $f"
    fail=1
  fi
done < <(git ls-files | grep -E '\.(cpp|h|cu|sh|py)$|(^|/)Makefile$|^configs/.*\.txt$|^tests/configs/.*\.txt$' |
  grep -v '^scripts/header.txt$')

while IFS= read -r f; do
  bash -n "$f" || { echo "shell syntax: $f"; fail=1; }
done < <(git ls-files | grep -E '\.sh$|^\.githooks/')

while IFS= read -r f; do
  # Parse only: compiling would leave a __pycache__ directory behind.
  python3 -c 'import ast, sys; ast.parse(open(sys.argv[1]).read(), sys.argv[1])' "$f" ||
    { echo "python syntax: $f"; fail=1; }
done < <(git ls-files | grep -E '\.py$')

if python3 -c "import json" 2>/dev/null; then
  python3 -c "import json; json.load(open('skills/deepstream-evi-dev/evals/evals.json'))" ||
    { echo "invalid evals.json"; fail=1; }
fi

[ $fail -eq 0 ] && echo "repository checks passed"
exit $fail
