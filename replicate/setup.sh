#!/usr/bin/env bash
# Gets the two public repositories this kit builds on, pinned, and installs everything into .venv.
#   bash replicate/setup.sh
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); cd "$ROOT"
PY=${PYTHON:-python3}
"$PY" -c 'import sys; assert sys.version_info >= (3, 11), "Python 3.11 or newer is needed"'
fetch() {  # <folder> <url> <commit>
  [ -d "third_party/$1/.git" ] && return 0
  git init -q "third_party/$1"
  git -C "third_party/$1" remote add origin "$2"
  GIT_LFS_SKIP_SMUDGE=1 git -C "third_party/$1" fetch -q --depth 1 origin "$3"
  GIT_LFS_SKIP_SMUDGE=1 git -C "third_party/$1" checkout -q FETCH_HEAD
}
mkdir -p third_party
fetch halo https://github.com/xikronz/halo e11597288691749eb48c1e8a0d2b2bc2c1a25920          # the blog's renderer, prompts, splits
fetch cookbook https://github.com/fw-ai-external/cookbook 31ac78c5da08eeeff5c67f6911cc799b8845b539  # Fireworks' training recipes
[ -d .venv ] || "$PY" -m venv .venv
. .venv/bin/activate
pip install -q --upgrade pip
# On a machine without an NVIDIA GPU the CPU build of torch is much smaller; the kit only runs a small recogniser locally.
pip install -q torch --index-url "${TORCH_INDEX:-https://download.pytorch.org/whl/cpu}"
pip install -q -e third_party/cookbook/training
pip install -q -r replicate/requirements.txt
echo "Ready. Next:  source .venv/bin/activate && python replicate/s0_check.py"
