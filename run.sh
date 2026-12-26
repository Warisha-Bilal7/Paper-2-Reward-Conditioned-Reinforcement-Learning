#!/usr/bin/env bash
# One entry point. Needs: git, python 3.11, `pip install -r requirements.lock pymupdf pandas`; a GPU (or Modal) for step 3.
set -euo pipefail; cd "$(dirname "$0")"; mkdir -p ext/paper logs
[ -d ext/simbav2 ] || git clone https://github.com/DAVIAN-Robotics/SimbaV2 ext/simbav2
git -C ext/simbav2 checkout -q 86899c277cdc697b2b02d827243de1ea93f20a1d
[ -f ext/paper/main.tex ] || { curl -sL https://arxiv.org/e-print/2603.05066v4 -o ext/v4.tgz && tar -xzf ext/v4.tgz -C ext/paper; }
python forensics/analyze_figure1.py ext/paper ext/simbav2 | tee logs/forensics.log          # 1. Figure 1, minutes, CPU
JAX_PLATFORMS=cpu SIMBAV2_DIR=ext/simbav2 python experiment/test_equivalence.py              # 2. baseline == official agent
if [ "${1:-}" = modal ]; then modal run --detach modal_app.py::main --tasks "${TASKS:-Walker2d-v4}" --arms "${ARMS:-simbav2,rcrl}"
  modal volume get --force rcrl-repro / results_raw; fi                                       # 3. reruns
python experiment/aggregate.py                                                                # 4. tables
