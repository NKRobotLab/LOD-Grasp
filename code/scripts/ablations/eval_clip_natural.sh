#!/usr/bin/env bash
set -euo pipefail

# Direct CLIP-Natural changes the language path for both generator and evaluator.
# This wrapper runs one offline point-cloud inference. The paired Isaac Sim driver
# used for the paper requires the separately licensed Isaac Sim scenes.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export LODGRASP_LANGUAGE_MODE=clip_natural
exec python "$ROOT/scripts/infer_lodgrasp.py" \
    --config "$ROOT/configs/inference_final.yaml" \
    --language-mode clip_natural \
    "$@"
