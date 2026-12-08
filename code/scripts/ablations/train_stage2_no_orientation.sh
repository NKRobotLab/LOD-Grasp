#!/usr/bin/env bash
set -euo pipefail

# Ablation: w/o Orientation Condition, Stage II Qwen alignment.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export LODGRASP_NO_ORIENTATION_CONDITION=1
export LODGRASP_ABLATION_SUBSET="${LODGRASP_ABLATION_SUBSET:-1}"
export LODGRASP_LANGUAGE_MODE=qwen_anchor
export LOD_LANGUAGE_MODE=qwen_anchor
export TARGET="${TARGET:-both}"
export STAGE1_CHECKPOINT="${STAGE1_CHECKPOINT:-$ROOT/outputs/ablation_stage1_no_orientation/last.pth}"
export GEN_LOG_DIR="${GEN_LOG_DIR:-$ROOT/outputs/ablation_stage2_no_orientation}"
export STAGE1_DIS_CHECKPOINT="${STAGE1_DIS_CHECKPOINT:-$ROOT/outputs/ablation_stage1_no_orientation_evaluator/last.pth}"
export DIS_LOG_DIR="${DIS_LOG_DIR:-$ROOT/outputs/ablation_stage2_no_orientation_evaluator}"

bash "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/train_stage2.sh"
