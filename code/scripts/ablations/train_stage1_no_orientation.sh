#!/usr/bin/env bash
set -euo pipefail

# Ablation: w/o Orientation Condition, Stage I CLIP strict prior.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export LODGRASP_NO_ORIENTATION_CONDITION=1
export LODGRASP_ABLATION_SUBSET="${LODGRASP_ABLATION_SUBSET:-1}"
export LODGRASP_LANGUAGE_MODE=clip_strict
export LOD_LANGUAGE_MODE=clip_strict
export TARGET="${TARGET:-both}"
export GEN_LOG_DIR="${GEN_LOG_DIR:-$ROOT/outputs/ablation_stage1_no_orientation}"
export GEN_CHECKPOINT="${GEN_CHECKPOINT:-$GEN_LOG_DIR/last.pth}"
export DIS_LOG_DIR="${DIS_LOG_DIR:-$ROOT/outputs/ablation_stage1_no_orientation_evaluator}"
export DIS_CHECKPOINT="${DIS_CHECKPOINT:-$DIS_LOG_DIR/last.pth}"

bash "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/train_stage1.sh"
