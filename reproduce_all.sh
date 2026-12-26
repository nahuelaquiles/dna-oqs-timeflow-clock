#!/usr/bin/env bash
# MANUALLY WRITTEN
# One-command full reproduction of all simulation tables, validation checks, and figures.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

export PYTHONHASHSEED=0
export SOURCE_DATE_EPOCH=0
export MPLBACKEND=Agg

PYTHON_BIN="${PYTHON:-python3}"

echo "==================================================================="
echo "DNA Open-Quantum Timeflow & Aging Clock — Full Reproducibility Run"
echo "==================================================================="
echo "[1/5] Checking offline input SHA-256 checksums..."
"${PYTHON_BIN}" scripts/verify_reproducibility.py --inputs-only

echo "[2/5] Running Modules 1-4 (GKSL tunneling, POLB microtiming, aging, CISS & environments)..."
"${PYTHON_BIN}" -u scripts/run_polb_oqs_aging_pipeline.py

echo "[3/5] Running Module 5 (Human promoter G4 circuits, S0-S7 ablation & E. coli LTEE)..."
"${PYTHON_BIN}" -u scripts/run_dna_circuit_and_ltee_module5.py

echo "[4/5] Running zero-refit human CRY1 out-of-sample validation & Fig S2..."
"${PYTHON_BIN}" -u cry1_validation/run_cry1_full_test.py

echo "[5/5] Generating publication figures (Figs 1-5, S1) and running final verification..."
"${PYTHON_BIN}" -u scripts/generate_figures.py
"${PYTHON_BIN}" scripts/verify_reproducibility.py

echo "==================================================================="
echo "Reproduction complete with zero errors."
echo "==================================================================="
