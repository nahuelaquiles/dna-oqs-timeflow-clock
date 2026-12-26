#!/usr/bin/env bash
# MANUALLY WRITTEN
# One-command full reproduction of all v2.0.0 simulation tables, empirical benchmarks,
# certification checks (21/21), and publication figures (Figs 1-6, S1-S2).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

export PYTHONHASHSEED=0
export SOURCE_DATE_EPOCH=0
export MPLBACKEND=Agg

PYTHON_BIN="${PYTHON:-python3}"

echo "==================================================================="
echo "DNA Open-Quantum Timeflow & Aging Clock (v2.0.0) — Full Reproduction"
echo "==================================================================="
echo "[1/6] Checking all 18 offline input SHA-256 checksums..."
"${PYTHON_BIN}" scripts/verify_reproducibility.py --inputs-only

echo "[2/6] Running Modules 1-4 (GKSL/Choi PPT, POLB absorbing-chain, circadian, CISS & absorbed dose)..."
"${PYTHON_BIN}" -u scripts/run_polb_oqs_aging_pipeline.py

echo "[3/6] Running Module 5 (Strand-symmetric Davies-GKSL circuits, S0-S7d & E. coli LTEE)..."
"${PYTHON_BIN}" -u scripts/run_dna_circuit_and_ltee_module5.py

echo "[4/6] Running Module 6 (Independent human chr22 8-oxoG-seq GSE272366 zero-refit benchmark)..."
"${PYTHON_BIN}" -u scripts/run_human_8oxog_benchmark.py

echo "[5/6] Running zero-refit human CRY1 out-of-sample validation & Fig S2..."
"${PYTHON_BIN}" -u cry1_validation/run_cry1_full_test.py

echo "[6/6] Generating publication figures (Figs 1-6, S1) and running final verification..."
"${PYTHON_BIN}" -u scripts/generate_figures.py
if [ -n "${POLB_OUT_DIR:-}" ]; then
  "${PYTHON_BIN}" scripts/verify_reproducibility.py --root "${SCRIPT_DIR}" --out-dir "${POLB_OUT_DIR}"
else
  "${PYTHON_BIN}" scripts/verify_reproducibility.py
fi

echo "==================================================================="
echo "v2.0.0 reproduction complete with zero errors (21/21 checks PASSED)."
echo "==================================================================="
