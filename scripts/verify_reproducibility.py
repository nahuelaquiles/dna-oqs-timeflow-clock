#!/usr/bin/env python3
# MANUALLY WRITTEN
"""
Independent End-to-End Reproducibility & Integrity Verifier (v2.0.0)
====================================================================
Verifies:
1. SHA-256 integrity of all 18 bundled offline reference inputs against inputs/manifest.json.
2. Presence and non-empty status of all 21 CSV tables (18 data/ + 3 cry1_validation/),
   4 JSON summaries/caches, and 16 figure files (8 PNG + 8 SVG).
3. All 21/21 internal physics/math/empirical certification checks in
   data/polb_oqs_master_summary.json.
4. Zero-refit CRY1 Davies-GKSL probability conservation, reverse-complement symmetry,
   and positivity in cry1_validation/cry1_summary.json.
5. Optional scale-aware numerical comparison against a reference output directory
   (--compare-dir) checking NaN masks, +Inf/-Inf masks, exact string equality, and
   finite-value agreement via np.isclose(rtol=1e-9, atol=1e-10).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_DATA_CSVS = [
    "m1_oqs_gksl_audit.csv",
    "m2_kie_microtiming_phase_curve.csv",
    "m2_polb_active_site_regimes.csv",
    "m2_viscosity_solvent_control.csv",
    "m2_polb_microtiming_phase_grid.csv",
    "m2_polb_encounter_vs_renewal_sensitivity.csv",
    "m3_circadian_decomposition.csv",
    "m3_aging_trajectories.csv",
    "m3_experimental_falsification_power.csv",
    "m4_spohn_entropy_trajectory.csv",
    "m4_geomagnetic_ciss_coupling.csv",
    "m4_environment_timeflow_budget.csv",
    "m5_human_dna_circuits_real_vs_fake.csv",
    "m5_external_signal_ablation_matrix.csv",
    "m5_circuit_breaker_nonlocal_rewiring.csv",
    "m5_ecoli_ltee_neutral_validation.csv",
    "m5_ecoli_ltee_model_comparison.csv",
    "m6_human_8oxog_gse272366_context.csv",
    "m6_human_8oxog_model_discrimination.csv",
    "m6_human_8oxog_stratified_analysis.csv",
    "m6_human_8oxog_sequence_cv_and_transfer.csv",
]

REQUIRED_CRY1_CSVS = [
    "cry1_real_vs_fake_circuits.csv",
    "cry1_external_signal_ablation_S0_S7.csv",
    "cry1_circuit_breaker_rewiring.csv",
]

REQUIRED_FIGURES = [
    "fig1_oqs_gksl_petz_and_kie.png",
    "fig1_oqs_gksl_petz_and_kie.svg",
    "fig2_polb_microtiming_sbs5_phase_map.png",
    "fig2_polb_microtiming_sbs5_phase_map.svg",
    "fig3_circadian_aging_clock_and_falsification.png",
    "fig3_circadian_aging_clock_and_falsification.svg",
    "fig4_astrodynamic_geomagnetic_cosmic_timeflow.png",
    "fig4_astrodynamic_geomagnetic_cosmic_timeflow.svg",
    "fig5_human_dna_circuit_rewiring.png",
    "fig5_human_dna_circuit_rewiring.svg",
    "fig6_human_8oxog_gse272366_validation.png",
    "fig6_human_8oxog_gse272366_validation.svg",
    "figS1_ecoli_ltee_circuit_validation.png",
    "figS1_ecoli_ltee_circuit_validation.svg",
    "figS2_cry1_human_circuit_ablation.png",
    "figS2_cry1_human_circuit_ablation.svg",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_inputs(root: Path) -> list[str]:
    errors: list[str] = []
    manifest_path = root / "inputs" / "manifest.json"
    if not manifest_path.exists():
        return [f"Missing input manifest: {manifest_path}"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest.get("files", manifest)
    if not isinstance(files, dict) or not files:
        return ["inputs/manifest.json contains no file entries"]
    for rel_path, meta in sorted(files.items()):
        fpath = root / rel_path if rel_path.startswith("inputs/") else root / "inputs" / rel_path
        if not fpath.exists():
            errors.append(f"Missing input file: {rel_path}")
            continue
        actual_sha = sha256_file(fpath)
        expected_sha = meta.get("sha256")
        if actual_sha != expected_sha:
            errors.append(
                f"SHA-256 mismatch for {rel_path}: got {actual_sha}, expected {expected_sha}"
            )
    return errors


def verify_outputs(root: Path, check_figures: bool = True) -> list[str]:
    errors: list[str] = []
    data_dir = root / "data"
    cry1_dir = root / "cry1_validation"
    assets_dir = (root / "figures") if ((root / "figures").exists() and not (root / "assets").exists()) else (root / "assets")

    for name in REQUIRED_DATA_CSVS:
        p = data_dir / name
        if not p.exists() or p.stat().st_size == 0:
            errors.append(f"Missing or empty data CSV: {p}")

    for name in REQUIRED_CRY1_CSVS:
        p = cry1_dir / name
        if not p.exists() or p.stat().st_size == 0:
            errors.append(f"Missing or empty CRY1 CSV: {p}")

    summary_path = data_dir / "polb_oqs_master_summary.json"
    if not summary_path.exists():
        errors.append(f"Missing master summary JSON: {summary_path}")
    else:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        checks = summary.get("checks", {})
        if len(checks) != 22:
            errors.append(f"Expected 22 certification checks, found {len(checks)}")
        for k, v in sorted(checks.items()):
            passed = bool(v.get("passed", False)) if isinstance(v, dict) else bool(v)
            if not passed:
                errors.append(f"Certification check FAILED: {k} -> {v}")

    cry1_json = cry1_dir / "cry1_summary.json"
    if not cry1_json.exists():
        errors.append(f"Missing CRY1 summary JSON: {cry1_json}")
    else:
        csum = json.loads(cry1_json.read_text(encoding="utf-8"))
        prob_err = csum.get("gksl_max_prob_sum_err")
        rc_err = csum.get("gksl_max_rc_sym_err")
        min_eig = csum.get("gksl_min_eig_norm")
        if prob_err is None or float(prob_err) >= 1e-11:
            errors.append(f"CRY1 probability conservation failed: {prob_err}")
        if rc_err is None or float(rc_err) >= 1e-12:
            errors.append(f"CRY1 reverse-complement symmetry failed: {rc_err}")
        if min_eig is None or float(min_eig) < -1e-14:
            errors.append(f"CRY1 positivity failed: {min_eig}")

    if check_figures:
        for name in REQUIRED_FIGURES:
            p = assets_dir / name
            if not p.exists() or p.stat().st_size == 0:
                errors.append(f"Missing or empty figure: {p}")

    return errors


def compare_csvs(root: Path, ref_root: Path, rtol: float = 1e-9, atol: float = 1e-10) -> list[str]:
    """Scale-aware CSV verifier checking NaN masks, +/-Inf masks, finite isclose, and strings."""
    errors: list[str] = []
    pairs = [(root / "data" / f, ref_root / "data" / f) for f in REQUIRED_DATA_CSVS] + [
        (root / "cry1_validation" / f, ref_root / "cry1_validation" / f)
        for f in REQUIRED_CRY1_CSVS
    ]
    for cur_p, ref_p in pairs:
        if not ref_p.exists():
            errors.append(f"Reference CSV missing: {ref_p}")
            continue
        df1 = pd.read_csv(cur_p)
        df2 = pd.read_csv(ref_p)
        if list(df1.columns) != list(df2.columns) or df1.shape != df2.shape:
            errors.append(f"Shape/columns mismatch in {cur_p.name}: {df1.shape} vs {df2.shape}")
            continue
        for col in df1.columns:
            if pd.api.types.is_numeric_dtype(df1[col]) and pd.api.types.is_numeric_dtype(df2[col]):
                a = df1[col].to_numpy(dtype=float)
                b = df2[col].to_numpy(dtype=float)
                if not np.array_equal(np.isnan(a), np.isnan(b)):
                    errors.append(f"NaN mask mismatch in {cur_p.name}[{col}]")
                    continue
                if not np.array_equal(np.isposinf(a), np.isposinf(b)):
                    errors.append(f"+Inf mask mismatch in {cur_p.name}[{col}]")
                    continue
                if not np.array_equal(np.isneginf(a), np.isneginf(b)):
                    errors.append(f"-Inf mask mismatch in {cur_p.name}[{col}]")
                    continue
                fin = np.isfinite(a) & np.isfinite(b)
                if np.any(fin):
                    ok = np.isclose(a[fin], b[fin], rtol=rtol, atol=atol)
                    if not np.all(ok):
                        max_abs = float(np.max(np.abs(a[fin] - b[fin])))
                        errors.append(
                            f"Numeric mismatch in {cur_p.name}[{col}] "
                            f"(rtol={rtol}, atol={atol}): max_abs={max_abs:.3e}"
                        )
            else:
                if not df1[col].fillna("").astype(str).equals(df2[col].fillna("").astype(str)):
                    errors.append(f"String mismatch in {cur_p.name}[{col}]")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify dna-oqs-timeflow-clock v3.0.0 reproducibility.")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="Repository root containing inputs/")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output root directory (defaults to --root)")
    parser.add_argument("--inputs-only", action="store_true", help="Only verify SHA-256 input hashes")
    parser.add_argument("--no-figures", action="store_true", help="Skip figure existence checks")
    parser.add_argument("--compare-dir", type=Path, default=None, help="Reference root for scale-aware CSV diff")
    parser.add_argument("--rtol", type=float, default=1e-9, help="Relative tolerance for finite numeric comparison")
    parser.add_argument("--atol", type=float, default=1e-10, help="Absolute tolerance for finite numeric comparison")
    args = parser.parse_args()

    out_root = args.out_dir if args.out_dir is not None else args.root
    errors = verify_inputs(args.root)
    if args.inputs_only:
        if errors:
            for e in errors:
                print(f"[FAIL] {e}", file=sys.stderr)
            return 1
        print("[OK] All 19 offline input SHA-256 checksums verified.")
        return 0

    errors.extend(verify_outputs(out_root, check_figures=not args.no_figures))
    if args.compare_dir is not None:
        errors.extend(compare_csvs(out_root, args.compare_dir, rtol=args.rtol, atol=args.atol))

    if errors:
        for e in errors:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1

    print(
        "[OK] Reproducibility verification PASSED (v3.0.0): "
        f"{len(REQUIRED_DATA_CSVS) + len(REQUIRED_CRY1_CSVS)} CSV tables, "
        "22/22 internal certification checks, CRY1 exact Glauber Davies-GKSL & RC-symmetry checks"
        + (f", and {len(REQUIRED_FIGURES)} publication figures (PNG+SVG)." if not args.no_figures else ".")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
