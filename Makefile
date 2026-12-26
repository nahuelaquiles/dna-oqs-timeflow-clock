# MANUALLY WRITTEN
# Deterministic GNU Make pipeline for dna-oqs-timeflow-clock (v3.0.0)
.DELETE_ON_ERROR:
SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c

PYTHON ?= python3
export PYTHONHASHSEED := 0
export SOURCE_DATE_EPOCH := 0
export MPLBACKEND := Agg
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1

DATA_M1_M4 := \
	data/m1_oqs_gksl_audit.csv \
	data/m2_kie_microtiming_phase_curve.csv \
	data/m2_polb_active_site_regimes.csv \
	data/m2_polb_encounter_vs_renewal_sensitivity.csv \
	data/m2_viscosity_solvent_control.csv \
	data/m2_polb_microtiming_phase_grid.csv \
	data/m3_circadian_decomposition.csv \
	data/m3_aging_trajectories.csv \
	data/m3_experimental_falsification_power.csv \
	data/m4_spohn_entropy_trajectory.csv \
	data/m4_geomagnetic_ciss_coupling.csv \
	data/m4_environment_timeflow_budget.csv

DATA_M5 := \
	data/m5_human_dna_circuits_real_vs_fake.csv \
	data/m5_external_signal_ablation_matrix.csv \
	data/m5_circuit_breaker_nonlocal_rewiring.csv \
	data/m5_ecoli_ltee_neutral_validation.csv \
	data/m5_ecoli_ltee_model_comparison.csv \
	data/module5_plot_cache.json

DATA_M6 := \
	data/m6_human_8oxog_gse272366_context.csv \
	data/m6_human_8oxog_model_discrimination.csv \
	data/m6_human_8oxog_stratified_analysis.csv \
	data/m6_human_8oxog_sequence_cv_and_transfer.csv \
	data/m6_plot_cache.json \
	data/polb_oqs_master_summary.json

DATA_CRY1 := \
	cry1_validation/cry1_real_vs_fake_circuits.csv \
	cry1_validation/cry1_external_signal_ablation_S0_S7.csv \
	cry1_validation/cry1_circuit_breaker_rewiring.csv \
	cry1_validation/cry1_summary.json \
	assets/figS2_cry1_human_circuit_ablation.png \
	assets/figS2_cry1_human_circuit_ablation.svg

FIGS_MAIN_S1 := \
	assets/fig1_oqs_gksl_petz_and_kie.png \
	assets/fig1_oqs_gksl_petz_and_kie.svg \
	assets/fig2_polb_microtiming_sbs5_phase_map.png \
	assets/fig2_polb_microtiming_sbs5_phase_map.svg \
	assets/fig3_circadian_aging_clock_and_falsification.png \
	assets/fig3_circadian_aging_clock_and_falsification.svg \
	assets/fig4_astrodynamic_geomagnetic_cosmic_timeflow.png \
	assets/fig4_astrodynamic_geomagnetic_cosmic_timeflow.svg \
	assets/fig5_human_dna_circuit_rewiring.png \
	assets/fig5_human_dna_circuit_rewiring.svg \
	assets/fig6_human_8oxog_gse272366_validation.png \
	assets/fig6_human_8oxog_gse272366_validation.svg \
	assets/figS1_ecoli_ltee_circuit_validation.png \
	assets/figS1_ecoli_ltee_circuit_validation.svg

INPUT_M5 := \
	inputs/manifest.json \
	inputs/human_refseqgenes.json \
	inputs/rel606.json.gz

INPUT_M6 := \
	inputs/manifest.json \
	inputs/gse272366_chr22_benchmark.npz \
	inputs/gse272366_chr21_chr20_unseen_benchmark.npz

INPUT_CRY1 := \
	inputs/manifest.json \
	inputs/cry1/CRY1_GRCh38_NC_000012_12_sense.fasta \
	inputs/cry1/NM_004075_5.json \
	inputs/cry1/NP_004066_1.json

.PHONY: all help verify-integrity data cry1 figures verify clean

all: verify-integrity data cry1 figures verify ## Run full end-to-end v3.0.0 pipeline and verification

help: ## Show available Make targets
	@grep -E '^[a-zA-Z0-9_-]+:.*?## .*$$' "$(MAKEFILE_LIST)" | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-18s %s\n", $$1, $$2}'

verify-integrity: ## Verify SHA-256 checksums of all 19 bundled offline inputs
	@"$(PYTHON)" scripts/verify_reproducibility.py --inputs-only

$(DATA_M1_M4) &: scripts/run_polb_oqs_aging_pipeline.py
	@"$(PYTHON)" -u scripts/run_polb_oqs_aging_pipeline.py

$(DATA_M5) &: scripts/run_dna_circuit_and_ltee_module5.py $(DATA_M1_M4) $(INPUT_M5)
	@"$(PYTHON)" -u scripts/run_dna_circuit_and_ltee_module5.py

$(DATA_M6) &: scripts/run_human_8oxog_benchmark.py $(DATA_M5) $(INPUT_M6)
	@"$(PYTHON)" -u scripts/run_human_8oxog_benchmark.py

data: $(DATA_M6) ## Run Modules 1-6 physics, aging, circuit, LTEE, and multi-chromosome GSE272366 pipelines

$(DATA_CRY1) &: cry1_validation/run_cry1_full_test.py $(DATA_M5) $(INPUT_CRY1)
	@"$(PYTHON)" -u cry1_validation/run_cry1_full_test.py

cry1: $(DATA_CRY1) ## Run zero-refit human CRY1 out-of-sample validation and Fig S2

$(FIGS_MAIN_S1) &: scripts/generate_figures.py $(DATA_M1_M4) $(DATA_M5) $(DATA_M6)
	@"$(PYTHON)" -u scripts/generate_figures.py

figures: $(FIGS_MAIN_S1) $(DATA_CRY1) ## Regenerate all Main (1-6) and Supplementary (S1-S2) figures

verify: $(DATA_M6) $(DATA_CRY1) $(FIGS_MAIN_S1) ## Run full numerical and artifact integrity checks
	@"$(PYTHON)" scripts/verify_reproducibility.py

clean: ## Remove generated CSV/JSON/figure artifacts (preserves inputs/ and scripts/)
	rm -f $(DATA_M1_M4) $(DATA_M5) $(DATA_M6) $(DATA_CRY1) $(FIGS_MAIN_S1)
	rm -f cry1_validation/fig_cry1_human_circuit_ablation.png cry1_validation/fig_cry1_human_circuit_ablation.svg
