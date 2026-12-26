# Pre-Submission Editorial, Mathematical, Empirical & Reproducibility Audit Report (v2.0.0)

**Manuscript Title (13 words):** *Open-quantum kinetics and thermal hole transport predict human DNA oxidation hotspots and mutagenesis*  
**Sole Author:** Nahuel Aquiles Garcia (`gecorpinfo@gmail.com`; ORCID `0000-0001-6903-9972`)  
**Target Journal:** *Nature Communications*  
**Release / Version:** `v2.0.0` (December 26, 2026)  
**Repository:** https://github.com/nahuelaquiles/dna-oqs-timeflow-clock

---

## 1. Executive Summary

Following an independent editorial and mathematical review (`uploads/DNA_Chronometer_Editorial_Review.pdf`) that identified four **Critical** and four **Major** scientific issues in `v1.0.0`, I executed a comprehensive v2.0.0 overhaul spanning all mathematical solvers, empirical validation datasets, figures, tables, verification scripts, and manuscript prose. Every Critical and Major issue has been resolved directly in code and re-verified from scratch, and an **independent zero-refit empirical human single-nucleotide 8-oxoG-seq benchmark (`GSE272366`, GRCh38 `chr22`, 525,796 calls across 3 HAP1 biological replicates)** has been added as Module 6 to directly test mechanistic discrimination against competing physical and null models.

| Audit Dimension | v2.0.0 Certified Status |
|---|---|
| Automated physics & empirical assertions | **21/21 PASS** (`data/polb_oqs_master_summary.json`) + **CRY1 PASS** (`cry1_validation/cry1_summary.json`) |
| Offline SHA-256 verified inputs | **18/18 PASS** (`inputs/manifest.json`, including `gse272366_chr22_benchmark.npz`) |
| Curated CSV tables & Excel workbook | **21/21 CSVs** + `Supplementary_Data_All_Tables.xlsx` (`21` sheets + `Index`, `1,023` rows, zero formulas) |
| Publication figures | **8/8 pairs** (Main Figs 1–6 + SI Figs S1–S2; 16 PNG+SVG files visually inspected) |
| Submission PDFs | `main_manuscript.pdf` (22 pp, 0.0 pt overflow), `supplementary_information.pdf` (15 pp), `cover_letter_natcomm.pdf` (3 pp) |
| Title / Abstract compliance | Title **13 words** ($\le 15$); Abstract **132–138 words** ($\le 150$), **0 citations** |
| Scalar cross-audit (`.tex` vs disk CSV/JSON) | **24/24 PASS**; zero undefined citations or references; strict first-person singular (`I/my`) |

---

## 2. Point-by-Point Resolution of Independent Editorial Review Findings

| # | Severity | Independent Audit Finding (v1.0.0) | v2.0.0 Mathematical / Code / Empirical Resolution |
|---|---|---|---|
| 1 | **Critical** | Claimed `0.11 ps` entanglement-breaking threshold fails Choi partial-transpose test (`min eig = -0.111`). | Removed the `0.11 ps` entanglement-breaking claim everywhere; renamed `t_coherence_1_3_ps = ln(3)/g_LPP` (`0.1095–0.1099 ps`), implemented exact Choi PPT separability test $A_{ij}(t)A_{ji}(t)\ge \exp(-2g_{ij}t)$ (`t_choi_ppt_lower_bound_ps = 1.250–2.486 ps`, check `C3`), cited Hanson et al. (2019), and restricted `RoM = 1.0000` strictly to the stationary Gibbs state (`C4`). |
| 2 | **Critical** | Greedy MYC G4 regex broke reverse-complement symmetry (`19` vs `24` sites; `62.02%` vs `80.58%`). | Replaced with strand-symmetric $5'\to 3'$ forward + reverse-complement union G4 sequence-motif mask and exact eigenbasis KMS Davies–GKSL solver; verified `max_rc_symmetry_err <= 3.20e-14` (Module 5, `C15`) and `<= 3.55e-15` (CRY1). Clearly labeled as an *in silico* sequence-motif mask distinct from folded PDB `1XAV` / cellular folded G4s. |
| 3 | **Critical** | Radiation mutation fractions (`ID8%`) were hardcoded inputs routed into substitution profiles; Mars used `1.8 mGy/d` over 90 yr. | Derived radiation sSNVs directly from absorbed dose (`0.020 * D_tot * Q_mut`) and separated `ID8` indels (`0.002 * D_tot * Q_mut`, `C14`); updated Mars to measured MSL/RAD cruise `0.481 mGy/d` (`1.840 mSv/d`, Zeitlin 2013 / Hassler 2014); added finite whole-life mission budgets (`S7d` 1-yr ISS `+0.94%–1.04%`, `S7c` 1,000-d Mars `+4.53%–5.13%`) separate from 90-yr annualized ceilings (`S7a`/`S7b`). |
| 4 | **Critical** | LTEE AUROC (`0.6516`) was degenerate with `RateNorm` (`0.6502`, $\rho=0.9984$) because v1.0 used high-T Haken–Strobl. | Upgraded DNA transport to exact eigenbasis KMS Davies–GKSL (`310.15 K`), added 5-model LTEE comparison (`m5_ecoli_ltee_model_comparison.csv`) transparently showing `RateNorm` (`0.6666`) beats `Davies_GKSL` (`0.5574`) on bacterial fixation, AND added **Module 6 (`GSE272366` human HAP1 chr22 8-oxoG-seq)** where zero-refit `Davies_GKSL` (`0.6401`, `0.5884`, `0.5564`, `0.5969`) significantly beats `RateNorm`, `Boltzmann_Eq`, `ClassHop_NN/SE`, `Flank_NoGG`, and `Legacy_HakenStrobl_v1` (`C20`, `C21`), replicating `5'-GG` polarity (`OR=1.726`, `p=1.69e-60`) and An et al. (2021) cellular G4 depletion (`OR=0.369`). |
| 5 | **Major** | SBS5 attribution claimed without 96-channel spectrum; Spisak et al. (*Nature*, 9 Dec 2026) not addressed. | Reframed `15.7%–28.8%` strictly as nested partial rate-budget magnitudes relative to Ganz et al. (2024) (`14.5/yr` SBS5, `16.0/yr` total); cited and differentiated from Spisak, de Manuel & Przeworski (*Nature*, 2026, `spisak2026nature`) via the testable viscogen-controlled cell-free POLB $\mathrm{H_2O}/\mathrm{D_2O}$ KIE discriminator. |
| 6 | **Major** | Printed Eq. 2 was single-pass rather than absorbing-chain; missing $q=0.75$, viscosity control, and exact Eckart limits/Rangadurai citation. | Replaced Eq. 2 with exact absorbing-chain $D=(o+w)(r+c)+fc$ with $q=0.75$; tabulated single-pass error (`2.19%`, `0.255%`, `0.0375%`), exact conditional fixation, long-patch weights (`1.45`/`2.05`), Eckart limits (`E_min+1e-6` to `V1+30 kT`), Rangadurai et al. (2020) duplex NMR citation, and 12-row $\mathrm{D_2O}$ viscosity control (`m2_viscosity_solvent_control.csv`, $\eta=1.23$). |
| 7 | **Major** | Magnetic polarity vanishes under 3D isotropic orientation averaging; Eq. 3 projector ambiguous; ISS used 50 vs 40 uT. | Wrote explicit chiral recombination projector $P_{\mathrm{rec}}(-\chi)$ in Eq. 3; added pure-singlet $P_{\mathrm{S}}$ (`-0.687 pp`), ISS `40 uT` (`-3.090 pp`, used directly in `S7a`/`S7d`), and $12\times 24$ 3D isotropic averages (`2.78e-15 pp` polarity cancellation; `-0.03460 pp` HMF, `114x` attenuated; `C11`, `C12`); separated closed-shell B-DNA `P_triplet = 4.02e-57` from `0.000` Zeeman shift. |
| 8 | **Major** | Empirical comparator omitted birth intercepts (`107`/`165`) and full `16.0`/`29.0` slopes; circadian drift dominated by capacity loss; LTEE 41-bp/150-pair truncation; verifier tolerances & requirements. | Updated trajectories to full Ganz et al. (2024) `107 + 16.0/yr` (CI `15.2–17.5`) and `165 + 29.0/yr` (CI `27.6–30.9`); added `m3_circadian_decomposition.csv` (`92.64%` capacity loss vs `5.30%` amplitude/lag, `C8`); added assay-adjusted sequencing power; unified all `318` LTEE proximal pairs in `61-bp` windows with first-detection check (`148` vs `154`, `16` tied); normalized local GC/AT weights to 42% human GC; removed band truncation in `CRY1`; specified haploid vs diploid allele convention; pinned `numpy>=2.0` + tested versions in `requirements.txt` and added scale-aware `isclose(rtol=1e-9, atol=1e-10)` + `NaN`/`inf` mask auditing in `verify_reproducibility.py`; added explicit *Nature Communications* AI-use disclosure. |

---

## 3. Clean-Room Verification & Release Checklist

- [x] Modules 1–6 and `CRY1` executed deterministically (`SEED = 20261225`, `PYTHONHASHSEED=0`) -> `21/21` checks PASS.
- [x] All 8 publication figure pairs (PNG + SVG) regenerated and visually inspected for zero text overlap.
- [x] Consolidated 21-sheet Excel workbook (`Supplementary_Data_All_Tables.xlsx`, `1,023` rows, zero formulas) verified.
- [x] All 3 submission PDFs compiled cleanly with zero errors, zero undefined citations/references, and clean margins.
- [x] All 4 new bibliographic entries (`spisak2026nature`, `an2021nar`, `rangadurai2020jbnmr`, `hanson2019eb`) verified via Knowledge Base and PubMed API.
- [x] Mirrored complete `v2.0.0` package, passed clean-room `POLB_OUT_DIR=/tmp/polb_cleanroom` verification (`18/18` SHA-256 inputs, `21/21` internal checks, `21` CSVs matched at `rtol=1e-9` / `atol=1e-10`, `16` publication figures), and published Release `v2.0.0` to `https://github.com/nahuelaquiles/dna-oqs-timeflow-clock` (preserving `v1.0.0` history).
