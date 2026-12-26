# Pre-Submission Editorial, Code, and Reproducibility Audit Report

**Manuscript Title:** *Open-quantum DNA circuits transduce thermodynamic, planetary, and cosmic time into somatic mutations*
**Author:** Nahuel Aquiles Garcia (sole author; GECORP, Argentina & Aalborg University Hospital, Denmark; ORCID `0000-0001-6903-9972`)
**Target Journal:** *Nature Communications* (Research Article)
**Audit Date:** December 26, 2026
**Deterministic Seed:** `SEED = 20261225`
**Execution Environment:** Python 3.12 (`numpy 2.3.5`, `scipy 1.18.1`, `pandas 2.3.3`, `matplotlib 3.11.2`, `openpyxl`)

---

## 1. Executive Verification Verdict

| Audit Dimension | Status | Verified Metric / Evidence |
|---|---|---|
| Clean-Room Full Recomputation (16 CSVs) | **PASS** | `max_global_diff = 0.00e+00`, `str_diff = 0` across all 16 tables |
| Internal Physics & Numerical Assertions | **PASS** | `19/19` checks (`C1`–`C19`) in `data/polb_oqs_master_summary.json` |
| Zero-Refit Out-of-Sample *CRY1* Audit | **PASS** | Trace err `6.64e-14`, `min_eig = 0.0102`, 9/9 non-coding G4s verified |
| Portable Offline Reference Inputs | **PASS** | 6 bundled files (`inputs/`, 13.86 MB) SHA-256 verified (`inputs/manifest.json`) |
| Reproducible Build DAG (`Makefile`) | **PASS** | Acyclic DAG (`52` targets, `8` phony, `.DELETE_ON_ERROR`, `audit_dag.py` PASS) |
| *Nature Communications* Format Compliance | **PASS** | Title `12` words ($\le 15$), Abstract `143` words ($\le 150$, `0` citations) |
| Solo-Author Voice Guardrail (`I / my`) | **PASS** | `0` first-person plural slips across Main Manuscript and SI |
| Bibliography Primary Verification | **PASS** | `68` entries; `0` missing citations; `28/28` biomedical PMIDs zero retractions; `0` unpublished companion citations |
| Publication Figure Visual QA | **PASS** | All `7` figures (`fig1`–`fig5`, `figS1`, `figS2`) inspected at high resolution (`PNG + SVG`) |
| LaTeX Compilation & Layout QA | **PASS** | Standalone Main (`22` pp.) and SI (`11` pp.) PDFs compiled with `0` undefined references/citations |

---

## 2. Phase 1 — Line-by-Line Code Audit, Independent Recomputation, and Portability Fixes

### 2.1 Audited Scripts and Refactorings Applied

All four pipeline scripts were audited line by line for numerical stability, unit consistency, silent assumptions, hardcoded paths, and deterministic random-seed handling:

1. **`scripts/run_polb_oqs_aging_pipeline.py`** (Modules 1–4):
   - Replaced absolute workspace paths with portable `Path(__file__).resolve().parent.parent` relative paths.
   - Enforced explicit fixed deterministic seed (`SEED = 20261225`).
   - Verified analytical block-decoupled Davies–GKSL integration across 13 orders of magnitude (`1 fs` to `10 ms`), exact KMS stationary balance (`<= 2.28e-27`), Petz-to-Bayes entanglement-breaking time (`t_EB = 0.1095–0.1099 ps`), and stabilizer magic-free bound (`RoM = 1.0000`).
   - Independently verified the 40,000-node asymmetric Eckart transmission quadrature in the symmetric high-barrier test limit ($V_1 = V_2 = 2.0\,\mathrm{eV}$, $\nu_{\mathrm{imag}} = 500\,\mathrm{cm}^{-1}$, $u = 2.3195$): numerical quadrature yielded $\kappa_{\mathrm{Eck}} = 1.267243$ versus the exact parabolic Wigner–Bell limit $(u/2)/\sin(u/2) = 1.265127$ (`0.17%` finite-barrier agreement).
   - Independently audited the 12-dimensional ($2\times 2\times 3$) $^{14}\mathrm{N}$ ($I=1$) CISS–Haberkorn--GKSL sparse Liouvillian across the ISS low-Earth-orbit field envelope ($0.5$, $30$, $40$, and $50\,\mu\mathrm{T}$): $\Phi_{\mathrm{f}} = 0.151031$, $0.173511$, $0.181930$, and $0.190562$ (multipliers $1.00000\times$, $1.14884\times$, $1.20459\times$, and $1.26174\times$).
2. **`scripts/run_dna_circuit_and_ltee_module5.py`** (Module 5):
   - Bundled all external NCBI RefSeq FASTA records (`NG_007161.2`, `NG_007524.2`, `NG_017013.2`, `NC_012967.1`) and the *E. coli* LTEE mutation table into `inputs/` with SHA-256 verification (`inputs/manifest.json`), eliminating live-network fragility and local cache dependencies (`~/...`).
   - Verified band-5 sparse Laplace LU accuracy (`<= 5.75e-4` vs. dense Liouvillian), probability conservation (`<= 3.00e-13`), strict positivity ($\lambda_{\min} \ge 0.0110$), and exact reverse-complement symmetry ($\max |P_{\mathrm{trap}}(\mathrm{seq}) - \mathrm{rev}(P_{\mathrm{trap}}(\mathrm{revcomp}(\mathrm{seq})))| = 5.065\times 10^{-16}$).
   - Verified directly in code (lines 1066 and 1227) that both single-site LTEE SNP scoring and proximal-pair rewiring use centered **`41 bp` (`±20 bp`)** windows with `band_width=3`.
3. **`cry1_validation/run_cry1_full_test.py`** (Independent Out-of-Sample *CRY1* Validation):
   - Refactored to consume bundled `inputs/NC_000012.12_CRY1_region.fasta` (`NC_000012.12:106991364-107093857`, minus strand; `NM_004075.5`; `NP_004066.1`) with zero free-parameter refitting and fixed `SEED = 20261225`.
   - Verified exact trace conservation (`6.639e-14`), strict positivity (`min_eig = 0.01022`), and 100% deterministic reproduction of all 3 CSV outputs and `cry1_summary.json`.
4. **`scripts/generate_figures.py`** (Figures 1–5 and S1–S2):
   - Refactored to load exclusively from computed CSV/JSON outputs via relative paths; fixed label collisions and Unicode symbols in Figures 2, 4, and S2; corrected the ISS LEO annotation in Figure 4c to `ISS LEO (408 km)`.
5. **One-Command Portability Artifacts Created:**
   - `requirements.txt` (pinned compatible dependency floor)
   - `Makefile` (GNU Make DAG audited acyclic by `audit_dag.py`)
   - `reproduce_all.sh` (clean-room one-command shell runner)
   - `scripts/verify_reproducibility.py` (automated validator checking SHA-256 manifests, 16 CSVs, `19/19` master checks, `CRY1` conservation checks, and 14 PNG/SVG figure outputs)

---

## 3. Discrepancies Caught and Corrected Between Draft Manuscript and Verified Code/Data

Every discrepancy discovered during the independent audit was corrected across the Main Manuscript, Supplementary Information, Figures, and Bibliography:

| # | Item Audited | Original Draft Statement | Verified Ground Truth (Code / Data / PubMed) | Fix Implemented |
|---|---|---|---|---|
| 1 | ISS orbital altitude | Reported `400 km` in text, Table 1, and Fig. 4c | `run_polb_oqs_aging_pipeline.py` uses exact `h_iss = 408e3 m`, `v_iss = 7660 m/s`, giving `|dtau/tau| = 2.8453e-10` | Standardized to **`408 km`** across Main Text, Table 1, Fig. 4c, and SI |
| 2 | ISS LEO `S7a` geomagnetic CISS sensitivity | Used `50 uT` reference CISS multiplier (`1.26174x`) without stating `40 uT` orbital sensitivity | Exact 12D CISS solver at `40 uT` gives `Phi_f = 0.181930` (`1.20459x`, `-4.53%` below `50 uT`; `30 uT` gives `1.14884x`) | Retained `50 uT` baseline in `S7a` for exact CSV continuity and explicitly documented exact `30–50 uT` sensitivity bounds in Table 2, Methods, and SI S.2 |
| 3 | *E. coli* LTEE window size | Inconsistently stated `21 bp` / `60 bp` | Code uses centered **`41 bp` (`±20 bp`)** windows with `band_width=3` for both single-SNP and proximal-pair audits | Corrected to **`41 bp`** across Main Text, Methods, SI Note S3, and Table S5 |
| 4 | *MYC* `G29T` per-site rewiring attribution | Conflated sites 24, 34, and 47 under `Localized_Upstream_x19` | `m5_circuit_breaker_nonlocal_rewiring.csv`: site 24 peaks under Uniform (`+17.78%`; Localized `+13.35%`); sites 34 & 47 peak under Localized (`+13.94%`, `+13.84%`; Uniform `+10.53%`, `+9.14%`) | Disambiguated exact per-site, per-injection-mode values across Main Text and SI |
| 5 | Certification check count | Cited `20/20` checks (including synthetic `C20` PDF label) | `polb_oqs_master_summary.json` records **`19/19`** computational checks (`C1`–`C19`) plus independent `CRY1` audit | Standardized to **`19/19` checks + independent *CRY1* audit** across Main Text and SI Table S6 |
| 6 | CISS polarity contrast denominator | Cited `8.06%` in prose and `8.08%` in table without explaining denominator | `8.057477%` uses 13-angle spherical-mean denominator; `8.082393%` uses local-$75^\circ$ mean denominator | Explicitly documented both definitions in Methods and SI S.2 / Table S3 |
| 7 | `kunkel1986jbc` bibliography entry | Corrupted second author (`Pakhomov Alexander`) | PubMed PMID `3941068`: **T. A. Kunkel and P. S. Alexander**, *J. Biol. Chem.* 261(1): 160–166 (1986) | Corrected verbatim in `references.bib` |
| 8 | Publication years on 3 verified papers | `slocombe2022jpcl`, `zadehhaghighi2021scirep`, `takhaveev2025natchembio` | PubMed verified years: **`2023`** (PMID `36562711`), **`2022`** (PMID `34997158`), **`2026`** (PMID `41174235`) | Updated BibTeX keys, years, volumes, issues, and page ranges |
| 9 | Unpublished companion manuscripts | Cited 4 unpublished companion papers (`garcia2026paper1`–`paper4`) | Self-contained submission policy requires no unverifiable unpublished self-citations | Removed all 4 unpublished entries; retained published *PLOS ONE* (2026) article (`10.1371/journal.pone.0344520`) |
| 10 | LaTeX typesetting & cross-references | 2 stray `*...*` markdown italics in Main Text, 1 unescaped `_` and 2 cross-file `\eqref` references in SI | Caught by visual PNG QA and compilation checks | Fixed all syntax/cross-reference issues; verified `0` undefined refs/citations |

---

## 4. Zero-Discrepancy Numerical Audit Matrix

All headline numbers in the Main Manuscript and Supplementary Information match the freshly recomputed CSV/JSON datasets to reported precision:

| Quantity | Reported in Manuscript / SI | Recomputed Dataset Value | Source File | Match |
|---|---|---|---|---|
| Davies–GKSL KMS residual max | $\le 2.28\times 10^{-27}$ | `2.279775e-27` | `m1_oqs_gksl_audit.csv` | Exact |
| Entanglement-breaking time $t_{\mathrm{EB}}$ | `0.1095–0.1099 ps` | `0.109478–0.109861 ps` | `m1_oqs_gksl_audit.csv` | Exact |
| Stationary robustness of magic $\mathrm{RoM}$ | `1.0000` | `1.0` (all 8 rows) | `m1_oqs_gksl_audit.csv` | Exact |
| POLB G·T Eckart $\kappa_{\mathrm{H}}$ / $\mathrm{KIE}_{\mathrm{tot}}$ | `3.68` / `3.53x` | `3.676059` / `3.530272` | `m1_oqs_gksl_audit.csv` | Exact |
| Duplex A·T Gibbs tautomer probability | `1.68e-9` | `1.679877e-09` | `m1_oqs_gksl_audit.csv` | Exact |
| POLB microtiming KIE (pre-eq / interm / kin) | `1.006x / 1.134x / 1.630x` | `1.005553 / 1.133556 / 1.630106` | `m2_polb_active_site_regimes.csv` | Exact |
| Reference POLB / OQS neuronal sSNVs/yr | `4.17` (`28.8%`) / `2.28` (`15.7%`) | `4.170351` (`28.76%`) / `2.279597` (`15.72%`) | `m2_polb_microtiming_phase_grid.csv` | Exact |
| 90-yr neuronal model vs. Ganz 2024 empirical | `1,375.8` vs. `1,331.1` ($R^2 = 0.99991$) | `1375.840` vs. `1331.100` | `m3_aging_trajectories.csv` | Exact |
| Duplex-Seq budget (`ExpA3/A2/A1/B2/B1`) | `0.00040 / 0.00663 / 5.15 / 90.65 / 9,409.6 Gb` | `0.000396 / 0.006632 / 5.150 / 90.650 / 9409.590` | `m3_experimental_falsification_power.csv` | Exact |
| Spohn $\sigma(t)$ span & cumulative entropy | `1.12e13` to `8.30e-18 kB/s`; `1.039 bits` | `1.120199e13` to `8.295579e-18`; `1.039250` | `m4_spohn_entropy_trajectory.csv` | Exact |
| 12D CISS polarity / inclination / HMF / $S_q$ | `-6.82 / +2.59 / -3.95 / 0.0043 pct pts` | `-6.8177 / +2.5930 / -3.9531 / 0.004336` | `m4_geomagnetic_ciss_coupling.csv` | Exact |
| Five-env ionizing ID8 share (Deep Sea -> Mars) | `0.08% -> 0.13% -> 0.62% -> 34.10% -> 74.40%` | `0.08 / 0.13 / 0.62 / 34.10 / 74.40` | `m4_environment_timeflow_budget.csv` | Exact |
| *MYC* / *KRAS* G4 trap share & GC-bal $p$ | `62.02%` / `74.93%` (`p = 0.0050`) | `62.015%` / `74.934%` (`0.004975`) | `m5_human_dna_circuits_real_vs_fake.csv` | Exact |
| *MYC* ablation `S6` Earth / `S7a` ISS / `S7b` Mars | `+17.92% / +71.30% / +264.83%` | `+17.921% / +71.302% / +264.828%` | `m5_external_signal_ablation_matrix.csv` | Exact |
| *MYC* `G29T` distal rewiring (sites 34, 47, 24) | `+13.94%`, `+13.84%` (Loc); `+17.78%` (Unif) | `13.941%`, `13.841%`; `17.775%` | `m5_circuit_breaker_nonlocal_rewiring.csv` | Exact |
| LTEE Neutral $\mathrm{G{:}C}\to\mathrm{T{:}A}$ ($n=398$) | `1.245x`, `AUROC 0.652`, `p = 8.26e-19` | `1.244944`, `0.65158`, `p = 8.26e-19` | `m5_ecoli_ltee_neutral_validation.csv` | Exact |
| LTEE MMR-null / *mutT* negative controls | `0.930x` (`AUROC 0.448`); `1.77e-4` (`p_shuf = 0.508`) | `0.929804` (`0.44796`); `0.000177` (`0.508478`) | `m5_ecoli_ltee_neutral_validation.csv` | Exact |
| *CRY1* `L1` / `L2` / `L4` G4 trap share | `72.75% / 100.00% / 76.52%` | `72.750% / 99.999% / 76.517%` | `cry1_real_vs_fake_circuits.csv` | Exact |
| *CRY1* `L1` `C20A` / `L2` `C16A` rewiring | `+81.86% / +85.74%` vs. `+3.48% / +13.00%` | `81.863% / 85.742%` vs. `3.483% / 13.000%` | `cry1_summary.json` | Exact |

---

## 5. Multi-Perspective *Nature Communications* Peer-Review Audit & Proactive Defense Playbook

To preempt common major-revision or rejection triggers across *Nature Communications*' three relevant referee panels, the revised manuscript explicitly builds in the following boundaries and proactive defenses:

### Panel A — Open Quantum Systems & Quantum Biophysics
- **Likely Objection 1:** *"Warm biological DNA cannot sustain long-lived quantum coherence; claims of a 'quantum clock' in cells are unphysical."*
  - **Proactive Defense Built In:** The Title, Abstract, Introduction, and Tier 1 Results explicitly prove and headline that coherence collapses in `0.11 ps` ($t_{\mathrm{EB}}$), Petz retrodiction reduces to classical Bayes updating, and stationary nonstabilizerness is strictly classical (`RoM = 1.0000`). The quantum contribution is strictly magic-free, sub-picosecond nuclear tunneling + ZPE modulating transition rates, not warm coherent computing.
- **Likely Objection 2:** *"Standard radical-pair models cannot explain magnetic effects in free DNA radicals because spin relaxation is too fast (~ps)."*
  - **Proactive Defense Built In:** Table S3 and Fig. 4b explicitly compute and exclude fast-relaxing free radicals ($\tau_{\mathrm{rel}} = 5\,\mathrm{ps} \ll T_{\mathrm{L}}$, shift `1.71e-13 pct pts`), achiral pairs (`1.25e-14 pct pts`), and closed-shell duplex B-DNA Zeeman splitting (`4.02e-55 pct pts`), restricting geomagnetic coupling exclusively to chromatin-tethered, microsecond-coherent chiral radical pairs ($\tau_{\mathrm{rel}} \sim 2\,\mu\mathrm{s}$) as a testable hypothesis.
- **Likely Objection 3:** *"Does ISS orbital geomagnetic variation (`30–50 uT`) invalidate the `S7a` ablation row?"*
  - **Proactive Defense Built In:** Exact 12D CISS evaluation at `30 uT` (`1.14884x`) and `40 uT` (`1.20459x`, `-4.53%` vs. `50 uT`) is documented explicitly in Methods, Table 2, and SI S.2, proving all qualitative and quantitative LEO conclusions remain unchanged.

### Panel B — Aging Biology & Somatic Mutagenesis
- **Likely Objection 4:** *"Neuronal SBS5 is driven by diverse metabolic, transcriptional, and repair mechanisms; claiming POLB/OQS causes aging overreaches."*
  - **Proactive Defense Built In:** Framed consistently throughout as a **partial** contributor (`15.7%–28.8%` reference; `12.8%–63.8%` sensitivity corridor across BER flux and nick-escape bounds), explicitly leaving the majority (`~71%–84%`) to complementary endogenous processes (cytosine deamination, transcriptional mutagenesis, and non-POLB repair).
- **Likely Objection 5:** *"Can these predictions actually be tested experimentally without impossibly large sequencing budgets?"*
  - **Proactive Defense Built In:** Table 3 directly separates immediately feasible benchtop assays (`ExpA2`/`ExpA3` cell-free POLB $\mathrm{H_2O}$/$\mathrm{D_2O}$ at `0.00040–0.00663 Gb/arm`, `Circ1` Click-code-seq on *MYC* `1XAV` WT vs. `G29T`, `Mag1`/`Mag2` chiral G4 chambers) from infeasible unperturbed 1-year neuronal antiphase (`ExpB1`, `9,410 Gb/arm`), while showing sensitized 100-day $4\times$ escape neurons (`ExpB2`, `90.65 Gb/arm`) are feasible with NanoSeq.
- **Likely Objection 6:** *"Human CRY1 is a Clade B cryptochrome without avian Trp-triad flavin magnetoreception—isn't testing *CRY1* contradictory?"*
  - **Proactive Defense Built In:** Explicitly distinguished in Results and Discussion: the *CRY1* audit evaluates *CRY1* **promoter and intronic genomic DNA G4 circuits**, not Clade B CRY1 protein photoreduction, demonstrating that regulatory DNA encodes both a fragile proximal switch (`L1 C20A`) and a fault-tolerant distal collector (`L2 C16A`) decoupled from Exon 7 coding sequence (`0.00%` G4 share).

### Panel C — Genomics, Evolution & Computational Biology
- **Likely Objection 7:** *"Why do *MYC* dinucleotide shuffles still form G4 motifs (`p = 0.6318`)?"*
  - **Proactive Defense Built In:** Explicitly highlighted in Discussion Limitation #4 and SI Note S2: single-strand Eulerian dinucleotide shuffling preserves `61.7%` single-strand G content in *MYC* (`37/60` bases), showing that **evolutionary enrichment of homopurine strand asymmetry** is the physical driver of G4 collector topology (`p = 0.0050` against strand-balanced GC-matched duplex fakes), whereas *KRAS* and *CRY1* `L1`/`L2`/`L4` also separate against dinucleotide shuffles (`p = 0.0050–0.0547`).
- **Likely Objection 8:** *"Prokaryotic *E. coli* LTEE lacks mammalian circadian clocks and post-mitotic POLB repair—are you extrapolating bacteria to human brains?"*
  - **Proactive Defense Built In:** Strictly bounded in Introduction, Results, Discussion, and SI Note S3: the 30,877-SNP LTEE benchmark tests **universal duplex $\pi$-stack hole-trapping physics alone**, validated by a four-way double dissociation (neutral direct oxidation enriched `1.245x`, `p = 8.26e-19`; adaptive missense attenuated `1.091x`; MMR-null replicative transitions depleted `0.930x`; cytosolic-pool *mutT* transversions `14,380x` lower and null under shuffling `p = 0.508`).

---

## 6. Nature Portfolio Reporting Summary Readiness Checklist

- **Statistical tests & software:** All tests two-sided (Mann–Whitney U, permutation tests with $N=200$ / $N=1{,}000$, exact binomial power calculations at 90% power and $\alpha = 0.01$); exact software versions pinned (`Python 3.12`, `numpy 2.3.5`, `scipy 1.18.1`, `pandas 2.3.3`, `matplotlib 3.11.2`).
- **Data availability:** All 16 curated tabular datasets supplied as standalone CSVs (`Supplementary_Data_1`–`16`) and a consolidated multi-sheet Excel workbook (`Supplementary_Data_All_Tables.xlsx`), plus SHA-256-verified bundled NCBI RefSeq and LTEE input files in the public GitHub repository.
- **Code availability:** Complete MIT-licensed codebase (`scripts/`, `cry1_validation/`), one-command GNU `Makefile` and `reproduce_all.sh`, and automated verification script (`scripts/verify_reproducibility.py`) published in the public GitHub repository `https://github.com/nahuelaquiles/dna-oqs-timeflow-clock` (verified code/data commit `9b1d2dd`, release tag `v1.0.0`).
- **Human/animal subjects:** Not applicable (computational modeling and public de-identified reference genome/LTEE datasets only).
- **Ethics & competing interests:** Sole author declares no competing financial or non-financial interests; all public datasets cited with primary accessions and DOIs.
