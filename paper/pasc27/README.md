# PASC27 paper: fused matrix-core phase linking (`tceig`)

**Deadline: 12 Dec 2026, AoE (UTC−12), no extensions.** Submission portal:
https://pasc-conference.org/editions/pasc27/submission/

- **Format:** 10 pages in ACM sigconf, excluding references; one extra page at
  revision.
- **Portal fields:** title of at most 20 words, abstract of at most 250 words.
- **Domains:** primary *Computational Methods and Applied Mathematics*,
  secondary *Climate, Weather, and Earth Sciences*.
- **Other requirements:** ORCID iDs for all authors; presentation in person
  (Lugano, 28–30 Jun 2027); an AI-use statement in the methods section.
- **Review:** not double-blind (author named; ORCID 0000-0002-4444-8136). The
  repository can be made public and linked before submission.
- **AI use:** must be described in the methods section if used in the research
  (ACM Policy on Authorship); writing assistance needs no disclosure. Done in
  Evaluation → Setup.
- **Portal:** https://submissions.pasc-conference.org/ (author details are required
  at submission; ORCID is mandatory for publication).

## Build
```
python3 figures/make_tables.py        # tables from ../../results and ../../tceig/results
python3 figures/make_fig_time.py      # Figure 2
BIBINPUTS=.: latexmk -pdf main.tex    # needs acmart + libertine/newtx/inconsolata (TeX Live / TinyTeX)
```
`draft.pdf` is the latest local build (7 pages including references).

## Where the numbers come from
| Table | Source (raw JSON lines, committed) |
|---|---|
| `table_amd`, Figure 2 (speed, all pipelines) | `results/amd/tcsar-mi325x_gfx942_20261129T1631Z_baselines/`, `results/amd/tcsar-mi355x_gfx950_20261129T1712Z_baselines/`; dolphin curve from `results/amd/tcsar-mi355x_gfx950_20261129T1731Z_dolphin/` |
| `table_dolphin` (speed and accuracy vs dolphin) | `results/amd/tcsar-mi355x_gfx950_20261129T1731Z_dolphin/`, `tceig/results/t4_dolphin_vs_fused_small.jsonl` |
| `table_matched` (matched accuracy) | `results/amd/tcsar-mi355x_gfx950_20261129T1751Z_dolphin_matched/` (see its NOTE.md) |
| `table_registers` and the profile paragraph | `register_usage.jsonl` and `tceig_profile.txt` in the two baseline directories |
| `table_real` (Sentinel-1 Long Beach stack) | `results/amd/real_longbeach_mi325x/`, `tceig/results/real_t4/` |

## Status and to-do before submission
1. [x] Skeleton: all sections, abstract (≤250 words), generated tables.
2. [x] Baselines on AMD: MAGMA 2.10, hipSOLVER, rocSOLVER, on MI325X and MI355X.
3. [x] dolphin on AMD, including the matched-accuracy sweep; abstract updated.
4. [x] Figure 1 (kernel dataflow) and Figure 2 (time per pixel vs N).
5. [x] Real-data row: Long Beach OPERA CSLC-S1 stack on MI325X (dolphin vs `tceig`) and T4.
6. [x] FP16x3 bound derivation; register-study table; cycle-profile paragraph.
7. [x] Every bib entry verified (arXiv API, Crossref, project citation files).
8. [x] Author, affiliation, ORCID; AI-use statement moved to the methods.
   [x] Sole author, no funding; license Apache-2.0; code DOI 10.5281/zenodo.24686298.
   [ ] Still open: whether AMD GPU time was credits or paid (acknowledgement line in
   main.tex), and an optional email in the paper.
9. [x] Builds locally: 7 pages including references, so there is room for the
   Sentinel-1 section.

## Claims discipline (from the literature review)
- **Allowed:** "to our knowledge, the first published fused, matrix-core batched
  Hermitian eigensolver for InSAR phase linking, and the first phase-linking
  evaluation on AMD CDNA", with the search scope stated.
- **Not allowed:**
  - "world's first", or "first GPU phase linking" (dolphin/JAX exists);
  - calling BF16x3 FP32-accurate (it is TF32-class);
  - headline speedups against full-spectrum solvers without the
    partial-spectrum (`heevx`) and MAGMA comparisons next to them.
