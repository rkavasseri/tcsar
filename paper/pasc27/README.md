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
- **Review:** single- or double-blind? Check the portal before deciding on
  anonymization and whether to make the repo public before review.

## Build
```
python3 figures/make_tables.py   # tables from ../../results and ../../tceig/results
latexmk -pdf main.tex            # needs acmart (TeX Live), or upload this folder to Overleaf
```

## Where the numbers come from
| Table | Source (raw JSON lines, committed) |
|---|---|
| `table_amd` (speed, all pipelines) | `results/amd/tcsar-mi325x_gfx942_20261129T1631Z_baselines/`, `results/amd/tcsar-mi355x_gfx950_20261129T1712Z_baselines/` (plus the dolphin run on AMD, when added) |
| `table_dolphin` (speed and accuracy vs dolphin) | AMD dolphin run (pending), `tceig/results/t4_dolphin_vs_fused_small.jsonl` |
| Register/occupancy study | `tceig/README.md`, `results/amd/tcsar-mi355x_gfx950_20261128T1548Z/`, `results/amd/tcsar-mi325x_gfx942_20261128T1742Z/` |

## Status and to-do before submission
1. [x] Skeleton: all sections, abstract (250 words), bib with VERIFY marks, generated tables.
2. [x] Baselines on AMD: MAGMA 2.10, hipSOLVER, rocSOLVER, on MI325X and MI355X.
3. [ ] dolphin on AMD (run in progress), then update the abstract numbers.
4. [ ] Figure 1 (kernel dataflow) and Figure 2 (time per pixel vs N).
5. [ ] Real-data row: one Sentinel-1 burst stack through dolphin vs `tceig`.
6. [ ] FP16x3 bound derivation (Accuracy section); register-study table.
7. [ ] Check every VERIFY entry in `refs.bib`.
8. [ ] Authors, ORCID iDs, AI-use statement, artifact DOI (Zenodo) and license.
9. [ ] Page budget: aim for 9.5 pages; move detail to the artifact README.

## Claims discipline (from the literature review)
- **Allowed:** "to our knowledge, the first published fused, matrix-core batched
  Hermitian eigensolver for InSAR phase linking, and the first phase-linking
  evaluation on AMD CDNA", with the search scope stated.
- **Not allowed:**
  - "world's first", or "first GPU phase linking" (dolphin/JAX exists);
  - calling BF16x3 FP32-accurate (it is TF32-class);
  - headline speedups against full-spectrum solvers without the
    partial-spectrum (`heevx`) and MAGMA comparisons next to them.
