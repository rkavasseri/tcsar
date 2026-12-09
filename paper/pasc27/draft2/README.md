# PASC27 draft 2

Independent conference revision of the December 9, 2026 draft, now incorporating
the completed Run 2 common-input/error-budget experiments and real Sentinel-1 run.
The compiled paper is ../draft2.pdf. This directory contains its editable LaTeX
source, reproducible generators and validation evidence. The original ../draft.pdf
and manuscript source remain preserved.

Build from the repository root:

    bash paper/pasc27/draft2/build.sh

Requirements: Python 3 with NumPy and Matplotlib; latexmk, acmart, pbalance and fonts;
Poppler pdfinfo. Build intermediates go under the operating system temporary
directory, in pdfs/tcsar-pasc27-draft2. The build regenerates all active tables and
the common-budget plot, then copies the compiled PDF to ../draft2.pdf.

The original library/resource measurements remain labeled MI325X/MI355X.
The new common-budget data are exclusively MI300X VF from source
f9c573b15e8e01792f19e6efa76c5f47246792a0, in:

    results/amd/tcsar-20261209172542/results/amd/
      tcsar-20261209172542_gfx942_20261209T1737Z_matched_low/
      tcsar-20261209172542_gfx942_20261209T1813Z_matched_moderate/
      tcsar-20261209172542_gfx942_20261209T1835Z_matched_real/

The generator verifies every p99 selection against all successful recorded candidates.
generated/run2_summary.json records source/report hashes, selected settings, errors,
timing dispersion, guard overhead and failures. The paper uses within-harness ratios
for the new campaign because timing conventions differ and the N=16 timing offset
against the standard benchmark remains unexplained. Strict-tail selections are not
treated as optimized comparisons. The older table_dolphin.tex, fig_time.pdf and its
generator remain historical, unreferenced assets.

See [the original review](../review-draft1.md) and
[the updated revision ledger](REVISION_NOTES.md). The manuscript uses ACM sigconf
for a PASC27 initial submission: at most 10 pages excluding references, a title
of at most 20 words and an abstract of at most 250 words.

The optional guard repairs the tested large-gap fixed-start failure. Its finite
eigenvalue margin does not certify arbitrary small-gap leading vectors.
[Validation instructions](validation/README.md) document both cases.
The new code/results and this manuscript are not yet included in the older public
Zenodo archive; updating the artifact release remains a submission task.
