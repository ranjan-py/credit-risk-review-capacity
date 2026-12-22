# Credit-risk screening under fixed review capacity

Somyaranjan Rout and Md. Haidar Sharif  
Version 0.1.0 · 22 December 2026

How many adverse outcomes can a model identify if two review teams have exactly the same number of slots? This package reproduces Tables 1–10 and Figures 1–3 of the study draft (main_v01) from four credit datasets. It includes a separate set of checks for the reported values.

With 40 slots for 200 German applicants, random forest identified 28 of the 60 bad credits and logistic regression identified 27. The paired 95% bootstrap interval for the difference was −4 to +5. The German holdout had already been examined, so this comparison is retrospective.

With 1,200 slots for 6,000 Taiwanese accounts, the counts were 680 and 653 defaults. The exact paired test gave p = 0.01323 and the Holm-adjusted value across four cohorts was 0.05293. At 600 slots the counts were 407 and 408. See [results by capacity](appendix/taiwan_capacity.csv) and [paired comparisons](verified/diagnostics/exact_tests.csv).

## Reproduce the checks

To check file integrity on macOS or Linux, run `shasum -a 256 -c SHA256SUMS` at the project root. Use Python 3.12 in a clean environment. Run the commands from the extracted project root. Both paths require assertions enabled and a new output directory. The programs use local input files. No data downloads are needed after environment setup.

~~~sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python replicate.py --quick --out run-check
python replicate.py --out run --jobs 2
python checks/overleaf.py run run-figures
~~~

On Windows use the virtual environment's Scripts/python.exe. The default is one job. The quick check recomputes queue rankings, exact tests, bootstrap intervals and manuscript comparisons from the shipped verification results without retraining. A full run starts with empty result and figure folders in a temporary copy. It uses the original German data, three external input files, historical prediction files and other archived references. The full run fits both models, repeats development selection and calibration, regenerates the figures, checks the companion notebook and exports the fold maps.

The full verification ran on macOS arm64 with Python 3.12.16. See verified/diagnostics/runtime.json. The numeric stack matches the December experiment. Figures used a second interpreter with ReportLab 4.4.10, Pillow 13.0.0 and pypdfium2 5.13.0. The original Taiwan budget script ran under NumPy 2.3.5. For that exact separation use the optional flags below with absolute interpreter paths. The one-environment requirements file uses the December numeric stack, includes the figure dependencies and uses NumPy 2.5.4 for the budget script. The new independent calculation with that NumPy version gave the same Taiwan intervals. Historical dependencies are in requirements_Dec11.txt and review/original/requirements.txt.

~~~sh
python replicate.py --out run-separated --jobs 4 --figure-python /path/to/plot/python --appendix-python /path/to/numpy235/python
~~~

## Evidence map

| Location | Contents |
| --- | --- |
| review/original | Original German analysis program, companion notebook, data, split, reference predictions and outputs. |
| review | December experiment scripts, archived inputs, outputs and figures. |
| appendix | Taiwan budget script and expected Table 7. The driver stages the new paired scores beside the script. |
| provenance/sources.csv | Dataset DOIs, source and mirror URLs, file lengths, SHA-256 values and mirrored Git object identifiers. |
| verified/results | Clean rerun of the revised study. Includes policy metrics, calibration, subgroup Wilson limits, resampling results, bootstrap draws and nested selections. |
| verified/folds | Main and ancillary validation indices. See the fold definitions below. |
| verified/diagnostics | Independent test arithmetic, table audit, score differences, seed-dependent checks, model defaults, calibration and nested predictions, runtime and logs. |
| verified/figures | Regenerated historical PDFs and PNGs. |
| overleaf | Vector PDFs in current order. Figure 1 has 16 extra points of right margin for the longest label. Figure 2 is reliability and Figure 3 is capacity sensitivity. |
| reference/manuscript_rows.json | Normalized printed data rows from the ten tables. Each array is one table. These rows serve only as expected values. |
| checks | New verification code. No paper values enter model training or decision selection. |

## Verification scope

The 61 printed data rows contain 352 numeric comparisons, including separate interval endpoints and both entries in a paired cell. All matched at the stated precision. See verified/diagnostics/table_cells.csv. Counts are checked as integers, and decimals use half of the last printed unit plus a small floating-point tolerance. The source for Table 5 is the development sample. Table 10 refers to a single queue per model with subgroup outcomes calculated afterward.

The new queue calculation in checks/independent.py uses sorted record indices, bootstrap multiplicities and integer combinations for the exact tests. It matches every German case bootstrap draw. The independent calibration check solves the logistic score equations and uses SciPy isotonic regression. checks/folds.py uses the original feature and estimator definitions, refits the nested candidates and checks all 45 recorded rows. These are separate computational checks by the study team on existing data. They do not establish independent third-party replication or prospective accuracy.

All German RF scores reproduced at stored precision. The maximum LR difference from November was 3.103e-7 or less. The Taiwan LR difference from the December archive was below 9.71e-9. Both score orderings and referral sets were unchanged. The file comparison log records differing PDF hashes because PDF metadata can vary. The decompressed page drawing commands and PNG files matched in the verification run. Lower-level numerical variation across platforms remains possible. Investigate any changed ordering or failed check before interpreting the results.

The full November twelve-pipeline search, imputation stress tests, feature selection and leave-one-out experiment have archived outputs. The complete November stack was not rerun. The December resampling implementation was compared with all 40 archived fold-level AP and ROC AUC pairs. The companion notebook's five Python cells ran headlessly with PNG readability checks. The original interval code was replayed on the archived predictions. To attempt the full historical run use a separate copy of review/original with its own dependencies and follow its README. Some historical dependency versions and the original Python patch were never recorded.

## Reading the folds and predictions

- In [splits.csv](verified/folds/splits.csv), source_row is a zero-based file position after any header. For Japan it corresponds to the Lisp subject number minus one. position describes order within a partition. The oof_fold column is 1–5 for development and zero for test.
- germany_inner_outer.csv has separate nested, calibration and target-encoding maps. Each outer validation row has inner_fold zero. In each outer training set, positive inner_fold numbers identify the inner validation partition. The rest of that outer training set fits the model. Repeated rows across folds are intentional.
- germany_original.csv maps the original five- and ten-fold schemes and the leave-one-out position. The fold maps were regenerated from the recorded recipes. German out-of-fold assignments and all four held-out sequences were checked against saved records.
- [paired_test.csv](verified/diagnostics/paired_test.csv) includes both scores, observed target and review flags for all primary queues. Germany and Taiwan have repayment outcomes with different definitions. Australia and Japan record historical decisions. The positive label in the anonymous Australian file follows the negative-class count. It does not establish default.
- The 10,000 German and 2,000 external case draws hold fitted scores and class counts fixed. Training sensitivity uses 300 different refits with a fixed test cohort. The five German Fisher comparisons and four cohort McNemar comparisons have separate Holm corrections. The unequal-threshold correctness test is separate again.

## Data and reuse

The data come from the UCI Machine Learning Repository and are attributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The donor files and the analysis mirrors are distinguished in provenance/sources.csv.

- Ulrike Grömping, South German Credit (2019), https://doi.org/10.24432/C5X89F. Reversed kredit and derived seven predictors.
- Ross Quinlan, Statlog Australian Credit Approval (1987), https://doi.org/10.24432/C59012. Label 0 is the target. Section 8 of the accompanying australian.doc describes the upstream substitutions. Its file extension is historical and its contents are plain text.
- Chiharu Sano, Japanese Credit Screening (1992), https://doi.org/10.24432/C5259N. Used the 125-subject credit.lisp fact blocks. Historical refusal is positive. The tenure fact is absent for s15. Expert rules are excluded.
- I-Cheng Yeh, Default of Credit Card Clients (2009), https://doi.org/10.24432/C55S3H. The mirror converts the spreadsheet to CSV. The target is next-month default.

Derived files add analysis labels, folds, predictions, flags and metrics. The original analysis and verification code is available under the [MIT License](LICENSE). The four source datasets and accompanying third-party materials retain their original terms. The software license does not cover those materials or the manuscript. Cite the relevant datasets and describe any changes when redistributing data.
