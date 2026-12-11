# Interior Finishing Product Set Inference

Source code for the SL5 eight-project nested leave-one-project-out (LOPO) experiment on interior finishing product set inference.

## Public data release

- `inputs/sl-pr_4.0.csv` contains the original 28 column headers and **zero data rows**. No space records, feature values, or reference labels are distributed.
- `inputs/pr_unitprice_public.xlsx` is the supplied publication sample, copied without modification. Unit prices are masked with `*` or left blank. It replaces the original private price workbook.
- Original input files, trained models, caches, predictions, price ledgers, result tables, figures, logs, and archived baseline results are excluded because they may contain or reveal restricted information.

The public files describe the input structure. They do not reproduce the reported results on their own. Authorized local data and actual unit prices are required to run the full experiment. Masked prices are missing values, never zero prices.

All documentation, code comments, and user-facing messages are in English. Original-language sheet names, category identifiers, and legacy input-header aliases are retained where required for compatibility. The supplied sample also retains its original multilingual product descriptions.

## Experiment

Eight projects (A, B, C, D, E, G, H, J) each serve once as the outer test project. Inner validation leaves out one development project at a time. Preprocessing, model selection, semantic predictions, and lookup construction use the applicable training projects only.

The product stage evaluates 48 candidates per task and deployable group: Random Forest, Extra Trees, CatBoost, and LightGBM, with 12 configurations per family. Stage-one semantic prediction evaluates 24 candidates. The fractional candidate grid includes five feature sets, Raw/Log preprocessing, two parameter sets, and three weighting strategies; it is not a full Cartesian product. The code generates `protocol.json` and `tables/candidate_grid.csv` for an authorized local run.

| Group | Definition |
| --- | --- |
| G1 | Spatial and geometric features |
| G1-SL-opt | Spatial features and known SL prefixes; independently selected |
| G2 | Spatial features, known prefixes, and predicted SL/Ss semantics |
| G4 | Frozen G2 model with reference semantics substituted at test time; diagnostic only |
| Lookup | Training-side out-of-fold semantic lookup with hierarchical fallback |

The primary contrast is G2 versus G1-SL-opt. Product metrics include exact match, macro-F1, and Jaccard, summarized with equal project weights. Paired project bootstrap intervals use 10,000 resamples and seed 42; exploratory sign-flip tests use Holm adjustment across the four tasks. Cost analysis uses matched support and geometry-derived provisional quantities. These amounts are experimental scenarios, not actual quotations.

## Setup and local execution

Use Python 3.12. `scripts/requirements.txt` preserves the dependency versions declared by the supplied experiment package; the public release has not repeated model training.

```bash
python -m venv .venv
# Activate the environment for your operating system.
python -m pip install -r scripts/requirements.txt
python scripts/check_public_release.py
```

Before training, replace the header-only CSV **locally** with an authorized dataset using exactly the same columns. The code rejects the public empty template with an explicit message.

For cost analysis, provide authorized numeric unit prices locally in `inputs/pr_unitprice_public.xlsx`. Both the supplied English headers and the legacy private headers are accepted, including `Unit` and `Units`. The public sample omits `PriceItemCode`; it is left empty by the loader. To reproduce the original duplicate-billing-item exclusions, restore the authorized `PriceItemCode` column locally. Never invent billing codes or infer prices from the sample.

```bash
python scripts/run_lopo.py --workers 10
python scripts/analyze.py
python scripts/summarize_update.py
python scripts/plot_results.py
node scripts/build_workbook.mjs
python scripts/verify_results.py
python scripts/finalize.py
```

Workbook export additionally requires Node.js with `@oai/artifact-tool` available to the module loader. The Python pipeline writes CSV outputs independently of workbook export. On Windows, `scripts/run_local.ps1` accepts `-PythonPath`, `-NodePath`, and `-Workers`.

Generated artifacts and local replacements may contain restricted data. `.gitignore` excludes generated outputs and additional input files, but it cannot protect replacements of already tracked templates. Never commit private replacements. Run `python scripts/check_public_release.py` before sharing a checkout; it rejects changes to the reviewed public inputs. Only the reviewed public templates belong in a public release.

## Source layout

| File | Purpose |
| --- | --- |
| `scripts/run_lopo.py` | Nested project validation and model fitting |
| `scripts/experiment_core.py` | Candidate models, data loading, and metrics |
| `scripts/feature_pipeline.py` | Training-fitted geometric preprocessing |
| `scripts/src/preprocessing.py` | Parsing and label normalization |
| `scripts/src/price_matcher.py` | Price schema normalization and matching |
| `scripts/cost_analysis.py` | Quantity proxies and fixed price policy |
| `scripts/analyze.py` | Product, cost, correction, and case analyses |
| `scripts/summarize_update.py` | Candidate grid and selected-family summaries |
| `scripts/plot_results.py` | English figures from local analysis tables |
| `scripts/build_workbook.mjs` | Local result workbook export |
| `scripts/verify_results.py` | Reconciliation of local results |
| `scripts/finalize.py` | English local summary; no private-data packaging |
| `scripts/check_public_release.py` | Public input disclosure checks |

## Data availability

The source code is available in this repository. Owing to copyright restrictions, the underlying SL–Pr dataset and actual unit-price values are not publicly disclosed. A header-only dataset template and a unit-price sample with all price values masked are provided to document the input structure.

## Release validation

The release check verifies the exact dataset header, absence of dataset rows, masked unit-price cells, workbook provenance, and the absence of original outputs and models. Python sources are syntax-checked. Full model training and result reproduction require authorized private inputs and have not been performed for this public release.
