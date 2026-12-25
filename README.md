# GutMIM-paper

This repository extends the [GutMIM Python package](https://github.com/YangF0u0/GutMIM) with the paper's cohort-specific experiments and R plotting code. It is a collection of directly runnable scripts, not a separately installed package.

## Setup

Install GutMIM first. With the two repositories side by side, run from this directory:

```bash
python -m pip install ../GutMIM -r requirements.txt
```

Retrieve the complete `pretrained/gutmim/` bundle from GutMIM using Git LFS. Cohort data and frozen prepared inputs are supplied separately. In the examples below, replace `MODEL` with that bundle directory and `DATA` with the directory containing the cohort inputs. Neither environment variables nor a job scheduler are required.

## Run an experiment

```bash
python run.py disease_transfer --model MODEL --data-root DATA --output results
```

One command prepares inputs, runs the task, and summarizes its results. Files are written to `results/disease_transfer/`; the default is `outputs/<task>/` under this repository. Original data, frozen splits, and the plotting tables under `figures/source_data/` are preserved.

The general task scripts accept `--mode`, `--seed`, `--device cpu` or `--device cuda`, `--epochs`, `--batch-size`, `--learning-rate`, and `--config`. Use `--config` to select other input files or task settings. Paper defaults are used when options are omitted. Classification and Keystoneness training settings are in their task configurations.

## Disease classification: PRIME

Use PRIME abundances/labels under `data/evaluation/PRIME_multilabel/`, prepared inputs under `downstream/disease_phenotyping/multilabel_classification/`, and the frozen grouped splits under `data/eval_data/`. The default command runs all configured seeds and produces grouped OOF probabilities and summaries. Multilabel macro AUROC includes all ten labels; single-label evaluation uses the seven eligible diseases.

```bash
python run.py disease_classification --model MODEL --data-root DATA
python run.py disease_classification --model MODEL --data-root DATA --label-mode single
# After multilabel predictions are available:
python run.py disease_classification --data-root DATA --mode burden
```

Burden analysis uses the frozen 103-sample selection, averages seeds within each sample, then calculates stratum means and confidence intervals. For an individual classification seed, add `--seed 42`; this saves per-seed predictions. Aggregate after all configured seeds finish with `python run.py disease_classification --data-root DATA --stage summarize`.

## Disease transfer: ASD cohorts and PRIME

The default ASD example transfers PRJEB27306 to PRJEB42687 using the frozen subject splits under `downstream/disease_phenotyping/cross_cohort_transfer/`. The PRIME example uses the SIBO-to-IBS split under `downstream/disease_phenotyping/cross_disease_transfer/`. These produce target probabilities, AUROC, and balanced accuracy. Cohort transfer uses a source-validation balanced-accuracy threshold; cross-disease transfer uses source-validation F1.

```bash
python run.py disease_transfer --model MODEL --data-root DATA --mode cohort
python run.py disease_transfer --model MODEL --data-root DATA --mode disease
```

Select another frozen cohort split or disease pair in the task configuration.

## Metabolite prediction: PRISM

Provide `microbiome_PRISM.csv`, `metabolome_PRISM.csv`, and `metabolome_annotation.csv` under `data/evaluation/PRISM_NLIBD/`. Five-fold GroupKFold produces OOF predictions for 155 samples and 466 annotated metabolites, with CLR calculated over all 8,848 peaks. Associations use genus vectors from one corresponding held-out fold, unbiased squared distance correlation, and co-occurrence branch sensitivity.

```bash
python run.py metabolite_prediction --model MODEL --data-root DATA --mode regression
python run.py metabolite_prediction --model MODEL --data-root DATA --mode associations
```

## Community reconstruction: Gut15 BHI

Provide BHI abundances, strain taxonomy, phylogenetic topology, and frozen assembly splits under `data/evaluation/Gut15/PRJEB72096/` and `downstream/community_ecology/steady_state_prediction/`. Membership-only prediction disables the abundance branch and uses the native composition and phylogeny losses. Interaction responses add a source to unmeasured backgrounds, reclose over retained members, and normalize directed responses across richness strata.

```bash
python run.py community_reconstruction --model MODEL --data-root DATA --mode composition
python run.py community_reconstruction --model MODEL --data-root DATA --mode interactions
```

The interaction request-table interface has been corrected; its complete rerun remains pending. Existing validation status is recorded in `manifests/remaining_runtime_checks.json`.

## Longitudinal analysis: COCOA

Provide prepared counts, metadata, taxonomy, child splits under `downstream/community_ecology/longitudinal_development/inputs/cocoa/`, and the shared GMT reference under `downstream/community_ecology/gmt_reference/`. Development predicts eight joint age-by-AD classes. Microbiome age and calibrated clinical readouts use the native subject OOF protocol. Transitions reuse the GMT model for adjacent observed visits.

```bash
python run.py temporal_dynamics --model MODEL --data-root DATA --mode development
python run.py temporal_dynamics --model MODEL --data-root DATA --mode stage
python run.py temporal_dynamics --model MODEL --data-root DATA --mode transition
```

## FMT reconstruction: GutBugs

Provide `gutbugs_metaphlan_table.tsv` and `gutbugs_sampledata.tsv` under `data/evaluation/GutBugs/`. Leave-treatment-batch-out prediction uses recipient baseline and matched donor input, with a dual abundance/embedding head. The default TF36 case supplies observed donor-pool, baseline, and week-26 MAM networks, plus baseline/week-6/week-26 P/B attention decomposition.

```bash
python run.py fmt_reassembly --model MODEL --data-root DATA --mode prediction
python run.py fmt_reassembly --model MODEL --data-root DATA --mode network
python run.py fmt_reassembly --model MODEL --data-root DATA --mode attention
```

## Representation analysis

`embedding` uses COCOA abundances by default. `context` uses the manuscript's frozen cross-source sample/target table and canonical token shards. `reconstruction` evaluates native MTM/MAM/joint masks on the frozen validation tokens. `ecology` evaluates locked independent-unit neighborhoods including SHIME; `robustness` evaluates paired perturbation and assay views including HMC.

```bash
python run.py representation --model MODEL --data-root DATA --mode embedding
python run.py representation --model MODEL --data-root DATA --mode context
python run.py representation --model MODEL --data-root DATA --mode reconstruction
python run.py representation --model MODEL --data-root DATA --mode ecology
python run.py representation --model MODEL --data-root DATA --mode robustness
```

## Keystoneness: T2D progression

Provide abundances, five-class labels, and clinical metadata under `data/evaluation/T2D_progression/PRJNA541332/`. Outputs include sample/taxon K/C, genus phenotype directions, three-branch decomposition, and glucose-AUC associations.

```bash
python run.py keystoneness --model MODEL --data-root DATA
python run.py keystoneness --data-root DATA --mode clinical
```

## Draw figures

R with `ggplot2` and `svglite` is needed only for plotting. Use the same output directory as the experiment:

```bash
python run.py metabolite_prediction --stage plot --mode regression --output results
python run.py disease_classification --stage plot --output results
```

Classification and Keystoneness plot their frozen paper tables. Other tasks plot newly generated summaries. Method names already match the figures; plotting tables contain the identifiers, features, groups, and metrics needed for drawing.

For targeted work, `--stage prepare`, `--stage run`, and `--stage summarize` are optional. They are not required for a normal complete run. `python check_inputs.py --task representation --mode context --data-root DATA --model-dir MODEL` checks inputs without starting an experiment.

## Developer checks

```bash
python validation/smoke.py --model-dir MODEL
python validation/remaining_smoke.py --model-dir MODEL --tasks representation --modes context
python validation/check_response.py
python validation/check_plot_tables.py
```

The synthetic checks use small random models and public frozen priors. They do not reproduce paper performance. Use `--model-dir` to select the model bundle for synthetic checks.
