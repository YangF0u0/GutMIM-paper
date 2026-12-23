# GutMIM-paper

Paper experiment code and frozen plotting tables for [GutMIM](https://github.com/YangF0u0/GutMIM). All model code comes from the public GutMIM package; no private research Python source is required.

## Setup and execution

Clone GutMIM and GutMIM-paper side by side. From this repository:

```bash
git -C ../GutMIM lfs pull
python -m pip install ../GutMIM -r requirements.txt
export GUTMIM_MODEL_DIR="$(cd ../GutMIM/pretrained/gutmim && pwd)"
export GUTMIM_DATA_ROOT=/path/to/cohort-inputs
export PAPER_PYTHON="$(command -v python)"
```

The public model bundle corresponds to the manuscript-selected training step 64,000. Cohort datasets are supplied separately. Each task's `config.json` contains input paths relative to `GUTMIM_DATA_ROOT`; absolute paths also work. Frozen splits and prepared inputs are data dependencies, not Python source dependencies.

Every task follows **prepare → run → summarize → plot**. Its Slurm script runs the first three stages. Submit from the script directory after creating `logs/`. To run stages directly on a compute node, for example:

```bash
python run.py prepare --task tasks/metabolite_prediction --mode regression
python run.py run --task tasks/metabolite_prediction --mode regression
python run.py summarize --task tasks/metabolite_prediction --mode regression
```

Before submission, run `python check_inputs.py --task metabolite_prediction --mode regression`. Use `--config` for different inputs/settings. The six general task runners accept `--seed`, `--device`, `--epochs`, `--batch-size`, and `--learning-rate` where applicable. Omitted values retain paper defaults.

## Disease classification: PRIME

Use PRIME abundances and labels in `data/evaluation/PRIME_multilabel/`, the prepared inputs in `downstream/disease_phenotyping/multilabel_classification/`, and grouped splits in `data/eval_data/`. The native label-wise attention classifier produces grouped five-fold OOF predictions with validation-only thresholds. Multilabel macro AUROC includes all ten labels; single-label evaluation uses the seven eligible diseases.

```bash
cd tasks/disease_classification
mkdir -p logs
for seed in 42 43 44; do
  PAPER_SEED=$seed PAPER_LABEL_MODE=multilabel sbatch submit.slurm
done
# Use PAPER_LABEL_MODE=single for single-label classification.
```

After all seeds finish, summarize with `python ../../run.py summarize --task . --label-mode multilabel`. Run `PAPER_SEED=42 sbatch submit.slurm --mode burden` after all multilabel seeds finish. `inputs/burden_samples.tsv` supplies the fixed 103-sample selection. Scores are averaged across seeds within each sample before burden-stratum means and normal 95% confidence intervals are calculated.

## Disease transfer: ASD cohorts and PRIME

The default ASD example transfers PRJEB27306 to PRJEB42687 using prepared subject splits in `downstream/disease_phenotyping/cross_cohort_transfer/`. `cohort_scope`, `source_cohort`, and `target_cohort` can select a single-cohort, leave-one-cohort-out, or within-cohort split. The threshold maximizes source-validation balanced accuracy.

The PRIME example uses the SIBO-to-IBS `same_high` split in `downstream/disease_phenotyping/cross_disease_transfer/`. Its threshold maximizes source-validation F1; `pair_id` selects another frozen pair.

```bash
cd tasks/disease_transfer
mkdir -p logs
sbatch submit.slurm --mode cohort --seed 42
sbatch submit.slurm --mode disease --seed 42
```

## Metabolite prediction: PRISM

Provide `microbiome_PRISM.csv`, `metabolome_PRISM.csv`, and `metabolome_annotation.csv` under `data/evaluation/PRISM_NLIBD/`. Five-fold GroupKFold produces OOF predictions for all 155 samples and 466 annotated metabolites. CLR is calculated over all 8,848 peaks before selecting annotated targets. Fine-tuning uses the native linear MSE head.

```bash
cd tasks/metabolite_prediction
mkdir -p logs
sbatch submit.slurm --mode regression --seed 42
# After fitting:
sbatch submit.slurm --mode associations --seed 42
```

Associations use genus vectors from one corresponding held-out fold: 31 samples with the default sample-as-subject mapping. `association_fold` selects the fold. Outputs include unbiased squared distance correlation and co-occurrence branch sensitivity; training-fold samples do not enter the association analysis.

## Community reconstruction: Gut15 BHI

Provide BHI abundances, named strain taxonomy, phylogenetic topology, and frozen assembly splits under `data/evaluation/Gut15/PRJEB72096/` and `downstream/community_ecology/steady_state_prediction/`. Membership-only prediction disables the abundance branch and uses cross entropy, Bray–Curtis loss, and the native phylogenetic regularizer. Validation Bray–Curtis selects the checkpoint.

```bash
cd tasks/community_reconstruction
mkdir -p logs
sbatch submit.slurm --mode composition --seed 42
# After fitting:
sbatch submit.slurm --mode interactions --seed 42
```

Interactions add the source to unmeasured backgrounds containing the target. Predictions are reclosed over the original background, scored as `(u - v) / (u + v)`, averaged within/across richness strata, then divided by the source's RMS over nonself targets.

## Longitudinal analysis: COCOA

Provide source counts, metadata, taxonomy, and child splits under `downstream/community_ecology/longitudinal_development/inputs/cocoa/`, plus the shared GMT reference under `downstream/community_ecology/gmt_reference/`. Development predicts eight joint age-by-AD classes from the current microbiome. Microbiome age uses normalized probabilities over the four non-AD classes. Training-child OOF predictions supply healthy calibration; clinical readouts use outer-training children only. GMT classification and adjacent-observed-visit transitions share the frozen reference and child split.

```bash
cd tasks/temporal_dynamics
mkdir -p logs
sbatch submit.slurm --mode development --seed 42
sbatch submit.slurm --mode stage --seed 42
# After stage finishes, reuse its model:
sbatch submit.slurm --mode transition --seed 42
```

## FMT reconstruction: GutBugs

Provide `gutbugs_metaphlan_table.tsv` and `gutbugs_sampledata.tsv` under `data/evaluation/GutBugs/`. Each treatment batch is held out in turn. Inputs are recipient baseline and the matched donor pool. Follow-up composition and frozen teacher embedding are training labels; the dual head uses KL plus scaled embedding MSE.

```bash
cd tasks/fmt_reassembly
mkdir -p logs
sbatch submit.slurm --mode prediction --seed 42
# After prediction finishes:
sbatch submit.slurm --mode network --seed 42
sbatch submit.slurm --mode attention --seed 42
```

The default TF36 case uses its held-out-batch model for observed donor-pool, recipient-baseline, and week-26 MAM networks. P/B K/C decomposition uses baseline, week 6, and week 26 from the same model. `case_participant` and `focal_genera` select another eligible case.

## Frozen representations: validation reconstruction, SHIME and HMC

`embedding` and `context` use the configured abundance table (COCOA by default) and return sample or contextual taxon vectors. `reconstruction` uses the frozen validation token manifest under `tokens/builds/silva_identity/`, deterministic native MTM/MAM masks, and independent single-target joint views. It reports native losses and filtered complete-path top-k accuracy.

For the manuscript context panels, supply the frozen selected profiles as the configured abundance table or an `input_bundle`; the default COCOA input is a general extraction example.

`ecology` uses prepared ecological cases including SHIME, retaining the fixed candidate neighborhoods that exclude the same independent unit. `robustness` uses prepared technical cases, including paired taxonomy and measured HMC assay views. Abundance noise and dropout are applied before top-512 selection. Stability is separated by independence group.

```bash
cd tasks/representation
mkdir -p logs
sbatch submit.slurm --mode embedding
sbatch submit.slurm --mode context
sbatch submit.slurm --mode reconstruction
sbatch submit.slurm --mode ecology
sbatch submit.slurm --mode robustness
```

## Keystoneness: T2D progression

Provide abundances, five-class phenotype labels, and clinical information under `data/evaluation/T2D_progression/PRJNA541332/`. The full-cohort classifier supplies sample/taxon K/C, genus phenotype directions, and the native direction-aligned three-branch decomposition.

```bash
cd tasks/keystoneness
mkdir -p logs
sbatch submit.slurm
# After scoring:
sbatch submit.slurm --mode clinical
```

## Outputs and synthetic checks

Existing paper tables remain in `figures/source_data/`. New runs write under each task's ignored `outputs/` directory. Plot tables contain the identifiers, features, groups, and metrics needed for drawing. Method names already match the figures; colors are in `manifests/plot_methods.tsv`.

From a task directory, run `Rscript plot.R MODE SEED` for new outputs, or `Rscript plot.R` for frozen classification/Keystoneness tables. Plotting requires R with `ggplot2` and `svglite`.

Synthetic checks use small random models with public frozen priors. They verify execution, held-out coverage, checkpoint restoration, response direction, and table schemas. They do not retrain real cohorts or reproduce paper metrics:

```bash
cd validation
mkdir -p logs
sbatch submit.slurm
sbatch remaining_submit.slurm
```

Reports are written under `manifests/`. Temporary synthetic data and models are removed automatically.

The Gut15 interaction request-table interface has been simplified after a synthetic-check failure. Its end-to-end rerun remains pending; other validated modes are listed in `manifests/remaining_runtime_checks.json`.
