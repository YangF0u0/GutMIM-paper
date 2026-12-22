# GutMIM-paper usage examples

Running these experiments requires the existing GutMIM research source tree (including `model/`), frozen priors, model weights, and the relevant cohort data.
Place this repository at `GutMIM-paper/` under the research project root to reuse the existing data and model assets.

Start each example from this repository's root directory. Install the Python dependencies in your chosen environment and select its Python executable:

```bash
python -m pip install -r requirements.txt
export PAPER_PYTHON="$(command -v python)"
```

Before submitting a task, check its dependencies and inputs with `python check_inputs.py --task disease_transfer` (replace the task name as needed).

Original data and experiment directories stay in place; new results are written to each task's `outputs/` directory.
Disease transfer and longitudinal analysis reuse existing prepared inputs and splits.
The six additional task scripts run preparation, computation, and summarization sequentially after submission.

## Disease classification: PRIME

Use microbiome abundances and disease labels from `data/evaluation/PRIME_multilabel/`
to obtain sample-level disease probabilities, out-of-fold (OOF) predictions, and classification metrics. Single-label classification uses the existing single-label prepared inputs.

```bash
cd tasks/disease_classification
mkdir -p logs
for seed in 42 43 44; do
  PAPER_SEED=$seed PAPER_LABEL_MODE=multilabel sbatch submit.slurm
done
```

For single-label classification, replace `multilabel` with `single`. After all three seeds finish, summarize the results:

```bash
sbatch --output=logs/summary_%j.out --error=logs/summary_%j.err \
  --wrap='"$PAPER_PYTHON" ../../run.py summarize --task . --label-mode multilabel'
```

Results are written to `outputs/models/` and `outputs/tables/`.
After multilabel prediction finishes, run `PAPER_SEED=42 sbatch submit.slurm --mode burden`
to summarize precision, recall, and F1 by disease burden in `outputs/burden/`.

## Disease transfer: ASD cohorts and PRIME

The default cohort example trains on ASD cohort PRJEB27306 and transfers to PRJEB42687,
producing target-cohort ASD probabilities, AUROC, and balanced accuracy. Data reside in `data/evaluation/ASD_cohorts/`.
The cross-disease example reuses existing PRIME splits, with SIBO to IBS as the default transfer pair.

```bash
cd tasks/disease_transfer
mkdir -p logs
sbatch submit.slurm --mode cohort --seed 42
sbatch submit.slurm --mode disease --seed 42
```

## Metabolite prediction: PRISM

Use `microbiome_PRISM.csv`, `metabolome_PRISM.csv`, and the annotation table
in `data/evaluation/PRISM_NLIBD/` to obtain metabolite predictions and regression errors.
After fitting, calculate distance-correlation associations between microbiome representations and metabolites.

```bash
cd tasks/metabolite_prediction
mkdir -p logs
sbatch submit.slurm --mode regression --seed 42
# After the preceding job finishes:
sbatch submit.slurm --mode associations --seed 42
```

## Community reconstruction: Gut15 BHI

Use community membership, abundance, and strain taxonomy tables in `data/evaluation/Gut15/PRJEB72096/`
to predict community composition and calculate Bray–Curtis error. After fitting, remove community members to obtain an interaction-response table.

```bash
cd tasks/community_reconstruction
mkdir -p logs
sbatch submit.slurm --mode composition --seed 42
# After the preceding job finishes:
sbatch submit.slurm --mode interactions --seed 42
```

## Longitudinal analysis: COCOA

Use longitudinal microbiome and participant information from `data/evaluation/COCOA/PRJEB41351/`,
together with existing prepared inputs, subject splits, and GMT reference states, to predict age and phenotype, predict GMT states, or summarize transitions between adjacent visits.

```bash
cd tasks/temporal_dynamics
mkdir -p logs
sbatch submit.slurm --mode development --seed 42
sbatch submit.slurm --mode stage --seed 42
sbatch submit.slurm --mode transition --seed 42
```

## FMT reconstruction: GutBugs

Use `gutbugs_metaphlan_table.tsv` and `gutbugs_sampledata.tsv` in `data/evaluation/GutBugs/`
to match recipients with donors and predict follow-up community composition.
After fitting, extract MAM removal-response networks and K/C attention decompositions.

```bash
cd tasks/fmt_reassembly
mkdir -p logs
sbatch submit.slurm --mode prediction --seed 42
# After the preceding job finishes, run each analysis separately:
sbatch submit.slurm --mode network --seed 42
sbatch submit.slurm --mode attention --seed 42
```

## Representation analysis: COCOA example

Use the existing COCOA abundance table to obtain sample embeddings, PCA coordinates, and gate weights.
Additional modes extract contextual token representations, reconstruct individually masked tokens, and assess representation stability under abundance perturbations.

```bash
cd tasks/representation
mkdir -p logs
sbatch submit.slurm --mode embedding --seed 42
sbatch submit.slurm --mode context --seed 42
sbatch submit.slurm --mode reconstruction --seed 42
sbatch submit.slurm --mode robustness --seed 42
```

## Keystoneness: T2D progression cohort

Use abundances, five-class phenotype labels, and clinical information from `data/evaluation/T2D_progression/PRJNA541332/`
to obtain sample/taxon K/C scores, genus-level phenotype directions, and three-branch decompositions.

```bash
cd tasks/keystoneness
mkdir -p logs
sbatch submit.slurm
# After scoring finishes, calculate glucose AUC associations and phenotype-specific detection rates:
sbatch submit.slurm --mode clinical
```

## View results and plot

The six additional tasks write results to `outputs/<mode>/seed_42/`:
`predictions.tsv` contains predictions and `metrics.tsv` contains metrics. Associations, networks, embeddings, and other outputs use descriptive filenames.
Plot the current results from the relevant task directory, for example:

```bash
Rscript plot.R regression 42
```

Replace `regression` with the current task mode to generate `results.pdf` in the same result directory.
For the original disease classification and Keystoneness tasks, `Rscript plot.R` redraws frozen source tables; plotting requires the R packages `ggplot2` and `svglite`.
For the additional tasks, adjust training with `--epochs`, `--batch-size`, `--learning-rate`, and `--device` as needed.
Use `--config` to select a task-specific JSON configuration when changing datasets or cohorts.

## Synthetic data check

```bash
cd validation
mkdir -p logs
sbatch remaining_submit.slurm
```

The validation report is written to `manifests/remaining_runtime_checks.json`; synthetic data, models, and results are removed automatically.
This check uses a small randomly initialized model with the existing frozen priors; it does not train on real cohorts.

Plotting tables contain only identifiers, groups, and plotted metrics. Method labels are already the figure labels; no renaming is required in R. Colors are kept separately in `manifests/plot_methods.tsv`.

The multilabel macro plot uses all ten disease labels. FMT removal responses use the signed, renormalized difference `(u - v) / (u + v)`.
