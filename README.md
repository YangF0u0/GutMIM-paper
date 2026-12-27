# GutMIM-paper

Experiment scripts, manuscript figures, and numerical source data accompanying GutMIM. This repository extends the [GutMIM Python package](https://github.com/YangF0u0/GutMIM); it is used directly from the source directory.

## Install dependencies for experiments

Install [Git LFS](https://git-lfs.com/) before cloning GutMIM to retrieve its complete model bundle. With the repositories side by side:

```bash
git clone https://github.com/YangF0u0/GutMIM.git
git clone https://github.com/YangF0u0/GutMIM-paper.git
python -m pip install ./GutMIM
cd GutMIM-paper
python -m pip install -r requirements.txt
```

Use the complete `pretrained/gutmim/` directory from GutMIM as the model input. Experiments additionally require the relevant cohort data and, where applicable, prepared inputs and fixed split manifests. These data are provided separately and are not downloaded by the experiment runner.

## Run an experiment

Pass input locations and training options directly on the command line. Data paths may be absolute
or relative to `--data-root`, which is the common base directory for your cohort files.
`--cohort-dir` selects a cohort folder within that base. For PRISM, place
`microbiome_PRISM.csv`, `metabolome_PRISM.csv`, and `metabolome_annotation.csv` in `inputs/prism/`:

```bash
python run.py metabolite_prediction --mode regression \
  --model ../GutMIM/pretrained/gutmim --data-root . \
  --cohort-dir inputs/prism --output results \
  --epochs 80 --batch-size 16 --learning-rate 0.0001 --device cpu
```

This prepares inputs, fits the model, and writes summaries under `results/metabolite_prediction/`.
Run `python run.py <task> --help` for that task's input paths and adjustable parameters.
No run configuration file is required. The defaults retain the manuscript's task settings and label axes.

## Choose a task

| Task | Example cohort | Required data | Main outputs / modes |
| --- | --- | --- | --- |
| `disease_classification` | PRIME | Abundances, disease labels, prepared model inputs, grouped folds | OOF disease probabilities; `--label-mode single` or `multilabel`; `--mode burden` |
| `disease_transfer` | ASD cohorts / PRIME | Prepared source and target inputs, subject or disease-transfer splits | Target-cohort probabilities and metrics; `cohort`, `disease` |
| `metabolite_prediction` | PRISM | Matched microbiome/metabolome matrices, feature annotations, optional subject map | Five-fold OOF predictions for 466 metabolites; `regression`, `associations` |
| `community_reconstruction` | Gut15 BHI | Membership and abundance observations, strain taxonomy, topology, assembly splits | Community compositions and directed responses; `composition`, `interactions` |
| `temporal_dynamics` | COCOA | Visit metadata, source counts, taxonomy, child splits, GMT reference | Joint development readouts, GMT states, transitions; `development`, `stage`, `transition` |
| `fmt_reassembly` | GutBugs | Genus abundances, recipient/donor metadata, treatment batches, follow-up visits | Held-out-batch predictions, networks, K/C decomposition; `prediction`, `network`, `attention` |
| `representation` | COCOA / SHIME / HMC | Abundances or prepared canonical tokens, selected profiles, ecological/technical cases | `embedding`, `context`, `reconstruction`, `ecology`, `robustness` |
| `keystoneness` | T2D progression | Abundances, five-class labels, clinical metadata | K/C scores, genus directions and branch contributions; optional `clinical` analysis |

Each task exposes its relevant input, training, and analysis parameters. Raw cohort downloads alone are insufficient for analyses requiring fixed grouped splits, reference states, canonical tokens, or prepared case sets. Use the task's `--help` and its loader to check the required input format before substituting another cohort. For general pretraining, classification, or regression on new user data, use the GutMIM package APIs.

The default classification command runs all configured seeds. Selecting `--seed` writes per-seed predictions; aggregate after all required seeds finish using `--stage summarize`.

## More task examples

PRIME classification uses prepared inputs and the fixed grouped splits. For multilabel training:

```bash
python run.py disease_classification --model ../GutMIM/pretrained/gutmim --data-root . \
  --prepared-inputs inputs/prime/prepared_inputs.pt \
  --split-manifest inputs/prime/split_manifest.json --evaluation-dir inputs/prime/evaluation \
  --epochs 20 --batch-size 8 --learning-rate 0.0001 --output results
```

Use `--label-mode single` with `--single-label-inputs`, `--single-label-splits`, and
`--single-label-tasks` for the single-label chain. Classification retains the fixed paper seed axis;
use `--seed 42` to run one seed, then summarize after the other required seeds finish.

The T2D progression cohort produces a five-class fitted classifier and Keystoneness scores:

```bash
python run.py keystoneness --model ../GutMIM/pretrained/gutmim --data-root . \
  --abundance inputs/t2d/asv_table.csv --labels inputs/t2d/label.csv \
  --clinical inputs/t2d/metadata.csv --biosample inputs/t2d/biosample_metadata.csv \
  --epochs 40 --batch-size 16 --learning-rate 0.00005 --output results
```

Other task inputs can be selected in the same way:

```bash
# ASD transfer: prepared cohort inputs and fixed subject splits in this directory.
python run.py disease_transfer --mode cohort --model ../GutMIM/pretrained/gutmim \
  --data-root . --cohort-source inputs/asd_transfer --source-cohort PRJEB27306 \
  --target-cohort PRJEB42687 --output results

# Gut15 BHI: observed community compositions, strain taxonomy, topology, and assembly splits.
python run.py community_reconstruction --mode composition --model ../GutMIM/pretrained/gutmim \
  --data-root . --abundance inputs/bhi/abundance.csv --taxonomy inputs/bhi/taxonomy.csv \
  --topology inputs/bhi/phylogeny.json --split-table inputs/bhi/assembly_split_seed42.tsv --output results

# COCOA: prepared visit tables, source taxonomy, fixed child split, and GMT reference labels.
python run.py temporal_dynamics --mode development --model ../GutMIM/pretrained/gutmim \
  --data-root . --prepared-root inputs/cocoa --state-labels inputs/cocoa/gmt_reference.csv \
  --split-manifest inputs/cocoa/subject_split_seed42.json --output results

# GutBugs: genus abundances and recipient/donor follow-up metadata.
python run.py fmt_reassembly --mode prediction --model ../GutMIM/pretrained/gutmim \
  --data-root . --cohort-dir inputs/gutbugs --output results

# COCOA abundance profiles: sample representations.
python run.py representation --mode embedding --model ../GutMIM/pretrained/gutmim \
  --data-root . --abundance inputs/cocoa/abundance.csv --sample-column Sample --output results
```

To check dependencies and inputs, use `python check_inputs.py --task <task>` with the same
task parameters, `--data-root`, and `--model-dir`. This checks availability without fitting a model.

## Run follow-up analyses and plot

Use the same model, inputs, parameters, output directory, and seed for a fitted task and its follow-up analysis. Run `regression` before PRISM `associations`, `composition` before Gut15 `interactions`, `stage` before COCOA `transition`, and FMT `prediction` before `network` or `attention`.

Options include `--seed`, `--device`, `--epochs`, `--batch-size`, and `--learning-rate` for tasks that fit models. Omitted options use the task defaults. `--stage prepare`, `--stage run`, and `--stage summarize` allow targeted execution; a normal command runs the complete chain.

R with `ggplot2` and `svglite` is required for the included task plotters:

```bash
python run.py metabolite_prediction --stage plot --mode regression --output results
```

The disease-burden plot can be redrawn directly from the included source data, including P/A-LR:

```bash
python run.py disease_classification --mode burden --output results
python run.py disease_classification --stage plot --mode burden --output results
```

To summarize your own saved label predictions, without training or prediction, run the existing burden analysis and then plot its output:

```bash
python run.py disease_classification --mode burden --input saved_predictions.tsv --output results
python run.py disease_classification --stage plot --mode burden --output results
```

The input table requires `method`, `seed`, `sample_id`, `label`, `y_true`, and `prediction`, with every configured label and seed for each sample in `tasks/disease_classification/inputs/burden_samples.tsv`.

Classification and Keystoneness plotters read the included source-data tables. Other task plotters read new experiment summaries. Schematic panels have no data-table requirement; their image is included in the corresponding PNG.

## Validation and scope

The included checks validate interfaces and assets. Synthetic integration scripts are provided separately; these checks do not establish paper performance.

```bash
python validation/check_figures.py
```


## Current manuscript figures

The single figure set contains six main figures and nine supplementary figures.
Figure S2 is model configuration selection; Figure S3 is pretraining corpus sensitivity.
The former supplementary figures S3–S8 are now S4–S9. The panel-to-image and direct
numerical-table mapping is in [manifests/figures.tsv](manifests/figures.tsv).
The PNGs and source tables follow the current manuscript plotting inputs; experiment
outputs are generated separately by the task commands above.

The current S2 and S3 plotting code can redraw PNGs directly from the included source data:

```bash
Rscript figures/scripts/model_selection.R outputs
Rscript figures/scripts/corpus_sensitivity.R outputs
```

These renderers use base R with a Cairo-enabled PNG device, write to the selected output
directory, and do not train a model or recompute evaluation metrics. Labels and bubble
styles match the manuscript panels; there is no rank legend.

- [S2: model configuration selection](figures/figS02_model_selection.png)
- [S3: corpus sensitivity](figures/figS03_data_ablation.png)
