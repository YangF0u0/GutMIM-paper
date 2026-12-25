# GutMIM-paper

Experiment scripts, manuscript figures, and numerical source data accompanying GutMIM. This repository extends the [GutMIM Python package](https://github.com/YangF0u0/GutMIM); it is used directly from the source directory.

## Figures and source data

The PDFs in [`figures/manuscript/`](figures/manuscript/) are the figure files referenced by the manuscript. Their numerical plotting inputs are in [`figures/source_data/manuscript/`](figures/source_data/manuscript/). These files can be used independently of model training or cohort-data preparation.

[`manifests/manuscript_figures.tsv`](manifests/manuscript_figures.tsv) maps figures and panels to their data tables using repository-relative paths.

| Figure | Content |
| --- | --- |
| [Figure 1](figures/manuscript/fig01_gutmim_framework.pdf) | Framework and corpus composition |
| [Figure 2](figures/manuscript/fig02_representations.pdf) | Reconstruction, representations, ecological structure, and robustness |
| [Figure 3](figures/manuscript/fig03_disease_phenotyping.pdf) | Disease classification and transfer |
| [Figure 4](figures/manuscript/fig04_community_ecology.pdf) | Community development, composition, and interactions |
| [Figure 5](figures/manuscript/fig05_keystoneness.pdf) | Keystoneness and branch decomposition |
| [Figure 6](figures/manuscript/fig06_metabolism_and_fmt.pdf) | Metabolite associations and FMT |
| [Supplementary Figure 1](figures/manuscript/figS01_data_description.pdf) | Taxon counts and prevalence |
| [Supplementary Figure 2](figures/manuscript/figS02_ablation.pdf) | Branch and architecture comparisons |
| [Supplementary Figure 3](figures/manuscript/figS03_mtm_joint.pdf) | Taxonomy and joint reconstruction |
| [Supplementary Figure 4](figures/manuscript/figS04_embeddings.pdf) | Taxonomy and contextual embeddings |
| [Supplementary Figure 5](figures/manuscript/figS05_disease_distribution.pdf) | Disease counts and correlations |
| [Supplementary Figure 6](figures/manuscript/figS06_per_disease_auroc.pdf) | Per-disease classification performance |
| [Supplementary Figure 7](figures/manuscript/figS07_temporal_analysis.pdf) | Longitudinal analyses |
| [Supplementary Figure 8](figures/manuscript/figS08_metabolism_and_fmt_prediction.pdf) | Metabolite and FMT prediction performance |

Tables contain plotted observations, coordinates, scores, uncertainty intervals, and necessary grouping or ordering columns. Method names use the figure labels. Individual-level disease labels are summarized as counts for Supplementary Figure 5a. Framework diagrams are supplied as part of the figure PDFs.

CSV files use commas; TSV files use tabs. For example:

```python
import pandas as pd

coordinates = pd.read_csv(
    'figures/source_data/manuscript/fig02d_contextual_token_pca_coordinates.tsv',
    sep='\t',
)
associations = pd.read_csv(
    'figures/source_data/manuscript/fig06b_taxon_metabolite_associations.csv',
)
```

Both parts of Figure 3c include 13 methods, including P/A-LR. The lower panel evaluates 103 profiles using previously trained classifiers on samples excluded from the respective classifiers' training, without further training or threshold recalibration. Its sample-level F1 values and curve summary are included; repeated seeds are averaged within each sample before calculating means and confidence intervals across samples. Existing subset tables used by the task-specific plotters are retained under `figures/source_data/`.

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

## Configure your inputs

The configuration files under [`tasks/`](tasks/) define each experiment's required inputs and settings. Set input locations to files on your own machine. Paths may be absolute or relative to the directory passed with `--data-root`.

For example, copy [`tasks/metabolite_prediction/config.json`](tasks/metabolite_prediction/config.json) to `prism.json`. Set its `data_root` to a folder containing `microbiome_PRISM.csv`, `metabolome_PRISM.csv`, and `metabolome_annotation.csv`. Update these entries in the copied configuration, retaining the other task settings:

```json
{
  "data_root": "inputs/prism",
  "device": "cpu",
  "epochs": 80,
  "batch_size": 16
}
```

Then run from the repository root:

```bash
python run.py metabolite_prediction --mode regression \
  --model ../GutMIM/pretrained/gutmim \
  --data-root . --config prism.json --output results
```

The command prepares inputs, runs the experiment, and writes summaries under `results/metabolite_prediction/`. Input locations in a custom configuration are resolved against `--data-root`, rather than the configuration file's parent directory.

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

Classification and Keystoneness use task-specific preparation contracts and settings. Other tasks accept `--config` for input locations and settings. Raw cohort downloads alone are insufficient for analyses requiring fixed grouped splits, reference states, canonical tokens, or prepared case sets. Review the selected task's configuration and loader before substituting another cohort. For general pretraining, classification, or regression on new user data, use the GutMIM package APIs.

The default classification command runs all configured seeds. Selecting `--seed` writes per-seed predictions; aggregate after all required seeds finish using `--stage summarize`.

## Run follow-up analyses and plot

Use the same model, inputs, configuration, output directory, and seed for a fitted task and its follow-up analysis. Run `regression` before PRISM `associations`, `composition` before Gut15 `interactions`, `stage` before COCOA `transition`, and FMT `prediction` before `network` or `attention`.

Options include `--seed`, `--device`, `--epochs`, `--batch-size`, and `--learning-rate` for the general task scripts. Omitted options use the task defaults. `--stage prepare`, `--stage run`, and `--stage summarize` allow targeted execution; a normal command runs the complete chain.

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

Classification and Keystoneness plotters use the existing frozen subset tables. Other task plotters read new experiment summaries. The manuscript PDFs and complete curated source-data directory are available independently through the figure index.

## Validation and scope

The included synthetic checks validate software execution rather than paper performance. The Gut15 interaction runner still requires a complete rerun after its request-table interface change. Validation records are in [`manifests/remaining_runtime_checks.json`](manifests/remaining_runtime_checks.json).

```bash
python validation/check_manuscript_figures.py
python validation/check_plot_tables.py
```
