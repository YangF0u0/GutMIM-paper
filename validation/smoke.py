"""Validate the paper pilots on synthetic cohorts in an automatically removed copy."""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot(root):
    return {p.relative_to(root).as_posix(): digest(p) for p in root.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts
            and "outputs" not in p.parts and "logs" not in p.parts
            and p.name != "runtime_checks.json"}


def validate(paper, research, work, include_plots=False):
    import numpy as np
    import pandas as pd
    import torch

    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "2")))
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    clone = work / "paper"
    shutil.copytree(paper, clone, ignore=shutil.ignore_patterns("outputs", "logs", "__pycache__"))
    fixture = work / "research"
    fixture.mkdir()
    (fixture / "model").symlink_to(research / "model", target_is_directory=True)
    os.environ["GUTMIM_RESEARCH_ROOT"] = str(fixture)
    sys.path.insert(0, str(clone))
    from common import model as cm
    from common.io import invoke

    # Read only frozen priors and vocabulary; never load a cohort or trained weight.
    contract = json.loads((research / "downstream/keystoneness_mechanisms/config/model_contract.json").read_text())
    pool = cm.TaxonomyPool.load(research / contract["taxonomy_pool_manifest"])
    vocab = cm.TaskVocabulary.load(research / contract["data_task_vocabulary"])
    co = torch.load(research / contract["cooccurrence_asset"], map_location="cpu", weights_only=False)
    cfg = cm.ModelConfig(**contract["model_configuration"])
    cfg = dataclasses.replace(cfg, d_model=32, num_layers=1, num_heads=2,
                              intermediate_size=64, dropout=0, gate_hidden_dim=16, gate_dropout=0)
    base = cm.GutTUMPretrainModel(
        cfg, pool_manifest=str(research / contract["taxonomy_pool_manifest"]),
        taxonomy_asset=str(research / contract["taxonomy_asset"]),
        data_task_vocabulary=str(research / contract["data_task_vocabulary"]),
        cooccurrence_asset=str(research / contract["cooccurrence_asset"]),
        cooccurrence_corpus=str(research / contract["cooccurrence_corpus_manifest"]))
    context = dict(root=research, contract=contract, config=cfg, base_state=base.state_dict(),
                   pool=pool, resolver=cm.TaxonomyResolver(pool), vocabulary=vocab,
                   cooccurrence_map={str(k): i + 1 for i, k in enumerate(co["data_taxon_keys"])},
                   cooccurrence_available={i + 1 for i, v in enumerate(co["available"][1:].tolist()) if v},
                   model_asset_source="synthetic random initialization",
                   model_asset_sha256="synthetic random initialization")
    cm.load_task_context = lambda *a, **kw: context
    from tasks.keystoneness._impl.names import qualify_genus_name
    features, genera = [], set()
    for key, path in vocab.data_path_by_key.items():
        levels = vocab.level_ids(key)
        if len(path) != 6 or len(levels) != 6 or not int(levels[5]):
            continue
        gid = int(levels[5])
        if gid in genera or not qualify_genus_name(f"genus:{gid}", gid, path[-1]).qualified:
            continue
        text = "; ".join(f"{prefix}__{name}" for prefix, name in zip("dpcofg", path))
        resolved = context["resolver"].resolve_text(text, source="SILVA", feature_key="synthetic")
        if str(resolved.data_taxon_key) != str(key):
            continue
        features.append(text)
        genera.add(gid)
        if len(features) == 20:
            break
    assert len(features) == 20, "need twenty distinct named registered genera"
    samples = [f"synthetic_sample_{i}" for i in range(30)]
    units = [f"synthetic_subject_{i}" for i in range(30)]
    counts = rng.integers(5, 100, size=(30, 20)).astype(float)
    counts *= 1 + np.arange(30)[:, None] % 5 * np.linspace(0.02, 0.5, 20)[None, :]
    records, _ = cm.encode_taxonomy_table(samples, features, counts, "synthetic", context)
    print("fixture_ready: samples=30 genera=20 model_width=32 layers=1", flush=True)

    # Exercise the actual raw-table preparation and complete keystoneness chain.
    from tasks.keystoneness import pipeline as kp
    from tasks.keystoneness._impl import model as km, prepare_impl, training as kt, scoring as ks
    km.project_context = kt.project_context = ks.project_context = lambda: context
    data = fixture / "data/evaluation/T2D_progression/PRJNA541332"
    data.mkdir(parents=True)
    classes = ["healthy", "IFG", "IGT", "IFG+IGT", "T2D"]
    pd.DataFrame(counts, index=pd.Index(samples, name="Sample"), columns=features).to_csv(data / "asv_table.csv")
    pd.DataFrame({"Sample": samples, "Group": [classes[i % 5] for i in range(30)],
                  "Group ID": units}).to_csv(data / "label.csv", index=False)
    pd.DataFrame({"sample_accession": samples, "auc_glucose": np.arange(30) * 0.2 + 1}).to_csv(data / "PRJNA541332_metadata.csv", index=False)
    prepare_impl.DATA_DIR = data
    kp.prepare(SimpleNamespace())
    kp.run(SimpleNamespace())
    kp.summarize(SimpleNamespace())
    keyout = kp.TASK / "outputs"
    taxa = pd.read_csv(keyout / "results/sample_taxon_scores.tsv", sep="\t")
    assert len(taxa) == 600 and taxa["K"].notna().all()
    assert np.isfinite(taxa[["K", "C_cooccurrence", "C_taxonomy", "C_abundance"]].to_numpy()).all()
    assert np.allclose(taxa["K"], taxa[["C_cooccurrence", "C_taxonomy", "C_abundance"]].sum(axis=1), atol=1e-6)
    direction = pd.read_csv(keyout / "tables/discovery/genus_phenotype_direction.tsv", sep="\t")
    decomp = pd.read_csv(keyout / "tables/branches/genus_direction_aligned_decomposition.tsv", sep="\t")
    assert len(direction) == 80 and len(decomp) == 60
    print("keystoneness: prepare/train/restore/score/aggregate/direction/decompose passed", flush=True)

    # Construct a locked synthetic five-fold fixture, without changing the real protocol.
    from tasks.disease_classification import pipeline as dp
    from tasks.disease_classification._impl import data as dd, training as dt, single_label as ds
    from tasks.disease_classification._impl import metrics as dm
    dt.load_task_context = ds.load_task_context = lambda *a, **kw: context
    config_path = dp.TASK / "config.json"
    config = json.loads(config_path.read_text())
    config["seeds"] = [42]
    config["training"].update(epochs=1, batch_size=8, patience=1)
    dump(config_path, config)
    labels = config["labels"]
    y = np.asarray([[(i + j) % 3 != 0 for j in range(10)] for i in range(30)], dtype=np.int8)
    blocks = [samples[i * 6:(i + 1) * 6] for i in range(5)]
    folds = []
    for i in range(5):
        test, val = blocks[i], blocks[(i + 1) % 5]
        folds.append(dict(fold=i, fit_ids=[s for s in samples if s not in test + val],
                          validation_ids=val, test_ids=test))
    evaldir = fixture / "data/eval_data"
    evaldir.mkdir(parents=True)
    mapping = [dict(sample_id=s, global_unit_id=u, unit_mapping_source="synthetic") for s, u in zip(samples, units)]
    pd.DataFrame(mapping).to_csv(evaldir / "sample_eligibility.tsv", sep="\t", index=False)
    pd.DataFrame(dict(disease=labels, common_disease=True)).to_csv(evaldir / "common_disease_axis.tsv", sep="\t", index=False)
    mapping_hash = dd.fingerprint(mapping)
    payload = dict(sample_ids=samples, independent_units=units, records=records,
                   baseline=counts.astype(np.float32), raw_features=counts.astype(np.float32),
                   hierarchy=np.zeros((20, 6), dtype=np.int32), feature_names=features,
                   labels=y, independent_unit_mapping_sha256=mapping_hash)
    prepared = dp.SOURCE / "runs/prepared_inputs.pt"
    prepared.parent.mkdir(parents=True)
    torch.save(payload, prepared)
    split_payload = {"cohort": "synthetic", "folds": folds}
    split = dict(sample_axis=samples, label_axis=labels, independent_unit_axis=units,
                 independent_unit_mapping_sha256=mapping_hash, folds=folds,
                 sample_axis_sha256=dd.fingerprint(samples), label_axis_sha256=dd.fingerprint(labels),
                 split_fingerprint_payload=split_payload, split_payload_sha256=dd.fingerprint(split_payload),
                 prepared_inputs_sha256=digest(prepared))
    dump(prepared.parent / "split_manifest.json", split)
    single_prepared = dp.SOURCE / "runs/single_label/prepared_inputs.pt"
    single_prepared.parent.mkdir()
    torch.save(payload, single_prepared)
    disease = labels[0]
    single_split = dict(prepared_inputs_sha256=digest(single_prepared), diseases={disease: dict(
        status="five_fold_grouped", folds=folds, sample_rows=[dict(sample_id=s, role="case" if i % 2 else "control",
            global_unit_id=units[i], case_control_pair_id=f"synthetic_pair_{i // 2}", BioProject="synthetic")
            for i, s in enumerate(samples)])})
    dump(evaldir / "split_manifest.json", single_split)
    pd.DataFrame([dict(disease=disease, method="GutMIM-FT", seed=42,
                       task_fingerprint=dd.fingerprint(single_split))]).to_csv(evaldir / "single_label_tasks.tsv", sep="\t", index=False)
    dp.prepare(SimpleNamespace())
    dp.run(SimpleNamespace(seed=42, label_mode="single"))
    dp.run(SimpleNamespace(seed=42, label_mode="multilabel"))
    # Synthetic fixture replaces only the historical cohort lock and seed axis in memory.
    dm.SEEDS = (42,)
    loader = dm.load_multilabel_context
    dm.load_multilabel_context = lambda: loader(enforce_lock=False)
    from tasks.disease_classification._impl import summary as summary_module
    summary_module.SEEDS = (42,)
    dp.summarize(SimpleNamespace(label_mode="multilabel"))
    source_data = clone / "figures/source_data"
    original_single = {name: (source_data / name).read_bytes() for name in (
        "fig03a_single_label_per_disease_metrics.tsv", "fig03a_single_label_macro_summary.tsv")}
    pd.DataFrame([dict(method="GutMIM-FT", disease=disease, seed=42, status="evaluable", auroc=0,
                       average_precision=0)]).to_csv(source_data / "fig03a_single_label_per_disease_metrics.tsv", sep="\t", index=False)
    pd.DataFrame([dict(method="GutMIM-FT", seed=42, common_axis=json.dumps([disease]),
                       single_label_macro_auroc=0, single_label_macro_average_precision=0)]).to_csv(
                           source_data / "fig03a_single_label_macro_summary.tsv", sep="\t", index=False)
    dp.summarize(SimpleNamespace(label_mode="single"))
    for name, value in original_single.items():
        (source_data / name).write_bytes(value)
    single = pd.read_csv(ds.task_dir(disease, "GutMIM-FT", 42) / "predictions.tsv", sep="\t")
    multi = pd.read_csv(dm.MODELS / "GutMIM-FT/seed_42/predictions.tsv", sep="\t")
    assert len(single) == 30 and len(multi) == 300
    assert single.sample_id.nunique() == 30 and multi[["sample_id", "label"]].drop_duplicates().shape[0] == 300
    assert np.isfinite(single.score).all() and np.isfinite(multi.score).all()
    assert len(list((dp.TASK / "outputs/tables").glob("*.tsv"))) == 5
    print("classification: prepare/binary/multilabel/OOF/summarize passed", flush=True)

    report = dict(status="computation_passed", data="synthetic; no real cohort or trained weights loaded",
                model=dict(d_model=32, num_layers=1, initialization="random", frozen_priors="registered"),
                classification=dict(samples=30, labels=10, seeds=[42], folds=5, epochs=1,
                    single_label_oof_rows=30, multilabel_oof_rows=300, summary_tables=5),
                keystoneness=dict(samples=30, classes=5, genera=20, epochs=40, taxon_score_rows=600,
                    direction_rows=80, decomposition_rows=60),
                plotting_status="not_requested", plot_inputs="adopted frozen drawing tables", plot_artifacts={},
                numerical_equivalence_tested=False, github_operations=False)
    # Drawing is optional and reports its result separately from the two computations.
    if include_plots:
        for task in ("disease_classification", "keystoneness"):
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
            try:
                subprocess.run(["conda", "run", "--no-capture-output", "-n", "qiime", "Rscript", str(clone / "tasks" / task / "plot.R")],
                               check=True, env=env, timeout=900)
                images = [p for p in (clone / "tasks" / task / "outputs/figures").rglob("*")
                          if p.suffix in (".pdf", ".svg", ".png")]
                assert images and all(p.stat().st_size > 100 for p in images)
                report["plot_artifacts"][task] = len(images)
            except (subprocess.SubprocessError, AssertionError) as exc:
                report.update(plotting_status="failed", plotting_error=f"{task}: {type(exc).__name__}")
                return report
        report["plotting_status"] = "passed"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--research-root", type=Path)
    parser.add_argument("--plots", action="store_true", help="Also redraw frozen paper tables in the temporary copy")
    args = parser.parse_args()
    paper = args.paper_root.resolve(strict=True)
    research = (args.research_root or paper.parent).resolve(strict=True)
    before = snapshot(paper)
    report_path = paper / "manifests/runtime_checks.json"
    report = dict(status="failed", temporary_copy_removed=False)
    try:
        with tempfile.TemporaryDirectory(prefix="gutmim_paper_smoke_") as tmp:
            report = validate(paper, research, Path(tmp), args.plots)
    finally:
        report["temporary_copy_removed"] = True
        report["pilot_source_and_frozen_tables_unchanged"] = snapshot(paper) == before
        dump(report_path, report)
    assert report["pilot_source_and_frozen_tables_unchanged"]
    if args.plots and report["plotting_status"] != "passed":
        raise RuntimeError("computation passed; optional plotting failed, see runtime_checks.json")
    print("smoke_computation=passed temporary_copy_removed=true", flush=True)


if __name__ == "__main__":
    main()
