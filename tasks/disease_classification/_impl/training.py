from __future__ import annotations
from common.io import output_root
from common.io import source_root, task_root
ROOT = source_root()
TASK = task_root('disease_classification')
SOURCE_TASK = ROOT / 'downstream/disease_phenotyping/multilabel_classification'
PREPARED = SOURCE_TASK / 'runs'
MODELS = output_root('disease_classification') / 'models/multilabel'
LEGACY_METHODS = ()
import argparse, csv, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from common.model import collate_task_records, load_task_context, new_task_model

class LabelWiseAttention(nn.Module):

    def __init__(self, hidden: int, labels: int):
        super().__init__()
        self.query = nn.Parameter(torch.randn(labels, hidden) * 0.02)
        self.bias = nn.Parameter(torch.zeros(labels))

    def forward(self, hidden, mask):
        scores = torch.einsum('bld,cd->bcl', hidden, self.query).masked_fill(~mask[:, None, :], -10000.0)
        weights = torch.softmax(scores, dim=-1)
        pooled = torch.einsum('bcl,bld->bcd', weights, hidden)
        return (pooled * self.query[None, :, :]).sum(-1) / np.sqrt(hidden.shape[-1]) + self.bias[None, :]

class GutMIMFTDecoupledLabelWiseAttention(nn.Module):

    def __init__(self, hidden: int, labels: int):
        super().__init__()
        self.query = nn.Parameter(torch.randn(labels, hidden) * 0.02)
        self.classifier_weight = nn.Parameter(torch.empty(labels, hidden))
        nn.init.xavier_uniform_(self.classifier_weight)
        self.bias = nn.Parameter(torch.zeros(labels))

    def forward(self, hidden, mask):
        scores = torch.einsum('bld,cd->bcl', hidden, self.query).masked_fill(~mask[:, None, :], -10000.0)
        weights = torch.softmax(scores, dim=-1)
        pooled = torch.einsum('bcl,bld->bcd', weights, hidden)
        return (pooled * self.classifier_weight[None, :, :]).sum(dim=-1) + self.bias[None, :]

def threshold_for(y, score):
    candidates = np.unique(np.r_[0.5, score])
    best = (0.0, 0.5)
    for threshold in candidates:
        value = float(f1_score(y, (score >= threshold).astype(int), zero_division=0))
        if value > best[0] or (np.isclose(value, best[0]) and abs(threshold - 0.5) < abs(best[1] - 0.5)):
            best = (value, float(threshold))
    return best[1]

def neural_scores(ctx, records, fit_idx, val_idx, test_idx, y, cfg, seed, device, adapter_path, adaptation='pretrained'):
    (model, adapter) = new_task_model(ctx, device, adaptation=adaptation, seed=seed)
    nlabels = y.shape[1]
    head_class = GutMIMFTDecoupledLabelWiseAttention if adaptation == 'pretrained' else LabelWiseAttention
    head = head_class(ctx['config'].d_model, nlabels).to(device)
    parameters = [p for p in list(model.parameters()) + list(head.parameters()) if p.requires_grad]
    if not parameters:
        raise ValueError('no trainable GutMIM adapter or task head parameters')
    opt = torch.optim.AdamW(parameters, lr=float(cfg['learning_rate']), weight_decay=float(cfg['weight_decay']))
    loss_fn = nn.BCEWithLogitsLoss()
    batch_size = int(cfg['batch_size'])
    best_ap = -1.0
    best_state = None
    best_head = None
    stale = 0
    rng = np.random.default_rng(seed)
    for epoch in range(int(cfg['epochs'])):
        model.train()
        head.train()
        order = rng.permutation(fit_idx)
        for start in range(0, len(order), batch_size):
            ids = order[start:start + batch_size]
            batch = collate_task_records(records, ids, int(cfg['max_len']))
            batch = {k: v.to(device) for (k, v) in batch.items()}
            labels = torch.as_tensor(y[ids], dtype=torch.float32, device=device)
            opt.zero_grad(set_to_none=True)
            hidden = model(batch)['hidden_states']
            logits = head(hidden, batch['input_mask'].bool())
            loss = loss_fn(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            opt.step()
        model.eval()
        head.eval()
        val_parts = []
        with torch.no_grad():
            for start in range(0, len(val_idx), batch_size):
                ids = val_idx[start:start + batch_size]
                batch = collate_task_records(records, ids, int(cfg['max_len']))
                batch = {k: v.to(device) for (k, v) in batch.items()}
                val_parts.append(torch.sigmoid(head(model(batch)['hidden_states'], batch['input_mask'].bool())).cpu().numpy())
        val_score = np.concatenate(val_parts)
        aps = [average_precision_score(y[val_idx, j], val_score[:, j]) for j in range(nlabels) if np.unique(y[val_idx, j]).size > 1]
        score = float(np.mean(aps)) if aps else -1.0
        if score > best_ap:
            best_ap = score
            best_state = {k: v.detach().cpu().clone() for (k, v) in model.state_dict().items()}
            best_head = {k: v.detach().cpu().clone() for (k, v) in head.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if stale >= int(cfg['patience']):
            break
    if best_state is None:
        raise ValueError('validation did not produce a selectable model')
    model.load_state_dict(best_state)
    head.load_state_dict(best_head)
    model.eval()
    head.eval()

    def infer(indices):
        pieces = []
        with torch.no_grad():
            for start in range(0, len(indices), batch_size):
                ids = indices[start:start + batch_size]
                batch = collate_task_records(records, ids, int(cfg['max_len']))
                batch = {k: v.to(device) for (k, v) in batch.items()}
                pieces.append(torch.sigmoid(head(model(batch)['hidden_states'], batch['input_mask'].bool())).cpu().numpy())
        return np.concatenate(pieces)
    val_score = infer(val_idx)
    test_score = infer(test_idx)
    adapter_path.parent.mkdir(parents=True, exist_ok=True)
    selected = best_state
    if adaptation == 'pretrained':
        selected = {k: v for (k, v) in best_state.items()}
    torch.save({'adapter_state': selected, 'head_state': best_head, 'adapter': adapter, 'best_validation_macro_ap': best_ap}, adapter_path)
    return (val_score, test_score, {'adapter': adapter, 'best_validation_macro_ap': best_ap})

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--config', type=Path, default=TASK / 'config.json')
    parser.add_argument('--prepared-inputs', type=Path)
    parser.add_argument('--label-metadata', type=Path)
    parser.add_argument('--split-manifest', type=Path)
    parser.add_argument('--output-root', type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.expanduser().resolve(strict=True).read_text())
    method = args.method
    if method not in cfg['methods']:
        raise ValueError(f'unknown configured method: {method}')
    training_cfg = cfg.get('training')
    if training_cfg is None:
        training_source = ROOT / cfg['training_config']
        training_cfg = json.loads(training_source.read_text())['training']
    split_path = args.split_manifest.expanduser().resolve() if args.split_manifest else TASK / 'runs/split_manifest.json'
    if not split_path.is_file():
        raise FileNotFoundError('missing split manifest; run the configured preparation entry first')
    manifest = json.loads(split_path.read_text())
    prepared = args.prepared_inputs.expanduser().resolve() if args.prepared_inputs else TASK / 'runs/prepared_inputs.pt'
    if not prepared.is_file():
        raise FileNotFoundError('missing prepared inputs; run the configured preparation entry first')
    payload = torch.load(prepared, map_location='cpu', weights_only=False)
    ids = payload['sample_ids']
    records = payload['records']
    baseline = payload['baseline']
    hierarchy = payload['hierarchy']
    y = np.asarray(payload['labels'], dtype=np.int8)
    raw_features = pd.DataFrame(payload['raw_features'], index=ids, columns=payload['feature_names'])
    if payload.get('independent_unit_mapping_sha256') != manifest.get('independent_unit_mapping_sha256'):
        raise ValueError('prepared independent-unit mapping fingerprint differs from the split manifest')
    independent_units = payload['independent_units']
    if len(set(ids)) != len(ids) or len(independent_units) != len(ids) or y.shape != (len(ids), len(cfg['labels'])) or (manifest.get('sample_axis') != ids) or (manifest.get('label_axis') != cfg['labels']):
        raise ValueError('prepared sample, independent-unit, or disease-label axes are inconsistent')
    if any((not str(unit).strip() for unit in independent_units)):
        raise ValueError('prepared independent-unit mapping contains an empty unit')
    validate_grouped_splits(manifest, ids, independent_units)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    context = load_task_context(ROOT)
    rows = []
    output_root = args.output_root.expanduser().resolve() if args.output_root else MODELS
    run_dir = output_root / method.replace(' ', '_') / f'seed_{args.seed}'
    run_dir.mkdir(parents=True, exist_ok=True)
    completed_predictions = run_dir / 'predictions.tsv'
    completed_manifest = run_dir / 'run_manifest.json'
    if method in LEGACY_METHODS and completed_predictions.is_file() and completed_manifest.is_file():
        completed = json.loads(completed_manifest.read_text(encoding='utf-8'))
        expected_variant = {'DeepPhylo': 'DeepPhylo joint multilabel task adapter', 'PhyloSpec': 'PhyloSpec joint multilabel task adapter'}.get(method)
        expected_rows = sum((len(split['test_ids']) for split in manifest['folds'])) * y.shape[1]
        if completed.get('method') == method and completed.get('seed') == args.seed and (completed.get('prediction_rows') == expected_rows) and (completed.get('prediction_sha256') == __import__('hashlib').sha256(completed_predictions.read_bytes()).hexdigest()) and (completed.get('split_payload_sha256') == manifest.get('split_payload_sha256')) and (expected_variant is None or completed.get('method_variant') == expected_variant):
            return
    for split in manifest['folds']:
        fold = int(split['fold'])
        index = {sample: i for (i, sample) in enumerate(ids)}
        fit = np.asarray([index[x] for x in split['fit_ids']])
        val = np.asarray([index[x] for x in split['validation_ids']])
        test = np.asarray([index[x] for x in split['test_ids']])
        (val_score, test_score, train_meta) = neural_scores(context, records, fit, val, test, y, training_cfg, args.seed + fold, device, run_dir / f'fold_{fold}' / 'adapter.pt', adaptation='pretrained')
        thresholds = [threshold_for(y[val, j], val_score[:, j]) for j in range(y.shape[1])]
        for (p, sample_index) in enumerate(test):
            for (j, label) in enumerate(cfg['labels']):
                threshold = thresholds[j]
                score = float(test_score[p, j])
                rows.append({'method': method, 'seed': args.seed, 'fold': fold, 'sample_id': ids[int(sample_index)], 'independent_unit': independent_units[int(sample_index)], 'label': label, 'label_index': j, 'y_true': int(y[sample_index, j]), 'score': score, 'threshold': threshold, 'prediction': int(score >= threshold)})
        meta = {'method': method, 'seed': args.seed, 'model_seed': args.seed + fold, 'fold': fold, 'threshold_strategy': 'per-label validation F1', 'fit_sample_sha256': __import__('hashlib').sha256('\n'.join(split['fit_ids']).encode()).hexdigest(), 'validation_sample_sha256': __import__('hashlib').sha256('\n'.join(split['validation_ids']).encode()).hexdigest(), 'test_sample_sha256': __import__('hashlib').sha256('\n'.join(split['test_ids']).encode()).hexdigest(), 'split_payload_sha256': manifest.get('split_payload_sha256'), **train_meta}
        (run_dir / f'fold_{fold}').mkdir(parents=True, exist_ok=True)
        (run_dir / f'fold_{fold}/run_manifest.json').write_text(json.dumps(meta, indent=2) + '\n')
    columns = ['method', 'seed', 'fold', 'sample_id', 'independent_unit', 'label', 'label_index', 'y_true', 'score', 'threshold', 'prediction']
    with (run_dir / 'predictions.tsv').open('w', encoding='utf-8', newline='') as h:
        w = csv.DictWriter(h, fieldnames=columns, delimiter='\t', lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    if context:
        source = {'initialization': 'registered GutMIM checkpoint', 'checkpoint': context['model_asset_source'], 'checkpoint_sha256': context['model_asset_sha256']}
    else:
        source = {'initialization': train_meta.get('method_variant', 'feature baseline'), 'checkpoint': 'not applicable', 'checkpoint_sha256': 'not applicable'}
    run_manifest = {'method': method, 'seed': args.seed, 'source': source, 'method_variant': train_meta.get('method_variant', 'feature baseline'), 'prediction_rows': len(rows), 'threshold_strategy': 'per-label validation F1', 'split_payload_sha256': manifest.get('split_payload_sha256')}
    run_manifest['split_manifest_sha256'] = __import__('hashlib').sha256(split_path.read_bytes()).hexdigest()
    run_manifest['prepared_inputs_sha256'] = __import__('hashlib').sha256(prepared.read_bytes()).hexdigest()
    run_manifest['prediction_sha256'] = __import__('hashlib').sha256((run_dir / 'predictions.tsv').read_bytes()).hexdigest()
    run_manifest['classifier_head'] = 'GutMIMFTDecoupledLabelWiseAttention'
    (run_dir / 'run_manifest.json').write_text(json.dumps(run_manifest, indent=2) + '\n')
from common.data import validate_grouped_splits
