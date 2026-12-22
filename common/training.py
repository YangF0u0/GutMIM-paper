from __future__ import annotations
from pathlib import Path
from typing import Any,Mapping,Sequence
import numpy as np
import torch
import torch.nn as nn
from common.model import BinaryHead, DecoupledMultilabelHead, OriginalLabelWiseAttention, collate_task_records, new_task_model, pooled_hidden, predict_binary_model

def fit_binary_adapter(context: Mapping[str, Any], records: Sequence[Mapping[str, Any]], fit_indices: Sequence[int], validation_indices: Sequence[int], test_indices: Sequence[int], labels: np.ndarray, *, seed: int, device: torch.device, config: Mapping[str, Any], adapter_path: str | Path, initialization: str='pretrained', save_full_model: bool=False, select_on_validation: bool=True) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    fit_indices = np.asarray(fit_indices, dtype=int)
    validation_indices = np.asarray(validation_indices, dtype=int)
    test_indices = np.asarray(test_indices, dtype=int)
    target = np.asarray(labels, dtype=np.float32)
    model, adapter = new_task_model(context, device, adaptation=initialization, seed=seed)
    head = BinaryHead(context['config'].d_model).to(device)
    parameters = [parameter for parameter in list(model.parameters()) + list(head.parameters()) if parameter.requires_grad]
    if not parameters:
        raise ValueError('no trainable parameters in GutMIM adapter')
    optimizer = torch.optim.AdamW(parameters, lr=float(config['learning_rate']), weight_decay=float(config['weight_decay']))
    positives = float(target[fit_indices].sum())
    negatives = float(len(fit_indices) - positives)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([negatives / max(positives, 1.0)], device=device))
    batch_size = int(config['batch_size'])
    rng = np.random.default_rng(int(seed))
    best_ap, best_model, best_head, stale = (-1.0, None, None, 0)
    for _epoch in range(int(config['epochs'])):
        model.train()
        head.train()
        order = rng.permutation(fit_indices)
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            if not len(indices):
                continue
            batch = collate_task_records(records, indices, int(config['max_len']))
            batch = {name: value.to(device) for name, value in batch.items()}
            y = torch.as_tensor(target[indices], dtype=torch.float32, device=device)
            optimizer.zero_grad(set_to_none=True)
            pooled = pooled_hidden(model, batch)
            loss = criterion(head(pooled), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
        if not select_on_validation:
            best_model = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_head = {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}
            best_ap = None
            continue
        validation_score = predict_binary_model(model, head, records, validation_indices, device, config)
        from sklearn.metrics import average_precision_score
        valid = np.unique(target[validation_indices]).size > 1
        ap = float(average_precision_score(target[validation_indices], validation_score)) if valid else -1.0
        if ap > best_ap:
            best_ap = ap
            best_model = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_head = {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if stale >= int(config['patience']):
            break
    if best_model is None:
        raise ValueError('validation could not select a binary model')
    model.load_state_dict(best_model)
    head.load_state_dict(best_head)
    validation_score = predict_binary_model(model, head, records, validation_indices, device, config)
    test_score = predict_binary_model(model, head, records, test_indices, device, config)
    target_path = Path(adapter_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    save_full_model = save_full_model or initialization == 'random_init'
    selected = best_model if save_full_model else {key: value for key, value in best_model.items() if key.startswith('fusion.') or 'lora_' in key}
    artifact = {'adapter_state': selected, 'head_state': best_head, 'adapter': adapter, 'best_validation_average_precision': best_ap}
    if save_full_model:
        artifact['saved_full_model'] = True
    torch.save(artifact, target_path)
    return (validation_score, test_score, {'adapter': adapter, 'best_validation_average_precision': best_ap})

def fit_multilabel_adapter(context: Mapping[str, Any], records: Sequence[Mapping[str, Any]], fit_indices: Sequence[int], validation_indices: Sequence[int], test_indices: Sequence[int], labels: np.ndarray, *, seed: int, device: torch.device, config: Mapping[str, Any], adapter_path: str | Path, initialization: str='pretrained', save_full_model: bool=False, select_on_validation: bool=True) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    fit_indices = np.asarray(fit_indices, dtype=int)
    validation_indices = np.asarray(validation_indices, dtype=int)
    test_indices = np.asarray(test_indices, dtype=int)
    target = np.asarray(labels, dtype=np.float32)
    if target.ndim != 2 or target.shape[1] < 2:
        raise ValueError('multilabel adaptation requires a two-dimensional target matrix')
    model, adapter = new_task_model(context, device, adaptation=initialization, seed=seed)
    head_type = DecoupledMultilabelHead if initialization == 'pretrained' else OriginalLabelWiseAttention
    head = head_type(context['config'].d_model, target.shape[1]).to(device)
    parameters = [p for p in list(model.parameters()) + list(head.parameters()) if p.requires_grad]
    if not parameters:
        raise ValueError('no trainable parameters in GutMIM adapter')
    optimizer = torch.optim.AdamW(parameters, lr=float(config['learning_rate']), weight_decay=float(config['weight_decay']))
    criterion = nn.BCEWithLogitsLoss()
    batch_size = int(config['batch_size'])
    rng = np.random.default_rng(int(seed))
    from sklearn.metrics import average_precision_score
    best_ap, best_model, best_head, stale = (-1.0, None, None, 0)
    for _epoch in range(int(config['epochs'])):
        model.train()
        head.train()
        order = rng.permutation(fit_indices)
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            if not len(indices):
                continue
            batch = collate_task_records(records, indices, int(config['max_len']))
            batch = {name: value.to(device) for name, value in batch.items()}
            y = torch.as_tensor(target[indices], dtype=torch.float32, device=device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(batch)
            logits = head(outputs['hidden_states'], batch['input_mask'].bool())
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
        model.eval()
        head.eval()
        scores = []
        with torch.no_grad():
            for start in range(0, len(validation_indices), batch_size):
                indices = validation_indices[start:start + batch_size]
                batch = collate_task_records(records, indices, int(config['max_len']))
                batch = {name: value.to(device) for name, value in batch.items()}
                scores.append(torch.sigmoid(head(model(batch)['hidden_states'], batch['input_mask'].bool())).cpu().numpy())
        val_score = np.concatenate(scores) if scores else np.empty((0, target.shape[1]))
        if not select_on_validation:
            best_model = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_head = {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}
            best_ap = None
            continue
        aps = [average_precision_score(target[validation_indices, j], val_score[:, j]) for j in range(target.shape[1]) if np.unique(target[validation_indices, j]).size > 1]
        ap = float(np.mean(aps)) if aps else -1.0
        if ap > best_ap:
            best_ap = ap
            best_model = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_head = {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if stale >= int(config['patience']):
            break
    if best_model is None:
        raise ValueError('validation could not select a multilabel model')
    model.load_state_dict(best_model)
    head.load_state_dict(best_head)
    model.eval()
    head.eval()

    def predict(indices: np.ndarray) -> np.ndarray:
        values = []
        with torch.no_grad():
            for start in range(0, len(indices), batch_size):
                selected = indices[start:start + batch_size]
                batch = collate_task_records(records, selected, int(config['max_len']))
                batch = {name: value.to(device) for name, value in batch.items()}
                values.append(torch.sigmoid(head(model(batch)['hidden_states'], batch['input_mask'].bool())).cpu().numpy())
        return np.concatenate(values) if values else np.empty((0, target.shape[1]), dtype=np.float32)
    val_score = predict(validation_indices)
    test_score = predict(test_indices)
    path = Path(adapter_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_full_model = save_full_model or initialization == 'random_init'
    selected = best_model if save_full_model else {key: value for key, value in best_model.items() if key.startswith('fusion.') or 'lora_' in key}
    artifact = {'adapter_state': selected, 'head_state': best_head, 'adapter': adapter, 'classifier_head': head_type.__name__, 'best_validation_macro_average_precision': best_ap}
    if save_full_model:
        artifact['saved_full_model'] = True
    torch.save(artifact, path)
    return (val_score, test_score, {'adapter': adapter, 'classifier_head': head_type.__name__, 'best_validation_macro_average_precision': best_ap})
