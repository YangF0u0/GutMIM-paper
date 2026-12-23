import math, hashlib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from common.io import source_root
from common.model import load_task_context, new_task_model, encode_taxonomy_table
def seed_everything(seed):
    import random
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def _fit_gutmim_task(method_id, metadata, source_features, source_values, target, fit_indices, validation_indices, *, task, seed, device, checkpoint_path, num_classes=None, save_embeddings=False, context=None, settings=None):
    from sklearn.metrics import f1_score, mean_absolute_error
    from common.model import collate_task_records, pooled_hidden
    if method_id != 'gutmim':
        raise ValueError(f'Unsupported COCOA GutMIM method: {method_id}')
    context = context or load_task_context(source_root())
    init = 'pretrained'
    ids = metadata['sample_id'].astype(str).tolist()
    records, _ = encode_taxonomy_table(ids, source_features, source_values, 'COCOA', context, max_len=settings['max_len'])
    fit = np.asarray(fit_indices, dtype=int)
    val = np.asarray(validation_indices, dtype=int)
    y = np.asarray(target)
    if task == 'classification':
        y = y.astype(np.int64)
        width = num_classes or int(y[fit].max()) + 1
        center, scale = (0.0, 1.0)
        if num_classes is None and np.unique(y[fit]).size != width:
            raise ValueError('COCOA fit split lacks a class')
    elif task == 'regression':
        y = y.astype(np.float32)
        center = float(y[fit].mean())
        scale = float(y[fit].std(ddof=1)) if len(fit) > 1 else 1.0
        width = 1
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError('Invalid COCOA age scale')
    else:
        raise ValueError(f'Unknown task: {task}')
    seed_everything(seed)
    model, adapter = new_task_model(context, device, adaptation=init, seed=seed)
    head = nn.Linear(context['config'].d_model, width).to(device)
    params = [p for p in list(model.parameters()) + list(head.parameters()) if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=settings['learning_rate'], weight_decay=settings['weight_decay'])
    rng = np.random.default_rng(int(seed))
    best = -math.inf if task == 'classification' else math.inf
    best_model = best_head = None
    stale = 0

    def forward(indices, embedding_batches=None):
        values = []
        with torch.no_grad():
            for start in range(0, len(indices), settings['batch_size']):
                ix = np.asarray(indices[start:start + settings['batch_size']], dtype=int)
                batch = collate_task_records(records, ix, settings['max_len'])
                batch = {k: v.to(device) for k, v in batch.items()}
                pooled = pooled_hidden(model, batch)
                if embedding_batches is not None:
                    embedding_batches.append(pooled.cpu())
                values.append(head(pooled).cpu().numpy())
        return np.concatenate(values)
    for _ in range(settings['epochs']):
        model.train()
        head.train()
        order = rng.permutation(fit)
        for start in range(0, len(order), settings['batch_size']):
            ix = order[start:start + settings['batch_size']]
            batch = collate_task_records(records, ix, settings['max_len'])
            batch = {k: v.to(device) for k, v in batch.items()}
            pooled = pooled_hidden(model, batch)
            output = head(pooled)
            if task == 'classification':
                loss = F.cross_entropy(output, torch.as_tensor(y[ix], dtype=torch.long, device=device))
            else:
                label = torch.as_tensor((y[ix] - center) / scale, dtype=torch.float32, device=device)
                loss = F.mse_loss(output.squeeze(-1), label)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
        model.eval()
        head.eval()
        prediction = forward(val)
        if task == 'classification':
            score = float(f1_score(y[val], prediction.argmax(1), average='macro', zero_division=0))
            improved = score > best
        else:
            score = float(mean_absolute_error(y[val], prediction.reshape(-1) * scale + center))
            improved = score < best
        if improved:
            best = score
            best_model = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_head = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= settings['patience']:
                break
    if best_model is None:
        raise ValueError('COCOA validation selected no GutMIM model')
    model.load_state_dict(best_model, strict=True)
    head.load_state_dict(best_head, strict=True)
    model.eval()
    head.eval()
    embedding_batches = [] if save_embeddings else None
    output = forward(np.arange(len(records)), embedding_batches)
    if task == 'classification':
        output = np.exp(output - output.max(1, keepdims=True))
        output /= output.sum(1, keepdims=True)
    else:
        output = output.reshape(-1) * scale + center
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    state = best_model
    if init == 'pretrained':
        state = {k: v for k, v in best_model.items()}
    artifact = {'adapter_state': state, 'head_state': best_head, 'adapter': adapter, 'task': task, 'seed': int(seed), 'best_validation_objective': best, 'fit_indices': fit.tolist(), 'validation_indices': val.tolist(), 'sample_ids': ids}
    if embedding_batches is not None:
        artifact['sample_embeddings'] = torch.cat(embedding_batches)
    torch.save(artifact, checkpoint_path)
    return (output, {'model_source': 'GutMIM LoRA Q/K/V and fusion with task head', 'adapter': adapter, 'best_validation_objective': best, 'checkpoint_sha256': hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()})
