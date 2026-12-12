import numpy as np
import torch
from common.model import collate_task_records
MASK_BATCH=16

def masked_log_reconstruction(model, record, device):
    keys = [str(key) for key in record['data_taxon_keys']]
    n = len(keys)
    if n < 3 or len(set(keys)) != n:
        raise ValueError('MVM state requires distinct valid tokens and visible members')
    base = collate_task_records([record], [0], max_len=n)
    if not base['input_mask'][0].all() or not base['token_ids'][0].ne(0).all():
        raise ValueError('MVM token axis has unexpected padding')
    original = base['abund_vals'][0].float()
    results = np.empty(n, dtype=np.float64)
    with torch.inference_mode():
        for start in range(0, n, MASK_BATCH):
            positions = list(range(start, min(start + MASK_BATCH, n)))
            count = len(positions)
            batch = {name: value.repeat((count,) + (1,) * (value.ndim - 1)).to(device) for name, value in base.items()}
            chosen = torch.as_tensor(positions, dtype=torch.long, device=device)
            row_index = torch.arange(count, device=device)
            original_device = original.to(device)
            visible_mean = (original_device.sum() - original_device[chosen]) / (n - 1)
            centered = original_device.unsqueeze(0).repeat(count, 1) - visible_mean[:, None]
            centered[row_index, chosen] = 0.0
            mask = torch.zeros_like(batch['input_mask'], dtype=torch.bool)
            mask[row_index, chosen] = True
            batch['abund_vals'] = centered
            batch['abundance_task_mask'] = mask
            output = model(batch)['abundance_prediction']
            predicted_centered = output[row_index, chosen]
            results[start:start + count] = (predicted_centered + visible_mean).detach().cpu().numpy()
    if not np.isfinite(results).all():
        raise ValueError('MVM produced nonfinite masked reconstructions')
    stabilized = results - results.max()
    exp_values = np.exp(stabilized)
    probabilities = exp_values / exp_values.sum()
    if not np.isfinite(probabilities).all() or not np.isclose(probabilities.sum(), 1):
        raise ValueError('MVM reconstructed composition is invalid')
    return (dict(zip(keys, probabilities.tolist(), strict=True)), results)
