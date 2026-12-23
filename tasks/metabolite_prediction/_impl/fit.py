import numpy as np
import torch
from common.model import new_task_model, collate_task_records, pooled_hidden


def fit_predict(records, target, train, test, context, initialization, device, cfg, seed, encoder_output=None, heldout_samples=None):
    model, detail = new_task_model(context, device, adaptation=initialization, seed=seed)
    head = torch.nn.Linear(context['config'].d_model, target.shape[1]).to(device)
    params = [p for p in list(model.parameters()) + list(head.parameters()) if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    rng = np.random.default_rng(seed)
    for _ in range(cfg['epochs']):
        model.train()
        head.train()
        for group in np.array_split(rng.permutation(train), max(1, int(np.ceil(len(train) / cfg['batch_size'])))):
            if not len(group):
                continue
            inputs = collate_task_records(records, group, cfg['max_len'])
            inputs = {key: value.to(device) for key, value in inputs.items()}
            truth = torch.as_tensor(target[group], dtype=torch.float32, device=device)
            prediction = head(pooled_hidden(model, inputs))
            loss = torch.nn.functional.mse_loss(prediction, truth)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1)
            optimizer.step()
    model.eval()
    head.eval()
    if encoder_output is not None:
        encoder_output.parent.mkdir(parents=True, exist_ok=True)
        torch.save({'model_state_dict': {key: value.detach().cpu() for key, value in model.state_dict().items() if key.startswith(('fusion.', 'backbone.'))}, 'head_state_dict': head.state_dict(), 'heldout_sample_ids': heldout_samples, 'asset_fingerprints': context['contract']['asset_fingerprints']}, encoder_output)
    output = []
    with torch.no_grad():
        for group in np.array_split(test, max(1, int(np.ceil(len(test) / cfg['batch_size'])))):
            inputs = collate_task_records(records, group, cfg['max_len'])
            inputs = {key: value.to(device) for key, value in inputs.items()}
            output.append(head(pooled_hidden(model, inputs)).cpu().numpy())
    return (np.concatenate(output), detail)
