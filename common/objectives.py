"""Corruption views and sample-balanced MTM/MVM statistics."""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

from gutmim.contracts import model_input_dict, validate_data_targets, validate_model_inputs


@dataclass(frozen=True)
class CorruptionView:
    model_inputs: dict[str, Any]
    targets: dict[str, torch.Tensor]
    view: str
    skipped_samples: int


def _mask_count(n: int, ratio: float, keep_visible: bool, exact_one: bool) -> int:
    if exact_one:
        return 1 if n >= 2 else 0
    if ratio <= 0:
        return 0
    upper = n - 1 if keep_visible else n
    return min(max(1, math.ceil(n * ratio)), max(0, upper))


def random_mask(input_mask: torch.Tensor, ratio: float, *, keep_visible: bool = False, exact_one: bool = False, generator: torch.Generator | None = None) -> torch.Tensor:
    result = torch.zeros_like(input_mask, dtype=torch.bool)
    for row in range(input_mask.shape[0]):
        positions = torch.nonzero(input_mask[row].bool(), as_tuple=False).flatten()
        count = _mask_count(int(positions.numel()), ratio, keep_visible, exact_one)
        if count:
            result[row, positions[torch.randperm(positions.numel(), device=positions.device, generator=generator)[:count]]] = True
    return result


def unique_abundance_mask(
    input_mask: torch.Tensor,
    abund_vals: torch.Tensor,
    ratio: float,
    *,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, int]]:
    """Select MTM positions without masking equal-CLR tokens twice in one sample.

    The desired count follows random_mask's existing per-sample rule; when there
    are fewer distinct eligible CLR values, the actual count is capped and reported.
    """
    if input_mask.ndim != 2 or abund_vals.shape != input_mask.shape:
        raise ValueError("input masks and CLR abundance values must share shape [B, L]")
    if not math.isfinite(ratio) or ratio < 0 or ratio > 1:
        raise ValueError("MTM masking ratio must be finite and lie in [0, 1]")
    eligible = input_mask.bool()
    if not bool(torch.isfinite(abund_vals[eligible]).all()):
        raise ValueError("eligible input CLR abundances must be finite")
    result = torch.zeros_like(input_mask, dtype=torch.bool)
    requested_total = 0
    actual_total = 0
    eligible_total = 0
    for row in range(input_mask.shape[0]):
        positions = torch.nonzero(eligible[row], as_tuple=False).flatten()
        count = int(positions.numel())
        eligible_total += count
        requested = _mask_count(count, ratio, keep_visible=False, exact_one=False)
        requested_total += requested
        if requested == 0:
            continue
        _values, group_ids = torch.unique(
            abund_vals[row, positions], sorted=True, return_inverse=True
        )
        group_count = int(group_ids.max().item()) + 1 if group_ids.numel() else 0
        actual = min(requested, group_count)
        if actual == 0:
            continue
        order = torch.randperm(count, device=positions.device, generator=generator)
        random_rank = torch.empty_like(order)
        random_rank[order] = torch.arange(count, device=positions.device)
        group_first_rank = torch.full(
            (group_count,), count, dtype=torch.long, device=positions.device
        )
        group_first_rank.scatter_reduce_(
            0, group_ids, random_rank, reduce="amin", include_self=True
        )
        representative_tokens = order.index_select(0, group_first_rank)
        chosen_groups = torch.randperm(group_count, device=positions.device, generator=generator)[:actual]
        selected = positions.index_select(0, representative_tokens.index_select(0, chosen_groups))
        result[row, selected] = True
        actual_total += actual
    return result, {
        "requested_masked_tokens": requested_total,
        "actual_masked_tokens": actual_total,
        "eligible_tokens": eligible_total,
    }


def fixed_mask(input_mask: torch.Tensor, sample_ids: Sequence[str], ratio: float, *, seed: int, view: str, exact_one: bool = False) -> torch.Tensor:
    if len(sample_ids) != input_mask.shape[0]:
        raise ValueError("sample_ids do not align with the batch")
    result = torch.zeros_like(input_mask, dtype=torch.bool)
    for row, sample_id in enumerate(sample_ids):
        positions = torch.nonzero(input_mask[row].bool(), as_tuple=False).flatten()
        count = _mask_count(int(positions.numel()), ratio, view in {"mvm", "joint"}, exact_one)
        if count:
            digest = hashlib.sha256(f"{seed}:{view}:{sample_id}".encode()).digest()
            generator = torch.Generator(device="cpu").manual_seed(int.from_bytes(digest[:8], "little"))
            chosen = torch.randperm(positions.numel(), generator=generator)[:count]
            result[row, positions[chosen.to(positions.device)]] = True
    return result


def fixed_joint_masks(input_mask: torch.Tensor, sample_ids: Sequence[str], *, seed: int, max_targets: int = 4) -> list[torch.Tensor]:
    if len(sample_ids) != input_mask.shape[0] or max_targets < 1:
        raise ValueError("sample_ids and max_targets do not match the batch")
    masks = [torch.zeros_like(input_mask, dtype=torch.bool) for _ in range(max_targets)]
    for row, sample_id in enumerate(sample_ids):
        positions = torch.nonzero(input_mask[row].bool(), as_tuple=False).flatten()
        if positions.numel() < 2:
            continue
        digest = hashlib.sha256(f"{seed}:joint:{sample_id}".encode()).digest()
        generator = torch.Generator(device="cpu").manual_seed(int.from_bytes(digest[:8], "little"))
        for target_index, position in enumerate(positions[torch.randperm(positions.numel(), generator=generator)[:max_targets]].tolist()):
            masks[target_index][row, position] = True
    return [mask for mask in masks if bool(mask.any())]


def build_corruption_view(batch: Mapping[str, Any], view: str, positions: torch.Tensor) -> CorruptionView:
    validate_data_targets(batch)
    model_batch = {key: value for key, value in batch.items() if key != "sample_ids"}
    validate_model_inputs({key: model_batch[key] for key in ("token_ids", "data_taxon_ids", "data_residual_ids", "reference_anchor_id", "reference_match_depth", "cooccurrence_id", "co_available", "abund_vals", "input_mask")})
    if view not in {"mtm", "mvm", "joint"} or tuple(positions.shape) != tuple(batch["input_mask"].shape):
        raise ValueError("view must be mtm, mvm, or joint and positions must have shape [B, L]")
    real = batch["input_mask"].bool()
    positions = positions.bool() & real
    inputs = {key: value.clone() if isinstance(value, torch.Tensor) else value for key, value in batch.items()}
    inputs["taxonomy_task_mask"] = positions.clone() if view in {"mtm", "joint"} else torch.zeros_like(positions)
    inputs["cooccurrence_task_mask"] = inputs["taxonomy_task_mask"].clone()
    inputs["abundance_task_mask"] = positions.clone() if view in {"mvm", "joint"} else torch.zeros_like(positions)
    targets: dict[str, torch.Tensor] = {
        "taxonomy_ids": batch["taxonomy_ids"].clone(),
        "taxonomy_level_mask": batch["taxonomy_level_mask"].clone(),
        "task_node_id": batch["task_node_id"].clone(),
        "data_trusted_depth": batch["data_trusted_depth"].clone(),
        "mtm_mask": positions.clone() if view in {"mtm", "joint"} else torch.zeros_like(positions),
        "mvm_target": torch.zeros_like(batch["abund_vals"], dtype=torch.float32),
        "mvm_valid_mask": torch.zeros_like(positions),
    }
    if view in {"mtm", "joint"}:
        hidden = positions
        inputs["data_taxon_ids"][hidden] = 0
        inputs["data_residual_ids"][hidden] = 0
        inputs["reference_anchor_id"][hidden] = 0
        inputs["reference_match_depth"][hidden] = 0
        inputs["cooccurrence_id"][hidden] = 0
        inputs["co_available"][hidden] = False
        inputs["taxonomy_ids"][hidden] = -1
        inputs["taxonomy_level_mask"][hidden] = False
        inputs["task_node_id"][hidden] = 0
        inputs["data_trusted_depth"][hidden] = 0
    valid_sample = real.sum(dim=1).ge(2)
    if view in {"mvm", "joint"}:
        visible = real & ~positions
        visible_count = visible.sum(dim=1)
        ref = torch.where(visible_count.gt(0), (batch["abund_vals"].float() * visible).sum(dim=1) / visible_count.clamp_min(1).float(), torch.zeros_like(visible_count, dtype=torch.float32))
        centered = batch["abund_vals"].float() - ref.unsqueeze(1)
        effective = positions & valid_sample.unsqueeze(1)
        inputs["abund_vals"] = torch.where(real & ~effective, centered, torch.zeros_like(centered))
        targets["mvm_target"] = torch.where(effective, centered, torch.zeros_like(centered))
        targets["mvm_valid_mask"] = effective
    return CorruptionView(model_input_dict(inputs), targets, view, int((~valid_sample & real.any(dim=1)).sum().item()))


def _sample_mean(values: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
    counts = valid.sum(dim=1)
    sums = (values * valid.to(values.dtype)).sum(dim=1)
    sample_valid = counts.gt(0)
    if not bool(sample_valid.any()):
        return None, sums, counts
    return (sums[sample_valid] / counts[sample_valid].to(values.dtype)).mean(), sums, counts


def _empty_accuracy() -> dict[str, list[int]]:
    return {
        "level_correct": [0] * 6,
        "level_counts": [0] * 6,
        "prefix_correct": [0] * 6,
        "prefix_counts": [0] * 6,
        "terminal_correct": [0] * 6,
        "terminal_counts": [0] * 6,
        "full_path_correct": [0],
        "full_path_count": [0],
        "full_path_top5_correct": [0],
        "full_path_top5_count": [0],
        "filtered_full_path_correct": [0],
        "filtered_full_path_count": [0],
        "filtered_full_path_top5_correct": [0],
        "filtered_full_path_top5_count": [0],
        "parent_inconsistent": [0],
        "parent_edges": [0],
    }


def _select_taxonomy_targets(logits: torch.Tensor, targets: Mapping[str, torch.Tensor], head, positions: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    mask = targets["mtm_mask"].bool()
    if positions is None:
        positions = torch.nonzero(mask, as_tuple=False)
    else:
        positions = positions.long()
        if positions.ndim != 2 or positions.shape[-1] != 2:
            raise ValueError("taxonomy positions must have shape [N, 2]")
        if positions.numel() and not bool(mask[positions[:, 0], positions[:, 1]].all()):
            raise ValueError("taxonomy positions must be selected MTM targets")
    if logits.ndim == 3 and tuple(logits.shape[:-1]) == tuple(mask.shape):
        selected_logits = logits[positions[:, 0], positions[:, 1]]
    elif logits.ndim == 2 and logits.shape[0] == positions.shape[0]:
        selected_logits = logits
    else:
        raise ValueError("taxonomy logits must be dense [B, L, C] or sparse [N, C] for selected targets")
    target_nodes = targets["task_node_id"].long()[positions[:, 0], positions[:, 1]]
    target_paths = head.target_paths(target_nodes)
    return selected_logits, target_paths, positions, target_nodes


def _path_accuracy(
    logits: torch.Tensor,
    targets: Mapping[str, torch.Tensor],
    head,
    positions: torch.Tensor | None = None,
    candidate_masks: torch.Tensor | None = None,
) -> dict[str, list[int]]:
    selected_logits, target_paths, positions, target_nodes = _select_taxonomy_targets(logits, targets, head, positions)
    valid = target_paths[..., 0].ge(0)
    accuracy = _empty_accuracy()
    if not bool(valid.any()):
        return accuracy
    selected_logits = selected_logits[valid]
    selected_paths = target_paths[valid]
    selected_nodes = target_nodes[valid]
    selected_depths = targets["data_trusted_depth"].long()[positions[:, 0], positions[:, 1]][valid]
    target_terminal = head.leaf_nodes[selected_nodes]
    top_paths, top_depths, top_values = head.decode_topk(selected_logits, k=5)
    predicted_paths = top_paths[..., 0, :]
    predicted_depth = top_depths[..., 0]
    level_correct, level_counts, prefix_correct, prefix_counts, terminal_correct, terminal_counts = [], [], [], [], [], []
    for level in range(6):
        level_valid = selected_paths[..., level].ge(0)
        level_counts.append(int(level_valid.sum().item()))
        level_correct.append(int((level_valid & predicted_paths[..., level].eq(selected_paths[..., level])).sum().item()))
        depth = level + 1
        grouped = selected_depths.eq(depth) & selected_paths[..., level].ge(0)
        prefix_ok = predicted_depth.ge(depth) & predicted_paths[..., :depth].eq(selected_paths[..., :depth]).all(dim=-1)
        prefix_counts.append(int(grouped.sum().item()))
        prefix_correct.append(int((grouped & prefix_ok).sum().item()))
        terminal_grouped = grouped & target_terminal
        terminal_ok = prefix_ok & predicted_depth.eq(depth)
        terminal_counts.append(int(terminal_grouped.sum().item()))
        terminal_correct.append(int((terminal_grouped & terminal_ok).sum().item()))
    full_grouped = selected_depths.eq(6) & selected_paths[..., 5].ge(0) & target_terminal
    top1_full = predicted_depth.eq(6) & predicted_paths.eq(selected_paths).all(dim=-1)
    top5_full = top_values.isfinite() & top_depths.eq(6) & top_paths.eq(selected_paths.unsqueeze(-2)).all(dim=-1)
    edge_pred_valid = predicted_paths.ge(0)
    parent_ok = head.parents[predicted_paths[..., 1:].clamp_min(0)] == predicted_paths[..., :-1].clamp_min(0)
    parent_edges = edge_pred_valid[..., 1:]
    if candidate_masks is None:
        filtered_top1 = top1_full
        filtered_top5 = top5_full
    else:
        if (
            candidate_masks.ndim != 2
            or candidate_masks.shape[0] != valid.shape[0]
            or candidate_masks.shape[1] != selected_logits.shape[-1]
        ):
            raise ValueError("taxonomy candidate masks must align with selected taxonomy logits")
        if candidate_masks.dtype != torch.bool:
            raise ValueError("taxonomy candidate masks must be boolean")
        filtered_top1 = top1_full.clone()
        filtered_top5 = top5_full.clone()
        full_rows = torch.nonzero(full_grouped, as_tuple=False).flatten()
        if full_rows.numel():
            full_candidate_masks = candidate_masks[valid].index_select(0, full_rows)
            metric_leaf_ids = torch.tensor(
                head.leaf_node_ids, dtype=torch.long, device=full_candidate_masks.device
            )
            legal_leaf_mask = full_candidate_masks.index_select(-1, metric_leaf_ids)
            if bool((~legal_leaf_mask.any(dim=-1)).any()):
                raise ValueError("empty legal candidate set for complete taxonomy metric target")
            full_target_nodes = selected_nodes.index_select(0, full_rows)
            target_is_legal = full_candidate_masks.gather(
                1, full_target_nodes.unsqueeze(1)
            ).squeeze(1)
            if not bool(target_is_legal.all()):
                bad = int(torch.nonzero(~target_is_legal, as_tuple=False)[0, 0].item())
                target_id = int(full_target_nodes[bad].item())
                raise ValueError(
                    "visible candidate set excludes complete taxonomy metric target leaf "
                    + str(target_id)
                )
            filtered_paths, filtered_depths, filtered_values = head.decode_topk(
                selected_logits.index_select(0, full_rows),
                k=5,
                candidate_mask=full_candidate_masks,
            )
            full_targets = selected_paths.index_select(0, full_rows)
            filtered_top1[full_rows] = (
                filtered_depths[..., 0].eq(6)
                & filtered_paths[..., 0, :].eq(full_targets).all(dim=-1)
            )
            filtered_top5[full_rows] = (
                filtered_values.isfinite()
                & filtered_depths.eq(6)
                & filtered_paths.eq(full_targets.unsqueeze(-2)).all(dim=-1)
            )
    accuracy.update({
        "level_correct": level_correct,
        "level_counts": level_counts,
        "prefix_correct": prefix_correct,
        "prefix_counts": prefix_counts,
        "terminal_correct": terminal_correct,
        "terminal_counts": terminal_counts,
        "full_path_correct": [int((full_grouped & top1_full).sum().item())],
        "full_path_count": [int(full_grouped.sum().item())],
        "full_path_top5_correct": [int((full_grouped & top5_full.any(dim=-1)).sum().item())],
        "full_path_top5_count": [int(full_grouped.sum().item())],
        "parent_inconsistent": [int((parent_edges & ~parent_ok).sum().item())],
        "parent_edges": [int(parent_edges.sum().item())],
    })
    accuracy.update({
        "filtered_full_path_correct": [int((full_grouped & filtered_top1).sum().item())],
        "filtered_full_path_count": [int(full_grouped.sum().item())],
        "filtered_full_path_top5_correct": [int((full_grouped & filtered_top5.any(dim=-1)).sum().item())],
        "filtered_full_path_top5_count": [int(full_grouped.sum().item())],
    })

    frequency_by_node = getattr(head, "training_frequency_by_node", None)
    if frequency_by_node is not None:
        frequency_buckets = (
            ("zero", 0, 0),
            ("one", 1, 1),
            ("two_to_five", 2, 5),
            ("six_to_twenty", 6, 20),
            ("over_twenty", 21, None),
        )
        target_frequencies = torch.tensor(
            [int(frequency_by_node.get(int(node_id), 0)) for node_id in selected_nodes.tolist()],
            dtype=torch.long,
            device=selected_logits.device,
        )
        frequency_metrics = {
            "raw_top1": top1_full,
            "raw_top5": top5_full.any(dim=-1),
            "filtered_top1": filtered_top1,
            "filtered_top5": filtered_top5.any(dim=-1),
        }
        for bucket, minimum, maximum in frequency_buckets:
            grouped = full_grouped & target_frequencies.eq(minimum) if maximum == minimum else full_grouped & target_frequencies.ge(minimum)
            if maximum is not None and maximum != minimum:
                grouped &= target_frequencies.le(maximum)
            for metric, correct in frequency_metrics.items():
                stem = f"training_frequency_{bucket}_{metric}"
                accuracy[f"{stem}_correct"] = [int((grouped & correct).sum().item())]
                accuracy[f"{stem}_count"] = [int(grouped.sum().item())]

    if getattr(head, "candidate_aware_loss", False):
        family_ids = selected_paths[:, 4]
        family_correct_top1 = 0
        family_correct_top5 = 0
        family_count = int(full_grouped.sum().item())
        if family_count:
            with torch.no_grad():
                terminal_scores = head._terminal_log_scores(selected_logits)
            full_depth_leaf_ids = set(head.full_depth_leaf_ids)
            for family_id in torch.unique(family_ids[full_grouped]).detach().cpu().tolist():
                family_id = int(family_id)
                rows = full_grouped & family_ids.eq(family_id)
                leaf_ids = [leaf_id for leaf_id in head.descendant_leaf_ids[family_id] if leaf_id in full_depth_leaf_ids]
                if not leaf_ids:
                    raise ValueError(f"true family {family_id} has no full-depth terminal candidates")
                candidates = torch.tensor(leaf_ids, dtype=torch.long, device=selected_logits.device)
                scores = terminal_scores[rows].index_select(-1, candidates)
                _values, columns = torch.topk(scores, k=min(5, len(leaf_ids)), dim=-1)
                predicted_leaf_ids = candidates[columns]
                target_leaf_ids = selected_nodes[rows]
                family_correct_top1 += int(predicted_leaf_ids[:, 0].eq(target_leaf_ids).sum().item())
                family_correct_top5 += int(predicted_leaf_ids.eq(target_leaf_ids.unsqueeze(-1)).any(dim=-1).sum().item())
        accuracy["true_family_genus_correct"] = [family_correct_top1]
        accuracy["true_family_genus_count"] = [family_count]
        accuracy["true_family_genus_top5_correct"] = [family_correct_top5]
        accuracy["true_family_genus_top5_count"] = [family_count]

    complex_families = getattr(head, "complex_family_node_ids", frozenset()) if getattr(head, "candidate_aware_loss", False) else frozenset()
    if complex_families:
        family_ids = selected_paths[:, 4]
        complex_mask = full_grouped & torch.tensor(
            [int(value) in complex_families for value in family_ids.detach().cpu().tolist()],
            dtype=torch.bool,
            device=selected_logits.device,
        )
        family_correct_top1 = 0
        family_correct_top5 = 0
        family_count = int(complex_mask.sum().item())
        if family_count:
            with torch.no_grad():
                terminal_scores = head._terminal_log_scores(selected_logits)
            for family_id in torch.unique(family_ids[complex_mask]).detach().cpu().tolist():
                family_id = int(family_id)
                rows = complex_mask & family_ids.eq(family_id)
                full_depth_leaf_ids = set(head.full_depth_leaf_ids)
                leaf_ids = [leaf_id for leaf_id in head.descendant_leaf_ids[family_id] if leaf_id in full_depth_leaf_ids]
                if len(leaf_ids) < 2:
                    raise ValueError(f"complex family {family_id} has fewer than two depth-6 terminal candidates")
                candidates = torch.tensor(leaf_ids, dtype=torch.long, device=selected_logits.device)
                scores = terminal_scores[rows].index_select(-1, candidates)
                values, columns = torch.topk(scores, k=min(5, len(leaf_ids)), dim=-1)
                predicted_leaf_ids = candidates[columns]
                target_leaf_ids = selected_nodes[rows]
                family_correct_top1 += int(predicted_leaf_ids[:, 0].eq(target_leaf_ids).sum().item())
                family_correct_top5 += int(predicted_leaf_ids.eq(target_leaf_ids.unsqueeze(-1)).any(dim=-1).sum().item())
        accuracy["complex_family_genus_top1_correct"] = [family_correct_top1]
        accuracy["complex_family_genus_top1_count"] = [family_count]
        accuracy["complex_family_genus_top5_correct"] = [family_correct_top5]
        accuracy["complex_family_genus_top5_count"] = [family_count]
    return accuracy


def candidate_normalized_conditional_path_nll(
    logits: torch.Tensor,
    trusted_paths: torch.Tensor,
    edge_nll: torch.Tensor,
    trusted_depths: torch.Tensor,
    candidate_masks: torch.Tensor,
    head,
) -> torch.Tensor:
    if logits.ndim != 2 or trusted_paths.shape != (logits.shape[0], 6):
        raise ValueError("candidate-aware path logits and targets have incompatible shapes")
    if edge_nll.shape != trusted_paths.shape or trusted_depths.shape != (logits.shape[0],):
        raise ValueError("candidate-aware trusted depths or edge NLLs have incompatible shapes")
    if candidate_masks.shape != (logits.shape[0], head.node_count):
        raise ValueError("candidate masks do not align with path targets")
    if candidate_masks.dtype != torch.bool or candidate_masks.device != logits.device:
        raise ValueError("candidate masks must be boolean and share the path-logit device")
    if bool(candidate_masks[:, ~head.leaf_nodes].any()):
        raise ValueError("visible identity filtering marked a non-leaf node as a legal candidate")
    if bool((trusted_depths.lt(1) | trusted_depths.gt(6)).any()):
        raise ValueError("candidate-aware supervision requires a trusted taxonomy depth from 1 to 6")

    base_nll = edge_nll.sum(dim=-1)
    complete_rows = torch.nonzero(trusted_depths.eq(6), as_tuple=False).flatten()
    if complete_rows.numel() == 0:
        return base_nll

    leaf_ids = torch.tensor(head.leaf_node_ids, dtype=torch.long, device=logits.device)
    legal_leaves = candidate_masks.index_select(-1, leaf_ids)
    complete_paths = trusted_paths.index_select(0, complete_rows)
    target_leaf_ids = complete_paths[:, 5]
    if bool(target_leaf_ids.lt(0).any()) or bool(target_leaf_ids.ge(head.node_count).any()):
        raise ValueError("complete taxonomy target has no valid leaf at trusted depth 6")
    if bool((~head.leaf_nodes.index_select(0, target_leaf_ids)).any()):
        raise ValueError("complete taxonomy target at depth 6 is not a terminal leaf")
    target_matches = target_leaf_ids.unsqueeze(1).eq(leaf_ids.unsqueeze(0))
    if bool(target_matches.sum(dim=-1).ne(1).any()):
        raise ValueError("complete taxonomy target is absent from the task leaf set")

    complete_legal = legal_leaves.index_select(0, complete_rows)
    if bool((~complete_legal.any(dim=-1)).any()):
        bad = int(torch.nonzero(~complete_legal.any(dim=-1), as_tuple=False)[0, 0].item())
        raise ValueError("empty legal candidate set for complete taxonomy target at selected row " + str(bad))
    target_columns = target_matches.to(dtype=torch.long).argmax(dim=-1)
    target_is_legal = complete_legal.gather(1, target_columns.unsqueeze(1)).squeeze(1)
    if not bool(target_is_legal.all()):
        bad = int(torch.nonzero(~target_is_legal, as_tuple=False)[0, 0].item())
        target_id = int(target_leaf_ids[bad].item())
        raise ValueError("visible candidate set excludes complete taxonomy target leaf " + str(target_id))

    filtered_complete = ~complete_legal.all(dim=-1)
    if not bool(filtered_complete.any()):
        return base_nll

    filtered_rows = complete_rows[filtered_complete]
    filtered_legal = complete_legal[filtered_complete]
    terminal_log_scores = head._terminal_log_scores(
        logits.index_select(0, filtered_rows).to(torch.float64)
    )
    legal_scores = terminal_log_scores.index_select(-1, leaf_ids)
    legal_log_mass = torch.logsumexp(
        legal_scores.masked_fill(~filtered_legal, float("-inf")), dim=-1
    )
    target_log_probability = -base_nll.index_select(0, filtered_rows).to(torch.float64)
    result = base_nll.clone()
    result[filtered_rows] = (legal_log_mass - target_log_probability).to(result.dtype)
    if not bool(torch.isfinite(result).all()):
        raise FloatingPointError("candidate-aware conditional path NLL is non-finite")
    return result


def taxonomy_stats(
    logits: torch.Tensor | None,
    targets: Mapping[str, torch.Tensor],
    head,
    *,
    positions: torch.Tensor | None = None,
    candidate_masks: torch.Tensor | None = None,
    compute_accuracy: bool = False,
) -> dict[str, Any]:
    if getattr(head, "global_leaf_objective", False):
        return head.taxonomy_stats(
            logits, targets, positions=positions, candidate_masks=candidate_masks,
            compute_accuracy=compute_accuracy,
        )
    if logits is None:
        if positions is None or positions.numel() != 0:
            raise ValueError("taxonomy logits are required when computing taxonomy statistics")
        batch_size = targets["mtm_mask"].shape[0]
        zeros = targets["mtm_mask"].new_zeros(batch_size, dtype=torch.float32)
        counts = targets["mtm_mask"].new_zeros(batch_size, dtype=torch.long)
        return {"loss": None, "raw_sum": zeros.sum(), "target_count": 0, "valid_samples": 0, "sample_sums": zeros, "sample_counts": counts, "edge_numerators": [zeros.sum() for _ in range(6)], "edge_counts": [0] * 6, "accuracy": _empty_accuracy() if compute_accuracy else None}
    selected_logits, target_paths, selected_positions, target_nodes = _select_taxonomy_targets(logits, targets, head, positions)
    selected_depths = targets["data_trusted_depth"].long()[selected_positions[:, 0], selected_positions[:, 1]]
    candidate_aware = bool(getattr(head, "candidate_aware_loss", False))
    if candidate_aware:
        if candidate_masks is None or candidate_masks.shape != (selected_logits.shape[0], head.node_count):
            raise ValueError("candidate-aware path loss requires one visible candidate mask per taxonomy target")
        levels = torch.arange(6, device=selected_logits.device).unsqueeze(0)
        trusted_paths = target_paths.clone()
        trusted_paths[levels >= selected_depths.unsqueeze(-1)] = -1
        edge_valid = trusted_paths.ge(0)
        edge_nll = head.edge_negative_log_probs(selected_logits, trusted_paths)
        token_valid = edge_valid.any(dim=-1)
    else:
        trusted_paths = target_paths
        edge_valid = target_paths.ge(0)
        edge_nll = head.edge_negative_log_probs(selected_logits, target_paths)
        token_valid = edge_valid.any(dim=-1)
    token_path_loss = edge_nll.sum(dim=-1)
    if candidate_aware and bool(token_valid.any()):
        candidate_loss = candidate_normalized_conditional_path_nll(
            selected_logits[token_valid],
            trusted_paths[token_valid],
            edge_nll[token_valid],
            selected_depths[token_valid],
            candidate_masks[token_valid],
            head,
        )
        token_path_loss = token_path_loss.clone()
        token_path_loss[token_valid] = candidate_loss
    batch_size = targets["mtm_mask"].shape[0]
    sample_sums = token_path_loss.new_zeros(batch_size)
    sample_counts = torch.zeros(batch_size, dtype=torch.long, device=token_path_loss.device)
    if bool(token_valid.any()):
        sample_indices = selected_positions[:, 0]
        sample_sums.index_add_(0, sample_indices[token_valid], token_path_loss[token_valid])
        sample_counts.index_add_(0, sample_indices[token_valid], torch.ones(int(token_valid.sum().item()), dtype=torch.long, device=sample_counts.device))
    sample_valid = sample_counts.gt(0)
    loss = (sample_sums[sample_valid] / sample_counts[sample_valid].to(token_path_loss.dtype)).mean() if bool(sample_valid.any()) else None
    accuracy = _path_accuracy(selected_logits, targets, head, selected_positions, candidate_masks) if compute_accuracy else None
    return {"loss": loss, "raw_sum": token_path_loss[token_valid].sum(), "target_count": int(token_valid.sum().item()), "valid_samples": int(sample_valid.sum().item()), "sample_sums": sample_sums, "sample_counts": sample_counts, "edge_numerators": [edge_nll[..., level][edge_valid[..., level]].sum() for level in range(6)], "edge_counts": [int(edge_valid[..., level].sum().item()) for level in range(6)], "accuracy": accuracy}


def abundance_stats(prediction: torch.Tensor, targets: Mapping[str, torch.Tensor], delta: float) -> dict[str, Any]:
    valid = targets["mvm_valid_mask"].bool()
    values = F.huber_loss(prediction, targets["mvm_target"], delta=float(delta), reduction="none")
    loss, sample_sums, sample_counts = _sample_mean(values, valid)
    count = int(valid.sum().item())
    if loss is None:
        return {"loss": None, "numerator": None, "count": 0, "valid_samples": 0, "sample_sums": sample_sums, "sample_counts": sample_counts}
    return {"loss": loss, "numerator": values[valid].sum(), "count": count, "valid_samples": int(valid.any(dim=1).sum().item()), "sample_sums": sample_sums, "sample_counts": sample_counts}


def task_loss(output: Mapping[str, Any], view: CorruptionView, *, task: str, huber_delta: float, compute_accuracy: bool = False) -> dict[str, Any] | None:
    if task not in {"mtm", "mvm"}:
        raise ValueError("training task must be mtm or mvm")
    if task == "mtm":
        mtm = taxonomy_stats(
            output["taxonomy_logits"],
            view.targets,
            output["taxonomy_path_head"],
            positions=output.get("taxonomy_positions"),
            candidate_masks=output.get("taxonomy_candidate_masks"),
            compute_accuracy=compute_accuracy,
        )
        mvm = None
        chosen = mtm
    else:
        mtm = None
        mvm = abundance_stats(output["abundance_prediction"], view.targets, huber_delta)
        chosen = mvm
    if chosen["loss"] is None:
        return None
    return {"loss": chosen["loss"], "mtm": mtm, "mvm": mvm}


def joint_loss(output: Mapping[str, Any], view: CorruptionView, *, huber_delta: float, compute_accuracy: bool = False) -> dict[str, Any] | None:
    mtm = taxonomy_stats(
        output["taxonomy_logits"],
        view.targets,
        output["taxonomy_path_head"],
        positions=output.get("taxonomy_positions"),
        candidate_masks=output.get("taxonomy_candidate_masks"),
        compute_accuracy=compute_accuracy,
    )
    mvm = abundance_stats(output["abundance_prediction"], view.targets, huber_delta)
    terms = [mtm["loss"]] if mtm["loss"] is not None else []
    if mvm["loss"] is not None:
        terms.append(mvm["loss"])
    if not terms:
        return None
    return {"loss": sum(terms), "mtm": mtm, "mvm": mvm}
