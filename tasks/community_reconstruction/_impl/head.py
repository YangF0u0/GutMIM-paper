from __future__ import annotations
from pathlib import Path
from typing import Any, Mapping, Sequence
from collections import defaultdict, deque
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F


class MembershipCompositionHead(nn.Module):

    def __init__(self, hidden: int, n_taxa: int, *, optimized: bool, dropout: float=0.1):
        super().__init__()
        self.n_taxa = int(n_taxa)
        self.optimized = bool(optimized)
        self.membership_projection = nn.Linear(self.n_taxa, hidden, bias=False)
        if self.optimized:
            self.strain_residual = nn.Embedding(self.n_taxa + 1, hidden, padding_idx=0)
            nn.init.normal_(self.strain_residual.weight, mean=0.0, std=0.02)
            with torch.no_grad():
                self.strain_residual.weight[0].zero_()
            self.context_norm = nn.LayerNorm(2 * hidden)
            self.scorer = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
        else:
            self.cls_norm = nn.LayerNorm(hidden)
            self.decoder = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, self.n_taxa))

    def logits(self, pooled: torch.Tensor, membership: torch.Tensor) -> torch.Tensor:
        if membership.ndim != 2 or membership.shape[1] != self.n_taxa:
            raise ValueError('Membership must have shape [batch, n_taxa]')
        member_mask = membership.bool()
        if (~member_mask.any(dim=1)).any():
            raise ValueError('Every BHI assembly must contain at least one declared strain')
        context = pooled + self.membership_projection(member_mask.to(pooled.dtype))
        if not self.optimized:
            return self.decoder(self.cls_norm(context)).masked_fill(~member_mask, -torch.inf)
        strain_ids = torch.arange(1, self.n_taxa + 1, device=pooled.device)
        residual = self.strain_residual(strain_ids)
        expanded_context = context[:, None, :].expand(-1, self.n_taxa, -1)
        expanded_residual = residual[None, :, :].expand(pooled.shape[0], -1, -1)
        features = self.context_norm(torch.cat([expanded_context, expanded_residual], dim=-1))
        scores = self.scorer(features).squeeze(-1)
        return scores.masked_fill(~member_mask, -torch.inf)

    def forward(self, pooled: torch.Tensor, membership: torch.Tensor) -> torch.Tensor:
        logits = self.logits(pooled, membership)
        return torch.softmax(logits, dim=-1).masked_fill(~membership.bool(), 0.0)

    def phylogeny_loss(self, distances: torch.Tensor, margin: float) -> torch.Tensor:
        if not self.optimized:
            return next(self.parameters()).new_zeros(())
        values = F.normalize(self.strain_residual.weight[1:], p=2, dim=-1)
        embedding_distance = torch.cdist(values, values, p=2)
        topological = distances.to(values.device)
        losses = []
        n_taxa = int(topological.shape[0])
        for anchor in range(n_taxa):
            for closer in range(n_taxa):
                for farther in range(n_taxa):
                    if topological[anchor, closer] < topological[anchor, farther]:
                        losses.append(F.relu(embedding_distance[anchor, closer] - embedding_distance[anchor, farther] + float(margin)))
        if not losses:
            raise ValueError('Topology has no ordered strain-distance triplets')
        return torch.stack(losses).mean()
