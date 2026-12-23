import torch
from torch import nn
TIMES = ("Week 6", "Week 12", "Week 26")

class DualHead(nn.Module):
    def __init__(self, hidden, features):
        super().__init__()
        self.time = nn.Embedding(len(TIMES), 16)
        self.shared = nn.Sequential(nn.Linear(2 * hidden + 2 * features + 16, 128), nn.GELU())
        self.abundance = nn.Linear(128, features)
        self.embedding = nn.Linear(128, hidden)

    def forward(self, recipient, donor, baseline, donor_abundance, time):
        joined = torch.cat((recipient, donor, baseline, donor_abundance, self.time(time)), dim=1)
        shared = self.shared(joined)
        return self.abundance(shared), self.embedding(shared)
