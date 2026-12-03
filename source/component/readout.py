import torch
import torch.nn as nn
import torch.nn.functional as F

class AttentionPool(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.pool_vec = nn.Sequential(
            nn.Tanh(),
            nn.Linear(in_dim, 1)
        )

    def forward(self, node_emb):
        """
        node_emb: [B, N, D]
        returns:  [B, D]
        """
        scores = self.pool_vec(node_emb).squeeze(-1)  # [B, N]
        socres_weights = F.softmax(scores, dim=1).unsqueeze(-1)  # [B, N, 1]
        graph_emb = torch.sum(socres_weights * node_emb, dim=1)

        return graph_emb, socres_weights


class GeneralReadout((nn.Module)):
    def __init__(self, mode='mean'):
        super().__init__()
        self.mode = mode

    def forward(self, node_emb):
        if self.mode == 'mean':
            return node_emb.mean(dim=1)

        elif self.mode == 'sum':
            return node_emb.sum(dim=1)

        elif self.mode == 'max':
            return node_emb.max(dim=1)[0]

        elif self.mode == 'min':
            return node_emb.min(dim=1)[0]

        elif self.mode == 'std':
            mean = node_emb.mean(dim=1, keepdim=True)
            std = node_emb.std(dim=1)
            return torch.cat([mean.squeeze(1), std], dim=1)