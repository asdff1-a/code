import torch
import torch.nn as nn
import torch.nn.functional as F


class ContrastiveLoss(nn.Module):
    def __init__(self, batch_size, temperature, device, feature_dim):
        super(ContrastiveLoss, self).__init__()
        self.batch_size = batch_size
        self.temperature = temperature
        self.device = device

        self.attention_mlp = nn.Sequential(
            nn.Linear(feature_dim * 2, feature_dim),
            nn.ReLU(),
            nn.Linear(feature_dim, feature_dim),
            nn.ReLU(),
            nn.Linear(feature_dim, 1)
        )

    def forward(self, h_i, h_j, weight=None, R=None, H=None):
        N = self.batch_size
        similarity_matrix = torch.matmul(h_i, h_j.T) / self.temperature
        positives = torch.diag(similarity_matrix)

        exp_sim = torch.exp(similarity_matrix)
        exp_pos = torch.exp(positives)

        mask = torch.ones((N, N)).to(self.device)
        mask = mask.fill_diagonal_(0)

        if R is not None and H is not None:
            concat_feat = torch.cat([R, H], dim=1)
            attention_scores = self.attention_mlp(concat_feat).squeeze()
            y_v = F.softmax(attention_scores, dim=0)

            weighted_exp_sim = exp_sim * y_v.unsqueeze(0)
        else:
            weighted_exp_sim = exp_sim

        sum_weighted_negatives = torch.sum(weighted_exp_sim * mask, dim=1)

        loss_partial = -(positives - torch.log(exp_pos + sum_weighted_negatives))
        loss = torch.sum(loss_partial) / N

        if weight is not None:
            loss = weight * loss

        return loss