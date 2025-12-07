# models/hybrid_trust_model.py
"""
Hybrid CNN + MLP model for Trust Scoring.

Inputs per sample:
- logprob_features: (MAX_SEQ_LEN,)  -> CNN branch
- execution_embedding: (EXEC_EMBEDDING_DIM,) -> dense branch
- jaccard_similarity, unmapped_entity_ratio -> scalar features
- invalid_api_count, api_trust_score -> scalar features

Output:
- Binary classification: hallucination vs non-hallucination
- (Later, you can extend to token-level tagging as a separate head.)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import MAX_SEQ_LEN, EXEC_EMBEDDING_DIM


class CNNCodeBranch(nn.Module):
    def __init__(self, in_channels: int = 1, num_filters: int = 64, kernel_sizes=(3,5,7)):
        super().__init__()
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(
                    in_channels=in_channels,
                    out_channels=num_filters,
                    kernel_size=k,
                    padding=k // 2,
                )
                for k in kernel_sizes
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, seq_len) or (batch, channels, seq_len)
        We assume (batch, seq_len) and expand channels = 1.
        """
        if x.dim() == 2:
            x = x.unsqueeze(1)  # (batch, 1, seq_len)
        conv_outs = []
        for conv in self.convs:
            c = conv(x)  # (batch, num_filters, seq_len)
            c = F.relu(c)
            c = F.adaptive_max_pool1d(c, 1).squeeze(-1)  # (batch, num_filters)
            conv_outs.append(c)
        out = torch.cat(conv_outs, dim=-1)  # (batch, num_filters * len(kernel_sizes))
        return out


class HybridTrustModel(nn.Module):
    def __init__(self):
        super().__init__()

        # CNN branch for logprob sequences
        self.cnn_branch = CNNCodeBranch(in_channels=1, num_filters=64, kernel_sizes=(3,5,7))
        cnn_out_dim = 64 * 3

        # Dense branch for execution embedding
        self.exec_fc = nn.Linear(EXEC_EMBEDDING_DIM, 128)

        # MLP for scalar features (ETF + API)
        scalar_in_dim = 4  # jaccard, unmapped, invalid_api_count, api_trust_score
        self.scalar_fc = nn.Linear(scalar_in_dim, 32)

        # Final fusion + classifier
        fusion_in_dim = cnn_out_dim + 128 + 32
        self.fusion_fc1 = nn.Linear(fusion_in_dim, 128)
        self.fusion_fc2 = nn.Linear(128, 1)  # binary classification

    def forward(
        self,
        logprob_features: torch.Tensor,
        execution_embedding: torch.Tensor,
        jaccard_similarity: torch.Tensor,
        unmapped_entity_ratio: torch.Tensor,
        invalid_api_count: torch.Tensor,
        api_trust_score: torch.Tensor,
    ) -> torch.Tensor:
        """
        All inputs are (batch, ...).

        Returns:
            logits: (batch, 1)
        """
        # CNN branch
        cnn_out = self.cnn_branch(logprob_features)  # (batch, cnn_dim)

        # Execution embedding branch
        exec_out = F.relu(self.exec_fc(execution_embedding))  # (batch, 128)

        # Scalar feature branch
        scalar_feats = torch.stack(
            [
                jaccard_similarity,
                unmapped_entity_ratio,
                invalid_api_count,
                api_trust_score,
            ],
            dim=-1,
        )  # (batch, 4)
        scalar_out = F.relu(self.scalar_fc(scalar_feats))  # (batch, 32)

        # Fusion
        fused = torch.cat([cnn_out, exec_out, scalar_out], dim=-1)
        fused = F.relu(self.fusion_fc1(fused))
        logits = self.fusion_fc2(fused)
        return logits
