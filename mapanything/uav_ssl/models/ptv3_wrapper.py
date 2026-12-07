"""PTv3-style UAV SSL wrapper with optional prototype/teacher heads."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class UAVSSLModelOutput:
    embedding: torch.Tensor
    prototype_logits: torch.Tensor | None = None
    feature_pred: torch.Tensor | None = None
    position_pred: torch.Tensor | None = None


class PointEncoderWrapper(nn.Module):
    def __init__(self, encoder: nn.Module | None = None, in_dim: int = 6, embed_dim: int = 128) -> None:
        super().__init__()
        self.encoder = encoder
        self.embed_dim = embed_dim
        self.fallback = None if encoder is not None else nn.Sequential(
            nn.Linear(in_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        if self.encoder is not None:
            out = self.encoder(batch)
            if isinstance(out, dict):
                out = out.get("feat", out.get("features"))
            return out
        x = torch.cat([batch["coord"].float(), batch["feat"].float()], dim=-1)
        return self.fallback(x)


class UAVSSLPTv3Wrapper(nn.Module):
    def __init__(
        self,
        encoder: nn.Module | None = None,
        input_feat_dim: int = 3,
        embed_dim: int = 128,
        prototype_dim: int | None = 128,
        feature_dim: int | None = None,
        position_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.encoder = encoder
        self.fallback = None
        if encoder is None:
            self.fallback = nn.Sequential(
                nn.Linear(3 + input_feat_dim, embed_dim),
                nn.GELU(),
                nn.Linear(embed_dim, embed_dim),
            )
        self.prototype_head = None if prototype_dim is None else nn.Linear(embed_dim, prototype_dim, bias=False)
        self.feature_head = None if feature_dim is None else nn.Linear(embed_dim, feature_dim)
        self.position_head = None if position_dim is None else nn.Linear(embed_dim, position_dim)

    def _encode(self, inputs) -> torch.Tensor:
        if self.encoder is not None:
            out = self.encoder(inputs.as_dict() if hasattr(inputs, "as_dict") else inputs)
            if isinstance(out, dict):
                out = out.get("feat", out.get("features"))
        else:
            coord = inputs.coord if hasattr(inputs, "coord") else inputs["coord"]
            feat = inputs.feat if hasattr(inputs, "feat") else inputs["feat"]
            out = self.fallback(torch.cat([coord.float(), feat.float()], dim=-1))
        if out.shape[-1] != self.embed_dim:
            raise ValueError(f"encoder embedding dim must be {self.embed_dim}, got {out.shape[-1]}")
        return out

    def forward(self, inputs, return_feature: bool = True, return_position: bool = True) -> UAVSSLModelOutput:
        embedding = self._encode(inputs)
        return UAVSSLModelOutput(
            embedding=embedding,
            prototype_logits=None if self.prototype_head is None else self.prototype_head(embedding),
            feature_pred=None if (self.feature_head is None or not return_feature) else self.feature_head(embedding),
            position_pred=None if (self.position_head is None or not return_position) else self.position_head(embedding),
        )
