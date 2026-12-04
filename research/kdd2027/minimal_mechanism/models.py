"""Small matched continuous and VQ models without observation bypasses."""
from __future__ import annotations

import copy
import torch
from torch import nn
from torch.nn import functional as F


class Representation(nn.Module):
    def __init__(self, discrete: bool):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(8, 32), nn.GELU(), nn.Linear(32, 4))
        self.decoder = nn.Sequential(nn.Linear(4, 32), nn.GELU(), nn.Linear(32, 8))
        self.discrete = discrete
        self.codebook = nn.Embedding(4, 4) if discrete else None

    def encode(self, x, quantize=True):
        latent = self.encoder(x)
        zero = latent.sum() * 0
        if not self.discrete or not quantize:
            return latent, zero, torch.full((len(x),), -1, device=x.device, dtype=torch.long)
        distances = (latent[:, None, :] - self.codebook.weight[None, :, :]).square().sum(-1)
        ids = distances.argmin(1)
        code = self.codebook(ids)
        vq_loss = F.mse_loss(code, latent.detach()) + 0.25 * F.mse_loss(latent, code.detach())
        straight_through = latent + (code - latent).detach()
        return straight_through, vq_loss, ids

    def initialize_codes(self, x, seed):
        """Training-only Lloyd initialization; four codes for sixteen observation types."""
        if not self.discrete:
            return
        with torch.no_grad():
            latent = self.encoder(x)
            generator = torch.Generator().manual_seed(seed)
            centers = latent[torch.randperm(len(latent), generator=generator)[:4]].clone()
            for _ in range(20):
                ids = (latent[:, None] - centers[None]).square().sum(-1).argmin(1)
                for k in range(4):
                    if (ids == k).any():
                        centers[k] = latent[ids == k].mean(0)
            self.codebook.weight.copy_(centers)


class Model(nn.Module):
    def __init__(self, discrete):
        super().__init__()
        self.representation = Representation(discrete)
        self.predictor = nn.Sequential(nn.Linear(4, 32), nn.GELU(), nn.Linear(32, 1))
        self.policy = nn.Sequential(nn.Linear(7, 32), nn.GELU(), nn.Linear(32, 3))

    def forward(self, x, context=None, quantize=True):
        latent, vq_loss, ids = self.representation.encode(x, quantize=quantize)
        output = {"prediction": self.predictor(latent).squeeze(-1),
                  "reconstruction": self.representation.decoder(latent), "vq_loss": vq_loss, "codes": ids}
        if context is not None:
            output["logits"] = self.policy(torch.cat((latent, context), -1))
        return output


def clone(model):
    result = copy.deepcopy(model)
    for parameter in result.parameters():
        parameter.requires_grad_(True)
    return result


def freeze_except(model, mode):
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    modules = {"prediction_head": [model.predictor], "prediction_joint": [model.representation, model.predictor],
               "decision_joint": [model.representation, model.predictor, model.policy], "headonly": [model.policy],
               "reconstruction": [model.representation]}[mode]
    for module in modules:
        for parameter in module.parameters():
            parameter.requires_grad_(True)


def parameter_counts(model):
    return {"all": sum(p.numel() for p in model.parameters()),
            "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "encoder": sum(p.numel() for p in model.representation.encoder.parameters()),
            "decoder": sum(p.numel() for p in model.representation.decoder.parameters()),
            "prediction_head": sum(p.numel() for p in model.predictor.parameters()),
            "policy_head": sum(p.numel() for p in model.policy.parameters()),
            "codebook": 16 if model.representation.discrete else 0}
