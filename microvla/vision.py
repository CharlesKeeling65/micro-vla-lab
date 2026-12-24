"""Theia/DeiT-tiny patch tokens. Independent PyTorch implementation.

The names below follow the Hugging Face ViT state dictionary. No remote/custom
Python code is imported. This is a reimplementation, not the Theia release.
"""
import torch
from torch import nn
from torch.nn import functional as F

WIDTH = 192


def group(**modules):
    obj = nn.Module()
    for key, value in modules.items():
        setattr(obj, key, value)
    return obj


class TransformerBlock(nn.Module):
    def __init__(self, d=WIDTH):
        super().__init__()
        self.heads = d // 64
        self.layernorm_before = nn.LayerNorm(d, eps=1e-12)
        self.layernorm_after = nn.LayerNorm(d, eps=1e-12)
        qkv = group(query=nn.Linear(d, d), key=nn.Linear(d, d), value=nn.Linear(d, d))
        self.attention = group(attention=qkv, output=group(dense=nn.Linear(d, d)))
        self.intermediate = group(dense=nn.Linear(d, d * 4))
        self.output = group(dense=nn.Linear(d * 4, d))

    def forward(self, tokens):
        n, length, width = tokens.shape
        z = self.layernorm_before(tokens)
        pieces = self.attention.attention
        q, k, v = [p(z).reshape(n, length, self.heads, width // self.heads).transpose(1, 2)
                   for p in (pieces.query, pieces.key, pieces.value)]
        h = F.scaled_dot_product_attention(q, k, v)
        tokens = tokens + self.attention.output.dense(h.transpose(1, 2).reshape(n, length, width))
        return tokens + self.output.dense(F.gelu(self.intermediate.dense(self.layernorm_after(tokens))))


class TheiaViT(nn.Module):
    """[N,3,224,224] -> [N,197,width]. Token 0 is CLS. No classifier."""
    def __init__(self, width=WIDTH):
        super().__init__()
        self.checkpoint_blocks = 0
        self.embeddings = group(
            patch_embeddings=group(projection=nn.Conv2d(3, width, 16, stride=16)),
            cls_token=nn.Parameter(torch.zeros(1, 1, width)),
            position_embeddings=nn.Parameter(torch.randn(1, 197, width) * 0.02))
        self.encoder = group(layer=nn.ModuleList(TransformerBlock(width) for _ in range(12)))
        self.layernorm = nn.LayerNorm(width, eps=1e-12)

    def forward(self, images):
        e = self.embeddings
        patch = e.patch_embeddings.projection(images).flatten(2).transpose(1, 2)
        x = torch.cat((e.cls_token.expand(images.shape[0], -1, -1), patch), dim=1)
        x = x + e.position_embeddings
        for i,layer in enumerate(self.encoder.layer):
            if i < self.checkpoint_blocks and self.training and torch.is_grad_enabled():
                # Blocks have no stochastic layers or batch-dependent statistics.
                from torch.utils.checkpoint import checkpoint
                x = checkpoint(layer,x,use_reentrant=False,preserve_rng_state=False)
            else:
                x = layer(x)
        return self.layernorm(x)

