"""Local reconstruction of the public seqGRU policy. No actuator/serial code.

The checkpoint fixes tensor names and sizes. Forward choices that are not
recoverable from shapes alone are isolated in Recipe and tested on demo clips.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file
from tokenizers import Tokenizer
from .vision import TheiaViT, group, WIDTH

ROOT = Path(__file__).resolve().parents[1]
SEQ_SHA = "740d8a4fba2b335bccf8a6e6b1705f31b1905703d6bfeb91e4669416ae69d6d1"


@dataclass
class Recipe:
    variant: str = "seqgru"
    special: bool = True
    text_scale: str = 'raw'
    text_readout: str = 'last'
    text_norm: bool = False
    cls: bool = True
    film_plus: int = 0
    q_plus: int = 0
    norm: str = 'rms'
    pool_heads: int = 1
    refine_heads: int = 4
    pool_res: str = 'none'
    kv: str = 'film'
    stream_before: bool = True
    pool_scale: float = 1.0
    refine_act: str = 'gelu'
    proj_act: str = 'identity'
    block_act: str = 'gelu'
    final_act: str = 'identity'
    proprio_act: str = 'gelu'
    proprio_final: str = 'identity'


def act(x, name):
    if name == 'identity':
        return x
    return {'gelu': F.gelu, 'silu': F.silu, 'relu': F.relu, 'tanh': torch.tanh}[name](x)


def weighted_norm(x, layer, style):
    if style == 'rms':
        return layer.weight * (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6))
    return F.layer_norm(x, (x.size(-1),), layer.weight)


class TextAdapter(nn.Module):
    def __init__(self, use_gru=True):
        super().__init__()
        if use_gru:
            self.gru = nn.GRU(64, 96, batch_first=True, bidirectional=True)
        self.tokenizer = Tokenizer.from_file(str(ROOT/'weights/potion/tokenizer.json'))
        table = load_file(str(ROOT/'weights/potion/model.safetensors'))['embeddings']
        self.register_buffer('table', table, persistent=False)

    def forward(self, texts, recipe):
        ids = [enc.ids for enc in self.tokenizer.encode_batch(
            list(texts), add_special_tokens=recipe.special)]
        if not all(ids):
            raise ValueError('Each instruction must contain at least one token.')
        # Group by length: padding must not change the backward GRU state.
        groups = {}
        for i, row in enumerate(ids):
            groups.setdefault(len(row), []).append(i)
        out = [None] * len(ids)
        for ix in groups.values():
            word_ids = torch.tensor([ids[i] for i in ix], device=self.table.device)
            x = self.table[word_ids]
            if recipe.text_scale == 'unit':
                x = F.normalize(x, dim=-1)
            elif recipe.text_scale != 'raw':
                x = x * float(recipe.text_scale)
            if hasattr(self, "gru"):
                sequence, h = self.gru(x)
            if not hasattr(self, "gru"):
                y = x.mean(1)
            elif recipe.text_readout == 'last':
                y = torch.cat((h[0], h[1]), dim=-1)
            elif recipe.text_readout == 'mean':
                y = sequence.mean(dim=1)
            else:
                y = sequence[:, -1]
            if recipe.text_norm:
                y = F.normalize(y, dim=-1)
            for j, value in zip(ix, y.unbind(dim=0)):
                out[j] = value
        return torch.stack(out)


class RefineBlock(nn.Module):
    def __init__(self, d=WIDTH):
        super().__init__()
        self.norm_self = nn.RMSNorm(d)
        self.self_attn = nn.MultiheadAttention(d, 4, batch_first=True)
        self.norm_cross_q = nn.RMSNorm(d)
        self.norm_cross_kv = nn.RMSNorm(d)
        self.cross_attn = nn.MultiheadAttention(d, 4, batch_first=True)
        self.norm_ffn = nn.RMSNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 4*d), nn.GELU(), nn.Linear(4*d, d))

    def forward(self, x, memory, r):
        self.self_attn.num_heads = self.cross_attn.num_heads = r.refine_heads
        z = weighted_norm(x, self.norm_self, r.norm)
        x = x + self.self_attn(z, z, z, need_weights=False)[0]
        q = weighted_norm(x, self.norm_cross_q, r.norm)
        k = weighted_norm(memory, self.norm_cross_kv, r.norm)
        x = x + self.cross_attn(q, k, k, need_weights=False)[0]
        z = weighted_norm(x, self.norm_ffn, r.norm)
        return x + self.ffn[2](act(self.ffn[0](z), r.refine_act))


class Fusion(nn.Module):
    def __init__(self, d=WIDTH, text_dim=192, queries=16):
        super().__init__()
        self.width, self.queries = d, queries
        self.film = group(gamma_proj=nn.Linear(text_dim, d), beta_proj=nn.Linear(text_dim, d))
        pool = group(latents=nn.Parameter(torch.randn(queries, d) * .02),
                     gamma_proj=nn.Linear(text_dim, queries*d), beta_proj=nn.Linear(text_dim, queries*d),
                     q_norm=nn.RMSNorm(d))
        self.attn = group(pool=pool, refine_blocks=nn.ModuleList([RefineBlock(d), RefineBlock(d)]))

    def forward(self, tokens, text, stream_embed, r):
        d = self.width
        visual = tokens if r.cls else tokens[:, :, 1:, :]
        if r.stream_before:
            visual = visual + stream_embed[None, :, None, :]
        raw = visual.flatten(1, 2)
        gamma = self.film.gamma_proj(text) + r.film_plus
        beta = self.film.beta_proj(text)
        x = gamma.unsqueeze(1) * raw + beta.unsqueeze(1)
        if not r.stream_before:
            x = (x.view_as(visual) + stream_embed[None, :, None, :]).flatten(1, 2)
        pool = self.attn.pool
        latent = pool.latents * (pool.gamma_proj(text).view(-1, self.queries, d) + r.q_plus)
        latent = latent + pool.beta_proj(text).view(-1, self.queries, d)
        q = weighted_norm(latent, pool.q_norm, r.norm)
        h = r.pool_heads
        qh, kh = [v.reshape(v.size(0), -1, h, d//h).transpose(1, 2) for v in (q, x)]
        z = F.scaled_dot_product_attention(qh * r.pool_scale, kh, kh)
        z = z.transpose(1, 2).reshape(q.shape)
        if r.pool_res != 'none':
            z = z + (q if r.pool_res == 'q' else latent)
        for block in self.attn.refine_blocks:
            z = block(z, x if r.kv == 'film' else raw, r)
        return z


class MLPHead(nn.Module):
    def __init__(self, hidden=512, input_size=3136, blocks=5, action_dim=7):
        super().__init__()
        self.action_dim = action_dim
        self.proj = nn.Linear(input_size, hidden)
        self.blocks = nn.ModuleList(group(norm=nn.LayerNorm(hidden), fc1=nn.Linear(hidden, hidden),
                                         fc2=nn.Linear(hidden, hidden)) for _ in range(blocks))
        self.norm = nn.LayerNorm(hidden)
        self.out = nn.Linear(hidden, 16*action_dim)

    def forward(self, fused, r):
        h = act(self.proj(fused), r.proj_act)
        for block in self.blocks:
            h = h + block.fc2(act(block.fc1(block.norm(h)), r.block_act))
        return self.out(act(self.norm(h), r.final_act)).reshape(-1, 16, self.action_dim)


class MicroVLA(nn.Module):
    def __init__(self, recipe=None):
        super().__init__()
        self.recipe = recipe or Recipe()
        v = self.recipe.variant
        if v not in ("paper", "seqgru", "big"):
            raise ValueError(v)
        self.width = 768 if v == "big" else 192
        queries = 16 if v == "seqgru" else 8
        self.cond_dim = self.width * queries + 64
        self.vision = group(vit=TheiaViT(self.width))
        self.stream_embed = nn.Parameter(torch.randn(2, self.width)*0.02)
        self.text_adapter = TextAdapter(use_gru=v=="seqgru")
        self.fusion = Fusion(self.width, 192 if v == "seqgru" else 64, queries)
        self.proprio_proj = nn.Sequential(nn.Linear(8, 64), nn.GELU(), nn.Linear(64, 64))
        self.head = MLPHead(1024 if v == "big" else 512, self.cond_dim, 12 if v == "big" else 5)
        self.register_buffer("action_mean", torch.zeros(7), persistent=False)
        self.register_buffer("action_std", torch.ones(7), persistent=False)

    def images(self, agentview, wrist_image):
        pair = torch.stack((agentview, wrist_image), dim=1)
        tokens = self.vision.vit(pair.flatten(0, 1))
        return tokens.view(pair.shape[0], 2, 197, self.width)

    def embed(self, texts):
        return self.text_adapter(texts, self.recipe)

    def features(self, tokens, text, proprio):
        r = self.recipe
        pooled = self.fusion(tokens, text, self.stream_embed, r)
        p = act(self.proprio_proj[0](proprio), r.proprio_act)
        state = act(self.proprio_proj[2](p), r.proprio_final)
        return torch.cat((pooled.flatten(1), state), dim=-1)

    def forward(self, agentview, texts, wrist_image, proprio):
        tokens = self.images(agentview, wrist_image)
        emb = self.embed(texts) if not torch.is_tensor(texts) else texts
        return self.head(self.features(tokens, emb, proprio), self.recipe)

    def denormalize(self, pred):
        return pred * self.action_std + self.action_mean

    def normalize(self, target):
        return (target - self.action_mean) / self.action_std


BIG_SHA = "a9437c64ca4b60138e6fe529a353587b37891ebe0ca1a731fcfb345a87755552"


def static_recipe(variant='paper', **kwargs):
    return Recipe(variant=variant, special=False, text_norm=True, text_readout='mean', **kwargs)


def load_policy(device='cpu', recipe=None, checkpoint=None):
    big = recipe is not None and recipe.variant == "big"
    hub_path = 'weights/big/ckpt_400000.pt' if big else 'weights/seqgru/model.pt'
    path = Path(checkpoint) if checkpoint else ROOT/hub_path
    if checkpoint is None:
        with path.open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != (BIG_SHA if big else SEQ_SHA):
                raise RuntimeError('Public checkpoint digest mismatch')
    ck = torch.load(path, weights_only=True, map_location='cpu', mmap=True)
    model = MicroVLA(recipe)
    model.load_state_dict(ck['model'], strict=True)
    model.action_mean.copy_(torch.as_tensor(ck['action_mean']))
    model.action_std.copy_(torch.as_tensor(ck['action_std']))
    if not torch.isfinite(model.action_std).all() or model.action_std.min() <= 0:
        raise ValueError('action_std must be finite and positive')
    return model.eval().to(device)

