"""Paper-shaped model and training objective. See docs for assumptions and evidence."""
from dataclasses import asdict
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file
from .model import ROOT, MicroVLA, Recipe, static_recipe
from .data import transform


def initialize(index, split='train', pretrain=True):
    m = MicroVLA(static_recipe())
    if pretrain:
        raw = load_file(str(ROOT/'weights/theia/model.safetensors'))
        prefix = 'backbone.model.'
        vit = {k[len(prefix):]:v for k,v in raw.items() if k.startswith(prefix)}
        m.vision.vit.load_state_dict(vit, strict=True)
    # Identity initialization keeps both visual pathways alive at step 0.
    for mod in (m.fusion.film, m.fusion.attn.pool):
        nn.init.ones_(mod.gamma_proj.bias)
        nn.init.zeros_(mod.beta_proj.bias)
    stats = index.summary['by_split'][split]
    m.action_mean.copy_(torch.tensor(stats['mean']))
    m.action_std.copy_(torch.tensor(stats['std']).clamp_min(1e-6))
    return m


def masked_l1(pred, target, valid):
    """Mean over all valid coordinates. Supports either simulator or joint actions."""
    if pred.shape != target.shape or pred.shape[:2] != valid.shape:
        raise ValueError('Expected matching [B,K,A] arrays and a [B,K] validity mask')
    error = (pred-target).abs().mean(dim=-1)
    return (error*valid).sum()/valid.sum().clamp_min(1)


def info_nce(left, right, temperature=.1):
    """Symmetric in-batch contrastive objective; row i matches column i."""
    if temperature <= 0 or left.shape != right.shape or left.shape[0] < 2:
        raise ValueError('Need matching views, >1 pair and positive temperature')
    z1, z2 = F.normalize(left.float(),dim=-1), F.normalize(right.float(),dim=-1)
    logits = z1 @ z2.T / temperature
    indices = torch.arange(len(left),device=left.device)
    return 0.5*(F.cross_entropy(logits,indices)+F.cross_entropy(logits.T,indices))


def projection(dim):
    return nn.Sequential(nn.Linear(dim,512),nn.GELU(),nn.Linear(512,256))


def condition(m, batch, table, device):
    b, parts = batch['state'].shape[:2]
    imgs = transform(batch['images'].flatten(0,1).to(device, non_blocking=True),device)
    proprio = batch['state'].flatten(0,1).to(device,non_blocking=True)
    emb = table[batch['label'].to(device)].repeat_interleave(parts,0)
    tok = m.images(imgs[:,0],imgs[:,1])
    return m.features(tok,emb,proprio).reshape(b,parts,-1)


def losses_from_condition(m, projector, cond, batch, device, temperature=.1):
    pred = m.head(cond[:,0],m.recipe)
    expert = m.normalize(batch['target'].to(device,non_blocking=True))
    action = masked_l1(pred, expert, batch['mask'].to(device,non_blocking=True))
    if cond.size(1)==1:
        return action, action.new_zeros(())
    z = projector(cond)
    return action, info_nce(z[:,0],z[:,1],temperature)


def batch_loss(m, projector, batch, table, device, temperature=.1):
    cond = condition(m, batch, table, device)
    return losses_from_condition(m, projector, cond, batch, device, temperature)


def backward_cached(m, projector, batch, table, device, temperature, weight, divisor, slice_size):
    """Two passes through the deterministic encoder, one global softmax and mask.

    Gradient at the fused condition is cached, then applied to recomputed slices.
    Requires no dropout, batch-dependent normalization or in-forward RNG in the encoder.
    Both the action head and auxiliary projector see the full batch exactly once.
    """
    count=len(batch['label'])
    if not 0<slice_size<=count:
        raise ValueError('Invalid cache slice size')
    def piece(i):
        return {k:v[i:i+slice_size] for k,v in batch.items()}
    starts=range(0,count,slice_size)
    with torch.no_grad():
        saved=torch.cat([condition(m,piece(i),table,device) for i in starts])
    saved.requires_grad_()
    action,ssl=losses_from_condition(m,projector,saved,batch,device,temperature)
    ((action+weight*ssl)/divisor).backward()
    for i in starts:
        live=condition(m,piece(i),table,device)
        live.backward(saved.grad[i:i+slice_size])
    return action.detach(),ssl.detach()


def save_atomic(path, obj):
    tmp = Path(str(path)+'.tmp')
    torch.save(obj,tmp)
    tmp.replace(path)


def policy_dict(model, step, config):
    return dict(model=model.state_dict(),recipe=asdict(model.recipe),step=step,
                action_mean=model.action_mean.tolist(),action_std=model.action_std.tolist(),
                training=config)


def load_trained(path, device='cpu'):
    ck = torch.load(path, map_location='cpu', weights_only=True)
    model = MicroVLA(Recipe(**ck['recipe']))
    model.load_state_dict(ck['model'],strict=True)
    model.action_mean.copy_(torch.as_tensor(ck['action_mean']))
    model.action_std.copy_(torch.as_tensor(ck['action_std']))
    return model.eval().to(device)

