"""Hybrid encoder (Suraj): ResNet-18 conv stem up to layer2, then 4 transformer encoder layers.

Input  : (B, 3, 224, 224), ImageNet-normalized (what the shared dataloader gives).
Output : (B, 196, dim) tokens, after a final LayerNorm.  dim = 384 by default.

Shapes inside:
  conv1/bn1/relu/maxpool -> (B,  64, 56, 56)
  layer1                 -> (B,  64, 56, 56)
  layer2                 -> (B, 128, 28, 28)
  proj (2x2 conv, s=2)   -> (B, dim, 14, 14) -> 196 tokens   (same token count as ViT-Tiny)
  + learned pos embed, 4 pre-norm transformer blocks, LayerNorm

The stem modules are taken straight from torchvision.models.resnet18, so the parameter
names are exactly torchvision's (conv1.*, bn1.*, layer1.*, layer2.*) and the ImageNet
weights load with no renaming. For the pretrained run only the stem is pretrained;
proj, pos_embed and the transformer blocks stay random (as planned).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

STEM_PREFIXES = ("conv1.", "bn1.", "layer1.", "layer2.")


class Attention(nn.Module):
    def __init__(self, dim, heads, drop=0.0):
        super().__init__()
        assert dim % heads == 0
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = drop
        self.proj_drop = nn.Dropout(drop)
        self.store_attn = False          # set True to keep attention maps (for figures)
        self.last_attn = None

    def forward(self, x):
        B, N, C = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        if self.store_attn:
            attn = ((q @ k.transpose(-2, -1)) * (q.shape[-1] ** -0.5)).softmax(-1)
            self.last_attn = attn.detach()                      # (B, heads, N, N)
            out = attn @ v
        else:
            p = self.attn_drop if self.training else 0.0
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=p)
        return self.proj_drop(self.proj(out.transpose(1, 2).reshape(B, N, C)))


class Block(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=4, drop=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, heads, drop)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio), nn.GELU(), nn.Dropout(drop),
            nn.Linear(dim * mlp_ratio, dim), nn.Dropout(drop),
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class HybridEncoder(nn.Module):
    def __init__(self, pretrained_stem=False, dim=384, depth=4, heads=6, mlp_ratio=4, drop=0.1,
                 pretrained=None):
        super().__init__()
        if pretrained is not None:                             # old name, still accepted
            pretrained_stem = pretrained
        r = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained_stem else None)
        # keep torchvision's module names so the state_dict keys match exactly
        self.conv1, self.bn1, self.relu, self.maxpool = r.conv1, r.bn1, r.relu, r.maxpool
        self.layer1, self.layer2 = r.layer1, r.layer2
        del r                                                  # drop layer3/4/fc

        self.proj = nn.Conv2d(128, dim, kernel_size=2, stride=2)   # 28x28 -> 14x14
        self.pos_embed = nn.Parameter(torch.zeros(1, 196, dim))
        self.pos_drop = nn.Dropout(drop)
        self.blocks = nn.ModuleList([Block(dim, heads, mlp_ratio, drop) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.out_dim = dim
        self.num_tokens = 196

        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        for m in self.blocks.modules():                        # only the transformer part
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)

    def stem(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        return self.layer2(self.layer1(x))                     # (B, 128, 28, 28)

    def forward(self, x):
        x = self.proj(self.stem(x)).flatten(2).transpose(1, 2)  # (B, 196, dim)
        x = self.pos_drop(x + self.pos_embed)
        for b in self.blocks:
            x = b(x)
        return self.norm(x)                                    # (B, 196, dim)

    def pooled(self, tokens):
        """(B, N, D) -> (B, D): mean of tokens (input for the object-position head)."""
        return tokens.mean(1)

    def param_groups(self, lr, weight_decay=0.05, stem_lr_mult=1.0):
        """Optional: AdamW param groups. For the pretrained run you can pass
        stem_lr_mult=0.1 so the ImageNet stem moves slower than the random transformer."""
        stem, rest = [], []
        for n, p in self.named_parameters():
            (stem if n.startswith(STEM_PREFIXES) else rest).append(p)
        return [{"params": stem, "lr": lr * stem_lr_mult, "weight_decay": weight_decay},
                {"params": rest, "lr": lr, "weight_decay": weight_decay}]


def load_resnet_stem(encoder, state_dict):
    """Load a torchvision ResNet-18 state_dict (e.g. from a local .pth) into the stem only.
    Returns the number of tensors loaded. Raises if any stem key is missing."""
    stem_sd = {k: v for k, v in state_dict.items() if k.startswith(STEM_PREFIXES)}
    missing, unexpected = encoder.load_state_dict(stem_sd, strict=False)
    missing_stem = [k for k in missing if k.startswith(STEM_PREFIXES)]
    assert not missing_stem and not unexpected, (missing_stem, unexpected)
    return len(stem_sd)


if __name__ == "__main__":
    enc = HybridEncoder()
    x = torch.randn(2, 3, 224, 224)
    t = enc(x)
    print("tokens", tuple(t.shape), "pooled", tuple(enc.pooled(t).shape))
    print("params (M): total %.2f" % (sum(p.numel() for p in enc.parameters()) / 1e6))
