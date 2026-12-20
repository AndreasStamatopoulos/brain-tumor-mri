"""R34 + four Swin blocks + one SS2D + one deep cross-attention skip.

SS2D is a four-route Mamba-1-style selective state-space recurrence.
It uses standard PyTorch operations: no mamba-ssm, Triton or nvcc required.
Activation checkpointing changes storage/recomputation, not the recurrence.
Sources and implementation choices are documented in docs/architecture.md.
"""
import math
from pathlib import Path
from typing import List
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from torchvision.models import resnet34, ResNet34_Weights
from torchvision.models.swin_transformer import SwinTransformerBlock
from artifact_io import sha256_file


@torch.jit.script
def scan_chunk(u: torch.Tensor, delta: torch.Tensor, b: torch.Tensor,
               c: torch.Tensor, a: torch.Tensor, d: torch.Tensor,
               state: torch.Tensor):
    # u,delta: B,K,D,L; b,c: B,K,N,L; a: K,D,N; d: K,D
    outputs = torch.jit.annotate(List[torch.Tensor], [])
    for t in range(u.size(-1)):
        dt = delta[:, :, :, t].unsqueeze(-1)
        ut = u[:, :, :, t]
        transition = torch.exp(dt * a.unsqueeze(0))
        state = transition * state + dt * b[:, :, :, t].unsqueeze(2) * ut.unsqueeze(-1)
        yt = (state * c[:, :, :, t].unsqueeze(2)).sum(-1) + d.unsqueeze(0) * ut
        outputs.append(yt)
    return torch.stack(outputs, dim=-1), state


def selective_scan(u, delta, b, c, a, d, chunk_size=16, recompute=True):
    state = u.new_zeros(u.shape[0], u.shape[1], u.shape[2], a.shape[-1])
    ys = []
    for start in range(0, u.shape[-1], chunk_size):
        end = start + chunk_size
        args = (u[..., start:end], delta[..., start:end], b[..., start:end],
                c[..., start:end], a, d, state)
        if recompute and torch.is_grad_enabled() and any(v.requires_grad for v in args):
            # Reentrant checkpointing is deliberate: scripted graph optimization
            # can change saved-tensor order between non-reentrant forward/replay.
            # This block is deterministic and standard loss.backward() is used.
            y, state = checkpoint(scan_chunk, *args, use_reentrant=True,
                                  preserve_rng_state=False)
        else:
            y, state = scan_chunk(*args)
        ys.append(y)
    return torch.cat(ys, dim=-1)


def scan_routes(x):
    row = x.flatten(2)
    col = x.transpose(2, 3).contiguous().flatten(2)
    return torch.stack((row, col, row.flip(-1), col.flip(-1)), dim=1)


def merge_routes(y, h, w):
    # Invert column-major flattening, then add all four directions.
    row = y[:, 0] + y[:, 2].flip(-1)
    col = y[:, 1] + y[:, 3].flip(-1)
    return row.reshape(-1, y.shape[2], h, w) + col.reshape(
        -1, y.shape[2], w, h).transpose(2, 3)


class SS2D(nn.Module):
    def __init__(self, channels=512, state_size=16, expand=2, chunk_size=16):
        super().__init__()
        self.inner = channels * expand
        self.state_size = state_size
        self.rank = math.ceil(channels / 16)
        self.chunk_size = chunk_size
        self.pre_norm = nn.LayerNorm(channels, eps=1e-5)
        self.in_proj = nn.Linear(channels, 2 * self.inner, bias=False)
        self.dwconv = nn.Conv2d(self.inner, self.inner, 3, padding=1,
                                groups=self.inner, bias=True)
        self.x_proj = nn.Parameter(torch.empty(4, self.rank + 2 * state_size, self.inner))
        self.dt_weight = nn.Parameter(torch.empty(4, self.inner, self.rank))
        self.dt_bias = nn.Parameter(torch.empty(4, self.inner))
        self.a_log = nn.Parameter(torch.arange(1, state_size + 1, dtype=torch.float32)
                                  .log().repeat(4, self.inner, 1))
        self.d = nn.Parameter(torch.ones(4, self.inner))
        self.out_norm = nn.LayerNorm(self.inner, eps=1e-5)
        self.out_proj = nn.Linear(self.inner, channels, bias=False)
        for k in range(4):
            nn.init.kaiming_uniform_(self.x_proj[k], a=math.sqrt(5))
        nn.init.uniform_(self.dt_weight, -self.rank ** -0.5, self.rank ** -0.5)
        dt = torch.exp(torch.rand(4, self.inner) * math.log(0.1 / 0.001) + math.log(0.001))
        dt = dt.clamp(min=1e-4)
        with torch.no_grad():
            self.dt_bias.copy_(dt + torch.log(-torch.expm1(-dt)))

    def forward(self, x):
        residual = x
        h, w = x.shape[-2:]
        z = self.in_proj(self.pre_norm(x.permute(0, 2, 3, 1)))
        v, gate = z.chunk(2, dim=-1)
        v = F.silu(self.dwconv(v.permute(0, 3, 1, 2).contiguous()))
        u = scan_routes(v)
        projected = torch.einsum("bkdl,kod->bkol", u, self.x_proj)
        dt, b, c = projected.split((self.rank, self.state_size, self.state_size), dim=2)
        delta = F.softplus(torch.einsum("bkrl,kdr->bkdl", dt, self.dt_weight)
                          + self.dt_bias[None, :, :, None])
        y = selective_scan(u, delta, b, c, -torch.exp(self.a_log), self.d,
                           chunk_size=self.chunk_size, recompute=self.training)
        y = merge_routes(y, h, w).permute(0, 2, 3, 1)
        y = self.out_proj(self.out_norm(y) * F.silu(gate))
        return residual + y.permute(0, 3, 1, 2).contiguous()


class SwinPair(nn.Module):
    def __init__(self, channels, heads):
        super().__init__()
        self.blocks = nn.Sequential(*[
            SwinTransformerBlock(channels, heads, [7, 7], [shift, shift],
                                 mlp_ratio=4.0, dropout=0.0, attention_dropout=0.0,
                                 stochastic_depth_prob=0.0)
            for shift in (0, 3)])
        # Match the initialization used by the full torchvision Swin model.
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.blocks(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()


class DoubleConv(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True))


class UpBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, 2, stride=2)
        self.conv = DoubleConv(out_channels + skip_channels, out_channels)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            raise RuntimeError("Unexpected decoder/skip geometry; input must be 224x224.")
        return self.conv(torch.cat((x, skip), dim=1))


class DeepCrossAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm_decoder = nn.LayerNorm(256)
        self.norm_encoder = nn.LayerNorm(256)
        self.q = nn.Linear(256, 128)
        self.k = nn.Linear(256, 128)
        self.v = nn.Linear(256, 128)
        self.out = nn.Linear(128, 256)
        self.refine = DoubleConv(256, 256)
        for m in (self.q, self.k, self.v, self.out):
            nn.init.trunc_normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)

    def forward(self, decoder, encoder):
        b, channels, h, w = decoder.shape
        d = decoder.flatten(2).transpose(1, 2)
        e = encoder.flatten(2).transpose(1, 2)
        dn, en = self.norm_decoder(d), self.norm_encoder(e)
        q = self.q(dn).reshape(b, h * w, 4, 32).transpose(1, 2)
        k = self.k(en).reshape(b, h * w, 4, 32).transpose(1, 2)
        v = self.v(en).reshape(b, h * w, 4, 32).transpose(1, 2)
        weights = (q @ k.transpose(-2, -1) / math.sqrt(32)).softmax(dim=-1)
        y = (weights @ v).transpose(1, 2).reshape(b, h * w, 128)
        y = (d + self.out(y)).transpose(1, 2).reshape(b, channels, h, w)
        return self.refine(y)


class HybridExperimentA(nn.Module):
    def __init__(self, pretrained=True, weights_path=""):
        super().__init__()
        self.encoder_checkpoint_sha256 = None
        if weights_path:
            self.encoder_checkpoint_sha256 = sha256_file(weights_path)
            if not self.encoder_checkpoint_sha256.startswith("b627a593"):
                raise RuntimeError("Offline weights do not match official ResNet34 IMAGENET1K_V1 (b627a593).")
            encoder = resnet34(weights=None)
            weights = torch.load(Path(weights_path), map_location="cpu", weights_only=True)
            encoder.load_state_dict(weights, strict=True)
        else:
            try:
                encoder = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
            except Exception as exc:
                raise RuntimeError("ResNet34 IMAGENET1K_V1 could not be loaded. "
                                   "No random-initialization fallback is permitted.") from exc
            if pretrained:
                cached = Path(torch.hub.get_dir()) / "checkpoints" / "resnet34-b627a593.pth"
                self.encoder_checkpoint_sha256 = sha256_file(cached)
                if not self.encoder_checkpoint_sha256.startswith("b627a593"):
                    raise RuntimeError("Cached ResNet34 file failed the official SHA-256 prefix check.")
        # Explicitly modify BasicBlocks; torchvision's replace_stride_with_dilation
        # constructor does not support this option for standard ResNet34 BasicBlocks.
        encoder.layer4[0].conv1.stride = (1, 1)
        encoder.layer4[0].stride = 1
        encoder.layer4[0].downsample[0].stride = (1, 1)
        for block in encoder.layer4:
            for conv in (block.conv1, block.conv2):
                conv.dilation = (2, 2)
                conv.padding = (2, 2)
        self.stem = nn.Sequential(encoder.conv1, encoder.bn1, encoder.relu)
        self.maxpool = encoder.maxpool
        self.layer1, self.layer2 = encoder.layer1, encoder.layer2
        self.layer3, self.layer4 = encoder.layer3, encoder.layer4
        self.swin28, self.swin14 = SwinPair(128, 4), SwinPair(256, 8)
        self.ss2d = SS2D()
        self.bottleneck_projection = nn.Conv2d(512, 256, 1, bias=False)
        self.deep_fusion = DeepCrossAttention()
        self.up28 = UpBlock(256, 128, 128)
        self.up56 = UpBlock(128, 64, 64)
        self.up112 = UpBlock(64, 64, 32)
        self.final_up = nn.Sequential(nn.ConvTranspose2d(32, 16, 2, stride=2), DoubleConv(16, 16))
        self.head = nn.Conv2d(16, 1, 1)
        for root in (self.bottleneck_projection, self.deep_fusion.refine, self.up28,
                     self.up56, self.up112, self.final_up, self.head):
            for m in root.modules():
                if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                    nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                elif isinstance(m, nn.BatchNorm2d):
                    nn.init.ones_(m.weight)
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1:] != (3, 224, 224):
            raise ValueError("Experiment A expects N x 3 x 224 x 224.")
        s0 = self.stem(x)
        s1 = self.layer1(self.maxpool(s0))
        s2 = self.swin28(self.layer2(s1))
        s3 = self.swin14(self.layer3(s2))
        bottleneck = self.ss2d(self.layer4(s3))
        d = self.deep_fusion(self.bottleneck_projection(bottleneck), s3)
        d = self.up28(d, s2)
        d = self.up56(d, s1)
        d = self.up112(d, s0)
        return self.head(self.final_up(d))

    def parameter_report(self):
        return {"total": sum(p.numel() for p in self.parameters()),
                "trainable": sum(p.numel() for p in self.parameters() if p.requires_grad),
                "modules": {name: sum(p.numel() for p in m.parameters())
                            for name, m in self.named_children()}}
