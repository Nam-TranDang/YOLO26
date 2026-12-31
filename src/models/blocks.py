import math
from typing import Sequence

import torch
import torch.nn as nn

''' cli
# Library module of pure-PyTorch YOLO26 blocks; verified via Stage 2 tests:
/home/dangnam/venv/bin/python -m pytest src/test/test_stage02_blocks_registry.py -v
'''

DEFAULT_BN_EPS = 1e-3
DEFAULT_BN_MOMENTUM = 0.03


def autopad(
    k: int | Sequence[int],
    p: int | Sequence[int] | None = None,
    d: int = 1,
) -> int | list[int]:
    """Compute same-padding for convolution kernels with optional dilation."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p


class Conv(nn.Module):
    """Standard Conv2d + BatchNorm2d + activation block."""

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int | Sequence[int] = 1,
        s: int = 1,
        p: int | Sequence[int] | None = None,
        g: int = 1,
        d: int = 1,
        act: bool | nn.Module = True,
        bn_eps: float = DEFAULT_BN_EPS,
        bn_momentum: float = DEFAULT_BN_MOMENTUM,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2, eps=bn_eps, momentum=bn_momentum)
        if act is True:
            self.act: nn.Module = nn.SiLU()
        elif isinstance(act, nn.Module):
            self.act = act
        else:
            self.act = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class DWConv(Conv):
    """Depthwise convolution using gcd(c1, c2) groups."""

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int | Sequence[int] = 1,
        s: int = 1,
        d: int = 1,
        act: bool | nn.Module = True,
        bn_eps: float = DEFAULT_BN_EPS,
        bn_momentum: float = DEFAULT_BN_MOMENTUM,
    ) -> None:
        super().__init__(
            c1,
            c2,
            k,
            s,
            g=math.gcd(c1, c2),
            d=d,
            act=act,
            bn_eps=bn_eps,
            bn_momentum=bn_momentum,
        )


class Bottleneck(nn.Module):
    """Standard two-conv bottleneck with optional residual add."""

    def __init__(
        self,
        c1: int,
        c2: int,
        shortcut: bool = True,
        g: int = 1,
        k: tuple[int, int] = (3, 3),
        e: float = 0.5,
        bn_eps: float = DEFAULT_BN_EPS,
        bn_momentum: float = DEFAULT_BN_MOMENTUM,
    ) -> None:
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1, bn_eps=bn_eps, bn_momentum=bn_momentum)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g, bn_eps=bn_eps, bn_momentum=bn_momentum)
        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.cv2(self.cv1(x))
        return x + out if self.add else out


class C3k(nn.Module):
    """CSP bottleneck variant with configurable 3x3 bottleneck stack."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        shortcut: bool = True,
        g: int = 1,
        e: float = 0.5,
        k: int = 3,
        bn_eps: float = DEFAULT_BN_EPS,
        bn_momentum: float = DEFAULT_BN_MOMENTUM,
    ) -> None:
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 1, 1, bn_eps=bn_eps, bn_momentum=bn_momentum)
        self.cv2 = Conv(c1, c_, 1, 1, bn_eps=bn_eps, bn_momentum=bn_momentum)
        self.cv3 = Conv(2 * c_, c2, 1, bn_eps=bn_eps, bn_momentum=bn_momentum)
        self.m = nn.Sequential(
            *(
                Bottleneck(
                    c_,
                    c_,
                    shortcut=shortcut,
                    g=g,
                    k=(k, k),
                    e=1.0,
                    bn_eps=bn_eps,
                    bn_momentum=bn_momentum,
                )
                for _ in range(n)
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))


class Attention(nn.Module):
    """Multi-head self-attention with depthwise positional encoding."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        attn_ratio: float = 0.5,
        bn_eps: float = DEFAULT_BN_EPS,
        bn_momentum: float = DEFAULT_BN_MOMENTUM,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.key_dim = int(self.head_dim * attn_ratio)
        self.scale = self.key_dim**-0.5
        nh_kd = self.key_dim * num_heads
        h = dim + nh_kd * 2
        self.qkv = Conv(dim, h, 1, act=False, bn_eps=bn_eps, bn_momentum=bn_momentum)
        self.proj = Conv(dim, dim, 1, act=False, bn_eps=bn_eps, bn_momentum=bn_momentum)
        self.pe = Conv(dim, dim, 3, 1, g=dim, act=False, bn_eps=bn_eps, bn_momentum=bn_momentum)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        n = h * w
        qkv = self.qkv(x)
        q, k, v = qkv.view(b, self.num_heads, self.key_dim * 2 + self.head_dim, n).split(
            [self.key_dim, self.key_dim, self.head_dim], dim=2
        )
        attn = (q.transpose(-2, -1) @ k) * self.scale
        attn = attn.softmax(dim=-1)
        x = (v @ attn.transpose(-2, -1)).view(b, c, h, w) + self.pe(v.reshape(b, c, h, w))
        return self.proj(x)


class PSABlock(nn.Module):
    """Position-sensitive attention block with 2-layer 1x1 FFN."""

    def __init__(
        self,
        c: int,
        attn_ratio: float = 0.5,
        num_heads: int = 4,
        shortcut: bool = True,
        bn_eps: float = DEFAULT_BN_EPS,
        bn_momentum: float = DEFAULT_BN_MOMENTUM,
    ) -> None:
        super().__init__()
        self.attn = Attention(
            c,
            attn_ratio=attn_ratio,
            num_heads=num_heads,
            bn_eps=bn_eps,
            bn_momentum=bn_momentum,
        )
        self.ffn = nn.Sequential(
            Conv(c, c * 2, 1, bn_eps=bn_eps, bn_momentum=bn_momentum),
            Conv(c * 2, c, 1, act=False, bn_eps=bn_eps, bn_momentum=bn_momentum),
        )
        self.add = shortcut

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(x) if self.add else self.attn(x)
        x = x + self.ffn(x) if self.add else self.ffn(x)
        return x


class C2PSA(nn.Module):
    """CSP block wrapping a sequence of PSABlock modules."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        e: float = 0.5,
        bn_eps: float = DEFAULT_BN_EPS,
        bn_momentum: float = DEFAULT_BN_MOMENTUM,
    ) -> None:
        super().__init__()
        if c1 != c2:
            raise ValueError(f"C2PSA requires c1 == c2, got c1={c1}, c2={c2}")
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1, bn_eps=bn_eps, bn_momentum=bn_momentum)
        self.cv2 = Conv(2 * self.c, c1, 1, bn_eps=bn_eps, bn_momentum=bn_momentum)
        num_heads = max(self.c // 64, 1)
        self.m = nn.Sequential(
            *(
                PSABlock(
                    self.c,
                    attn_ratio=0.5,
                    num_heads=num_heads,
                    bn_eps=bn_eps,
                    bn_momentum=bn_momentum,
                )
                for _ in range(n)
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        b = self.m(b)
        return self.cv2(torch.cat((a, b), 1))


class C3k2(nn.Module):
    """Faster CSP bottleneck with optional C3k or Bottleneck+PSABlock inner modules."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
        bn_eps: float = DEFAULT_BN_EPS,
        bn_momentum: float = DEFAULT_BN_MOMENTUM,
    ) -> None:
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1, bn_eps=bn_eps, bn_momentum=bn_momentum)
        self.cv2 = Conv((2 + n) * self.c, c2, 1, bn_eps=bn_eps, bn_momentum=bn_momentum)

        def _make_inner() -> nn.Module:
            if attn:
                return nn.Sequential(
                    Bottleneck(
                        self.c,
                        self.c,
                        shortcut=shortcut,
                        g=g,
                        bn_eps=bn_eps,
                        bn_momentum=bn_momentum,
                    ),
                    PSABlock(
                        self.c,
                        attn_ratio=0.5,
                        num_heads=max(self.c // 64, 1),
                        bn_eps=bn_eps,
                        bn_momentum=bn_momentum,
                    ),
                )
            if c3k:
                return C3k(
                    self.c,
                    self.c,
                    n=2,
                    shortcut=shortcut,
                    g=g,
                    bn_eps=bn_eps,
                    bn_momentum=bn_momentum,
                )
            return Bottleneck(
                self.c,
                self.c,
                shortcut=shortcut,
                g=g,
                k=(3, 3),
                e=1.0,
                bn_eps=bn_eps,
                bn_momentum=bn_momentum,
            )

        self.m = nn.ModuleList(_make_inner() for _ in range(n))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class SPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast with configurable pooling count and residual add."""

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 5,
        n: int = 3,
        shortcut: bool = False,
        bn_eps: float = DEFAULT_BN_EPS,
        bn_momentum: float = DEFAULT_BN_MOMENTUM,
    ) -> None:
        super().__init__()
        c_ = c1 // 2
        self.cv1 = Conv(c1, c_, 1, 1, act=False, bn_eps=bn_eps, bn_momentum=bn_momentum)
        self.cv2 = Conv(c_ * (n + 1), c2, 1, 1, bn_eps=bn_eps, bn_momentum=bn_momentum)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.n = n
        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = [self.cv1(x)]
        y.extend(self.m(y[-1]) for _ in range(self.n))
        out = self.cv2(torch.cat(y, 1))
        return x + out if self.add else out


class Concat(nn.Module):
    """Concatenate a list of tensors along dimension d."""

    def __init__(self, dimension: int = 1) -> None:
        super().__init__()
        self.d = dimension

    def forward(self, x: list[torch.Tensor] | tuple[torch.Tensor, ...]) -> torch.Tensor:
        return torch.cat(x, self.d)
