import copy
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.blocks import DEFAULT_BN_EPS, DEFAULT_BN_MOMENTUM, Conv, DWConv
from src.models.builder import HeadBuilder, HeadSpec, make_divisible

''' cli
# Library module for pure-PyTorch YOLO26 Detect, Proto26, and Segment26 heads:
/home/dangnam/venv/bin/python -m pytest src/test/test_stage03_heads_shimmer.py -v
'''


def make_anchors(
    feats: list[torch.Tensor],
    strides: torch.Tensor,
    grid_cell_offset: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate anchor center points and stride tensors from multi-scale feature maps."""
    anchor_points: list[torch.Tensor] = []
    stride_tensor: list[torch.Tensor] = []
    dtype, device = feats[0].dtype, feats[0].device
    for i, stride in enumerate(strides):
        h, w = feats[i].shape[2:]
        sx = torch.arange(end=w, device=device, dtype=dtype) + grid_cell_offset
        sy = torch.arange(end=h, device=device, dtype=dtype) + grid_cell_offset
        sy, sx = torch.meshgrid(sy, sx, indexing="ij")
        anchor_points.append(torch.stack((sx, sy), -1).view(-1, 2))
        stride_tensor.append(torch.full((h * w, 1), stride, dtype=dtype, device=device))
    return torch.cat(anchor_points), torch.cat(stride_tensor)


def dist2bbox(
    distance: torch.Tensor,
    anchor_points: torch.Tensor,
    xywh: bool = True,
    dim: int = -1,
) -> torch.Tensor:
    """Convert ltrb distances from anchors into xywh or xyxy boxes."""
    lt, rb = distance.chunk(2, dim)
    x1y1 = anchor_points - lt
    x2y2 = anchor_points + rb
    if xywh:
        c_xy = (x1y1 + x2y2) / 2
        wh = x2y2 - x1y1
        return torch.cat((c_xy, wh), dim)
    return torch.cat((x1y1, x2y2), dim)


class Detect(nn.Module):
    """YOLO26 Detect head with reg_max=1 (DFL-free) and optional one2one end2end branch."""

    def __init__(
        self,
        nc: int = 80,
        reg_max: int = 1,
        end2end: bool = True,
        ch: tuple[int, ...] | list[int] = (),
        bn_eps: float = DEFAULT_BN_EPS,
        bn_momentum: float = DEFAULT_BN_MOMENTUM,
    ) -> None:
        super().__init__()
        self.nc = nc
        self.nl = len(ch)
        self.reg_max = reg_max
        self.no = nc + self.reg_max * 4
        self.end2end = end2end
        self.inplace = True
        self.stride = torch.tensor([8.0 * (2**i) for i in range(self.nl)])
        self.shape: tuple[int, ...] | None = None
        self.anchors = torch.empty(0)
        self.strides = torch.empty(0)

        c2 = max((16, ch[0] // 4, self.reg_max * 4))
        c3 = max(ch[0], min(self.nc, 100))

        self.cv2 = nn.ModuleList(
            nn.Sequential(
                Conv(x, c2, 3, bn_eps=bn_eps, bn_momentum=bn_momentum),
                Conv(c2, c2, 3, bn_eps=bn_eps, bn_momentum=bn_momentum),
                nn.Conv2d(c2, 4 * self.reg_max, 1),
            )
            for x in ch
        )
        self.cv3 = nn.ModuleList(
            nn.Sequential(
                nn.Sequential(
                    DWConv(x, x, 3, bn_eps=bn_eps, bn_momentum=bn_momentum),
                    Conv(x, c3, 1, bn_eps=bn_eps, bn_momentum=bn_momentum),
                ),
                nn.Sequential(
                    DWConv(c3, c3, 3, bn_eps=bn_eps, bn_momentum=bn_momentum),
                    Conv(c3, c3, 1, bn_eps=bn_eps, bn_momentum=bn_momentum),
                ),
                nn.Conv2d(c3, self.nc, 1),
            )
            for x in ch
        )
        if self.reg_max != 1:
            raise NotImplementedError(f"Only reg_max=1 is supported for YOLO26, got {self.reg_max}")
        self.dfl = nn.Identity()

        if self.end2end:
            self.one2one_cv2 = copy.deepcopy(self.cv2)
            self.one2one_cv3 = copy.deepcopy(self.cv3)

    @property
    def one2many(self) -> dict[str, nn.ModuleList]:
        return {"box_head": self.cv2, "cls_head": self.cv3}

    @property
    def one2one(self) -> dict[str, nn.ModuleList]:
        return {"box_head": self.one2one_cv2, "cls_head": self.one2one_cv3}

    def forward_head(
        self,
        x: list[torch.Tensor],
        box_head: nn.ModuleList,
        cls_head: nn.ModuleList,
    ) -> dict[str, Any]:
        bs = x[0].shape[0]
        boxes = torch.cat(
            [box_head[i](x[i]).view(bs, 4 * self.reg_max, -1) for i in range(self.nl)],
            dim=-1,
        )
        scores = torch.cat(
            [cls_head[i](x[i]).view(bs, self.nc, -1) for i in range(self.nl)],
            dim=-1,
        )
        return {"boxes": boxes, "scores": scores, "feats": x}

    def _update_anchors(self, feats: list[torch.Tensor]) -> None:
        shape = tuple(feats[0].shape)
        if (
            self.shape != shape
            or self.anchors.device != feats[0].device
            or self.anchors.dtype != feats[0].dtype
        ):
            anchors, strides = make_anchors(feats, self.stride.to(device=feats[0].device, dtype=feats[0].dtype))
            self.anchors = anchors.transpose(0, 1)
            self.strides = strides.transpose(0, 1)
            self.shape = shape

    def decode_bboxes(
        self,
        bboxes: torch.Tensor,
        anchors: torch.Tensor,
        xywh: bool = True,
    ) -> torch.Tensor:
        return dist2bbox(bboxes, anchors, xywh=xywh, dim=1)

    def _inference(self, preds: dict[str, Any], xywh: bool = True) -> torch.Tensor:
        self._update_anchors(preds["feats"])
        dbox = (
            self.decode_bboxes(self.dfl(preds["boxes"]), self.anchors.unsqueeze(0), xywh=xywh)
            * self.strides
        )
        return torch.cat((dbox, preds["scores"].sigmoid()), dim=1)

    def forward_raw(self, x: list[torch.Tensor]) -> dict[str, Any]:
        """Run raw head branches without decoding (useful for training and parity checks)."""
        preds: dict[str, Any] = self.forward_head(x, **self.one2many)
        if self.end2end:
            x_in = [xi.detach() for xi in x] if self.training else x
            one2one = self.forward_head(x_in, **self.one2one)
            return {"one2many": preds, "one2one": one2one}
        return preds

    def forward(self, x: list[torch.Tensor]) -> Any:
        preds = self.forward_raw(x)
        if self.training:
            return preds
        branch = preds["one2one" if self.end2end else "one2many"] if "one2one" in preds else preds
        return self._inference(branch, xywh=True)


class Proto26(nn.Module):
    """YOLO26 multi-scale mask prototype module with auxiliary semseg branch."""

    def __init__(
        self,
        ch: tuple[int, ...] | list[int],
        c_: int = 256,
        c2: int = 32,
        nc: int = 80,
        bn_eps: float = DEFAULT_BN_EPS,
        bn_momentum: float = DEFAULT_BN_MOMENTUM,
    ) -> None:
        super().__init__()
        self.cv1 = Conv(c_, c_, k=3, bn_eps=bn_eps, bn_momentum=bn_momentum)
        self.upsample = nn.ConvTranspose2d(c_, c_, 2, 2, 0, bias=True)
        self.cv2 = Conv(c_, c_, k=3, bn_eps=bn_eps, bn_momentum=bn_momentum)
        self.cv3 = Conv(c_, c2, k=1, bn_eps=bn_eps, bn_momentum=bn_momentum)
        self.feat_refine = nn.ModuleList(
            Conv(x, ch[0], k=1, bn_eps=bn_eps, bn_momentum=bn_momentum) for x in ch[1:]
        )
        self.feat_fuse = Conv(ch[0], c_, k=3, bn_eps=bn_eps, bn_momentum=bn_momentum)
        self.semseg = nn.Sequential(
            Conv(ch[0], c_, k=3, bn_eps=bn_eps, bn_momentum=bn_momentum),
            Conv(c_, c_, k=3, bn_eps=bn_eps, bn_momentum=bn_momentum),
            nn.Conv2d(c_, nc, 1),
        )

    def forward(
        self,
        x: list[torch.Tensor],
        return_semantic: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        feat = x[0]
        for i, refine in enumerate(self.feat_refine):
            up_feat = refine(x[i + 1])
            up_feat = F.interpolate(up_feat, scale_factor=2 ** (i + 1), mode="nearest")
            feat = feat + up_feat
        p = self.cv3(self.cv2(self.upsample(self.cv1(self.feat_fuse(feat)))))
        if return_semantic:
            return p, self.semseg(feat)
        return p


class Segment26(Detect):
    """YOLO26 instance segmentation head combining Detect with Proto26 and mask coeffs."""

    def __init__(
        self,
        nc: int = 80,
        nm: int = 32,
        npr: int = 256,
        reg_max: int = 1,
        end2end: bool = True,
        ch: tuple[int, ...] | list[int] = (),
        bn_eps: float = DEFAULT_BN_EPS,
        bn_momentum: float = DEFAULT_BN_MOMENTUM,
    ) -> None:
        super().__init__(
            nc=nc,
            reg_max=reg_max,
            end2end=end2end,
            ch=ch,
            bn_eps=bn_eps,
            bn_momentum=bn_momentum,
        )
        self.nm = nm
        self.npr = npr
        self.proto = Proto26(ch, self.npr, self.nm, nc=self.nc, bn_eps=bn_eps, bn_momentum=bn_momentum)
        c4 = max(ch[0] // 4, self.nm)
        self.cv4 = nn.ModuleList(
            nn.Sequential(
                Conv(x, c4, 3, bn_eps=bn_eps, bn_momentum=bn_momentum),
                Conv(c4, c4, 3, bn_eps=bn_eps, bn_momentum=bn_momentum),
                nn.Conv2d(c4, self.nm, 1),
            )
            for x in ch
        )
        if self.end2end:
            self.one2one_cv4 = copy.deepcopy(self.cv4)

    @property
    def one2many(self) -> dict[str, nn.ModuleList]:
        return {"box_head": self.cv2, "cls_head": self.cv3, "mask_head": self.cv4}

    @property
    def one2one(self) -> dict[str, nn.ModuleList]:
        return {
            "box_head": self.one2one_cv2,
            "cls_head": self.one2one_cv3,
            "mask_head": self.one2one_cv4,
        }

    def forward_head(
        self,
        x: list[torch.Tensor],
        box_head: nn.ModuleList,
        cls_head: nn.ModuleList,
        mask_head: nn.ModuleList | None = None,
    ) -> dict[str, Any]:
        preds = super().forward_head(x, box_head=box_head, cls_head=cls_head)
        if mask_head is not None:
            bs = x[0].shape[0]
            preds["mask_coefficient"] = torch.cat(
                [mask_head[i](x[i]).view(bs, self.nm, -1) for i in range(self.nl)],
                dim=-1,
            )
        return preds

    def forward_raw(self, x: list[torch.Tensor]) -> dict[str, Any]:
        preds = super().forward_raw(x)
        proto = self.proto(x, return_semantic=False)
        if "one2one" in preds:
            preds["one2many"]["proto"] = proto
            preds["one2one"]["proto"] = proto.detach() if self.training else proto
        else:
            preds["proto"] = proto
        return preds

    def forward(self, x: list[torch.Tensor]) -> Any:
        preds = self.forward_raw(x)
        if self.training:
            return preds
        branch = preds["one2one" if self.end2end else "one2many"] if "one2one" in preds else preds
        det_y = self._inference(branch, xywh=True)
        y = torch.cat((det_y, branch["mask_coefficient"]), dim=1)
        return y, branch["proto"]


def _build_detect_head(spec: HeadSpec) -> Detect:
    return Detect(
        nc=spec.nc,
        reg_max=spec.reg_max,
        end2end=spec.end2end,
        ch=spec.in_channels,
        bn_eps=spec.bn_eps,
        bn_momentum=spec.bn_momentum,
    )


def _build_segment26_head(spec: HeadSpec) -> Segment26:
    nm = int(spec.raw_args[1]) if len(spec.raw_args) > 1 else 32
    npr_raw = int(spec.raw_args[2]) if len(spec.raw_args) > 2 else 256
    npr = make_divisible(min(npr_raw, spec.max_channels) * spec.width, 8)
    return Segment26(
        nc=spec.nc,
        nm=nm,
        npr=npr,
        reg_max=spec.reg_max,
        end2end=spec.end2end,
        ch=spec.in_channels,
        bn_eps=spec.bn_eps,
        bn_momentum=spec.bn_momentum,
    )


HEAD_BUILDERS: dict[str, HeadBuilder] = {
    "Detect": _build_detect_head,
    "Segment26": _build_segment26_head,
}
