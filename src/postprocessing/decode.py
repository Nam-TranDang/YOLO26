import torch
import torch.nn.functional as F
import torchvision

''' cli
# Library module for YOLO26 box decoding (one2one NMS-free / one2many NMS) and mask processing:
/home/dangnam/venv/bin/python -m pytest src/test/test_stage05_pipeline.py -v
'''


def _gather_along_anchors(tensor: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """Gather (B, N, C) values along dim=1 using anchor indices (B, K)."""
    return tensor.gather(1, index.unsqueeze(-1).expand(-1, -1, tensor.shape[-1]))


def get_topk_index(
    scores: torch.Tensor,
    max_det: int,
    agnostic_nms: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select top-k (score, class_id, anchor_index) matching Ultralytics Detect.get_topk_index."""
    bs, num_anchors, nc = scores.shape
    k = min(int(max_det), num_anchors)

    if agnostic_nms:
        best_scores, best_labels = scores.max(dim=-1)
        top_scores, anchor_idx = torch.topk(best_scores, k=k, dim=1)
        top_labels = best_labels.gather(1, anchor_idx).unsqueeze(-1).to(dtype=scores.dtype)
        return top_scores.unsqueeze(-1), top_labels, anchor_idx

    ori_scores, ori_index = torch.topk(scores.max(dim=-1).values, k=k, dim=1)
    del ori_scores
    gathered_scores = _gather_along_anchors(scores, ori_index)
    flat_scores = gathered_scores.reshape(bs, k * nc)
    top_scores, flat_idx = torch.topk(flat_scores, k=k, dim=1)
    top_labels = (flat_idx % nc).unsqueeze(-1).to(dtype=scores.dtype)
    anchor_idx = ori_index.gather(1, flat_idx // nc)
    return top_scores.unsqueeze(-1), top_labels, anchor_idx


def _filter_detections(
    det: torch.Tensor,
    conf_thres: float,
    classes: list[int] | None = None,
) -> torch.Tensor:
    """Filter a single-image (K, 6+nm) tensor by confidence and optional class allow-list."""
    keep = det[:, 4] >= conf_thres
    if classes is not None:
        cls_tensor = det.new_tensor(classes)
        keep = keep & (det[:, 5:6] == cls_tensor).any(dim=1)
    return det[keep]


def decode_one2one(
    prediction: torch.Tensor,
    nc: int,
    conf_thres: float = 0.25,
    max_det: int = 300,
    agnostic_nms: bool = False,
    classes: list[int] | None = None,
) -> list[torch.Tensor]:
    """NMS-free YOLO26 one2one decoding: top-k selection then confidence/class filtering."""
    preds = prediction.transpose(1, 2)  # (B, N, 4 + nc + extra)
    extra_dim = preds.shape[-1] - 4 - nc
    if extra_dim < 0:
        raise ValueError(f"Expected last dim >= {4 + nc}, got {preds.shape[-1]}")

    split_sizes = [4, nc] + ([extra_dim] if extra_dim > 0 else [])
    parts = preds.split(split_sizes, dim=-1)
    boxes = parts[0]
    scores = parts[1]
    extra = parts[2] if extra_dim > 0 else None

    top_scores, top_labels, anchor_idx = get_topk_index(
        scores,
        max_det=max_det,
        agnostic_nms=agnostic_nms,
    )
    top_boxes = _gather_along_anchors(boxes, anchor_idx)
    cat_parts = [top_boxes, top_scores, top_labels]
    if extra is not None:
        cat_parts.append(_gather_along_anchors(extra, anchor_idx))
    packed = torch.cat(cat_parts, dim=-1)  # (B, K, 6 + extra)

    return [_filter_detections(packed[b], conf_thres=conf_thres, classes=classes) for b in range(packed.shape[0])]


def decode_one2many(
    prediction: torch.Tensor,
    nc: int,
    conf_thres: float = 0.25,
    iou_thres: float = 0.7,
    max_det: int = 300,
    agnostic_nms: bool = False,
    classes: list[int] | None = None,
    max_nms: int = 30000,
    max_wh: int = 7680,
) -> list[torch.Tensor]:
    """Standard one2many decoding using multi-label thresholding and torchvision NMS."""
    preds = prediction.transpose(1, 2)  # (B, N, 4 + nc + extra)
    bs = preds.shape[0]
    extra_dim = preds.shape[-1] - 4 - nc
    if extra_dim < 0:
        raise ValueError(f"Expected last dim >= {4 + nc}, got {preds.shape[-1]}")

    outputs: list[torch.Tensor] = []
    for b in range(bs):
        x = preds[b]
        boxes = x[:, :4]
        cls_scores = x[:, 4 : 4 + nc]
        extra = x[:, 4 + nc :] if extra_dim > 0 else None

        if nc > 1:
            anchor_idx, cls_idx = (cls_scores > conf_thres).nonzero(as_tuple=False).T
            if anchor_idx.numel() == 0:
                outputs.append(x.new_zeros((0, 6 + extra_dim)))
                continue
            parts = [
                boxes[anchor_idx],
                cls_scores[anchor_idx, cls_idx].unsqueeze(-1),
                cls_idx.unsqueeze(-1).to(dtype=x.dtype),
            ]
            if extra is not None:
                parts.append(extra[anchor_idx])
            cand = torch.cat(parts, dim=-1)
        else:
            conf, cls_idx = cls_scores.max(dim=1, keepdim=True)
            keep = conf.squeeze(1) > conf_thres
            if not keep.any():
                outputs.append(x.new_zeros((0, 6 + extra_dim)))
                continue
            parts = [boxes[keep], conf[keep], cls_idx[keep].to(dtype=x.dtype)]
            if extra is not None:
                parts.append(extra[keep])
            cand = torch.cat(parts, dim=-1)

        if classes is not None:
            cls_tensor = cand.new_tensor(classes)
            cand = cand[(cand[:, 5:6] == cls_tensor).any(dim=1)]
        if cand.shape[0] == 0:
            outputs.append(x.new_zeros((0, 6 + extra_dim)))
            continue

        if cand.shape[0] > max_nms:
            cand = cand[cand[:, 4].argsort(descending=True)[:max_nms]]

        offsets = cand[:, 5:6] * (0.0 if agnostic_nms else float(max_wh))
        nms_boxes = cand[:, :4] + offsets
        keep_idx = torchvision.ops.nms(nms_boxes, cand[:, 4], iou_thres)[:max_det]
        outputs.append(cand[keep_idx])

    return outputs


def run_postprocess(
    prediction: torch.Tensor,
    nc: int,
    mode: str = "one2one",
    conf_thres: float = 0.25,
    iou_thres: float = 0.7,
    max_det: int = 300,
    agnostic_nms: bool = False,
    classes: list[int] | None = None,
) -> list[torch.Tensor]:
    """Dispatch between NMS-free one2one decoding (YOLO26 default) and one2many NMS."""
    if mode == "one2one":
        return decode_one2one(
            prediction,
            nc=nc,
            conf_thres=conf_thres,
            max_det=max_det,
            agnostic_nms=agnostic_nms,
            classes=classes,
        )
    if mode == "one2many":
        return decode_one2many(
            prediction,
            nc=nc,
            conf_thres=conf_thres,
            iou_thres=iou_thres,
            max_det=max_det,
            agnostic_nms=agnostic_nms,
            classes=classes,
        )
    raise ValueError(f"Unsupported decode mode {mode!r}; expected 'one2one' or 'one2many'")


def crop_mask(masks: torch.Tensor, boxes_xyxy: torch.Tensor) -> torch.Tensor:
    """Zero out mask values outside each corresponding (x1, y1, x2, y2) bounding box."""
    n, h, w = masks.shape
    if n == 0:
        return masks
    x1, y1, x2, y2 = torch.chunk(boxes_xyxy[:, :, None], 4, dim=1)
    r = torch.arange(w, device=masks.device, dtype=x1.dtype)[None, None, :]
    c = torch.arange(h, device=masks.device, dtype=y1.dtype)[None, :, None]
    return masks * ((r >= x1) * (r < x2) * (c >= y1) * (c < y2))


def process_mask(
    protos: torch.Tensor,
    mask_coeffs: torch.Tensor,
    bboxes_xyxy: torch.Tensor,
    input_shape: tuple[int, int],
    threshold: float = 0.5,
    binarize: bool = True,
) -> torch.Tensor:
    """Combine prototypes and coefficients, upsample to input_shape, crop to boxes, and sigmoid."""
    ih, iw = input_shape
    if mask_coeffs.numel() == 0 or bboxes_xyxy.numel() == 0:
        return protos.new_zeros((0, ih, iw), dtype=torch.float32)

    c, mh, mw = protos.shape
    logits = (mask_coeffs @ protos.to(dtype=mask_coeffs.dtype).view(c, -1)).view(-1, mh, mw)
    probs = logits.sigmoid()
    upsampled = F.interpolate(
        probs.unsqueeze(0).to(dtype=torch.float32),
        size=(ih, iw),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0)
    cropped = crop_mask(upsampled, bboxes_xyxy.to(dtype=upsampled.dtype))
    if binarize:
        return (cropped > threshold).to(dtype=torch.float32)
    return cropped
