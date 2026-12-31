from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F

''' cli
# Library module for pure-PyTorch/OpenCV letterbox preprocessing and coordinate unscaling:
/home/dangnam/venv/bin/python -m pytest src/test/test_stage05_pipeline.py -v
'''


@dataclass(frozen=True)
class LetterBoxInfo:
    orig_shape: tuple[int, int]  # (H, W)
    input_shape: tuple[int, int]  # (H, W)
    ratio: tuple[float, float]  # (rw, rh)
    pad: tuple[float, float]  # (left, top)


def letterbox(
    image: np.ndarray,
    new_shape: int | tuple[int, int] = 640,
    stride: int = 32,
    pad_value: int = 114,
    auto: bool = False,
) -> tuple[np.ndarray, LetterBoxInfo]:
    """Resize and pad an HWC image while preserving aspect ratio (Ultralytics LetterBox parity)."""
    if image.ndim != 3:
        raise ValueError(f"Expected HWC image array, got shape {image.shape}")

    orig_h, orig_w = image.shape[:2]
    target_h, target_w = (new_shape, new_shape) if isinstance(new_shape, int) else new_shape

    r = min(target_h / orig_h, target_w / orig_w)
    new_unpad_w = int(round(orig_w * r))
    new_unpad_h = int(round(orig_h * r))
    dw = float(target_w - new_unpad_w)
    dh = float(target_h - new_unpad_h)

    if auto:
        dw = float(np.mod(dw, stride))
        dh = float(np.mod(dh, stride))

    dw /= 2.0
    dh /= 2.0

    if (orig_w, orig_h) != (new_unpad_w, new_unpad_h):
        image = cv2.resize(image, (new_unpad_w, new_unpad_h), interpolation=cv2.INTER_LINEAR)

    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(
        image,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(pad_value, pad_value, pad_value),
    )

    info = LetterBoxInfo(
        orig_shape=(orig_h, orig_w),
        input_shape=(padded.shape[0], padded.shape[1]),
        ratio=(new_unpad_w / orig_w, new_unpad_h / orig_h),
        pad=(float(left), float(top)),
    )
    return padded, info


def preprocess_image(
    image_bgr: np.ndarray,
    imgsz: int | tuple[int, int] = 640,
    stride: int = 32,
    pad_value: int = 114,
    auto: bool = False,
) -> tuple[torch.Tensor, LetterBoxInfo]:
    """Letterbox BGR image, convert BGR->RGB, and return float32 NCHW tensor in [0, 1]."""
    padded_bgr, info = letterbox(
        image_bgr,
        new_shape=imgsz,
        stride=stride,
        pad_value=pad_value,
        auto=auto,
    )
    rgb = padded_bgr[:, :, ::-1]
    chw = np.ascontiguousarray(rgb.transpose(2, 0, 1))
    tensor = torch.from_numpy(chw).to(dtype=torch.float32).div_(255.0).unsqueeze(0)
    return tensor, info


def scale_boxes(
    boxes_xyxy: torch.Tensor,
    info: LetterBoxInfo,
    clip: bool = True,
) -> torch.Tensor:
    """Map xyxy boxes from letterboxed input coordinates back to original image pixels."""
    if boxes_xyxy.numel() == 0:
        return boxes_xyxy.clone()

    out = boxes_xyxy.clone()
    pad_x, pad_y = info.pad
    gain_w, gain_h = info.ratio

    out[:, [0, 2]] -= pad_x
    out[:, [1, 3]] -= pad_y
    out[:, [0, 2]] /= gain_w
    out[:, [1, 3]] /= gain_h

    if clip:
        orig_h, orig_w = info.orig_shape
        out[:, [0, 2]] = out[:, [0, 2]].clamp_(0.0, float(orig_w))
        out[:, [1, 3]] = out[:, [1, 3]].clamp_(0.0, float(orig_h))
    return out


def scale_masks(
    masks: torch.Tensor,
    info: LetterBoxInfo,
) -> torch.Tensor:
    """Remove letterbox padding from (N, H_in, W_in) masks and resize to original (H, W)."""
    orig_h, orig_w = info.orig_shape
    if masks.numel() == 0:
        return masks.new_zeros((0, orig_h, orig_w))

    mh, mw = masks.shape[-2:]
    gain = min(mh / orig_h, mw / orig_w)
    pad_x = (mw - orig_w * gain) / 2.0
    pad_y = (mh - orig_h * gain) / 2.0

    top = int(round(pad_y - 0.1))
    left = int(round(pad_x - 0.1))
    bottom = mh - int(round(pad_y + 0.1))
    right = mw - int(round(pad_x + 0.1))

    cropped = masks[..., max(top, 0) : max(bottom, top + 1), max(left, 0) : max(right, left + 1)]
    if cropped.ndim == 3:
        resized = F.interpolate(
            cropped.unsqueeze(0).to(dtype=torch.float32),
            size=(orig_h, orig_w),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)
    else:
        raise ValueError(f"Expected 3D mask tensor (N, H, W), got shape {tuple(masks.shape)}")
    return resized
