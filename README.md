# YOLO26 — Pure-PyTorch Reimplementation (Detect & Segment)

Clean, modular, reimplementation of **YOLO26** for object detection and instance segmentation.
- **Supported tasks:** `detect`, `segment` (config-driven scales `n`, `s`, `m`, `l`, `x`; `m` weights verified end-to-end)
- **Default decoding:** `one2one` (**NMS-free** YOLO26 head), with optional `--mode one2many` (NMS)

## Demo (`yolo26m-seg` & `yolo26m`)
| Pure-PyTorch `yolo26m-seg` (`one2one`, NMS-free) |Pure-PyTorch `yolo26m` (`one2one`, Detect) |
| :---: | :---: |
| ![Ours yolo26m-seg one2one](outputs/inference/user_segment_one2one/user_input.jpg) | ![Ours yolo26m detect one2one](outputs/inference/user_detect_one2one/user_input.jpg) |
| `person 0.89` | `person 0.88` (identical mask contours) | `person 0.97` |


## Developed by
- Nam Tran Dang, Dec/2026 - 2027

## Reference
- Official Ultralytics, [https://github.com/ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)
