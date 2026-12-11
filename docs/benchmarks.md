# Benchmarks

Measured only. Every row names hardware.

## Hardware
| Box | GPU | VRAM | CPU | OS |
|---|---|---|---|---|
| dev | GTX 1650 | 4 GB | ? | Windows 11 |
| train | Tesla T4 (Google Colab) | 15 GB | Colab VM | Linux, Ultralytics 8.4.x, torch 2.14.1+cu130 |

## Results
| Milestone | Model | Dataset/split | Metric | Value | Hardware | Date | Notes |
|---|---|---|---|---|---|---|---|
| M0 | YOLO26n @640, b16 | VisDrone2019-DET val (548 img) | mAP50-95 | 0.188 | T4 | 2026-11-30 | best = ep 77; early-stopped ep 97 (patience 20) |
| M0 | YOLO26n @640, b16 | VisDrone2019-DET val (548 img) | mAP50 | 0.338 | T4 | 2026-11-30 | P 0.475, R 0.342 |
| M0 | YOLO26n @640, b16 | VisDrone2019-DET train (6471 img) | train time | 4.26 h (97 ep, ~158 s/ep) | T4 | 2026-11-30 | one resume at ep 84; peak GPU_mem 6.66 GB |
| M0 | YOLO26n @640 | VisDrone2019-DET val | inference | 4.8 ms/img | T4 | 2026-11-30 | from Ultralytics val, PyTorch fp32, model only |

Per-class mAP50-95 (M0, T4): car 0.494, bus 0.292, van 0.251, truck 0.191, motor 0.161, pedestrian 0.158, tricycle 0.118, people 0.103, awning-tricycle 0.076, bicycle 0.036.

Run artifacts: `docs/m0/results.csv`, `docs/m0/args.yaml`, plots in `docs/img/m0_*`.

## Decisions
- M0 baseline at imgsz 640 on purpose (default settings). 43% of train boxes are < 16 px wide at native res, so ~9 px at 640; imgsz 1280 is a planned ablation, not the baseline.
- Pretrained COCO weights score near 0 on VisDrone (different class names), so the baseline must be VisDrone-trained.
- MLflow db only holds the resumed part (ep 84–97); `results.csv` is the full history.
