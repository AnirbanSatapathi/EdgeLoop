# Benchmarks

Measured only. Every row names hardware.

## Hardware
| Box | GPU | VRAM | CPU | OS |
|---|---|---|---|---|
| dev | GTX 1650 (laptop, driver 621.47) | 4 GB | AMD Ryzen 5 4600H | Windows 11, Ultralytics 8.4.234, torch 2.14.1+cu130, opencv 5.1.0 |
| train | Tesla T4 (Google Colab) | 15 GB | Colab VM | Linux, Ultralytics 8.4.x, torch 2.14.1+cu130 |

## Results
| Milestone | Model | Dataset/split | Metric | Value | Hardware | Date | Notes |
|---|---|---|---|---|---|---|---|
| M0 | YOLO26n @640, b16 | VisDrone2019-DET val (548 img) | mAP50-95 | 0.188 | T4 | 2026-11-30 | best = ep 77; early-stopped ep 97 (patience 20) |
| M0 | YOLO26n @640, b16 | VisDrone2019-DET val (548 img) | mAP50 | 0.338 | T4 | 2026-11-30 | P 0.475, R 0.342 |
| M0 | YOLO26n @640, b16 | VisDrone2019-DET train (6471 img) | train time | 4.26 h (97 ep, ~158 s/ep) | T4 | 2026-11-30 | one resume at ep 84; peak GPU_mem 6.66 GB |
| M0 | YOLO26n @640 | VisDrone2019-DET val | inference | 4.8 ms/img | T4 | 2026-11-30 | from Ultralytics val, PyTorch fp32, model only |
| M0 | YOLO26n @640 | VisDrone2019-VID val, seq uav0000268_05773_v (978 frames, 3840x2160) | model-only p50 / p95 | 20.6 / 44.1 ms | GTX 1650 | 2026-12-12 | PyTorch fp32, 10 warmup frames skipped, `inference/detect_video.py` |
| M0 | YOLO26n @640 | same | end-to-end p50 / p95, FPS | 79.7 / 123.0 ms, 11.5 FPS | GTX 1650 | 2026-12-12 | read JPG + predict + JSON write; JPG decode of 4K frame ~41 ms p50 = main cost |
| M0 | YOLO26n @640 | same | model-only p50 / p95 | 41.7 / 57.9 ms | Ryzen 5 4600H (CPU) | 2026-12-12 | PyTorch fp32 |
| M0 | YOLO26n @640 | same | end-to-end p50 / p95, FPS | 90.7 / 115.4 ms, 10.6 FPS | Ryzen 5 4600H (CPU) | 2026-12-12 | GPU only ~1.1x faster end-to-end: decode-bound |

Per-class mAP50-95 (M0, T4): car 0.494, bus 0.292, van 0.251, truck 0.191, motor 0.161, pedestrian 0.158, tricycle 0.118, people 0.103, awning-tricycle 0.076, bicycle 0.036.

Run artifacts: `docs/m0/results.csv`, `docs/m0/args.yaml`, plots in `docs/img/m0_*`.

## Decisions
- M0 baseline at imgsz 640 on purpose (default settings). 43% of train boxes are < 16 px wide at native res, so ~9 px at 640; imgsz 1280 is a planned ablation, not the baseline.
- Pretrained COCO weights score near 0 on VisDrone (different class names), so the baseline must be VisDrone-trained.
- MLflow db only holds the resumed part (ep 84–97); `results.csv` is the full history.
- M0 weights `m0_yolo26n_640.pt` SHA-256: `462B32A2C43CF7DEC2ABE5458035C8D621A740D5DA19D93566AE8246D37F7807` (file kept out of git).