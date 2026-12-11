# EdgeLoop

Self-improving edge vision: YOLO detects, a local VLM double-checks low-confidence detections, disagreements drive retraining, and better models ship back to the edge as canaries with auto-rollback.

> Architecture diagram lands here (M9).

## Status
| Milestone | State |
|---|---|
| M0: repo, CI, dataset, baseline YOLO | done |
| Inference slice: video → detect → flag low-conf → JSON | in progress |
| M1–M9 | not started |

## Results so far
All numbers are measured, with the hardware named. Full log: [docs/benchmarks.md](docs/benchmarks.md).

| What | Value | Hardware |
|---|---|---|
| YOLO26n @640, VisDrone2019-DET val: mAP50 / mAP50-95 | 0.338 / 0.188 | Tesla T4 (Colab) |
| Train time (97 epochs, early-stopped) | 4.26 h | Tesla T4 |
| Same model, VisDrone2019-VID val (2846 frames) @640: R / mAP50-95 | 0.412 / 0.205 | GTX 1650 |
| Same, predicted @1280 (no retrain): R / mAP50-95 | 0.414 / 0.196 (2.3x slower) | GTX 1650 |
| VID 4K sequence, model-only p50 / p95 | 20.6 / 44.1 ms | GTX 1650 (laptop) |
| VID 4K sequence, end-to-end p50, FPS | 79.7 ms, 11.5 FPS | GTX 1650 (laptop) |
| VID 4K sequence, end-to-end p50, FPS | 90.7 ms, 10.6 FPS | Ryzen 5 4600H (CPU) |

Finding: on 4K frames the pipeline is **decode-bound**. JPEG decode takes about 41 ms per frame, twice the model's 20.6 ms, so the GPU gives only about a 1.1× end-to-end gain over the CPU. Predicting at 1280 without retraining doesn't improve recall, so 640 stays the default.

## Setup (dev, Windows)
```powershell
python -m venv .venv
.venv\Scripts\activate
# needs the Microsoft Visual C++ x64 runtime (vc_redist.x64.exe) installed
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -r inference/requirements.txt -r requirements-dev.txt
nbstripout --install   # strip notebook outputs on commit
```

## Data (public only)
- Training: VisDrone2019-DET, converted in `ml/notebooks/visdrone.ipynb` (Colab).
- Video eval: VisDrone2019-VID val, from the [VisDrone GitHub](https://github.com/VisDrone/VisDrone-Dataset), unzipped to `data/visdrone_vid/`. Convert it to YOLO format with:
  ```
  python -m inference.convert_vid_to_yolo
  yolo val model=ml/weights/m0_yolo26n_640.pt data=visdrone_vid.yaml imgsz=640 device=0 batch=8 workers=1
  ```

## Run detection on a video sequence
```
python -m inference.detect_video --source data/visdrone_vid/VisDrone2019-VID-val/sequences/uav0000268_05773_v --weights ml/weights/m0_yolo26n_640.pt --device 0 --out data/flagged/run1
```
This prints p50/p95 latency (model-only and end-to-end) and FPS. For every frame with detections in the 0.10–0.50 confidence band, it writes a JSON file using an atomic write (`.tmp` file, then `os.replace`). Each JSON record includes `schema_version`, the frame, `image_wh`, `box_format`, and the weights' SHA-256 prefix.

Weights are not stored in git. M0 weights SHA-256: `462B32A2C43CF7DEC2ABE5458035C8D621A740D5DA19D93566AE8246D37F7807`.

## Tests / CI
`pytest -q`, `ruff check .`, `ruff format --check .`, and `nbstripout --verify` run on every push (GitHub Actions). Pure logic (`inference/flagging.py`) uses only the standard library, so CI tests it without torch.

## Layout
```
ml/            train, export, eval, MLflow
inference/     detect_video, flagging, VID converter (later: FastAPI, VLM verifier)
agent/         Go edge agent
controlplane/  Go API, canary, ingester, edgeloopctl
search/        FAISS event search, Ragas eval
deploy/        Dockerfiles, compose, cloud config
docs/          architecture, benchmarks
```
