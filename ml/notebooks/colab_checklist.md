# Colab checklist — M0 dataset questions

Paste each block into a new Colab cell, run it, and copy the output back.
Run these after the existing download/convert cells.

---

## Cell A — get the raw train annotations again

Your convert cell ran `shutil.rmtree(...)`, so the raw files are gone. This cell puts a separate copy in `/content/raw`.

```python
from pathlib import Path
from ultralytics.utils.downloads import download
from ultralytics.utils import ASSETS_URL

download([f"{ASSETS_URL}/VisDrone2019-DET-train.zip"], dir=Path("/content/raw"))
!ls /content/raw
```

Raw row format: `x,y,w,h,flag,category,truncation,occlusion`

---

## Cell B — category 11 rows: what is their flag?

```python
!awk -F, '$6==11 {print "flag=" $5}' /content/raw/VisDrone2019-DET-train/annotations/*.txt | sort | uniq -c
```

Q1: What flag value do the cat-11 rows have?
Q2: Your converter has `if row[4] != "0"`. What happens to those rows?

---

## Cell C — what does Ultralytics do with class id 10?

This builds a tiny 5-image dataset, puts a fake class `10` in one label, then runs val.

```python
import shutil
from pathlib import Path

src = Path("/content/VisDrone")
mini = Path("/content/mini")
shutil.rmtree(mini, ignore_errors=True)
(mini / "images/val").mkdir(parents=True)
(mini / "labels/val").mkdir(parents=True)

imgs = sorted((src / "images/val").glob("*.jpg"))[:5]
for im in imgs:
    shutil.copy(im, mini / "images/val" / im.name)
    shutil.copy(
        src / "labels/val" / (im.stem + ".txt"),
        mini / "labels/val" / (im.stem + ".txt"),
    )

bad = mini / "labels/val" / (imgs[0].stem + ".txt")
with open(bad, "a") as f:
    f.write("10 0.5 0.5 0.1 0.1\n")  # fake class 10

yaml_txt = (
    open("visdrone.yaml")
    .read()
    .replace("path: VisDrone", f"path: {mini}")
    .replace("train: images/train", "train: images/val")
)
open("mini.yaml", "w").write(yaml_txt)

from ultralytics import YOLO

YOLO("yolo26n.pt").val(data="mini.yaml", imgsz=640, batch=1)
```

Look for `WARNING` lines in the output. Copy them back.

Q3: Did it crash, skip the image, or keep it? Why is that dangerous in a real pipeline?

---

## Cell D — sizes, for the imgsz decision

```python
from PIL import Image
import glob, statistics

files = sorted(glob.glob("/content/VisDrone/labels/train/*.txt"))[:500]
img_w, box_w = [], []
for f in files:
    W, H = Image.open(f.replace("labels", "images").replace(".txt", ".jpg")).size
    img_w.append(W)
    for line in open(f):
        box_w.append(float(line.split()[3]) * W)  # normalized w -> pixels

print("image width  median:", statistics.median(img_w))
print("box width px median:", statistics.median(box_w))
print("boxes < 16 px wide :", sum(b < 16 for b in box_w) / len(box_w))
```

Q4: Resize the image width to 640. How big does the median box get?
  Hint: `box_px * 640 / image_width`.
Q5: Is that size easy or hard for YOLO? Does it change your imgsz pick?

---

## Cell E — VRAM check, for the batch decision

Run this during or right after a short train (`epochs=1`):

```python
!nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
```

Q6: How much of the 16 GB did batch=16 use? Is there room for more?

---

Bring back: outputs from B, C, D, E + your answers to Q1–Q6, in your own words.
