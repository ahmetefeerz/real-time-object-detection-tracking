# Third-party software, models and data

## License compatibility
This repository is released under **AGPL-3.0** (see `LICENSE`). It imports Ultralytics, which is AGPL-3.0. Distributing a combined work under a more permissive license would conflict with that. Using it commercially without releasing source requires an Ultralytics Enterprise License.

| Component | Use | License |
|---|---|---|
| [Ultralytics](https://github.com/ultralytics/ultralytics) 8.4.234 | YOLO inference, ByteTrack implementation, detection validation | AGPL-3.0 |
| YOLO26 weights (`yolo26n/s/m.pt`) | pretrained COCO detector, downloaded on demand to `weights/` (not committed) | AGPL-3.0 (Ultralytics) |
| ByteTrack algorithm | Zhang et al., *ByteTrack: Multi-Object Tracking by Associating Every Detection Box*, ECCV 2022 | method; implementation via Ultralytics |
| [PyTorch](https://pytorch.org) | inference runtime | BSD-3-Clause |
| [OpenCV](https://opencv.org) (opencv-python) | video decode/encode, drawing | Apache-2.0 |
| NumPy, SciPy, Matplotlib, PyYAML, psutil, lap, Pillow | numerics, Hungarian matching, plots, config, memory stats | BSD / MIT / PSF-compatible / HPND |

## Data (downloaded on demand, never committed)

| Data | Source | License / terms | Used for |
|---|---|---|---|
| *Bangkok Traffic During Enduring Partners 26* (1920×1080, 30 FPS, 706 frames) | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Bangkok_Traffic_During_Enduring_Partners_26_(1009429).webm), U.S. Army National Guard video by Staff Sgt. James Bunn (DVIDS) | **Public domain** (U.S. federal government work) | demo video, throughput benchmark |
| COCO128 (first 128 images of COCO train2017 + labels) | [Ultralytics assets](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip) | COCO annotations CC BY 4.0; images under their Flickr licenses | detection-metric sanity check |

The derived demo GIF and stills in `docs/assets/` are made from the public-domain video above.
