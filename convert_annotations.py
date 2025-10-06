# Ultralytics YOLO 🚀, AGPL-3.0 license
"""
Convert annotations to YOLO format
"""

import contextlib
import json
from pathlib import Path

from ultralytics.data.utils import autosplit


def convert_coco(labels_dir='../coco/annotations/', use_segments=False, use_keypoints=False):
    """Converts COCO dataset annotations to YOLO format."""
    from pycocotools.coco import COCO

    dir = Path(labels_dir)
    for split in 'train', 'val', 'test':
        ann_file = dir / f'instances_{split}2017.json'
        out_dir = dir.parent / 'labels' / split
        out_dir.mkdir(parents=True, exist_ok=True)

        coco = COCO(str(ann_file))
        names = [x["name"] for x in coco.loadCats(coco.getCatIds())]

        for img_id in coco.getImgIds():
            img = coco.loadImgs([img_id])[0]
            h, w, file_name = img["height"], img["width"], img["file_name"]
            out_file = out_dir / (Path(file_name).stem + ".txt")

            with open(out_file, "w") as f:
                ann_ids = coco.getAnnIds(imgIds=[img_id], iscrowd=None)
                for a in coco.loadAnns(ann_ids):
                    if a["iscrowd"]:
                        continue
                    x, y, w_box, h_box = a["bbox"]
                    x_c = (x + w_box / 2) / w
                    y_c = (y + h_box / 2) / h
                    w_box /= w
                    h_box /= h
                    cls = a["category_id"] - 1
                    f.write(f"{cls} {x_c} {y_c} {w_box} {h_box}\n")


def convert_coco_kpts(labels_dir='../coco/annotations/'):
    """Converts COCO keypoints annotations to YOLO format."""
    from pycocotools.coco import COCO

    dir = Path(labels_dir)
    for split in 'train', 'val':
        ann_file = dir / f'person_keypoints_{split}2017.json'
        out_dir = dir.parent / 'labels' / split
        out_dir.mkdir(parents=True, exist_ok=True)

        coco = COCO(str(ann_file))

        for img_id in coco.getImgIds():
            img = coco.loadImgs([img_id])[0]
            h, w, file_name = img["height"], img["width"], img["file_name"]
            out_file = out_dir / (Path(file_name).stem + ".txt")

            with open(out_file, "w") as f:
                ann_ids = coco.getAnnIds(imgIds=[img_id], iscrowd=None)
                for a in coco.loadAnns(ann_ids):
                    if a["iscrowd"]:
                        continue
                    x, y, w_box, h_box = a["bbox"]
                    x_c = (x + w_box / 2) / w
                    y_c = (y + h_box / 2) / h
                    w_box /= w
                    h_box /= h
                    cls = a["category_id"] - 1
                    keypoints = a["keypoints"]
                    keypoints_str = " ".join([str(k) for k in keypoints])
                    f.write(f"{cls} {x_c} {y_c} {w_box} {h_box} {keypoints_str}\n")


def convert_coco_panoptic(labels_dir='../coco/annotations/'):
    """Converts COCO Panoptic dataset annotations to YOLO format."""
    from panopticapi.utils import rgb2id
    import numpy as np
    import cv2

    dir = Path(labels_dir)
    for split in 'train', 'val':
        ann_file = dir / f'panoptic_{split}2017.json'
        out_dir = dir.parent / 'labels' / split
        out_dir.mkdir(parents=True, exist_ok=True)

        with contextlib.suppress(Exception):
            from panopticapi.evaluation import pq_compute

            coco = pq_compute(str(ann_file))
            for img_id, anns in coco.items():
                file_name = img_id + ".jpg"
                out_file = out_dir / (Path(file_name).stem + ".txt")

                with open(out_file, "w") as f:
                    for a in anns:
                        mask = rgb2id(cv2.imread(str(a["segmentation"])))
                        ys, xs = np.where(mask > 0)
                        if len(xs) == 0 or len(ys) == 0:
                            continue
                        x1, y1, x2, y2 = xs.min(), ys.min(), xs.max(), ys.max()
                        x_c = (x1 + x2) / 2 / w
                        y_c = (y1 + y2) / 2 / h
                        w_box = (x2 - x1) / w
                        h_box = (y2 - y1) / h
                        cls = a["category_id"] - 1
                        f.write(f"{cls} {x_c} {y_c} {w_box} {h_box}\n")


if __name__ == "__main__":
    convert_coco()
    convert_coco_kpts()
    convert_coco_panoptic()
