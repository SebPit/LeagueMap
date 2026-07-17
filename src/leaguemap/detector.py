"""Champion-blob detection on a minimap crop, with per-game roster masking.

The Ultralytics YOLO11 model emits 170-way champion boxes. We convert them to
RawDetections (champion key + center pixel + confidence) and keep only champions
present in this match. Identity ultimately comes from the roster mask (Phase 1)
or a per-match classifier (Phase 2); the model supplies location + a candidate.
"""
from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class RawDetection:
    champion_key: str
    center_px: tuple[float, float]
    confidence: float


def parse_detections(class_ids, centers, confidences, names) -> list[RawDetection]:
    """Convert raw model arrays into RawDetections."""
    out: list[RawDetection] = []
    for cid, ctr, conf in zip(class_ids, centers, confidences):
        out.append(
            RawDetection(
                champion_key=names[int(cid)],
                center_px=(float(ctr[0]), float(ctr[1])),
                confidence=float(conf),
            )
        )
    return out


def filter_to_roster(dets, allowed_keys) -> list[RawDetection]:
    """Keep detections whose champion is in this game; match case-insensitively
    and canonicalize the key to the roster's spelling (Fiddlesticks quirk)."""
    canonical = {k.lower(): k for k in allowed_keys}
    out: list[RawDetection] = []
    for d in dets:
        key = canonical.get(d.champion_key.lower())
        if key is not None:
            out.append(d if key == d.champion_key else replace(d, champion_key=key))
    return out


class Detector:
    """Wraps an Ultralytics YOLO minimap detector (torch imported lazily)."""

    def __init__(self, model_path, conf: float = 0.25, device=None) -> None:
        from ultralytics import YOLO

        self.model = YOLO(str(model_path))
        self.conf = conf
        if device is None:
            # Pin the device explicitly: GPU when present. Leaving it None would
            # let ultralytics decide per-call, invisibly to logs and benchmarks.
            try:
                import torch

                device = 0 if torch.cuda.is_available() else "cpu"
            except Exception:
                device = None
        self.device = device

    def detect(self, image_bgr, allowed_keys=None) -> list[RawDetection]:
        """Run detection on a minimap image; optionally mask to a roster."""
        res = self.model.predict(image_bgr, conf=self.conf, verbose=False, device=self.device)[0]
        boxes = res.boxes
        class_ids = [int(c) for c in boxes.cls.tolist()]
        centers = [(float(xywh[0]), float(xywh[1])) for xywh in boxes.xywh.tolist()]
        confidences = [float(c) for c in boxes.conf.tolist()]
        dets = parse_detections(class_ids, centers, confidences, self.model.names)
        if allowed_keys is not None:
            dets = filter_to_roster(dets, allowed_keys)
        return dets
