"""Tests for synthetic-data YOLO label geometry and augmentation."""
import random

import pytest
from PIL import Image

from leaguemap.training.synth import generate_sample, yolo_label


def _fake_setup(n_champs=4):
    base = Image.new("RGBA", (64, 64), (30, 60, 30, 255))
    icons = {
        f"Champ{i}": Image.new("RGBA", (64, 64), (200 - 20 * i, 40 + 30 * i, 90, 255))
        for i in range(n_champs)
    }
    class_index = {k: i for i, k in enumerate(icons)}
    return base, icons, class_index


def test_badge_occlusion_changes_pixels_but_not_labels():
    base, icons, class_index = _fake_setup()
    img_plain, labels_plain = generate_sample(
        base, icons, class_index, rng=random.Random(7), badge_prob=0.0
    )
    img_badged, labels_badged = generate_sample(
        base, icons, class_index, rng=random.Random(7), badge_prob=1.0
    )
    # Same rng seed -> same icon placement, so labels must be identical...
    assert labels_plain == labels_badged
    # ...but the badges must actually be drawn.
    assert list(img_plain.getdata()) != list(img_badged.getdata())


def test_badged_sample_is_deterministic_for_a_seed():
    base, icons, class_index = _fake_setup()
    a_img, a_labels = generate_sample(base, icons, class_index, rng=random.Random(3), badge_prob=1.0)
    b_img, b_labels = generate_sample(base, icons, class_index, rng=random.Random(3), badge_prob=1.0)
    assert a_labels == b_labels
    assert list(a_img.getdata()) == list(b_img.getdata())


def test_badged_labels_stay_normalized():
    base, icons, class_index = _fake_setup(8)
    _, labels = generate_sample(base, icons, class_index, rng=random.Random(11), badge_prob=1.0)
    assert labels  # rng guarantees at least 3 champs placed
    for _, cx, cy, w, h in labels:
        assert 0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0
        assert 0.0 < w <= 1.0 and 0.0 < h <= 1.0


def test_yolo_label_normalizes_center_and_size():
    # icon of size 24 centered on a 256x256 image
    cls, cx, cy, w, h = yolo_label(3, 128, 128, 24, 256)
    assert cls == 3
    assert (cx, cy) == pytest.approx((0.5, 0.5))
    assert (w, h) == pytest.approx((24 / 256, 24 / 256))


def test_yolo_label_corner():
    _, cx, cy, _, _ = yolo_label(0, 0, 256, 24, 256)
    assert (cx, cy) == pytest.approx((0.0, 1.0))
