"""Tests for champion icon fetching + circular masking.

Icons come from Data Dragon keyed by the champion key (e.g. MonkeyKing), so no
CommunityDragon codename mapping is needed. We circle-mask them to look like
minimap blips and cache to disk. The HTTP fetch is injected for testing.
"""
import io
import json

from PIL import Image

from leaguemap.icons import ChampionIcons, circle_mask


def _png_bytes(color=(200, 30, 30, 255), size=120):
    buf = io.BytesIO()
    Image.new("RGBA", (size, size), color).save(buf, "PNG")
    return buf.getvalue()


def test_circle_mask_makes_corners_transparent_center_opaque():
    masked = circle_mask(Image.new("RGBA", (64, 64), (255, 0, 0, 255)), 64)
    assert masked.size == (64, 64)
    assert masked.getpixel((0, 0))[3] == 0       # corner transparent
    assert masked.getpixel((32, 32))[3] == 255   # center opaque


def test_icon_path_fetches_masks_and_caches(tmp_path):
    icon_calls = []

    def fake_fetch(url):
        if "champion.json" in url:
            return json.dumps({"data": {"Ahri": {}}}).encode()
        icon_calls.append(url)
        return _png_bytes()

    icons = ChampionIcons(cache_dir=tmp_path, version="14.1.1", fetch=fake_fetch, size=48)
    path = icons.icon_path("Ahri")

    assert path.exists()
    assert len(icon_calls) == 1
    img = Image.open(path)
    assert img.size == (48, 48)
    assert img.getpixel((0, 0))[3] == 0  # masked round

    assert icons.icon_path("Ahri") == path  # cached
    assert len(icon_calls) == 1             # no second download


def test_icon_path_canonicalizes_casing(tmp_path):
    def fake_fetch(url):
        if "champion.json" in url:
            return json.dumps({"data": {"Fiddlesticks": {}}}).encode()
        assert "Fiddlesticks.png" in url  # Data Dragon casing, not the model's "FiddleSticks"
        return _png_bytes()

    icons = ChampionIcons(cache_dir=tmp_path, version="14.1.1", fetch=fake_fetch)
    assert icons.icon_path("FiddleSticks").name == "Fiddlesticks.png"


def test_version_resolves_latest_via_fetch(tmp_path):
    def fake_fetch(url):
        assert url.endswith("versions.json")
        return b'["15.12.1","15.11.1"]'

    icons = ChampionIcons(cache_dir=tmp_path, fetch=fake_fetch)
    assert icons.version() == "15.12.1"
