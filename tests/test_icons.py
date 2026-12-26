"""Tests for champion icon fetching + circular masking.

Icons come from Data Dragon keyed by the champion key (e.g. MonkeyKing), so no
CommunityDragon codename mapping is needed. We circle-mask them to look like
minimap blips and cache to disk. The HTTP fetch is injected for testing.
"""
import io
import json
import os
from types import SimpleNamespace

import pytest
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


# --- Data Dragon can't be reached --------------------------------------------


class _DataDragon:
    """fetch() for ChampionIcons. URLs that end with one of `down` get no answer."""

    def __init__(self, *down, version="16.11.1"):
        self.down, self.version, self.asked = down, version, []

    def __call__(self, url):
        self.asked.append(url.rsplit("/", 1)[1])
        if url.endswith(self.down):
            raise ConnectionError(f"no answer: {url}")
        if url.endswith("versions.json"):
            return json.dumps([self.version]).encode()
        if url.endswith("champion.json"):
            return json.dumps({"data": {"Fiddlesticks": {}, "Ahri": {}}}).encode()
        assert url.endswith(("/Fiddlesticks.png", "/Ahri.png")), "403: the case matters"
        return _png_bytes()


@pytest.mark.parametrize("down", ["versions.json", ".png", ""])
def test_the_newest_icon_on_disk_is_used_when_there_is_no_answer(tmp_path, down):
    for age, version in enumerate(["16.10.1", "16.9.1"]):  # as text, 16.9 is the newer one
        icons = ChampionIcons(cache_dir=tmp_path, fetch=_DataDragon(version=version))
        os.utime(icons.icon_path("Fiddlesticks"), (1e9 - age, 1e9 - age))
    # A later start, after a new patch. The game writes this name in its own way.
    icons = ChampionIcons(cache_dir=tmp_path, fetch=_DataDragon(down))
    assert icons.icon_path("FiddleSticks") == tmp_path / "16.10.1" / "Fiddlesticks.png"


def test_an_icon_that_is_nowhere_is_an_error(tmp_path):
    ChampionIcons(cache_dir=tmp_path, fetch=_DataDragon()).icon_path("Ahri")
    with pytest.raises(ConnectionError):
        ChampionIcons(cache_dir=tmp_path, fetch=_DataDragon("")).icon_path("Fiddlesticks")


def test_ten_champions_do_not_wait_for_ten_timeouts(tmp_path, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr("leaguemap.icons.time", SimpleNamespace(monotonic=lambda: now[0]))
    fetch = _DataDragon("")
    icons = ChampionIcons(cache_dir=tmp_path, fetch=fetch)
    for _ in range(10):
        with pytest.raises(ConnectionError):
            icons.icon_path("Ahri")
    assert fetch.asked == ["versions.json"]

    fetch.down = ("champion.json",)
    now[0] += 5  # asked again: it is back, but for the list of names
    assert icons.icon_path("Ahri").exists() and icons.icon_path("Ahri").exists()
    assert fetch.asked[1:] == ["versions.json", "champion.json", "Ahri.png"]


def test_a_champion_list_that_did_not_come_is_asked_for_again(tmp_path, monkeypatch):
    monkeypatch.setattr("leaguemap.icons._ASK_AGAIN_SEC", 0.0)
    fetch = _DataDragon("champion.json")
    icons = ChampionIcons(cache_dir=tmp_path, fetch=fetch)
    with pytest.raises(AssertionError, match="403"):
        icons.icon_path("FiddleSticks")
    fetch.down = ("nothing",)
    assert icons.icon_path("FiddleSticks").name == "Fiddlesticks.png"


# --- the app's icon provider ------------------------------------------------


def test_the_app_gets_a_failed_icon_later_in_the_same_game(qapp, tmp_path, monkeypatch, caplog):
    import leaguemap.app as app_mod

    fetch = _DataDragon("")
    provider = app_mod.make_icon_provider(ChampionIcons(cache_dir=tmp_path, fetch=fetch))
    waited = []

    def _sleep(seconds):
        assert provider("Ahri").isNull()
        waited.append(seconds)
        if len(waited) == 3:
            fetch.down = ("nothing",)  # the connection is back

    monkeypatch.setattr(app_mod, "time", SimpleNamespace(sleep=_sleep))
    monkeypatch.setattr("leaguemap.icons._ASK_AGAIN_SEC", 0.0)
    provider.prefetch(["Ahri", "Fiddlesticks"])
    assert not provider("Ahri").isNull() and not provider("Fiddlesticks").isNull()
    assert len(waited) == 3
    # Said once, not once per try.
    assert [r.getMessage() for r in caplog.records if "Ahri" in r.getMessage()] == [
        "no icons yet for ['Ahri', 'Fiddlesticks'] (ConnectionError: "
        "no answer: https://ddragon.leagueoflegends.com/api/versions.json)"
    ]


def test_the_next_game_asks_for_an_icon_again(qapp, tmp_path, monkeypatch):
    import leaguemap.app as app_mod

    monkeypatch.setattr(app_mod, "time", SimpleNamespace(sleep=lambda seconds: None))
    monkeypatch.setattr("leaguemap.icons._ASK_AGAIN_SEC", 0.0)
    fetch = _DataDragon("/Ahri.png")
    provider = app_mod.make_icon_provider(ChampionIcons(cache_dir=tmp_path, fetch=fetch))
    provider.prefetch(["Ahri", "Fiddlesticks"])  # and gives up at some point
    assert provider("Ahri").isNull() and not provider("Fiddlesticks").isNull()
    fetch.down = ("nothing",)
    provider.prefetch(["Ahri"])
    assert not provider("Ahri").isNull()
    asked = len(fetch.asked)
    provider.prefetch(["Ahri", "Fiddlesticks"])
    assert len(fetch.asked) == asked  # what is there isn't loaded again
