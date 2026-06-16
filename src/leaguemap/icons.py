"""Champion icon fetching + circular masking (Data Dragon).

Data Dragon serves a square portrait per champion key
(.../cdn/<ver>/img/champion/<Key>.png), so no CommunityDragon codename mapping is
needed. We resize + circle-mask each into a minimap-like blip and cache to disk.
The HTTP fetch is injected so this is testable offline.
"""
from __future__ import annotations

import io
import json
from pathlib import Path

from PIL import Image, ImageDraw

_DDRAGON = "https://ddragon.leagueoflegends.com"


def circle_mask(img: Image.Image, size: int) -> Image.Image:
    """Resize to size x size and apply a circular alpha mask."""
    img = img.convert("RGBA").resize((size, size), Image.LANCZOS)
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).ellipse((0, 0, size - 1, size - 1), fill=255)
    out = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    out.paste(img, (0, 0), mask)
    return out


def _default_fetch(url: str) -> bytes:
    import httpx

    resp = httpx.get(url, timeout=10.0, follow_redirects=True)
    resp.raise_for_status()
    return resp.content


class ChampionIcons:
    def __init__(self, cache_dir="data/icons", version=None, fetch=None, size: int = 64) -> None:
        self.cache_dir = Path(cache_dir)
        self._version = version
        self._fetch = fetch or _default_fetch
        self.size = size
        self._id_map = None

    def version(self) -> str:
        if self._version is None:
            self._version = json.loads(self._fetch(f"{_DDRAGON}/api/versions.json"))[0]
        return self._version

    def _ddragon_id(self, champion_key: str) -> str:
        """Canonical Data Dragon id for a key (case-insensitive; Fiddlesticks quirk)."""
        if self._id_map is None:
            try:
                data = json.loads(
                    self._fetch(f"{_DDRAGON}/cdn/{self.version()}/data/en_US/champion.json")
                )["data"]
                self._id_map = {cid.lower(): cid for cid in data}
            except Exception:
                self._id_map = {}
        return self._id_map.get(champion_key.lower(), champion_key)

    def icon_path(self, champion_key: str) -> Path:
        """Cached circular icon for a champion key, downloading+masking if needed."""
        ver = self.version()
        key = self._ddragon_id(champion_key)
        out = self.cache_dir / ver / f"{key}.png"
        if out.exists():
            return out
        raw = self._fetch(f"{_DDRAGON}/cdn/{ver}/img/champion/{key}.png")
        masked = circle_mask(Image.open(io.BytesIO(raw)), self.size)
        out.parent.mkdir(parents=True, exist_ok=True)
        masked.save(out)
        return out
