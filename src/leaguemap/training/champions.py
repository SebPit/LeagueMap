"""Champion roster: current (Data Dragon) vs what the model knows."""
from __future__ import annotations

_DDRAGON = "https://ddragon.leagueoflegends.com"


def _http_get_json(url: str):
    import httpx

    resp = httpx.get(url, timeout=15.0, follow_redirects=True)
    resp.raise_for_status()
    return resp.json()


def current_champion_keys(fetch=None) -> list[str]:
    """All champion keys (e.g. MonkeyKing) for the latest Data Dragon patch."""
    fetch = fetch or _http_get_json
    version = fetch(f"{_DDRAGON}/api/versions.json")[0]
    data = fetch(f"{_DDRAGON}/cdn/{version}/data/en_US/champion.json")["data"]
    return sorted(data.keys())


def model_champion_keys(model_path) -> list[str]:
    """Champion class names baked into a YOLO model."""
    from ultralytics import YOLO

    return sorted(YOLO(str(model_path)).names.values())


def missing_champions(current: list[str], model: list[str]) -> list[str]:
    """Champions live on the current patch that the model can't classify.

    Case-insensitive (Data Dragon 'Fiddlesticks' vs internal 'FiddleSticks')."""
    have = {k.lower() for k in model}
    return sorted(c for c in current if c.lower() not in have)
