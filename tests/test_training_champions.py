"""Tests for the champion-roster diff that decides whether retraining is needed."""
from leaguemap.training.champions import current_champion_keys, missing_champions


def test_missing_champions_lists_new_ones():
    assert missing_champions(["Ahri", "Ambessa", "Aatrox"], ["Ahri", "Aatrox"]) == ["Ambessa"]
    assert missing_champions(["Ahri"], ["Ahri", "Aatrox"]) == []


def test_missing_champions_is_case_insensitive():
    # Data Dragon 'Fiddlesticks' vs model 'FiddleSticks' -> not missing
    assert missing_champions(["Fiddlesticks"], ["FiddleSticks"]) == []


def test_current_champion_keys_from_datadragon():
    calls = []

    def fake_fetch(url):
        calls.append(url)
        if url.endswith("versions.json"):
            return ["15.12.1", "15.11.1"]
        return {"data": {"Aatrox": {}, "Ahri": {}, "MonkeyKing": {}}}

    keys = current_champion_keys(fetch=fake_fetch)
    assert keys == ["Aatrox", "Ahri", "MonkeyKing"]
    assert any("15.12.1" in u for u in calls)  # used the latest version
