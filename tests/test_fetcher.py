from datetime import date

from src.data.fetcher import resolve_end

TODAY = date(2026, 12, 15)


def test_open_end_is_capped_at_today():
    assert resolve_end(None, TODAY) == "2026-12-15"


def test_future_end_is_capped_at_today():
    assert resolve_end("2027-01-01", TODAY) == "2026-12-15"


def test_past_end_is_kept():
    assert resolve_end("2024-06-30", TODAY) == "2024-06-30"
