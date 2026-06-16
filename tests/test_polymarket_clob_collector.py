from app.collectors import polymarket_clob
from app.collectors.polymarket_clob import PolymarketClobCollector


def test_snapshot_includes_stable_book_hash(monkeypatch):
    book = {
        'bids': [{'price': '0.49', 'size': '10'}, {'price': '0.48', 'size': '3'}],
        'asks': [{'price': '0.51', 'size': '5'}, {'price': '0.52', 'size': '2'}],
    }
    collector = PolymarketClobCollector(base_url='https://example.invalid')
    monkeypatch.setattr(polymarket_clob.time, 'time', lambda: 1_700_000_000)
    monkeypatch.setattr(collector, '_book', lambda token_id: book)

    first = collector.snapshot('btc', 1_700_000_300, 'token', 5)
    second = collector.snapshot('btc', 1_700_000_300, 'token', 5)

    assert first is not None
    assert first['book_hash'] == second['book_hash']
    assert len(first['book_hash']) == 64


def test_snapshot_book_hash_changes_when_book_changes(monkeypatch):
    books = [
        {'bids': [{'price': '0.49', 'size': '10'}], 'asks': [{'price': '0.51', 'size': '5'}]},
        {'bids': [{'price': '0.50', 'size': '10'}], 'asks': [{'price': '0.52', 'size': '5'}]},
    ]
    collector = PolymarketClobCollector(base_url='https://example.invalid')
    monkeypatch.setattr(polymarket_clob.time, 'time', lambda: 1_700_000_000)
    monkeypatch.setattr(collector, '_book', lambda token_id: books.pop(0))

    first = collector.snapshot('btc', 1_700_000_300, 'token', 5)
    second = collector.snapshot('btc', 1_700_000_300, 'token', 5)

    assert first is not None and second is not None
    assert first['book_hash'] != second['book_hash']
