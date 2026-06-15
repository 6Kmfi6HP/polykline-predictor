from app.storage.migrations import init_db
from app.storage.db import fetch_one

def test_init_db(tmp_path):
    db=tmp_path/'test.db'; init_db(db); row=fetch_one('SELECT COUNT(*) AS c FROM sqlite_master WHERE type="table"', db_path=db); assert row['c'] >= 8
