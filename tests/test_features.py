import pandas as pd
from app.features.kline_features import build_kline_features
from app.features.label_builder import build_labels


def sample(n=40):
    base=1700000000000; rows=[]
    for i in range(n): rows.append({'asset':'BTC','interval':'5m','open_time':base+i*300000,'close_time':base+i*300000+299999,'open':100+i,'high':101+i,'low':99+i,'close':100+i+0.1,'volume':1000+i})
    return pd.DataFrame(rows)

def test_features_no_future():
    f=build_kline_features(sample()); assert 'ret_1' in f.columns; assert 'future_return_1' not in f.columns; assert len(f)==40

def test_labels():
    l=build_labels(sample()); assert 'future_return_1' in l.columns; assert 'future_direction_5' in l.columns; assert l['future_direction_1'].iloc[0] == 1
