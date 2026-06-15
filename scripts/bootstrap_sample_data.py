from __future__ import annotations

import argparse, math, random, time
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from app.storage.db import insert_many, upsert_many
from app.storage.migrations import init_db


def generate(asset='BTC', interval='5m', bars=800, seed=42):
    random.seed(seed); np.random.seed(seed); init_db(); asset=asset.upper()
    now_ms = int(time.time() // 300 * 300 * 1000); start_ms = now_ms - bars * 300_000
    price = {'BTC':105000,'ETH':3600,'SOL':170,'XRP':2.2}.get(asset,1000)
    klines=[]; slots=[]; books=[]; futures=[]
    for i in range(bars):
        ot=start_ms+i*300_000; ct=ot+299_999; shock=np.random.normal(0,0.0015)+0.00002*math.sin(i/30)
        op=price; cp=price*(1+shock); hi=max(op,cp)*(1+abs(np.random.normal(0,0.0008))); lo=min(op,cp)*(1-abs(np.random.normal(0,0.0008))); vol=abs(np.random.normal(1000,150)); price=cp
        pm=min(0.95,max(0.05,0.5+np.tanh(shock*400)*0.25+np.random.normal(0,0.05))); slot_ts=int((ot+300_000)/1000); spread=abs(np.random.normal(0.018,0.006)); bd=abs(np.random.normal(2500,500)); ad=abs(np.random.normal(2400,500)); oi=1_000_000+10_000*math.sin(i/50)+np.random.normal(0,1000)
        klines.append({'exchange':'binance_spot','asset':asset,'interval':interval,'open_time':ot,'close_time':ct,'open':op,'high':hi,'low':lo,'close':cp,'volume':vol,'quote_volume':vol*cp,'trades':int(abs(np.random.normal(500,100))),'taker_buy_volume':vol*random.random(),'taker_buy_quote_volume':vol*cp*random.random(),'created_at':int(time.time())})
        slots.append({'asset':asset,'slot_ts':slot_ts,'slug':f'{asset.lower()}-up-or-down-sample-{slot_ts}','question':f'{asset} Up or Down 5m sample ending {slot_ts}','condition_id':f'sample-{slot_ts}','up_token_id':f'up-{slot_ts}','down_token_id':f'down-{slot_ts}','up_price':pm,'down_price':1-pm,'volume':abs(np.random.normal(5000,1000)),'liquidity':abs(np.random.normal(15000,3000)),'active':1,'closed':0,'created_at':int(time.time())})
        books.append({'asset':asset,'slot_ts':slot_ts,'token_id':f'up-{slot_ts}','ts':int(ot/1000+240),'best_bid':max(0.01,pm-spread/2),'best_ask':min(0.99,pm+spread/2),'midpoint':pm,'spread':spread,'bid_depth_1':bd*0.25,'ask_depth_1':ad*0.25,'bid_depth_5':bd,'ask_depth_5':ad,'imbalance':(bd-ad)/(bd+ad)})
        futures.append({'exchange':'binance_futures','asset':asset,'interval':interval,'ts':int(ot/1000+120),'open_interest':oi,'open_interest_change':np.random.normal(0,0.002),'funding_rate':np.random.normal(0.00005,0.00002),'top_trader_long_ratio':0.5+np.random.normal(0,0.05),'top_trader_short_ratio':0.5+np.random.normal(0,0.05),'long_short_account_ratio':1+np.random.normal(0,0.15),'taker_buy_sell_ratio':1+np.random.normal(0,0.15),'created_at':int(time.time())})
    upsert_many('crypto_klines', klines, ['exchange','asset','interval','open_time']); upsert_many('polymarket_slots', slots, ['asset','slot_ts']); insert_many('polymarket_orderbook_snapshots', books); upsert_many('futures_sentiment', futures, ['exchange','asset','interval','ts'])
    print({'klines':len(klines),'slots':len(slots),'orderbooks':len(books),'futures':len(futures)})

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--asset',default='BTC'); p.add_argument('--interval',default='5m'); p.add_argument('--bars',type=int,default=800); p.add_argument('--seed',type=int,default=42)
    a=p.parse_args(); generate(a.asset,a.interval,a.bars,a.seed)
