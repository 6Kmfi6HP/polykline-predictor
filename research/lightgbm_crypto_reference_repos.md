# LightGBM crypto prediction reference repos

服务器端 GitHub API 检索到的参考项目（关键词：`lightgbm cryptocurrency price prediction`、`lightgbm crypto prediction`、`lightgbm bitcoin prediction`、`crypto price prediction lightgbm`、`binance lightgbm prediction crypto`）。

| Repo | Stars | 可参考点 |
|---|---:|---|
| Mechres/Price-Predict | 14 | Crypto & stock regression models；可参考简单多模型 price prediction 结构。 |
| YichengYang-Ethan/crypto-return-prediction-kaggle | 5 | 24h crypto return prediction；LightGBM ensemble；多资产 return target。 |
| AlphaVonAntraxia/AVA-AI.BCC | 3 | XGBoost、CatBoost、LightGBM 与应用层整合。 |
| sadovsd/crypto-price-prediction-ML-pipeline | 2 | Ethereum return quantile；feature store、model registry、Streamlit dashboard。 |
| TrombokenduShiv/Trend-Aware-Crypto-Predictor | 2 | 实时 OHLCV、Reddit sentiment、news analytics、LightGBM/XGBoost/GradBoost 多模型。 |
| bensonchiuhe/crypto-price-prediction-ml | 1 | End-to-end time-series crypto direction prediction；feature engineering、LightGBM、Optuna。 |
| wangweiyi-wwyz/Btc-Directional-Prediction | 1 | BTC directional prediction；walk-forward validation、backtesting pipeline。 |
| frediking/BTC-ALGO30max | 1 | Bitcoin percent return ML research；RNN/Transformer/XGBoost/LightGBM 对比。 |
| GusCorr/bitcoin-prediction-lightgbm | 0 | 直接用 LightGBM 预测 BTC price 的极简参考。 |
| fbzz/bitcoin-updown-lightgbm-deepgbm | 0 | Bitcoin 5-minute direction prediction；LightGBM teacher + neural residual；walk-forward retraining。 |
| vinisoaresdef/bitcoin-predictor | 0 | Go Binance streaming + Python LightGBM service + TradingView frontend。 |
| ernest-tolstonohov/btc-price-predictor | 0 | BTC/USDT multi-horizon LightGBM；1–15min movement/direction；live monitor。 |
| I-c-e-m-a-n/btc-24h-forecaster | 0 | LightGBM multi-horizon quantile regression、walk-forward、FastAPI。 |
| TaruniMallu/crypto_ml_pipeline | 0 | BTC/ETH/SOL OHLCV、technical indicators、RF/LightGBM/XGBoost movement classes。 |
| khoikhokhao/Volatility_prediction_support_hft_MM_crypto | 0 | Binance level-5 order book features + LightGBM volatility classification；盘口特征对本项目有直接参考价值。 |
| tobias-shin/DRW-Crypto-Market-Prediction-Kaggle-with-Ridge-Regression-and-LightGBM | 0 | Kaggle crypto prediction；Ridge + LightGBM；cross-validation/ensemble。 |

## 对本项目的结论

1. 不优先预测绝对价格，优先预测收益率与方向。
2. 必须使用 time split / walk-forward，禁止随机切分。
3. 多 horizon 采用单目标模型，便于评估和替换。
4. 必须保存 feature_columns，防止训练/推理列顺序错位。
5. Polymarket 特征必须做消融实验，不默认有增益。
6. PM orderbook 可借鉴 HFT/market-making 项目的 spread/depth/imbalance 特征。
