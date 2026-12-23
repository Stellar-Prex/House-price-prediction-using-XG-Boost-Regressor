<h1 align="center">Team Analytics Avengers</h1>

# House Price Prediction using XGBoost Regressor

An end-to-end supervised continuous regression pipeline for estimating residential property sale prices (`price`) from structural dimensions, build quality, temporal markers, geospatial coordinates, and 15-neighbor benchmarks using `XGBRegressor`.

## Project Structure

- [house_price_prediction.py](house_price_prediction.py) — Modular preprocessing, EDA, baseline & tuned `XGBRegressor` training, residual diagnostics, feature importance, and single-property inference pipeline.
- [house_price_prediction_xgboost.ipynb](house_price_prediction_xgboost.ipynb) — Interactive Jupyter / Google Colab notebook walking through the full workflow.
- [requirements.txt](requirements.txt) — Python dependencies.

## Quickstart

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Place `kc_house_data.xlsx` (or `kc_house_data.csv`) in this directory.
3. Run the CLI pipeline:
   ```bash
   python3 house_price_prediction.py --data kc_house_data.xlsx --search random --n-iter 20
   ```
   Or open `house_price_prediction_xgboost.ipynb` in Jupyter Notebook / Google Colab.
