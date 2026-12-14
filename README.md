# SPY option pricing with a Neural SDE

This project compares a risk-neutral Neural SDE with Black–Scholes on end-of-day SPY option quotes. The notebook includes the full training run and the saved 2023 test results.

## Data and preprocessing

- [Raw data](raw%20data/) contains 14 annual Parquet files from 2010–2023. The [Kaggle distribution](https://www.kaggle.com/datasets/dudesurfin/spy-options-eod-volatility-surface-2010-2023) is listed as MIT and credits [OptionsDX](https://www.optionsdx.com/product/spy-option-chains/) as the original data source.
- The preprocessing script generates `cleaned data/` locally. It adds daily input series from Yahoo Finance, whose [data terms](https://help.yahoo.com/kb/SLN2310.html) restrict redistribution.

From the repository root, install the preprocessing dependencies and regenerate the cleaned Parquet files:

```sh
python -m pip install -r "data preprecessing code/requirements.txt"
python "data preprecessing code/preprocess_spy_options.py" --input-dir "raw data" --output-dir "cleaned data"
```

## Training and evaluation

Open [Final_trained_model.ipynb](Final_trained_model.ipynb) in a Jupyter kernel with NumPy, pandas, PyArrow, Matplotlib and a CUDA-enabled PyTorch installation. Run the cells in order to reproduce the training and evaluation. The notebook loads the annual files from `cleaned data/` by default and saves the full run in `final_neural_sde_results_full/`.

| Split | Quote dates | Rows |
|---|---|---:|
| Training | 2010–2020 | 2,651,166 |
| Validation | 2021–2022 | 1,198,247 |
| Test | 2023 | 411,239 |

Epoch 6 was selected using validation data. On the held-out 2023 quotes, normalized MAE was 0.001714 for the Neural SDE and 0.003738 for Black–Scholes.
