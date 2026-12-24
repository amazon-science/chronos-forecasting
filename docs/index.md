# Chronos: Pretrained Models for Time Series Forecasting

Chronos is a family of pretrained time series forecasting models. **Chronos-3**, our latest model, supports zero-shot
univariate, multivariate, and covariate-informed forecasting, and its forecasts can optionally be steered with text.

## Installation

```bash
pip install "chronos-forecasting>=3.0"
# with forecasting with text via Amazon Bedrock
pip install "chronos-forecasting[text]>=3.0"
```

## Quickstart

```python
import pandas as pd  # requires: pip install 'pandas[pyarrow]'
from chronos import Chronos3Pipeline

pipeline = Chronos3Pipeline.from_pretrained("amazon/chronos-3-base", device_map="cuda")

# Load historical target values and past values of covariates
context_df = pd.read_parquet("https://autogluon.s3.amazonaws.com/datasets/timeseries/electricity_price/train.parquet")

# (Optional) Load future values of covariates
test_df = pd.read_parquet("https://autogluon.s3.amazonaws.com/datasets/timeseries/electricity_price/test.parquet")
future_df = test_df.drop(columns="target")

# Generate predictions with covariates
pred_df = pipeline.predict_df(
    context_df,
    future_df=future_df,
    prediction_length=24,  # Number of steps to forecast
    quantile_levels=[0.001, 0.1, 0.5, 0.9, 0.999],  # Quantiles for probabilistic forecast
    id_column="id",  # Column identifying different time series
    timestamp_column="timestamp",  # Column with datetime information
    target="target",  # Column(s) with time series values to predict
)
```

For a full walkthrough, see the [Quickstart](chronos-3/quickstart.ipynb). To deploy Chronos-3 to a SageMaker endpoint,
see [SageMaker JumpStart](deploy/sagemaker-jumpstart.ipynb). Older models (Chronos-2, Chronos-Bolt, and
Chronos) are listed in the [GitHub README](https://github.com/amazon-science/chronos-forecasting#available-models).
