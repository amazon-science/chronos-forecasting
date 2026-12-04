# Chronos: Pretrained Models for Time Series Forecasting

Chronos is a family of pretrained time series forecasting models. **Chronos-3** adds text-conditioned forecasting
on top of the zero-shot univariate, multivariate and covariate-informed forecasting of **Chronos-2**.

## Installation

```bash
pip install chronos-forecasting
# with text conditioning via Amazon Bedrock
pip install 'chronos-forecasting[text]'
```

## Quickstart

```python
import pandas as pd
from chronos import BaseChronosPipeline

pipeline = BaseChronosPipeline.from_pretrained("amazon/chronos-2", device_map="cuda")
context_df = pd.read_csv("https://autogluon.s3.amazonaws.com/datasets/timeseries/m4_hourly/train.csv")
pred_df = pipeline.predict_df(context_df, prediction_length=24)
```

## Documentation

- **Chronos-3**: [Quickstart](chronos-3/quickstart.ipynb) ·
  [Forecasting with text](chronos-3/forecasting-with-text.ipynb) ·
  API reference ([Chronos3Pipeline](chronos-3/api-pipeline.md), [Text translation](chronos-3/api-text.md))
- **Chronos-2**: [Quickstart](chronos-2/quickstart.ipynb) ·
  [Deploy to AWS](chronos-2/deploy-to-aws.ipynb) ·
  API reference ([Chronos2Pipeline](chronos-2/api-pipeline.md))
