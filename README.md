<div align="center">

# Chronos: Pretrained Models for Time Series Forecasting

📚 [Documentation](https://amazon-science.github.io/chronos-forecasting/latest/) · 🤗 [Models](https://huggingface.co/collections/amazon/chronos-3-models) · 📘 [Quickstart](https://amazon-science.github.io/chronos-forecasting/latest/chronos-3/quickstart/) · 📰 [Blog](https://www.amazon.science/blog/introducing-chronos-3-steering-forecasts-with-natural-language) · 🚀 [Deploy to AWS](https://amazon-science.github.io/chronos-forecasting/latest/deploy/sagemaker-jumpstart/)

</div>


## 🚀 News
- **18 Dec 2026**: ☁️ Chronos-3 is available on [Amazon SageMaker JumpStart](https://amazon-science.github.io/chronos-forecasting/latest/deploy/sagemaker-jumpstart/). Deploy any Chronos-3 size to a SageMaker endpoint in a few lines of code.
- **6 Dec 2026**: 🚀 [Chronos-3](https://huggingface.co/amazon/chronos-3-base) released. Beyond support for univariate, multivariate, and covariate-informed forecasting tasks, it can also be _steered with text_. Chronos-3 achieves state-of-the-art performance on fev-bench, GIFT-Eval and TIME. See the [Quickstart](https://amazon-science.github.io/chronos-forecasting/latest/chronos-3/quickstart/) to get started.
- **20 Oct 2025**: 🚀 [Chronos-2](https://huggingface.co/amazon/chronos-2) released. It offers _zero-shot_ support for univariate, multivariate, and covariate-informed forecasting tasks. Chronos-2 achieves the best performance on fev-bench, GIFT-Eval and Chronos Benchmark II amongst pretrained models. See the [Quickstart](https://amazon-science.github.io/chronos-forecasting/latest/chronos-2/quickstart/) to get started.
- **12 Dec 2024**: 📊 We released [`fev`](https://github.com/autogluon/fev), a lightweight package for benchmarking time series forecasting models based on the [Hugging Face `datasets`](https://huggingface.co/docs/datasets/en/index) library.
- **26 Nov 2024**: ⚡️ Chronos-Bolt models released [on Hugging Face](https://huggingface.co/collections/amazon/chronos-models-65f1791d630a8d57cb718444). Chronos-Bolt models are more accurate (5% lower error), up to 250x faster and 20x more memory efficient than the original Chronos models of the same size!
- **13 Mar 2024**: 🚀 Chronos [paper](https://arxiv.org/abs/2403.07815) and inference code released.

## ✨ Introduction

This package provides an interface to the Chronos family of **pretrained time series forecasting models**.

**Chronos-3** is our latest model and comes in 5 sizes. It supports univariate, multivariate, and covariate-informed forecasting with up to 32K steps of context and produces probabilistic forecasts for 103 quantile levels from 0.001 to 0.999. Forecasts can optionally be _steered with text_ (see [Forecasting with text](#forecasting-with-text)), but Chronos-3 is highly accurate even without it: even the smallest Chronos-3 model is more accurate than Chronos-2, so we recommend Chronos-3 over all of its predecessors.

### Available Models

<div align="center">

| Model size | Parameters | File size | Recommended for |
| ---------- | ---------- | ---------- | ---------- |
| [`chronos-3-tiny`](https://huggingface.co/amazon/chronos-3-tiny) | 25M | 49.5MB | Fastest on CPU; edge devices or strict latency limits |
| [`chronos-3-mini`](https://huggingface.co/amazon/chronos-3-mini) | 46M | 92.9MB | Edge devices and CPUs with few cores; more accurate than tiny at almost the same cost |
| [`chronos-3-small`](https://huggingface.co/amazon/chronos-3-small) | 156M | 311MB | CPUs with many cores, or high-throughput inference on GPU |
| [`chronos-3-base`](https://huggingface.co/amazon/chronos-3-base) | 473M | 947MB | Near-best accuracy at about half the cost of large; requires a GPU |
| [`chronos-3-large`](https://huggingface.co/amazon/chronos-3-large) | 1.5B | 3.02GB | Best accuracy; requires a GPU |

</div>

<details>
<summary><b>Predecessor models (Chronos-2, Chronos-Bolt, Chronos)</b></summary>

Beyond Chronos-3, this package supports the entire Chronos family of **pretrained time series forecasting models**. The following predecessor model types are still supported.

- **Chronos-2**: Our first model offering zero-shot support for univariate, multivariate, and covariate-informed forecasting tasks. It also achieves a win rate of over 90% against Chronos-Bolt in head-to-head comparisons. To learn more about Chronos, check out the [technical report](https://arxiv.org/abs/2510.15821).
- **Chronos-Bolt**: A patch-based variant of Chronos. It chunks the historical time series context into patches of multiple observations, which are then input into the encoder. The decoder then uses these representations to directly generate quantile forecasts across multiple future steps—a method known as direct multi-step forecasting. Chronos-Bolt models are up to 250 times faster and 20 times more memory-efficient than the original Chronos models of the same size. To learn more about Chronos-Bolt, check out this [blog post](https://aws.amazon.com/blogs/machine-learning/fast-and-accurate-zero-shot-forecasting-with-chronos-bolt-and-autogluon/).
- **Chronos**: The original Chronos family which is based on language model architectures. A time series is transformed into a sequence of tokens via scaling and quantization, and a language model is trained on these tokens using the cross-entropy loss. Once trained, probabilistic forecasts are obtained by sampling multiple future trajectories given the historical context. To learn more about Chronos, check out the [publication](https://openreview.net/forum?id=gerNCVqqtR).


<div align="center">

| Model ID                                                               | Parameters |
| ---------------------------------------------------------------------- | ---------- |
| [`amazon/chronos-2`](https://huggingface.co/amazon/chronos-2)   | 120M         |
| [`autogluon/chronos-2-synth`](https://huggingface.co/autogluon/chronos-2-synth)   | 120M         |
| [`autogluon/chronos-2-small`](https://huggingface.co/autogluon/chronos-2-small)   | 28M         |
| [`amazon/chronos-bolt-tiny`](https://huggingface.co/amazon/chronos-bolt-tiny)   | 9M         |
| [`amazon/chronos-bolt-mini`](https://huggingface.co/amazon/chronos-bolt-mini)   | 21M        |
| [`amazon/chronos-bolt-small`](https://huggingface.co/amazon/chronos-bolt-small) | 48M        |
| [`amazon/chronos-bolt-base`](https://huggingface.co/amazon/chronos-bolt-base)   | 205M       |
| [`amazon/chronos-t5-tiny`](https://huggingface.co/amazon/chronos-t5-tiny)   | 8M         |
| [`amazon/chronos-t5-mini`](https://huggingface.co/amazon/chronos-t5-mini)   | 20M        |
| [`amazon/chronos-t5-small`](https://huggingface.co/amazon/chronos-t5-small) | 46M        |
| [`amazon/chronos-t5-base`](https://huggingface.co/amazon/chronos-t5-base)   | 200M       |
| [`amazon/chronos-t5-large`](https://huggingface.co/amazon/chronos-t5-large) | 710M       |

</div>

</details>

## 📈 Usage

To perform inference with Chronos, the easiest way is to install this package through `pip`:

```sh
pip install "chronos-forecasting>=3.0"
```

### Forecasting

A minimal example showing how to perform forecasting using Chronos-3:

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

Chronos-3 can also directly forecast the sum, maximum, or minimum of a series over the forecast horizon. For example, to forecast the peak price over the next day:

```python
peak_df = pipeline.predict_df(context_df, future_df=future_df, prediction_length=24, id_column="id", aggregation="max")
```

For a full walkthrough, see the [Quickstart](https://amazon-science.github.io/chronos-forecasting/latest/chronos-3/quickstart/).

### Forecasting with text

Chronos-3 can be steered with a natural language description of upcoming events, in two steps: an LLM translates the text into statements the model reads, then `predict_df` forecasts with them. For example, to forecast the CPU demand of a deployment whose traffic is scheduled to return after a failover (translating calls Claude on Amazon Bedrock and needs `pip install "chronos-forecasting[text]>=3.0"` and AWS credentials):

```python
from chronos.chronos3.text import BedrockTranslator

context_df = pd.read_parquet("https://autogluon.s3.amazonaws.com/chronos-3/examples/failover/context.parquet")
text = "The traffic that failed over to another region on 2019-01-27 is scheduled to return here at 2019-01-31 12:00, over about 3 hours."

translator = BedrockTranslator("us.anthropic.claude-opus-5-5", region_name="us-east-1", context_length=pipeline.model_context_length)
forecast_texts = translator.translate_df(context_df, text, prediction_length=576)
pred_df = pipeline.predict_df(context_df, text=forecast_texts, prediction_length=576)
```

See [Forecasting with text](https://amazon-science.github.io/chronos-forecasting/latest/chronos-3/forecasting-with-text/) for how it works.

### Deploying to AWS

Chronos-3 is available on [Amazon SageMaker JumpStart](https://docs.aws.amazon.com/sagemaker/latest/dg/studio-jumpstart.html) in all 5 sizes, with model IDs `amazon-forecasting-chronos-3-{tiny,mini,small,base,large}`. To deploy a real-time endpoint:

```python
from sagemaker.jumpstart.model import JumpStartModel  # requires: pip install "sagemaker<3"

model = JumpStartModel(model_id="amazon-forecasting-chronos-3-base", instance_type="ml.g5.xlarge")
predictor = model.deploy()

payload = {"inputs": [{"target": [0.0, 4.0, 5.0, 1.5, -3.0, -5.0, -3.0, 1.5, 5.0, 4.0]}], "parameters": {"prediction_length": 5}}
response = predictor.predict(payload)
```

See [Deploy to AWS](https://amazon-science.github.io/chronos-forecasting/latest/deploy/sagemaker-jumpstart/) for CPU instances, serverless endpoints, batch transform, and the full endpoint API.

## 📝 Citation

If you find Chronos models useful for your research, please consider citing the [Chronos paper](https://arxiv.org/abs/2403.07815) and the [Chronos-2 report](https://arxiv.org/abs/2510.15821):

<details>
<summary><b>BibTeX</b></summary>

```
@article{ansari2024chronos,
  title={Chronos: Learning the Language of Time Series},
  author={Ansari, Abdul Fatir and Stella, Lorenzo and Turkmen, Caner and Zhang, Xiyuan, and Mercado, Pedro and Shen, Huibin and Shchur, Oleksandr and Rangapuram, Syama Syndar and Pineda Arango, Sebastian and Kapoor, Shubham and Zschiegner, Jasper and Maddix, Danielle C. and Mahoney, Michael W. and Torkkola, Kari and Gordon Wilson, Andrew and Bohlke-Schneider, Michael and Wang, Yuyang},
  journal={Transactions on Machine Learning Research},
  issn={2835-8856},
  year={2024},
  url={https://openreview.net/forum?id=gerNCVqqtR}
}

@article{ansari2025chronos2,
  title        = {Chronos-2: From Univariate to Universal Forecasting},
  author       = {Abdul Fatir Ansari and Oleksandr Shchur and Jaris Küken and Andreas Auer and Boran Han and Pedro Mercado and Syama Sundar Rangapuram and Huibin Shen and Lorenzo Stella and Xiyuan Zhang and Mononito Goswami and Shubham Kapoor and Danielle C. Maddix and Pablo Guerron and Tony Hu and Junming Yin and Nick Erickson and Prateek Mutalik Desai and Hao Wang and Huzefa Rangwala and George Karypis and Yuyang Wang and Michael Bohlke-Schneider},
  journal      = {arXiv preprint arXiv:2510.15821},
  year         = {2025},
  url          = {https://arxiv.org/abs/2510.15821}
}
```

</details>
