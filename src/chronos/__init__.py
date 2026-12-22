# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from importlib import metadata as _metadata

from .base import BaseChronosPipeline, ForecastType
from .chronos import (
    ChronosConfig,
    ChronosModel,
    ChronosPipeline,
    ChronosTokenizer,
    MeanScaleUniformBins,
)
from .chronos2 import Chronos2ForecastingConfig, Chronos2Model, Chronos2Pipeline
from .chronos3 import Chronos3Config, Chronos3Model, Chronos3Pipeline
from .chronos_bolt import ChronosBoltConfig, ChronosBoltPipeline

try:
    __version__ = _metadata.version("chronos-forecasting")
except _metadata.PackageNotFoundError:  # imported from a source tree that was never installed
    __version__ = "0+unknown"

__all__ = [
    "__version__",
    "BaseChronosPipeline",
    "ForecastType",
    "ChronosConfig",
    "ChronosModel",
    "ChronosPipeline",
    "ChronosTokenizer",
    "MeanScaleUniformBins",
    "ChronosBoltConfig",
    "ChronosBoltPipeline",
    "Chronos2ForecastingConfig",
    "Chronos2Model",
    "Chronos2Pipeline",
    "Chronos3Config",
    "Chronos3Model",
    "Chronos3Pipeline",
]
