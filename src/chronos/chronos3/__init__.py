# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from transformers import AutoConfig

from .config import Chronos3Config, Chronos3ForecastingConfig, Chronos3TextConfig
from .model import Chronos3Model, Chronos3Output
from .pipeline import Chronos3Pipeline
from .text import BedrockTranslator, Chronos3TextInputs, ForecastTexts, Translator

AutoConfig.register(Chronos3Config.model_type, Chronos3Config)

__all__ = [
    "Chronos3Config",
    "Chronos3ForecastingConfig",
    "Chronos3TextConfig",
    "Chronos3TextInputs",
    "Chronos3Model",
    "Chronos3Output",
    "Chronos3Pipeline",
    "ForecastTexts",
    "Translator",
    "BedrockTranslator",
]
