# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Text conditioning for Chronos-3: ``Translator`` turns plain text into a ``ForecastTexts``, which
``Chronos3Pipeline.predict_df`` lays out per series and embeds with ``Chronos3TextEncoder`` into
``Chronos3TextInputs``, what ``Chronos3Model`` takes."""

from .bedrock import BedrockTranslator
from .encoding import Chronos3TextEncoder, Chronos3TextInputs
from .translation import (
    ForecastTexts,
    ItemTranslation,
    Statement,
    StatementType,
    TranslationError,
    Translator,
)

__all__ = [
    "BedrockTranslator",
    "Chronos3TextEncoder",
    "Chronos3TextInputs",
    "ForecastTexts",
    "ItemTranslation",
    "Statement",
    "StatementType",
    "TranslationError",
    "Translator",
]
