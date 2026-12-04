# Chronos-3 API reference

## Pipeline

::: chronos.Chronos3Pipeline
    options:
        members:
        - "from_pretrained"
        - "predict_df"
        - "predict"
        - "predict_quantiles"
        - "predict_fev"
        - "embed"
        - "compile"
        - "save_pretrained"
        - "model_context_length"
        - "model_prediction_length"
        - "quantiles"

## Text translation

::: chronos.chronos3.BedrockTranslator
    options:
        members: false

::: chronos.chronos3.Translator
    options:
        members:
        - "translate_df"

::: chronos.chronos3.ForecastTexts
    options:
        members:
        - "save"
        - "load"
        - "check_window"

::: chronos.chronos3.text.Statement
