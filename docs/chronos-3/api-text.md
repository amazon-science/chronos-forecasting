# Text translation

::: chronos.chronos3.BedrockTranslator
    options:
        members: false

::: chronos.chronos3.Translator
    options:
        members:
        - "translate_df"
        - "_complete"

## Translating with another LLM provider

`BedrockTranslator` calls a chat model on Amazon Bedrock. To translate with another provider, subclass
`Translator` and implement `_complete`: one LLM call with the system prompt's parts, the user message and the
translation tool (`name`, `description` and the JSON schema `input_schema`), returning the arguments of the model's
call to that tool. Raise `TranslationError` when the reply is unusable, so that the item is asked again (up to
`max_attempts` times) and, if it keeps failing, is recorded in `ForecastTexts.failures` instead of stopping the whole
translation. The model needs tool use and should be allowed to think before it calls the tool.

For example, with the Anthropic API (`pip install anthropic`, with `ANTHROPIC_API_KEY` set):

```python
from collections.abc import Mapping, Sequence
from typing import Any

import anthropic

from chronos.chronos3.text import TranslationError, Translator


class AnthropicTranslator(Translator):
    """``Translator`` with a Claude model on the Anthropic API."""

    def __init__(self, model: str = "claude-opus-5-5", *, max_tokens: int = 64_000, **kwargs):
        super().__init__(**kwargs)
        self.model = model
        self.max_tokens = max_tokens
        self.client = anthropic.Anthropic()

    def _complete(self, system: Sequence[str], user: str, tool: Mapping[str, Any]) -> dict[str, Any]:
        # the system prompt is the same for every item of a translate_df call: cache it
        system_blocks: list[dict[str, Any]] = [{"type": "text", "text": part} for part in system]
        system_blocks[-1]["cache_control"] = {"type": "ephemeral"}
        try:
            # streaming, so that a long reply (reasoning included) does not hit the request timeout
            with self.client.messages.stream(
                model=self.model,
                max_tokens=self.max_tokens,
                system=system_blocks,
                messages=[{"role": "user", "content": user}],
                tools=[{"name": tool["name"], "description": tool["description"], "input_schema": tool["input_schema"]}],
            ) as stream:
                response = stream.get_final_message()
        except (anthropic.APIConnectionError, anthropic.RateLimitError, anthropic.InternalServerError) as e:
            raise TranslationError(str(e)) from e  # transient: the item is asked again
        calls = [block.input for block in response.content if block.type == "tool_use" and block.name == tool["name"]]
        if calls:
            return calls[0]
        raise TranslationError(f"no tool call, stop reason {response.stop_reason!r}")


translator = AnthropicTranslator(context_length=pipeline.model_context_length)
forecast_texts = translator.translate_df(context_df, text, prediction_length=576)
```

The translation can also be made elsewhere, saved as JSON and loaded with `ForecastTexts.load`.

::: chronos.chronos3.ForecastTexts
    options:
        members:
        - "save"
        - "load"
        - "check_window"
