"""The cookbook's Inkling renderer, with the model's reply already opened.

Found on the live service: at "effort 0" Inkling still begins with <|content_thinking|> and uses up all its tokens
planning (11 of 12 replies painted nothing). The blog's sampler wrote the reply's two header tokens itself, so the model
could only continue with the program. This does the same, for sampling and for RL alike. The headers belong to the
request, so no loss acts on them.
"""

HEAD = ("<|message_model|>", "<|content_text|>")


class Opened:
    def __init__(self, renderer):
        self._renderer = renderer
        self.head = [renderer.tokenizer.convert_tokens_to_ids(x) for x in HEAD]

    def __getattr__(self, name):
        return getattr(self._renderer, name)

    def build_generation_prompt(self, messages, role="assistant", prefill=None):
        from fireworks.training import sdk

        made = self._renderer.build_generation_prompt(messages, role, prefill)
        return sdk.ModelInput(chunks=[*made.chunks, sdk.EncodedTextChunk(tokens=list(self.head))])

    def parse_response(self, response):
        return self._renderer.parse_response([*self.head, *response])


def renderer_for(tokenizer, tokenizer_id, name):
    """Opened when thinking is off; the thinking renderer ("inkling2") is left to write its own headers."""
    from training.utils import build_renderer

    made = build_renderer(tokenizer, tokenizer_id, name, load_image_processor=False)
    return Opened(made) if name == "inkling2_disable_thinking" else made
