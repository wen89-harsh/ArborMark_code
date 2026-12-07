


















def count_generated_tokens(tokenizer, text, prompt):
    """Count the continuation by re-tokenizing output and prompt without special tokens."""
    output_count = len(tokenizer.encode(text, add_special_tokens=False))
    prompt_count = len(tokenizer.encode(prompt, add_special_tokens=False))
    return max(output_count - prompt_count, 0)


class TransformersConfig:

    def __init__(self, model, tokenizer, vocab_size=None, device='cuda', *args, **kwargs):
        self.device = device
        self.model = model
        self.tokenizer = tokenizer
        self.vocab_size = len(tokenizer) if vocab_size is None or vocab_size > len(tokenizer) else vocab_size
        self.gen_kwargs = {}
        self.gen_kwargs.update(kwargs)
