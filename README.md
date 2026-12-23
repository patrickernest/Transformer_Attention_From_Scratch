# Transformer Language Model from Scratch

A Transformer encoder written from scratch (multi-head attention, sinusoidal positions,
optional causal mask), trained to sort digit sequences, with attention-map plots that show
how each output position finds its digit.

```
transformer.py        model, data generator, training loop, attention plots
test_transformer.py   attention rows sum to one; causal mask; shapes
```

```bash
pip install -r requirements.txt
python transformer.py --steps 3000     # prints accuracy, writes figures/attention_sorting.png
python -m pytest -q
```

> This code is an independent implementation written for this portfolio. It is separate from my graded course submission: it uses its own synthetic or public data and its own design, and contains no course starter code, datasets or handouts.

## Background: the coursework version

I first built this as graded coursework in the UT Austin M.S. in Artificial Intelligence. Results in this section come from that version; its code stays private as the course requires.

A Transformer encoder and a character-level Transformer language model written from scratch,
including self-attention, positional encodings and causal masking.

### Results

| Task | Result |
| --- | --- |
| Character-level language model on text8 | Dev perplexity **5.49** (average log-probability -1.70), passing normalization and range checks |
| Letter counting with attention | Attention maps show each position attending to earlier occurrences of the same letter |

![Attention map](docs/coursework/attention_example_0.png)

### Tech

PyTorch, Transformers, self-attention, language modeling.

## License

MIT, see `LICENSE`.
