# NAPKIN Public-Domain Long-Context Benchmark Corpus

`public_domain_scientific_prose.txt` contains unwrapped, continuous English scientific and expository prose
from four worldwide **Public Domain** works (1859–1920), trimmed strictly to authorial chapters (no external
headers/footers, tables of contents, footnotes, page indexes, or 70-column hard line wraps) for clean
redistribution under Apache License 2.0:

| Work | Year | Paragraphs | Words |
| :--- | :---: | :---: | :---: |
| Albert Einstein — Relativity: The Special and General Theory | 1920 | `294` | `29,035` |
| Nikola Tesla — Experiments with Alternate Currents of High Potential and High Frequency | 1892 | `249` | `36,746` |
| Michael Faraday — The Chemical History of a Candle | 1861 | `127` | `29,926` |
| Charles Darwin — On the Origin of Species | 1859 | `689` | `149,027` |

- **Total Corpus Size:** `1,359` paragraphs · `244,734` words · `1,431,978` bytes
- **SHA-256:** `6fe20035d766cd4184ec8359bf83f5fd2ce8fb4c27ea434f23fb1b5466d2a719`

## How the current runner selects text

The [runner](../run_benchmarks.py) tokenizes the corpus with each model's tokenizer. It walks forward by token offsets, taking `max(64, target - 70)` tokens per size. If the next slice would exceed the corpus, it uses the last slice of that length. It decodes the slice, adds a `Document benchmark-<size>.` header and asks for a continuation. The chat template and tokenizer determine the actual `prompt_tokens`; sizes such as 8K are nominal.

For the two Qwen models a one-token preview reads the same passage before measurement to warm Engram file pages. Both requests set `cache_prompt=false`. Warming the file cache does not reuse a KV prefix. Check `cached_tokens` separately. Short Java, JSON, math and prose prompts are separate workloads.

Earlier cold and warm Radix sweeps used paragraph offsets or shared passages across slots. Those historical rules do not describe the current runner. See [benchmark history](../history/HISTORY.md).
