# Quality evidence

These are historical Windows measurements, not new runs. HumanEval was measured on **NAPKIN v2.10.0**. The QSA experiments used a v2.10.0 reference and separate development builds for the indexer work described in the [v3.0.0 changelog](../CHANGELOG.md#300-2027-01-01). The prototype and hybrid-candidate results are not a fresh evaluation of the shipped v3.0.0 binaries. The sanitized files provide task verdicts, retrieval flags, and reported numerical summaries without prompts, answers, or raw logs.

## HumanEval: Qwen4-35B-A3B v2

[Per-task verdicts and run totals](../benchmarks/quality/humaneval/qwen4-v2.10.0-windows-93w.json)

The Windows 93 W campaign used all 164 official HumanEval Python tasks, a clean resident per mode, four concurrent HTTP requests, temperature 0, thinking disabled, and a 2,048-token output limit. The chat prompt requested a complete implementation in a Python code fence. The evaluator extracted the candidate and ran the task's reference checks against it in a separate Python process with a 10-second timeout. The score is the fraction of tasks passed with one generated answer per task under this chat wrapper. It is not a multi-sample pass@k estimate or a raw code-completion result.

| v2.10.0 mode | Passed | Pass@1 | Length stops | Responses without a code fence |
| --- | ---: | ---: | ---: | ---: |
| Normal | 156/164 | 95.12% | 0 | 0 |
| `--fast` | 153/164 | 93.29% | 0 | 0 |

The runs passed 150 tasks in common. Six passed only in Normal, three only in `--fast`, and five in neither. The modes used the same Qwen4 model revision, with the shared expert running in INT8 in both modes and selected dense layers using MXFP4 in `--fast` instead of Normal's INT8. The results describe those mode configurations, not a general estimate of the effect of quantization or accuracy on v3.0.0, other models, or other coding tasks.

## Qwen4 QSA retrieval and numerical agreement

### Forced FP32 vs. forced BF16 WMMA

[Per-case verdicts, numerical summaries, and parity controls](../benchmarks/quality/needle/qwen4-qsa-ab-windows-93w.json)

On Windows at 93 W, the F2 prototype used FP32 index scoring and the F3 prototype forced BF16 WMMA scoring. Both used BF16 KV cache. Each arm ran the same 12 synthetic single-needle prompts at temperature 0 through `/v1/completions`, with prompt caching disabled and up to 24 output tokens. A synthetic document consisted of filler blocks, an inserted record, and a final question requesting its code. Depth is the **nominal fraction of filler blocks** before insertion, not a measured token percentile. A literal hit requires the code to occur in the response. A normalized hit strips whitespace and hyphens from both strings before the same substring check; it does not require an exact whole-answer match.

| Nominal context | Measured prompt tokens | Insertion depths | F2 FP32 (literal / normalized) | F3 BF16 WMMA (literal / normalized) |
| --- | ---: | --- | --- | --- |
| 36k | 36,315–36,321 | 8%, 22%, 38%, 55%, 73%, 91% | 6/6 / 6/6 | 6/6 / 6/6 |
| 64k | 65,759–65,768 | 8%, 22%, 38%, 55%, 73%, 91% | 6/6 / 6/6 | 6/6 / 6/6 |

The scores do not describe automatic dispatch. In v3.0.0, automatic WMMA selection starts above 65,536 tokens (`grupos_contrato > 16,384`); the four-slice path also requires sufficient score workspace. `NAPKIN_QSA_INDEXER_WMMA=0` forces FP32, and `=1` forces WMMA selection. The F3 results below that threshold come from a forced run.

### Log-probability method

The comparison uses the 12 retrieval prompts plus four separate parity prompts labeled 16k, 32k, 64k, and 128k (16,455, 32,856, 65,691, and 129,131 tokens in their companion chat runs). It requests five candidate log probabilities per output position. The evaluator also includes the emitted token if it is absent from the list. It reports:

- **Top-1 agreement:** equality of the emitted token at temperature 0.
- **Absolute ΔNLL:** the absolute change in negative log probability of the reference's emitted token, using the API's raw log probabilities. If the candidate run did not report that token, the evaluator substitutes its lowest listed log probability minus 0.5 nats. This is not a signed change or a corpus perplexity measurement.
- **Renormalized top-5 KL:** `KL(reference || candidate)` on the union of the two reported supports, with each side assigning missing entries its own minimum log probability minus 1 nat. Exponentiated scores are normalized separately over that union. This is an approximation on truncated support, not full-vocabulary KL.
- **Aligned positions:** both runs are compared while they share the same generated prefix. The first disagreeing token is included because its preceding prefix still matches; subsequent positions are excluded. Positions are pooled across prompts. This is not teacher forcing.

| F2 FP32 → F3 BF16 WMMA | Compared | Top-1 agreement | Mean absolute ΔNLL (nats) | Max absolute ΔNLL (nats) | Mean KL (nats) | Max KL (nats) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First token | 16 prompts | 16/16 (100%) | 0.012262 | 0.114710 | 0.004095 | 0.029134 |
| Aligned positions (including first tokens) | 190 positions | 99.47% | 0.005349 | Not reported | 0.001397 | Not reported |

As separate controls, v2.10.0 vs. F2 with BF16 KV and v2.10.0 vs. F4a with FP8 KV each produced matching text and tokens for all four parity prompts (16 generated tokens per prompt). The maximum reported absolute log-probability difference was zero to the saved precision, counting emitted tokens and candidates present in both top-five lists. This is sampled parity with the **same** KV format in each pair; it is not BF16-vs.-FP8 equivalence. The F4a FP8 multiplication smoke check also passed 32/32 substring checks.

### One needle at 704,512 document-prefix tokens

[Retrieval outcomes and available first-token comparisons](../benchmarks/quality/needle/qwen4-700k-windows-93w.json)

A separate Windows 93 W campaign built a synthetic token-ID document, inserted one record after the filler first reached at least 350,000 prefix tokens (roughly halfway), and appended the retrieval question after the 704,512-token document prefix. With BF16 KV, YaRN, one slot, and temperature 0, the harness extended a cached prefix through successive requests and checked cached-token counts. Intermediate requests were steps in the context buildup, not additional retrieval trials. The final response was scored by literal substring containment. The four-slice automatic candidate ran the same fixture in a separate pass, with the WMMA override unset.

| Build or variant | Literal retrieval | Numerical reference | First-token absolute ΔNLL (nats) | First-token KL (nats) |
| --- | ---: | --- | ---: | ---: |
| v2.10.0 reference | 1/1 | — | — | — |
| F2 FP32 prototype | 1/1 | v2.10.0 reference | 0.003510 | 0.000161 |
| F3 BF16 WMMA prototype | 1/1 | F2 FP32 prototype | 0.017361 | 0.004556 |
| Automatic four-slice hybrid candidate | 1/1 | — | Not retained | Not retained |

For each prototype comparison, the 11 compared output tokens and response text agreed. Only first-token ΔNLL and KL were retained; there is no aligned-position ΔNLL or KL summary at this length. The 0.004095 mean in the earlier experiment and the 0.004556 result here are both F2-to-F3 measurements, **not** four-slice hybrid scores.

## Additional Windows smoke checks

[Sanitized smoke checks and missing points](../benchmarks/quality/needle/windows-smoke-checks.json)

- **Muse Glimmer 1.5:** At temperature 0 with `low` reasoning effort, the Windows validation found the expected answer to a short arithmetic request and the passphrase in a 5,651-token prompt. The passphrase was inserted after 25 of 210 filler blocks, outside the 2,048-token sliding window from the end of the prompt. A follow-up returned the requested digits with 5,635 cached tokens. The follow-up prompt included the preceding answer, so it checked prefix reuse, not independent recovery of a hidden fact. A single two-color ViT-G/14 image check also passed; the harness checked for both color names, not their order. The later GPU+NPU run recorded the same four checks with successful answers and the same cached-token count.
- **Roughly 8K one-pass probe at 93 W:** The harness changed **after** Glimmer ran. Both Glimmer excerpts contain the requested passphrase at 8,522 tokens (40 filler blocks before the record, 280 after). The later Qwen4 and Mistral 5 Nano runs used a numeric pressure reading instead. Both of their saved answer excerpts per model contain that value. The harness accepted a match in the answer or reasoning; it did not require the whole response to equal the needle. These are different fixtures, not a cross-model accuracy ranking. Flash Next was skipped by the RAM guard; no GPU-only row was recorded for it. The GPU-only rows are controls in this experiment.

## Limits

The needle fixtures test single-fact recovery from synthetic filler at selected lengths and depths. They do not measure long-document reasoning, multi-needle retrieval, or performance across arbitrary depths and domains. The longest measured document prefix here is 704,512 tokens; a larger configured context capacity is not evidence of retrieval at 1M tokens. These runs do not report a RULER score. Neither the numerical checks nor the smoke checks should be read as full-vocabulary parity or as a substitute for a quality evaluation on the shipping build.
