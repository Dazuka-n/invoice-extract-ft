# Serving

The fine-tuned model is served by vLLM's OpenAI-compatible server; the compose file lives in
`infra/docker/compose.yml` (`make serve`). The server loads the merged 16-bit checkpoint written
by `training/train.py` (`outputs/merged`) under the model name in `VLLM_MODEL`.

Equivalent manual start:

```bash
vllm serve outputs/merged \
  --served-model-name invoice-extract-qwen2.5-3b \
  --port 8001 --max-model-len 4096 \
  --guided-decoding-backend xgrammar
```

## Guided JSON (ADR-004)

`OpenAICompatibleClient` sends `extra_body={"guided_json": <Invoice JSON Schema>}` on every
request, so the sampler can only emit tokens that keep the output schema-valid. This removes
the "almost JSON" failure class from the 3B model and is why the fine-tuned column of the
money table reports parse failures separately from field errors.

`--guided-decoding-backend` picks the grammar engine. `xgrammar` is the fast default on recent
vLLM; `outlines` is the fallback if the schema uses a feature xgrammar rejects. The Claude
baselines deliberately do **not** get guided decoding: they receive the schema in the prompt
only, which is how a prompted frontier model is normally deployed.

`InvoiceExtractor` is the single call path for all three systems (one repair retry on invalid
JSON), so the comparison isolates the model.
