# Step embeddings: how tokens are assigned to steps and pooled

Written 2026-11-28 as a reference for the `cp_step_embeddings` experiment (campaign C002, decision node D002). It records how a trace becomes one embedding per step, with one worked example produced by the real code and tokenizer. Sources are listed at the end.

## 1. In one paragraph

Each trace gets one forward pass through the frozen Qwen3.5-9B text decoder. A step's embedding is the mean of the hidden states of that step's own tokens. A token belongs to a step when its first character falls inside the character span of that step's text; tokens of the problem statement, the `Step k:` headers and the blank lines between steps belong to no step and are not pooled.

## 2. The pipeline

1. **Format the trace as one string** (`format_trace`, `pooling.py:20`). The problem is written once as `Problem:\n{prompt}\n\n`, followed by one `Step {k}:\n{step}\n\n` block per step with k counted from 1. While building the string, the function records one `(start, end)` character span per step, covering the step text only and not its header or trailing blank line.
2. **Tokenize with character offsets** (`extract.py:56`). No chat template and no special tokens are added. The fast tokenizer returns a `(start, end)` character offset for every token. A trace longer than 16,384 tokens raises an error, because the overlapping-window path of the work package is not implemented.
3. **Assign tokens to steps** (`token_step_ids`, `pooling.py:34`). For each token, find the last span that starts at or before the token's first character. The token gets that step's id if its first character lies before the span's end and the token is not zero-width; otherwise it gets −1.
4. **Run one forward pass per trace** (`extract.py:62`), in bf16, batch size 1. Hidden states are kept at 25, 50, 75 and 100% depth (hidden states 8, 16, 24 and 32). The three intermediate depths are captured by forward hooks on the block outputs; the final one is read from `last_hidden_state`, after the last norm.
5. **Mean-pool per step** (`pool_steps`, `pooling.py:48`). For each kept depth, the hidden states of a step's tokens are averaged in float32, giving a `[T, d]` array per trace. A step with no tokens raises an error.
6. **Store** (`extract.py:124`) as float16 in chunks of 256 traces. Each chunk holds one `emb_L{idx}` array per depth with the steps of all its traces concatenated, `lengths` to split them back into traces, and `y` for the first error step.

## 3. Worked example

The trace below is a toy one, written for this note. The output is what `format_trace` and `token_step_ids` return for it with the Qwen3.5-9B tokenizer.

- Prompt: `What is 12 * 3 + 4?`
- Steps: `12 * 3 = 36`, `36 + 4 = 42`, `The answer is 42.`

The formatted trace is 99 characters:

```
'Problem:\nWhat is 12 * 3 + 4?\n\nStep 1:\n12 * 3 = 36\n\nStep 2:\n36 + 4 = 42\n\nStep 3:\nThe answer is 42.\n\n'
```

The character spans of the three step texts are `(38, 49)`, `(59, 70)` and `(80, 97)`. The tokenizer gives 59 tokens, assigned as follows (step ids count from 0):

| Tokens | Text | Characters | Step id |
| --- | --- | --- | --- |
| 0–15 | `Problem:\nWhat is 12 * 3 + 4?\n\n` | 0–30 | −1 |
| 16–20 | `Step 1:\n` | 30–38 | −1 |
| 21–29 | `1` `2` ` *` ` ` `3` ` =` ` ` `3` `6` | 38–49 | 0 |
| 30–35 | `\n\n` `Step 2:\n` | 49–59 | −1 |
| 36–44 | `3` `6` ` +` ` ` `4` ` =` ` ` `4` `2` | 59–70 | 1 |
| 45–50 | `\n\n` `Step 3:\n` | 70–80 | −1 |
| 51–57 | `The` ` answer` ` is` ` ` `4` `2` `.` | 80–97 | 2 |
| 58 | `\n\n` | 97–99 | −1 |

The embedding of the first step is the mean of the hidden states at tokens 21–29, the second at tokens 36–44 and the third at tokens 51–57. The other 34 tokens are in the forward pass, so the step tokens attend to them, but they are not pooled.

The boundaries are clean in this example: the `\n` that ends each header and the `\n\n` after each step are their own tokens, so no token straddles a span edge. When one does, the first-character rule decides: a token that starts inside a step and runs past its end is pooled with that step, and a token that starts in the header and runs into the step is not pooled.

## 4. What this design implies

- **Context is one-directional.** The decoder is causal, so the embedding of step k sees the problem and steps 1 to k, and never the later steps. Any look-ahead comes only from the small bidirectional Transformer scorer trained on top.
- **The depths are not on the same scale.** The final depth is read after the last norm, while the other three are raw block outputs.
- **The step number is not pooled.** The `Step k:` header is excluded from the mean, though the step's tokens can attend to it.
- **Digits are single tokens and spaces before digits are separate tokens.** A step that is mostly arithmetic is therefore pooled over many digit and space tokens, as in the example.

## 5. Reproducing the example

```bash
uv run python - <<'EOF'
import os, yaml
from transformers import AutoTokenizer
from src.experiments.cp_step_embeddings.pooling import format_trace, token_step_ids

m = yaml.safe_load(open("setup/model/qwen3_5_9b_frozen_v1.yaml"))
tok = AutoTokenizer.from_pretrained(os.path.expanduser("~/hub/Qwen/Qwen3.5-9B"))
prompt = "What is 12 * 3 + 4?"
steps = ["12 * 3 = 36", "36 + 4 = 42", "The answer is 42."]
text, spans = format_trace(prompt, steps, m["prompt_format"], m["step_format"])
enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
ids = token_step_ids(enc["offset_mapping"], spans)
for i, ((a, b), s) in enumerate(zip(enc["offset_mapping"], ids)):
    print(i, repr(text[a:b]), (a, b), s)
EOF
```

The tokenizer is loaded from `~/hub/Qwen/Qwen3.5-9B` because the `path` in the model setup file (`/home/thanhdo/hub/Qwen/Qwen3.5-9B`) does not exist on the machine where this example was run.

## Sources

- Code: `src/experiments/cp_step_embeddings/pooling.py` (formatting, token assignment, pooling), `src/experiments/cp_step_embeddings/extract.py` (forward pass and storage).
- Model setup: `setup/model/qwen3_5_9b_frozen_v1.yaml`.
- Experiment README and worklog: `src/experiments/cp_step_embeddings/README.md`, `worklogs/cp_step_embeddings.md` in `docs/campaigns/2026-11-28-C002_conformal_training_first_error_proxy/`.
- Companion note: `conformal_training_first_error.md` in this folder.
