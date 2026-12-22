# kz-norms-llm: a local LLM for Kazakhstan building codes

English · [Русский](README.ru.md)

Ask a question in plain words and get an answer tied to a specific clause, with a verbatim quote that code checks against the source. If the codes don't contain the answer, the model returns `not_found`.

Everything runs on one RTX 3060 Ti (8 GB) with open models and no paid APIs: retrieval, a fine-tuned Qwen3-4B, and a Qwen3-8B that serves as teacher and judge.

![Answer with a verified quote](docs/img/ui_answer.jpg)

## Results

The test set has 183 questions (147 answerable, 36 not) on **documents that were not used in training**. "Oracle" means the right clause is guaranteed to be in the context; "e2e" is the full pipeline with real retrieval.

| oracle / e2e | Qwen3-4B base | + QLoRA, data v1 | + QLoRA, data v2 |
|---|---|---|---|
| quotes pass verification | 0.84 / 0.81 | **0.97 / 0.95** | 0.92 / 0.97 |
| correct `not_found` on unanswerable questions | 0.78 / 0.78 | **0.89 / 0.89** | 0.83 / 0.83 |
| `answered` status when the clause is in context | 0.85 / 0.80 | 0.92 / 0.92 | **0.93 / 0.95** |
| reference numbers present in the answer | **0.81 / 0.78** | 0.64 / 0.67 | 0.58 / 0.55 |
| LLM judge: correct | **0.47 / 0.46** | 0.44 / 0.45 | 0.40 / 0.36 |
| LLM judge: wrong | **0.07 / 0.09** | 0.07 / 0.11 | 0.12 / 0.13 |

Retrieval on the 147 answerable questions, Hit@5: BM25 0.80, BGE-M3 0.95, hybrid 0.94, **hybrid + reranker 0.99** (MRR@10 0.94).

<table>
<tr>
<td width="50%"><img src="docs/img/ui_not_found.jpg" alt="Honest refusal"></td>
<td width="50%"><img src="docs/img/ui_partial.jpg" alt="Partial answer"></td>
</tr>
<tr>
<td><b>Refusal.</b> The indexed codes say nothing about snow load, so the model returns "not found".</td>
<td><b>Overcaution in the base model.</b> The answer and quote are right, but the model marks the answer as partial.</td>
</tr>
</table>

**What fine-tuning did and did not do**

- It made the model more disciplined: more verbatim quotes, more correct refusals.
- It did **not** make answers more correct. In a paired e2e comparison, base won 22 questions and the v1 adapter 21 (sign test, p = 1.0). The tuned model names the first requirement of a clause and drops the rest, so fewer reference numbers survive.
- The second data iteration was worse than the first: 19 questions against 6, p = 0.015.
- In practice, the base model with the final prompt and `verify` gives the most complete answers. The v1 adapter is the choice when strict format and refusals matter more.

## How it works

```mermaid
flowchart LR
    PDF["32 bilingual PDFs<br/>~4,000 pages"] --> C["9,682 clauses"]
    C --> BM["BM25"]
    C --> D["BGE-M3 in Qdrant"]
    Q(["question"]) --> BM & D
    BM & D --> RRF["RRF, top 30"]
    RRF --> R["bge-reranker-v2-m3, top 5"]
    R --> LLM["Qwen3-4B (+ LoRA)<br/>llama.cpp, JSON schema"]
    LLM --> V{"verify: clause in context?<br/>quote verbatim?<br/>numbers from the quotes?"}
    V --> A(["answer + quotes"])
```

Main decisions:

- **Split by document group, not by question.** Otherwise the model would see the same clause in training and in the test.
- **Verification in code.** A quote must be a substring of the clause after normalisation. If a check fails, the API returns `verified: false` with a list of problems.
- **One prompt template** for synthetic data, training and inference.
- **Training data:** the local teacher wrote 9,000 questions; filtering left 5,352 examples, and about 25% of the generated contexts had the right clause removed to teach refusals.
- **QLoRA:** Unsloth, 4-bit, r=16, 4 hours, 6.7 GB VRAM at peak.

## Quick start

You need Python 3.11, [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU with 8 GB. Inference works on Windows; training needs Linux or WSL2.

```bash
uv sync
uv run kznorms ingest    # download and parse the codes
uv run kznorms index     # BM25 + BGE-M3 → Qdrant
```

Start the model in [llama.cpp](https://github.com/ggml-org/llama.cpp):

```bash
llama-server -m Qwen3-4B-Instruct-2507-Q4_K_M.gguf -c 8192 -ngl 99 --host 127.0.0.1 --port 8085 --jinja
```

Then run the UI (http://127.0.0.1:7860) or the API (http://127.0.0.1:8000/docs):

```bash
uv run kznorms ui
uv run kznorms serve
```

The tests need no GPU and no model:

```bash
uv run pytest
```

## Limitations

- The index covers the Russian pages only. The official PDFs print the same text in Kazakh and Russian.
- The judge is an 8B model, so its verdicts are useful for comparing models, not as absolute accuracy.
- The agent that checks a fragment of a project against the codes (`src/kznorms/agent/`) is planned, not implemented.

The [Russian README](README.ru.md) has the full pipeline commands and API reference. `docs/HANDOFF.md` is the engineering log, also in Russian.
