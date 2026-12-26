# Paddy testing assistant

Explains to farmers how their paddy is tested, and checks a sample against the
Government of India limits for KMS 2026-27. It covers testing only: no prices,
deductions or buying decisions.

## How it works

```
message -> plan -> confirm the numbers -> check against the limits -> answer
                -> hybrid search -> fine-tuned model writes the answer -> answer
```

| Part | File | What it does |
|---|---|---|
| Limits | `checker.py`, `categories.py` | Exact decimal checks. No AI decides a result |
| Facts | `data/facts.yaml` | 29 facts, each marked official or experience |
| Search | `search.py` | Qdrant: meaning + exact words, joined with RRF |
| Agent | `agent.py` | LangGraph: picks steps, remembers the sample, waits for a yes |
| Writer | `writer.py` | Fine-tuned model. An answer with a number not in the sources is not shown |
| Training | `train.py`, `notebooks/finetune.ipynb` | QLoRA on a free Colab T4 |
| App | `app.py`, `static/index.html` | FastAPI chat and sample form. Saves nothing to disk |

## Run it

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app:app --port 8020
```

Optional settings: `PADDY_MODEL` (folder of the trained adapter; also needs
`torch transformers peft`) and `GROQ_API_KEY` (an LLM chooses the tools instead
of rules; this sends messages to Groq).

## Fine-tune

```bash
python build_dataset.py     # facts -> training data
python export_test.py       # test questions + what search finds for them
python make_notebook.py     # packs everything into the notebook
```

Then run `notebooks/finetune.ipynb` on a T4 GPU. It scores the base model,
trains, and scores again on the same questions.

## Results

Test: 60 questions in a farmer's way of speaking (50 about testing, 10 not).
They were written for this project, not collected from farmers yet.

| | Right | Wrong | Sent to officer | Other topics refused |
|---|---|---|---|---|
| Search + rules, no fine-tuned model | 41 of 50 | 8 | 1 | 7 of 10 |
| Trial model before training (Qwen2.5-0.5B-Instruct) | 5 of 50 | 39 | 6 | 3 of 10 |
| Trial model after one pass of LoRA on a Mac | 36 of 50 | 7 | 7 | 9 of 10 |

The two model rows use an automatic score that is strict about wording, so it
undercounts the untrained model. The trial model is small; the main run
(Qwen2.5-1.5B with QLoRA on a T4) has not been done yet.

| Search | Right fact first | In top 3 |
|---|---|---|
| Facts only | 46% | 66% |
| Facts + known questions | 84% | 96% |

## Limits of this version

- Facts marked experience are still to be confirmed (meter manual, co-workers).
- Training questions are written from the facts, so they are cleaner than real speech.
- The test set was looked at while the search was improved. Real farmers' questions are the fair test.
- English only. Odia is next.
