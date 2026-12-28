# Paddy testing assistant

Explains to farmers how their paddy is tested, and checks a sample against the
Government of India limits for KMS 2026-27. It covers testing only: no prices,
deductions or buying decisions.

**Live demo:** https://pranatipradhan123-paddy-testing-assistant.hf.space
(free hosting: it may take a few minutes to wake up after two quiet days)

## How it works

```
message -> plan -> confirm the numbers -> check against the limits -> answer
                -> hybrid search -> fine-tuned model writes the answer -> answer
```

| Part | File | What it does |
|---|---|---|
| Limits | `checker.py`, `categories.py` | Exact decimal checks. No AI decides a result |
| Facts | `data/facts.yaml` | 33 facts, each marked official, experience or app |
| Search | `search.py` | Qdrant: meaning + exact words, joined with RRF |
| Agent | `agent.py` | LangGraph: picks steps, remembers the sample, waits for a yes |
| Writer | `writer.py` | Fine-tuned model. An answer with a number not in the sources is not shown |
| Tracing | `tracing.py` | Records each step and its time. Shown under every answer |
| Training | `train.py`, `notebooks/finetune.ipynb` | QLoRA on a free Colab T4 |
| App | `app.py`, `static/index.html` | FastAPI chat and sample form |
| Monitoring | `monitor.py`, `static/admin.html` | Admin page: outcomes, topics, gaps and speed. Never saves what people type |
| History | `history.py` | Keeps the counts in a private Hugging Face dataset, so a restart does not lose them |
| Hosting | `space/` | Runs the same app on a free Hugging Face Space |

## Run it

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app:app --port 8020
```

With the fine-tuned model (the first answer takes about 30 seconds on an M2
Mac while the model loads, later ones 1 to 2 seconds):

```bash
PADDY_MODEL=models/paddy-qlora .venv/bin/uvicorn app:app --port 8020
```

The adapter is not in git. Make it with the notebook below.

The admin page is at `/admin`. It is off unless `ADMIN_PASSWORD` is set. Free
hosting loses its disk at every restart, so the live app saves the counts to a
private dataset every 2 minutes. This needs `HISTORY_TOKEN` (write access to that
one dataset) and `HISTORY_REPO` (set automatically on a Space).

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
| Search + rules, no fine-tuned model | 39 of 50 | 10 | 1 | 10 of 10 |
| **Whole app with the fine-tuned model** | **38 of 50** | **1** | **11** | **10 of 10** |
| Trial model before training (Qwen2.5-0.5B-Instruct) | 5 of 50 | 39 | 6 | 3 of 10 |
| Trial model after one pass of LoRA on a Mac | 36 of 50 | 7 | 7 | 9 of 10 |
| Main model before training (Qwen2.5-1.5B-Instruct) | 0 of 50 | 13 | 37 | 10 of 10 |
| Main model after QLoRA, 3 epochs on a T4 | 38 of 50 | 1 | 11 | 10 of 10 |

The live app also refused 30 of 30 everyday questions, such as "how to make pizza".
The topic check alone stops 27 of those 30; the fine-tuned model catches the rest.

Facts added after training are not given to the model. They are shown word for
word, and only when both searches agree on them. Some search wording was adjusted
after reading mistakes on these questions, so new farmers' questions are the real test.

The first two rows test the whole app. The others test the model alone, with
the sources already found. The automatic score is strict about wording, so it
undercounts the untrained models.

Without the model the app gets one more right (39), but it gives 10 wrong
answers instead of 1. When the fine-tuned model is not sure, it sends the farmer
to the officer. For a farmer, that is safer than a wrong limit.

The live demo was tested with the same 60 questions and gave the same scores.
Half of its answers came within 3.1 seconds; the slowest took 4.8, on a CPU.

On facts that were kept out of training, the main model went from 1 to 12 right
out of 12. Training took 7 minutes. Validation loss was lowest after epoch 2
(0.0095) and 0.0105 after epoch 3.

| Search | Right fact first | In top 3 |
|---|---|---|
| Facts only | 46% | 66% |
| Facts + known questions | 84% | 96% |

## Limits of this version

- Admixture is on the report form but is not normally tested. Left blank, it is named in the result and does not hold it up.
- The government rule has a footnote: the damaged pile without discoloured grains should stay within 4%. The checker does not test it, because the pile is weighed once.
- Facts marked experience come from a working paddy quality analyst, not from a government document.
- Training questions are written from the facts, so they are cleaner than real speech.
- The test set was looked at while the search was improved. Real farmers' questions are the fair test.
- English only. Odia is next.
