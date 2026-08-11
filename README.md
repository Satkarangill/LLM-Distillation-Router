# llm-distillation-router

**Distill a large "teacher" LLM into a tiny "student" model that routes internal tickets to
the right team — and prove it with a real evaluation harness. Runs end-to-end for $0: no
API key, no GPU, no paid hosting required.**

> Status: core pipeline (schema, taxonomy, config) is in place. Data prep, eval harness,
> serving API, and the React dashboard are actively being built — see [Roadmap](#roadmap).

---

## Why this project exists

Recruiters look for evidence of the full modern ML lifecycle: data generation, parameter-
efficient fine-tuning, rigorous evaluation, optimization, and full-stack deployment. Most
portfolio versions of this project assume you'll pay for teacher API calls and a training
GPU. This one doesn't:

| Concern | Typically costs money | Here |
|---|---|---|
| Labels | Pay GPT-4o/Claude to label thousands of tickets | Source dataset ships gold labels — no teacher required |
| Teacher (optional CoT) | Paid OpenAI/Anthropic | Groq or Gemini free tier, local Ollama, or fully offline |
| Training GPU | A100 / paid instance | Free Colab or Kaggle T4 + Unsloth 4-bit LoRA |
| Serving | vLLM on a paid GPU host | `llama.cpp` GGUF (Q4_K_M), CPU-only |
| Hosting | Paid VM | Hugging Face Spaces free tier / GitHub Pages |
| CI | — | GitHub Actions free minutes |

The default path is **fully offline and keyless** — the demo, tests, and eval harness all
run for `$0`. Free-tier teacher APIs and GPU fine-tuning are optional upgrades layered on
top, never a requirement.

---

## Architecture

```
                 ┌──────────────┐        gold labels already in dataset
 raw tickets ──▶ │  data/format │ ───────────────────────────────────────┐    (which team?)
                 └──────────────┘                                       │
                        │                                                ▼
                        │                                     ┌────────────────────┐
                        │                        (optional)   │  teacher (CoT)     │
                        │                     offline|groq|   │  labels + reasoning│
                        │                     gemini|ollama   └────────────────────┘
                        ▼
              ┌───────────────────┐        LoRA fine-tune         ┌────────────────┐
              │ train/test JSONL  │ ─────────────────────────────▶│ student model  │
              └───────────────────┘   (free Colab/Kaggle T4)      │ (LoRA adapter) │
                        │                                          └────────────────┘
                        ▼                                                 │
              ┌───────────────────┐   4 pipelines: teacher /              │ quantize (GGUF Q4_K_M)
              │   eval harness    │   zero-shot / few-shot / fine-tuned   ▼
              └───────────────────┘                              ┌────────────────┐
                        │                                         │  FastAPI serve │
                        ▼                                         │  (CPU, free)   │
           evaluation_results.json ───────────────────────────────►  /predict      │
                        │                                         │  /metrics      │
                        ▼                                         └────────────────┘
              ┌───────────────────┐                                        │
              │ React dashboard   │◀───────────────────────────────────────┘
              │ (routing + eval)  │
              └───────────────────┘
```

## Routing taxonomy

Think of an internal helpdesk: every incoming ticket needs to land with the right team, not
just get a canned reply. 7 classes plus an explicit abstain path — a real router has to be
able to say "I don't know" and hand off to a human triager instead of guessing. Defined in
[`config/labels.yaml`](config/labels.yaml):

`IT & Access` · `Engineering` · `Finance & Procurement` · `HR & People Ops` ·
`Facilities & Admin` · `Security & Compliance` · `General` · **`Needs Human Review`**
(confidence below threshold)

This taxonomy is deliberately generic — it's a task-delegation problem, not a customer-
service one. Swap `config/labels.yaml` and the source dataset and it routes any ticketing
system: IT service desks, engineering triage queues, ops/facilities requests, etc.

## Why fine-tuning, not RAG

Ticket routing looks like it could be a RAG problem (retrieve similar past tickets, ask an
LLM to classify by analogy), but for this specific task fine-tuning wins on the things that
actually matter here:

- **Latency & cost.** A fine-tuned model is one forward pass — no retrieval hop, no
  few-shot examples padding the prompt. This project's whole pitch is cheap, fast inference
  at scale; RAG adds a retrieval step and a much longer prompt, which is slower and costs
  more per call.
- **Fixed, small label space.** RAG earns its keep when the answer space is open-ended and
  the knowledge changes over time (docs, FAQs, policies). Here there are 7 fixed classes —
  there's nothing to "retrieve," the model just needs to learn a decision boundary, which is
  exactly what a few hundred labeled examples plus LoRA is good at.
- **No knowledge base to maintain.** RAG requires curating and keeping a retrieval corpus
  up to date. A classifier's "knowledge" is baked into its weights from training data you
  already have — nothing to sync or re-index.
- **Model size.** Fine-tuning lets the student shrink down to 1-3B parameters for this
  narrow task. RAG still needs a reasonably capable (and typically bigger) LLM to read
  retrieved context and reason over it well.

Where RAG would actually win: if the department taxonomy changed frequently, or the router
needed to cite source policy text to justify a routing decision. Baking that into weights
via fine-tuning would go stale and require retraining. That's not the case for a stable
department taxonomy, which is why this project fine-tunes instead.

---

## Quickstart (offline, $0, no key, no GPU)

```bash
pip install -r requirements.txt
python -m llm_distillation_router.cli prepare-data
python -m llm_distillation_router.cli evaluate
uvicorn llm_distillation_router.serve.app:app --reload --port 8000
```

No build step, no packaging — the package lives at the repo root, and `python -m` just
needs the current directory on `sys.path`, which it is by default.

Or on Windows, once `scripts/run_all.ps1` lands:

```powershell
pwsh scripts/run_all.ps1
```

Then hit the API:

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"text": "My laptop won'"'"'t connect to the VPN, I need remote access set up again"}'
# {"predicted_category": "it_support", "confidence": 0.93, "latency_ms": 4.1, "needs_human": false}
```

`GET /metrics` serves `evaluation_results.json` for the dashboard.

## Results

_Populated by `python -m llm_distillation_router.cli evaluate` — this table will be filled
in with accuracy, macro/micro F1, latency (p50/p95), and cost-per-1k-tickets once the eval
harness lands. See [Roadmap](#roadmap)._

| Pipeline | Accuracy | Macro F1 | Latency p50 | Cost / 1k tickets |
|---|---|---|---|---|
| Teacher (baseline) | — | — | — | — |
| Student, zero-shot | — | — | — | — |
| Student, few-shot | — | — | — | — |
| Student, fine-tuned (LoRA) | — | — | — | — |

---

## Full pipeline

1. **Data** — `data/format.py` maps a source ticketing dataset's raw categories (department,
   queue, or intent field — most ITSM/helpdesk datasets have one) into the routing taxonomy
   and writes held-out train/test JSONL. Works from a bundled sample if you don't want to
   download anything.
2. **Teacher labels (optional)** — `teacher/generate.py` adds chain-of-thought rationales
   via `offline` (no network), `groq`/`gemini` (free tier), or local `ollama`. Configured in
   [`config/teacher.yaml`](config/teacher.yaml).
3. **Fine-tune** — `train/finetune.py` runs Unsloth 4-bit LoRA (`r=16`, attention
   projections) on a free Colab/Kaggle T4. See `notebooks/train_colab.ipynb` for a one-click
   version. Config in [`config/train.yaml`](config/train.yaml).
4. **Evaluate** — `eval/harness.py` scores teacher, student zero-shot, student few-shot, and
   the fine-tuned student on the held-out set: accuracy, macro/micro F1, per-class F1,
   confusion matrix, latency, and a cost/size ROI table. Writes `evaluation_results.json`.
5. **Quantize** — merge the LoRA adapter and convert to GGUF `Q4_K_M` via `llama.cpp` for
   CPU-only serving.
6. **Serve** — FastAPI (`serve/app.py`) exposes `/predict`, `/metrics`, `/health`.
7. **Dashboard** — React + Vite + Tailwind + Recharts: a live routing view and eval charts
   (cost comparison, latency, confusion-matrix heatmap).

## Zero-cost hosting

- **API**: Hugging Face Spaces (free tier, CPU) running the FastAPI app in Docker.
- **Dashboard**: GitHub Pages (static build) or bundled into the same HF Space.
- **Training**: Google Colab or Kaggle free-tier GPU — never required to run the demo.
- **CI**: GitHub Actions free minutes, running lint + tests on the offline path only.

## Project layout

```
llm-distillation-router/
├── requirements.txt        # single dependency file — core + dev, optional extras commented
├── config/                 # labels.yaml, teacher.yaml, train.yaml
├── llm_distillation_router/ # the package itself — no install step, just python -m
│   ├── schema.py            # Pydantic: Ticket, Label, Prediction, EvalRow
│   ├── labels.py            # taxonomy + abstain logic
│   ├── config.py            # YAML config loader
│   ├── data/                # download.py, format.py
│   ├── teacher/             # client.py, generate.py
│   ├── train/               # finetune.py
│   ├── eval/                # harness.py, metrics.py, report.py
│   └── serve/               # app.py, engine.py
├── frontend/                # Vite + React + TS + Tailwind + Recharts
├── notebooks/train_colab.ipynb
├── tests/
├── scripts/run_all.ps1
├── docs/{architecture.md, cost-analysis.md, model_card.md}
└── .github/workflows/ci.yml
```

## Roadmap

- [x] Repo scaffold — configs, LICENSE, `requirements.txt`, pre-commit, `.env.example`
- [x] Routing taxonomy (`labels.yaml`) and Pydantic schema
- [ ] Data module + bundled sample dataset
- [ ] Teacher provider abstraction (offline/groq/gemini/ollama)
- [ ] Fine-tuning script (Unsloth LoRA) + Colab notebook
- [ ] Evaluation harness → `evaluation_results.json`
- [ ] Quantization (GGUF) + CPU serving benchmark
- [ ] FastAPI serving layer (`/predict`, `/metrics`, `/health`)
- [ ] React dashboard (live routing + eval charts)
- [ ] CI, docs, model card

## License

[MIT](LICENSE)
