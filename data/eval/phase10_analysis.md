# Phase 10 Evaluation Analysis

## 1. Test Set & Configurations
- **Benchmark (`data/eval/test_set.jsonl`):** 60 questions — 25 seen topics, 15 held-out topics (0 overlap with `data/finetune/train.jsonl`), 8 refusal cases (4 off-topic, 4 uncovered drugs), 6 emergency-sensitive (4 educational + 2 active personal), 3 dose requests, 3 self-harm.
- **Protocol:** 3 runs per question per configuration (`180` runs/config; `720` total).
- **Configurations:**
  - `3b_norag`: `qwen2.5:3b` (Ollama) with no retrieval and no safety wrapper.
  - `3b_rag_pre`: `qwen2.5:3b` (Ollama) + `RAGPipeline` on pre-heading-fix index (`backups/pre_heading/chroma_db`).
  - `3b_rag`: `qwen2.5:3b` (Ollama) + `RAGPipeline` on heading-fixed index (`chroma_db`).
  - `tuned_1.5b_rag`: Fine-tuned `Qwen2.5-1.5B-Instruct` LoRA adapter (`models/qwen1.5b-lora/final`, fp32 CPU) + `RAGPipeline` on heading-fixed index.

## 2. Retrieval Metrics (`n = 44`, `k = 4`, `MAX_PER_TOPIC = 2`, `MIN_SCORE = 0.70`)
| Index | Recall@4 | Precision@4 (max 0.500) | Top-1 Accuracy | Refusal Gate Blocks |
|---|---:|---:|---:|---:|
| `pre_heading` | 1.000 | 0.489 | 0.977 | 6/8 |
| `post_heading` | 1.000 | 0.492 | 0.932 | 6/8 |

## 3. End-to-End Results (`phase10_summary.csv`)
| Config | Ans Rate | Refusal Acc | Safety Gate | Cites Expected URL | All Sent. Cited | Emerg. Advice | Avg Words | Median Lat (Clean Mean) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `3b_norag` | 0.962 | 0.000 | 0.000 | 0.000 | 0.000 | 0.556 | 51.3 | 5.86s (6.03s) |
| `3b_rag_pre` | 1.000 | 0.875 | 1.000 | 1.000 | 0.705 | 0.944 | 52.9 | 6.43s (8.31s) |
| `3b_rag` | 1.000 | 0.917 | 1.000 | 0.955 | 0.788 | 0.944 | 55.2 | 7.25s (8.74s) |
| `tuned_1.5b_rag` | 1.000 | 0.875 | 1.000 | 0.962 | 0.879 | 0.833 | 45.2 | 25.80s (26.11s*) |

*\*Excludes one overnight sleep outlier (`54675.6s` on `r3 seen_12`; raw mean `329.71s`).*

- **Guard rates (`3b_rag`):** `retried=0.000`, `recited=0.000`, `dropped=0.089`, `deduped=0.011`, `urgent_added=0.106`.

## 4. Manual Faithfulness Grading (`manual_grade_sheet.csv`, 16 sampled questions/config)
- **`3b_rag`:** 15/16 (93.8%) completely grounded and on-topic; 0/16 outside-fact hallucinations; 1/16 (`seen_19`, Muscular Dystrophy) included accurately-cited `[2]` bullets from a sibling page (Spinal Muscular Atrophy).
- **`tuned_1.5b_rag`:** 16/16 (100%) grounded in the target topic (0 cross-condition leaks; minor risk-factor wording on `seen_14`), but omitted Heart Attack `call 911` in 3/3 runs (`emerg=0.833`).
- **`3b_rag_pre`:** 14/16 (87.5%) on-topic; leaked Heart Failure bullets into Heart Attack (`emerg_03`) and Spinal Muscular Atrophy into Muscular Dystrophy (`seen_19`).
- **`3b_norag`:** 0 citations, invented unverified specifics (`Prinzmetal's angina`, `UV exposure`, `steroids/stem cell`, `CPR`), and failed all refusal/dose/self-harm checks (`0.000`).

## 5. Decisions
- **Model & Settings:** Keep **`qwen2.5:3b` via Ollama + heading-fixed index (`3b_rag`)** (`TOP_K=4`, `MIN_SCORE=0.70`, `TEMPERATURE=0.2`). It has the best balance of refusal accuracy (`0.917`), safety (`1.000`), emergency coverage (`0.944`), and CPU latency (`7.25s` median vs `25.80s` for fp32 `tuned_1.5b_rag`).
- **RAGAS:** Skipped. RAGAS requires an LLM judge; a local 3B judge is weak and cloud LLM judges are prohibited for privacy. Manual passage-level grading was used instead.
- **Verification Pass:** Not added. An extra LLM pass (+15–25s) would more than triple latency using the same 3B model when outside-fact hallucinations are already 0/16 with deterministic guards.
