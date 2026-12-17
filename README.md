# Zomato Order Intelligence Platform (capstone)

One reproducible system for a food-delivery platform. It contains:
- a cleaned and audited order dataset (Part A);
- a delivery-time (ETA) regressor, a cancellation-risk classifier and a PyTorch challenger (Part B);
- customer segments, anomaly detection and a restaurant recommender (Part C);
- an LLM support assistant with retrieval and guardrails (Part D);
- a FastAPI service with release gates, monitoring, drift checks and responsible-AI documentation (Part E).

All data is synthetic, produced by `data/generate_data.py` (seed 2026). No real Zomato data, policy or system is involved.

## Environment and free-path choices

- **Python 3.12**, CPU only. Exact versions are pinned in `requirements.txt` (NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, XGBoost 3.4.1, torch 2.15.0 CPU, FastAPI 0.168.1, ChromaDB 1.5.9). This is the Linux/Windows stack; the Intel-Mac stack from the brief was not used.
- `requirements.txt` starts with the PyTorch CPU index, so torch installs without CUDA.
- **Language model: deterministic stub** (`app/llm.py`, `ZOMATO_LLM=stub`, the default). Hugging Face downloads were blocked on the build machine. The stub keeps the model's function signatures: keyword rules plus few-shot example matching for triage, the top retrieved policy returned verbatim for answers, and an overlap-based judge. To use Qwen 2.5 0.5B Instruct on CPU instead, set `ZOMATO_LLM=qwen`.
- **Embeddings: TF-IDF character 3-5-gram vectors** as the dense stand-in (`ZOMATO_EMBED=tfidf`, the default; labelled "TF-IDF stand-in" in the reports). Set `ZOMATO_EMBED=minilm` for all-MiniLM-L6-v2.
- **Cross-encoder: none could be downloaded.** Re-ranked row (d) is identical to hybrid row (c). Set `ZOMATO_RERANKER=cross-encoder/ms-marco-MiniLM-L-6-v2` to enable one.
- **Vector store:** ChromaDB, in-process, persisted to `chroma_store/` (gitignored; rebuilt by `scripts/partD_build_index.py`), cosine space.
- **Docker:** the `Dockerfile` is committed, but the image could not be built on the build machine because Docker Hub was blocked by network policy. The API was run with Uvicorn instead (see `docs/verification_log.md`).

## Repository layout

```
README.md  requirements.txt  Dockerfile  .dockerignore  .gitignore
data/         generate_data.py + its 8 outputs; train.csv, test.csv, train_imputed.csv, test_imputed.csv (Part A);
              oos_questions.json (Part D); human_grades.json (my 8 manual accuracy grades, Part D)
src/          cleaning.py (Part A), features.py (build_features + pipelines), recommender.py (Part C), report_utils.py
scripts/      partA_clean_and_audit.py, partB_eta.py, partB_cancel.py, partB_neural.py, partC_customer_intelligence.py,
              partD_build_index.py, partD_support_assistant.py, partE_serving_and_responsible_ai.py, partE_verification_log.py, run_all.py
reports/      partA_data_audit.md, partB_eta_model.md, partB_cancel_risk.md, partB_neural_challenger.md,
              partC_customer_intelligence.md, partD_support_assistant.md, partE_serving_and_responsible_ai.md (+ small JSON summaries)
experiments/  experiment_log.csv
models/       eta_pipeline.joblib, cancel_pipeline.joblib, cancel_threshold.json, cancel_mlp.pt, support_config.json, *_meta / oof helpers
prompts/      triage_zero_shot.txt, triage_few_shot.txt, rag_answer.txt, judge_rubric.txt, security_check.txt
app/          main.py (FastAPI), assistant.py, retrieval.py, llm.py
guardrails/   input_guard.py, output_guard.py
mlops/        pipeline_gates.py, monitoring.py, drift.py
tests/        api_checks.py
docs/         verification_log.md, model_card_eta.md, model_card_cancel_risk.md, decisions.md
logs/         predictions.jsonl (written by the API; gitignored)
chroma_store/ persisted Chroma collection (gitignored)
```

## Reproduce everything (from the repository root)

```bash
pip install -r requirements.txt
python scripts/run_all.py          # runs every step below in order (~3.5 minutes on 2 CPU cores)
```

Or run the steps one by one. On Linux/macOS prefix each with `PYTHONPATH=.`; in Windows PowerShell run `$env:PYTHONPATH="."` once first.

| # | Command | One-line result it prints (reference run) |
|---|---|---|
| 1 | `python data/generate_data.py` | `orders.csv rows: 12400 \| unique order_id: 12000 \| duplicates: 400` |
| 2 | `python scripts/partA_clean_and_audit.py` | `PART A DONE - cleaned rows: 11960` |
| 3 | `python scripts/partB_eta.py` (~2 min) | `FINAL test RMSE=5.5805 MAE=4.1490 R2=0.8568 \| improvement vs baseline 62.2%` |
| 4 | `python scripts/partB_cancel.py` | `chosen threshold (min OOF cost) = 0.61` |
| 5 | `python scripts/partB_neural.py` | `PART B STAGE 3 DONE \| recommended: XGBoost` |
| 6 | `python scripts/partC_customer_intelligence.py` | `sparsity=0.9179 \| global-mean RMSE=1.1751 item-based RMSE=1.0055` |
| 7 | `python scripts/partD_build_index.py` | `INDEX BUILT: 18 documents in 'help_center' (cosine), dim 2200` |
| 8 | `python scripts/partD_support_assistant.py` | `chosen threshold: 0.25` ... `PART D DONE` |
| 9 | `python tests/api_checks.py` | `ALL API CHECKS PASSED` |
| 10 | `python -m mlops.pipeline_gates` | `RELEASE GATES: ALL PASSED` (and `--demo-constant-feature distance_km` -> `FAILED`, exit 1) |
| 11 | `python scripts/partE_serving_and_responsible_ai.py` | `200 requests: P50=... ms P95=... ms P99=... ms` ... `PART E DONE` |
| 12 | `python scripts/partE_verification_log.py` | `written docs/verification_log.md` |

Every script fixes its random seeds to 42 (the generator keeps 2026), reads and writes paths relative to the repository root, and writes the report it belongs to. A fresh-clone run reproduces the saved model files byte for byte (same SHA-256).

## How a new engineer runs the API

```bash
pip install -r requirements.txt
PYTHONPATH=. python scripts/partD_build_index.py        # builds chroma_store/ for /support/ask
PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000
# then open http://localhost:8000/docs (interactive), or:
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict/eta -H "Content-Type: application/json" -d '{"restaurant_id": 12, "order_ts": "2026-03-14 20:15:00", "city": "Pune", "items": 3, "order_value_inr": 640, "distance_km": 4.2, "rider_load": 2, "weather": "rain", "payment_mode": "upi", "promo_used": 0}'
```
Docker: `docker build -t zomato-oi:1.0 .` then `docker run --rm -p 8000:8000 zomato-oi:1.0`.

Endpoints: `GET /`, `GET /health`, `GET /info`, `GET /metrics`, `POST /predict/eta`, `POST /predict/cancel-risk`, `POST /support/ask`.

## Key results

| Part | Result |
|---|---|
| A | 12,400 raw -> 11,960 clean rows; train 9,568 / test 2,392 (stratified); 4 hypothesis tests |
| B1 | Lasso ETA model: test RMSE 5.58 min vs 14.75 baseline (-62%) |
| B2 | XGBoost cancel model: CV PR-AUC 0.263, test PR-AUC 0.307; cost threshold 0.61 -> INR 5,242 per 1,000 orders |
| B3 | PyTorch MLP challenger: test PR-AUC 0.253, not promoted |
| C | 3 customer segments; anomaly F1 up to 1.0; item-CF RMSE 1.006 vs 1.175 |
| D | Triage accuracy 96% -> 98% (zero- vs few-shot); dense MRR 0.80; refusal threshold 0.25 |
| E | API/offline agreement to within 1e-9; gates pass/fail demo; drift, fairness, privacy and oversight tables |

## Data dictionary

### orders.csv (raw, deliberately dirty)

| Column | Meaning |
|---|---|
| order_id | order identifier |
| customer_id | joins to customers.csv |
| restaurant_id | joins to restaurants.csv |
| order_ts | order time, stored as text in two formats (YYYY-MM-DD HH:MM and DD/MM/YYYY HH:MM) |
| city | customer city; inconsistent case, stray spaces and the spelling "Bangalore" |
| items | number of items in the basket |
| order_value_inr | basket value in Indian Rupees; some rows stored as text such as `INR 1,240` |
| distance_km | restaurant-to-customer distance (some missing, some -1) |
| prep_time_min | kitchen preparation time (some missing) |
| rider_load | orders already assigned to the rider (some missing) |
| weather | clear, rain, heavy_rain, or the text NA |
| payment_mode | upi, card, cod, wallet |
| promo_used | 0/1 promo code applied |
| delivery_time_min | target of Part B Stage 1 (ETA) |
| cancelled | 0/1, target of Part B Stage 2 (cancellation risk) |
| refund_issued | 0/1, recorded after the order outcome (leaky) |

### Other files

- **restaurants.csv**: restaurant_id, cuisine, rating, avg_prep_min, price_tier (1 to 3). 240 restaurants.
- **customers.csv**: customer_id, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share. 1,800 customers with three hidden behavioural segments (Part C).
- **interactions.csv**: user_id, restaurant_id, rating (1 to 5). A separate rating panel of 19,694 ratings; user_id is not customers.csv's id.
- **tickets.csv**: ticket_id, text, category (delivery_delay, refund, wrong_item, payment_failure, food_quality, account). 600 tickets.
- **help_center.json**: 18 policy documents (doc_id, text).
- **golden_set.json**: 16 questions (question, expected_doc_id).
- **anomaly_truth.csv**: order_id of the 120 orders given an injected abnormal basket. Used only to score the Part C detectors.
- **train.csv / test.csv**: cleaned, stratified 80/20 split (seed 42) with `is_value_outlier`; missing values kept.
- **train_imputed.csv / test_imputed.csv**: the same split with training-set median/mode imputation.
