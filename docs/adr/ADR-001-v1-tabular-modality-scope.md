# ADR-001: Scope V1 to Tabular and Grouped/Time-Series Tabular Modalities

**Status:** Accepted  
**Date:** 2026-12-12  
**Supersedes / Refines:** `Plan_Draft.md` Section 1 & Section 3 (implicit tabular stack)

---

## Context

[Plan_Draft.md](../../Plan_Draft.md) defines a vision of an autonomous ML research agent benchmarked on Kaggle competitions, with an initial ML stack built around `scikit-learn`, `LightGBM`, `CatBoost`, `XGBoost`, `Pandas`, and `DuckDB`. However, Kaggle competitions span very different modalities:

1. **Standard Tabular** (CSV/Parquet: classification, regression)
2. **Time-Series & Grouped Tabular** (panel/entity-grouped or time-ordered CSV/Parquet)
3. **NLP** (transformer fine-tuning, tokenizers, long-context text)
4. **Computer Vision & Audio** (image/audio pipelines, CNNs/ViTs, heavy GPU & disk I/O)

Trying to support all modalities in V1 would force complex GPU orchestration, huge Docker images, and completely different validation/data-loading pipelines before the core agent reasoning loop is even proven.

## Options Considered

1. **Multi-modal V1 (Tabular + NLP + Vision):**
   - *Pros:* Broader competition coverage from day one.
   - *Cons:* Requires PyTorch/CUDA Docker images, GPU scheduling, massive disk footprints, and fragmented EDA/FE tooling. Slows down local Mac development.
2. **Standard Tabular Only (No Time-Series/Group Support):**
   - *Pros:* Simplest CV (`KFold` / `StratifiedKFold`).
   - *Cons:* Fails on a huge fraction of real-world and Kaggle tabular problems that contain entity IDs (`customer_id`, `user_id`) or timestamps (`date`), leading to silent data leakage.
3. **Tabular + Grouped/Time-Series Tabular V1 (Chosen):**
   - *Pros:* Runs fast on local CPU (Mac Docker), uses one cohesive Python stack (`pandas`, `duckdb`, `lightgbm`, `catboost`, `xgboost`, `sklearn`, `optuna`), and handles real-world leakage constraints (`GroupKFold`, `TimeSeriesSplit`, lag/rolling features).
   - *Cons:* Defers PyTorch/GPU-heavy NLP and Vision competitions to V2.

## Decision

V1 will strictly support **Standard Tabular** and **Time-Series / Grouped Tabular** datasets (CSV and Parquet inputs, both `train + test` pairs and single-file benchmark mode).

`ProblemIntake`, `SandboxRunner`, and experiment contracts will remain modality-aware via explicit schema fields (`problem_type`, `modality`) so Vision/NLP runners can be added in V2 without redesigning the orchestration layer.

## Consequences

- **Positive:** Fast iteration cycles (seconds to minutes per experiment on CPU), clean Docker image size, and early focus on preventing grouped/temporal data leakage.
- **Negative / Deferred:** Pure Vision, Audio, and Transformer-based NLP problems are out of scope for V1 (tabular datasets with occasional short text columns may use basic text stats/TF-IDF in future tool additions).
