"""Phase 2 (Step 2B) — Stage 2 v2 LightGBM Rankers (Binary vs LambdaRank).

Reads from `doan_processed/stage1_v2/` and saves all models, predictions, and
reports under `doan_processed/stage2_v2/` (never overwriting Baseline v1).

Key upgrades over Baseline v1 (`src/ranker.py`):
  1. Uses 44 upgraded features (`src/features_v2.py`) across 4 Stage 1 sources.
  2. ~3x faster training by evaluating early-stopping only on `val_es` (skipping
     expensive per-tree AUC recomputation on the 14M-row training set).
  3. Trains and directly compares BOTH `LGBMClassifier (binary)` and
     `LGBMRanker (lambdarank)` on 100% of VAL (650,348 users / ~70M rows),
     alongside Baseline v1 metrics (`stage2/stage2_report.json`).
"""

from __future__ import annotations

import json
import pickle
import time
from typing import Any, Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd

from .candidates import _eval_ranked_lists
from .config import PathConfig, SplitConfig, Stage2V2Config
from .features_v2 import (
    CATEGORICAL_FEATURES_V2,
    FEATURE_COLS_V2,
    build_features_v2_for_split,
)
from .ranker import (
    _extract_topk_per_user,
    _select_eval_subset_mask,
    _summarize_score_distributions,
)


def _predict_scores_in_chunks(
    model: Any,
    df: pd.DataFrame,
    is_classifier: bool,
    chunk_size: int = 5_000_000,
) -> np.ndarray:
    """Predict scores in memory-friendly chunks for Classifier or Ranker."""
    n = len(df)
    preds = np.empty(n, dtype=np.float32)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        X_chunk = df.iloc[start:end][FEATURE_COLS_V2]
        if is_classifier:
            preds[start:end] = model.predict_proba(X_chunk)[:, 1].astype(np.float32)
        else:
            preds[start:end] = model.predict(X_chunk).astype(np.float32)
    return preds


def _prepare_grouped_data(
    df: pd.DataFrame, drop_zero_pos_groups: bool = False
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Sort by customer_id and return (sorted_df, group_sizes) for LGBMRanker."""
    sorted_df = df.sort_values("customer_id", kind="mergesort")
    if drop_zero_pos_groups:
        user_pos = sorted_df.groupby("customer_id", sort=False)["label"].transform("sum")
        sorted_df = sorted_df.loc[user_pos > 0]
    group_sizes = sorted_df.groupby("customer_id", sort=False).size().to_numpy(dtype=np.int32)
    return sorted_df, group_sizes


def _extract_feature_importance(model: Any) -> List[Dict[str, Any]]:
    booster = model.booster_
    imp_gain = booster.feature_importance(importance_type="gain")
    imp_split = booster.feature_importance(importance_type="split")
    total_gain = float(imp_gain.sum()) if imp_gain.sum() > 0 else 1.0
    return sorted(
        [
            {
                "feature": feat,
                "gain": round(float(g), 2),
                "gain_pct": round(float(g / total_gain * 100.0), 3),
                "split": int(s),
            }
            for feat, g, s in zip(FEATURE_COLS_V2, imp_gain, imp_split)
        ],
        key=lambda x: x["gain"],
        reverse=True,
    )


def run_stage2_v2(
    paths: Optional[PathConfig] = None,
    split_cfg: Optional[SplitConfig] = None,
    cfg: Optional[Stage2V2Config] = None,
    rebuild_features: bool = False,
) -> Dict[str, Any]:
    """Build 44 v2 features, train Binary & LambdaRank LightGBM, and compare vs v1."""
    paths = paths or PathConfig()
    split_cfg = split_cfg or SplitConfig()
    cfg = cfg or Stage2V2Config()
    paths.ensure_dirs()

    t_start = time.time()
    print("\n================ STAGE 2 v2: 44 FEATURES + BINARY vs LAMBDARANK ================")

    # 1. Build or load cached v2 feature tables
    train_feat_path = paths.stage2_v2_dir / "train_features.parquet"
    val_feat_path = paths.stage2_v2_dir / "val_features.parquet"

    if rebuild_features or not train_feat_path.exists():
        train_df, train_feat_stats = build_features_v2_for_split(
            "train", paths=paths, split_cfg=split_cfg, cfg=cfg, downsample_train=True
        )
    else:
        print(f"[Stage 2 v2] Loading cached {train_feat_path.name}...")
        train_df = pd.read_parquet(train_feat_path)
        train_feat_stats = {"loaded_from_cache": True, "n_rows": int(len(train_df))}

    if rebuild_features or not val_feat_path.exists():
        val_df, val_feat_stats = build_features_v2_for_split(
            "val", paths=paths, split_cfg=split_cfg, cfg=cfg, downsample_train=False
        )
    else:
        print(f"[Stage 2 v2] Loading cached {val_feat_path.name}...")
        val_df = pd.read_parquet(val_feat_path)
        val_feat_stats = {"loaded_from_cache": True, "n_rows": int(len(val_df))}

    # Deterministic 20% VAL user subset for early stopping
    es_mask = _select_eval_subset_mask(
        val_df["customer_id"].to_numpy(dtype=np.int32),
        frac=cfg.val_es_user_frac,
        seed=cfg.seed,
    )
    val_es_df = val_df.loc[es_mask]

    # Reference evaluation inputs (100% VAL)
    val_labels = pd.read_parquet(paths.splits_dir / "val_labels.parquet")
    val_pop = pd.read_parquet(paths.stage1_v2_dir / "val_pop30d.parquet")
    val_alpha = pd.read_parquet(paths.stage1_v2_dir / "val_user_alpha.parquet")
    warm_set = set(val_alpha["customer_id"].astype(int).tolist())
    pop_items = val_pop["item_idx"].to_numpy(dtype=np.int32)

    models_out: Dict[str, Any] = {}
    best_model_name = ""
    best_ndcg10 = -1.0
    best_preds: Optional[np.ndarray] = None

    # --- Model A: LightGBM Binary Classifier (v2) ---
    if cfg.run_binary:
        print(
            f"\n[Stage 2 v2 — Binary] Training on {len(train_df):,} rows "
            f"(val_es={len(val_es_df):,} rows, val-only eval for ~3x speedup)..."
        )
        t_fit = time.time()
        clf = lgb.LGBMClassifier(
            objective="binary",
            learning_rate=cfg.learning_rate,
            num_leaves=cfg.num_leaves,
            n_estimators=cfg.n_estimators,
            min_child_samples=cfg.min_child_samples,
            subsample=cfg.subsample,
            subsample_freq=cfg.subsample_freq,
            colsample_bytree=cfg.colsample_bytree,
            reg_alpha=cfg.reg_alpha,
            reg_lambda=cfg.reg_lambda,
            random_state=cfg.seed,
            n_jobs=-1,
            verbose=-1,
        )
        evals_bin: Dict[str, Dict[str, List[float]]] = {}
        clf.fit(
            train_df[FEATURE_COLS_V2],
            train_df["label"].to_numpy(dtype=np.int8),
            eval_set=[(val_es_df[FEATURE_COLS_V2], val_es_df["label"].to_numpy(dtype=np.int8))],
            eval_names=["val_es"],
            eval_metric=["auc", "binary_logloss"],
            categorical_feature=CATEGORICAL_FEATURES_V2,
            callbacks=[
                lgb.early_stopping(
                    stopping_rounds=cfg.early_stopping_rounds,
                    first_metric_only=True,
                    verbose=True,
                ),
                lgb.log_evaluation(period=50),
                lgb.record_evaluation(evals_bin),
            ],
        )
        fit_sec = round(time.time() - t_fit, 2)
        best_it = int(clf.best_iteration_ or cfg.n_estimators)

        clf.booster_.save_model(str(paths.stage2_v2_dir / "lgbm_v2_binary.txt"))
        with open(paths.stage2_v2_dir / "lgbm_v2_binary.pkl", "wb") as f:
            pickle.dump(clf, f, protocol=pickle.HIGHEST_PROTOCOL)

        print(f"[Stage 2 v2 — Binary] Predicting on 100% VAL ({len(val_df):,} rows)...")
        t_pred = time.time()
        bin_preds = _predict_scores_in_chunks(
            clf, val_df, is_classifier=True, chunk_size=cfg.predict_chunk_size
        )
        pred_sec = round(time.time() - t_pred, 2)

        recs_bin, top12_bin = _extract_topk_per_user(
            val_df["customer_id"].to_numpy(dtype=np.int32),
            val_df["item_idx"].to_numpy(dtype=np.int32),
            bin_preds,
            top_k=12,
        )
        bin_metrics = _eval_ranked_lists(val_labels, recs_bin, pop_items, warm_set, ks=(10, 12))
        top12_bin.to_parquet(
            paths.stage2_v2_dir / "val_top12_binary.parquet",
            index=False,
            compression=cfg.parquet_compression,
        )

        models_out["v2_lgbm_binary"] = {
            "best_iteration": best_it,
            "fit_sec": fit_sec,
            "predict_sec": pred_sec,
            "training_history": evals_bin,
            "feature_importance": _extract_feature_importance(clf),
            "score_distribution": _summarize_score_distributions(
                bin_preds, val_df["label"].to_numpy(dtype=np.int8)
            ),
            "metrics": bin_metrics,
        }
        print(
            f"  [v2 Binary] ALL R@10={bin_metrics['all']['recall@10']:.4f} | "
            f"NDCG@10={bin_metrics['all']['ndcg@10']:.4f} | "
            f"WARM R@10={bin_metrics['warm']['recall@10']:.4f} | "
            f"COLD R@10={bin_metrics['cold']['recall@10']:.4f} ({fit_sec}s fit)"
        )
        if bin_metrics["all"]["ndcg@10"] > best_ndcg10:
            best_ndcg10 = bin_metrics["all"]["ndcg@10"]
            best_model_name = "v2_lgbm_binary"
            best_preds = bin_preds
        del clf, recs_bin, top12_bin

    # --- Model B: LightGBM LambdaRank (v2) ---
    if cfg.run_lambdarank:
        print("\n[Stage 2 v2 — LambdaRank] Preparing grouped train/val_es data (dropping 0-pos train users)...")
        tr_rank_df, tr_groups = _prepare_grouped_data(train_df, drop_zero_pos_groups=True)
        ve_rank_df, ve_groups = _prepare_grouped_data(val_es_df, drop_zero_pos_groups=True)
        print(
            f"[Stage 2 v2 — LambdaRank] Training on {len(tr_rank_df):,} rows "
            f"({len(tr_groups):,} groups) | val_es={len(ve_rank_df):,} rows ({len(ve_groups):,} groups)..."
        )

        t_fit = time.time()
        ranker = lgb.LGBMRanker(
            objective="lambdarank",
            metric="ndcg",
            eval_at=[10],
            learning_rate=cfg.learning_rate,
            num_leaves=cfg.num_leaves,
            n_estimators=cfg.n_estimators,
            min_child_samples=cfg.min_child_samples,
            subsample=cfg.subsample,
            subsample_freq=cfg.subsample_freq,
            colsample_bytree=cfg.colsample_bytree,
            reg_alpha=cfg.reg_alpha,
            reg_lambda=cfg.reg_lambda,
            random_state=cfg.seed,
            n_jobs=-1,
            verbose=-1,
        )
        evals_rk: Dict[str, Dict[str, List[float]]] = {}
        ranker.fit(
            tr_rank_df[FEATURE_COLS_V2],
            tr_rank_df["label"].to_numpy(dtype=np.int8),
            group=tr_groups,
            eval_set=[(ve_rank_df[FEATURE_COLS_V2], ve_rank_df["label"].to_numpy(dtype=np.int8))],
            eval_group=[ve_groups],
            eval_names=["val_es"],
            eval_at=[10],
            categorical_feature=CATEGORICAL_FEATURES_V2,
            callbacks=[
                lgb.early_stopping(
                    stopping_rounds=cfg.early_stopping_rounds,
                    first_metric_only=True,
                    verbose=True,
                ),
                lgb.log_evaluation(period=50),
                lgb.record_evaluation(evals_rk),
            ],
        )
        fit_sec = round(time.time() - t_fit, 2)
        best_it = int(ranker.best_iteration_ or cfg.n_estimators)
        del tr_rank_df, ve_rank_df, tr_groups, ve_groups

        ranker.booster_.save_model(str(paths.stage2_v2_dir / "lgbm_v2_lambdarank.txt"))
        with open(paths.stage2_v2_dir / "lgbm_v2_lambdarank.pkl", "wb") as f:
            pickle.dump(ranker, f, protocol=pickle.HIGHEST_PROTOCOL)

        print(f"[Stage 2 v2 — LambdaRank] Predicting on 100% VAL ({len(val_df):,} rows)...")
        t_pred = time.time()
        rk_preds = _predict_scores_in_chunks(
            ranker, val_df, is_classifier=False, chunk_size=cfg.predict_chunk_size
        )
        pred_sec = round(time.time() - t_pred, 2)

        recs_rk, top12_rk = _extract_topk_per_user(
            val_df["customer_id"].to_numpy(dtype=np.int32),
            val_df["item_idx"].to_numpy(dtype=np.int32),
            rk_preds,
            top_k=12,
        )
        rk_metrics = _eval_ranked_lists(val_labels, recs_rk, pop_items, warm_set, ks=(10, 12))
        top12_rk.to_parquet(
            paths.stage2_v2_dir / "val_top12_lambdarank.parquet",
            index=False,
            compression=cfg.parquet_compression,
        )

        # Sigmoid-normalize raw lambdarank logits just for comparable [0, 1] histogram display
        rk_probs = (1.0 / (1.0 + np.exp(-np.clip(rk_preds, -20.0, 20.0)))).astype(np.float32)
        models_out["v2_lgbm_lambdarank"] = {
            "best_iteration": best_it,
            "fit_sec": fit_sec,
            "predict_sec": pred_sec,
            "training_history": evals_rk,
            "feature_importance": _extract_feature_importance(ranker),
            "score_distribution": _summarize_score_distributions(
                rk_probs, val_df["label"].to_numpy(dtype=np.int8)
            ),
            "metrics": rk_metrics,
        }
        print(
            f"  [v2 LambdaRank] ALL R@10={rk_metrics['all']['recall@10']:.4f} | "
            f"NDCG@10={rk_metrics['all']['ndcg@10']:.4f} | "
            f"WARM R@10={rk_metrics['warm']['recall@10']:.4f} | "
            f"COLD R@10={rk_metrics['cold']['recall@10']:.4f} ({fit_sec}s fit)"
        )
        if rk_metrics["all"]["ndcg@10"] > best_ndcg10:
            best_ndcg10 = rk_metrics["all"]["ndcg@10"]
            best_model_name = "v2_lgbm_lambdarank"
            best_preds = rk_preds
        del ranker, recs_rk, top12_rk, rk_probs

    # Save 200-user re-ranking sample using the winning v2 model
    sample_path = paths.stage2_v2_dir / "val_rerank_sample.parquet"
    if best_preds is not None:
        sample_users = val_alpha["customer_id"].head(200).to_numpy(dtype=np.int32)
        s_mask = val_df["customer_id"].isin(sample_users)
        sample_df = val_df.loc[
            s_mask,
            [
                "customer_id",
                "item_idx",
                "m2_rank",
                "als_rank",
                "itemcf_rank",
                "pop_rank_30d",
                "num_sources",
                "ui_buy_count",
                "ui_days_since_last",
                "ub_buy_count",
                "uc2_buy_count",
                "item_price",
                "label",
            ],
        ].copy()
        sample_df["v2_score"] = best_preds[s_mask.to_numpy()]
        sample_df.sort_values(["customer_id", "v2_score"], ascending=[True, False], inplace=True)
        sample_df["v2_rank"] = sample_df.groupby("customer_id").cumcount().astype(np.int16) + 1
        sample_df.to_parquet(sample_path, index=False, compression=cfg.parquet_compression)

    # Load Baseline v1 Stage 2 report for direct side-by-side comparison
    v1_s2_path = paths.stage2_dir / "stage2_report.json"
    benchmarks_all: Dict[str, Any] = {}
    delta_best_vs_v1: Dict[str, Dict[str, float]] = {}
    if v1_s2_path.exists():
        with open(v1_s2_path, "r", encoding="utf-8") as f:
            v1_rep = json.load(f)
        benchmarks_all.update(v1_rep.get("benchmarks", {}))

    for m_name, m_data in models_out.items():
        benchmarks_all[m_name] = m_data["metrics"]

    if "baseline_2_lgbm" in benchmarks_all and best_model_name:
        v1_lg = benchmarks_all["baseline_2_lgbm"]
        v2_best = benchmarks_all[best_model_name]
        for grp in ("all", "warm", "cold"):
            delta_best_vs_v1[grp] = {
                metric: round(v2_best[grp][metric] - v1_lg[grp][metric], 5)
                for metric in ("recall@10", "precision@10", "ndcg@10", "map@10")
            }

    report: Dict[str, Any] = {
        "version": "stage2_v2",
        "best_model": best_model_name,
        "stage2_v2_config": {
            "n_features": len(FEATURE_COLS_V2),
            "feature_cols": FEATURE_COLS_V2,
            "categorical_features": CATEGORICAL_FEATURES_V2,
            "train_neg_per_pos": cfg.train_neg_per_pos,
            "val_es_user_frac": cfg.val_es_user_frac,
            "learning_rate": cfg.learning_rate,
            "num_leaves": cfg.num_leaves,
            "n_estimators": cfg.n_estimators,
        },
        "feature_stats": {"train": train_feat_stats, "val": val_feat_stats},
        "models": models_out,
        "benchmarks": benchmarks_all,
        "delta_best_v2_vs_v1": delta_best_vs_v1,
        "total_elapsed_sec": round(time.time() - t_start, 2),
        "artifacts": {
            "val_rerank_sample": str(sample_path),
        },
    }

    report_path = paths.stage2_v2_dir / "stage2_v2_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\n=== STAGE 2 v2 WINNER: {best_model_name} ===")
    if delta_best_vs_v1:
        for grp in ("all", "warm", "cold"):
            d = delta_best_vs_v1[grp]
            print(
                f"  vs Baseline v1 [{grp.upper():4s}]: "
                f"R@10 {d['recall@10']:+.4f} | NDCG@10 {d['ndcg@10']:+.4f} | MAP@10 {d['map@10']:+.4f}"
            )
    print(f"Saved Stage 2 v2 report to: {report_path} ({report['total_elapsed_sec']}s)")
    return report
