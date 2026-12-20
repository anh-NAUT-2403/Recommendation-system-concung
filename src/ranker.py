"""Step 5 — Stage 2 LightGBM Baseline Ranker & Global Evaluation.

Trains a LightGBM Binary Classifier on Stage 1 candidates enriched with the
19 baseline features from `src/features.py`, evaluates Top-10 & Top-12 ranking
quality on 100% of `val` (All / Warm / Cold), compares directly against Stage 1
baselines (`Pop 30d`, `POEP`, `M²-gp²t`), and exports full diagnostics for the
visual inspection notebook.
"""

from __future__ import annotations

import json
import pickle
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd

from .candidates import _eval_ranked_lists
from .config import PathConfig, SplitConfig, Stage2Config
from .features import CATEGORICAL_FEATURES, FEATURE_COLS, build_features_for_split


def _predict_in_chunks(
    model: lgb.LGBMClassifier,
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    chunk_size: int = 5_000_000,
) -> np.ndarray:
    """Predict positive class probabilities in memory-friendly chunks."""
    n = len(df)
    preds = np.empty(n, dtype=np.float32)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        preds[start:end] = model.predict_proba(df.iloc[start:end][list(feature_cols)])[:, 1].astype(
            np.float32
        )
    return preds


def _extract_topk_per_user(
    customer_ids: np.ndarray,
    item_indices: np.ndarray,
    scores: np.ndarray,
    top_k: int = 12,
) -> Tuple[Dict[int, List[int]], pd.DataFrame]:
    """Vectorized extraction of Top-K item_idx per customer sorted by descending score."""
    # np.lexsort sorts by last key first -> (customer_id ASC, -score ASC)
    order = np.lexsort((-scores, customer_ids))
    c_sorted = customer_ids[order]
    i_sorted = item_indices[order]
    s_sorted = scores[order]

    is_new = np.empty(len(c_sorted), dtype=bool)
    is_new[0] = True
    is_new[1:] = c_sorted[1:] != c_sorted[:-1]
    starts = np.flatnonzero(is_new)
    counts = np.diff(np.append(starts, len(c_sorted)))
    ranks = np.arange(len(c_sorted), dtype=np.int32) - np.repeat(starts, counts)

    keep = ranks < top_k
    top_c = c_sorted[keep]
    top_i = i_sorted[keep]
    top_s = s_sorted[keep]
    top_r = (ranks[keep] + 1).astype(np.int16)

    # Build fast dict[customer_id -> list[item_idx]] for _eval_ranked_lists
    is_new_top = np.empty(len(top_c), dtype=bool)
    is_new_top[0] = True
    is_new_top[1:] = top_c[1:] != top_c[:-1]
    t_starts = np.flatnonzero(is_new_top)
    t_ends = np.append(t_starts[1:], len(top_c))

    recs_dict: Dict[int, List[int]] = {}
    top_c_list = top_c.tolist()
    top_i_list = top_i.tolist()
    for st, en in zip(t_starts.tolist(), t_ends.tolist()):
        recs_dict[top_c_list[st]] = top_i_list[st:en]

    top_df = pd.DataFrame(
        {
            "customer_id": top_c.astype(np.int32),
            "item_idx": top_i.astype(np.int32),
            "lgbm_score": top_s.astype(np.float32),
            "lgbm_rank": top_r,
        }
    )
    return recs_dict, top_df


def _summarize_score_distributions(
    preds: np.ndarray, labels: np.ndarray, n_bins: int = 30
) -> Dict[str, Any]:
    """Summarize predicted probability distributions for label=1 vs label=0."""
    pos = preds[labels == 1]
    neg = preds[labels == 0]
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    def _stats(arr: np.ndarray) -> Dict[str, Any]:
        if len(arr) == 0:
            return {"count": 0}
        hist_counts, _ = np.histogram(arr, bins=edges)
        return {
            "count": int(len(arr)),
            "mean": round(float(arr.mean()), 5),
            "std": round(float(arr.std()), 5),
            "quantiles": {
                str(q): round(float(np.quantile(arr, q)), 5)
                for q in (0.1, 0.25, 0.5, 0.75, 0.9, 0.99)
            },
            "hist_density": [round(float(c / max(len(arr), 1)), 6) for c in hist_counts],
        }

    return {
        "bin_edges": [round(float(x), 4) for x in edges],
        "positive": _stats(pos),
        "negative": _stats(neg),
    }


def _select_eval_subset_mask(
    customer_ids: np.ndarray, frac: float, seed: int
) -> np.ndarray:
    """Deterministic user-level subset mask for LightGBM early stopping."""
    if frac >= 1.0:
        return np.ones(len(customer_ids), dtype=bool)
    uniq_users = np.unique(customer_ids)
    rng = np.random.default_rng(seed)
    n_keep = max(1, int(round(len(uniq_users) * frac)))
    kept_users = np.sort(rng.choice(uniq_users, size=n_keep, replace=False))
    pos = np.searchsorted(kept_users, customer_ids)
    in_bounds = pos < len(kept_users)
    mask = np.zeros(len(customer_ids), dtype=bool)
    mask[in_bounds] = kept_users[pos[in_bounds]] == customer_ids[in_bounds]
    return mask


def run_stage2_baseline(
    paths: Optional[PathConfig] = None,
    split_cfg: Optional[SplitConfig] = None,
    stage2_cfg: Optional[Stage2Config] = None,
    rebuild_features: bool = False,
) -> Dict[str, Any]:
    """End-to-end Stage 2 Baseline v1: build features, train LightGBM, evaluate on VAL."""
    paths = paths or PathConfig()
    split_cfg = split_cfg or SplitConfig()
    stage2_cfg = stage2_cfg or Stage2Config()
    paths.ensure_dirs()

    t_start = time.time()
    print("\n================ STAGE 2: LIGHTGBM BASELINE (v1) ================")

    # 1. Build or load train & val feature tables
    train_feat_path = paths.stage2_dir / "train_features.parquet"
    val_feat_path = paths.stage2_dir / "val_features.parquet"

    if rebuild_features or not train_feat_path.exists():
        train_df, train_feat_stats = build_features_for_split(
            "train", paths=paths, split_cfg=split_cfg, stage2_cfg=stage2_cfg, downsample_train=True
        )
    else:
        print(f"[Stage 2] Loading cached {train_feat_path.name}...")
        train_df = pd.read_parquet(train_feat_path)
        train_feat_stats = {"loaded_from_cache": True, "n_rows": int(len(train_df))}

    if rebuild_features or not val_feat_path.exists():
        val_df, val_feat_stats = build_features_for_split(
            "val", paths=paths, split_cfg=split_cfg, stage2_cfg=stage2_cfg, downsample_train=False
        )
    else:
        print(f"[Stage 2] Loading cached {val_feat_path.name}...")
        val_df = pd.read_parquet(val_feat_path)
        val_feat_stats = {"loaded_from_cache": True, "n_rows": int(len(val_df))}

    # 2. Prepare Early-Stopping eval_set (user-level slice of VAL for fast training)
    es_mask = _select_eval_subset_mask(
        val_df["customer_id"].to_numpy(dtype=np.int32),
        frac=stage2_cfg.val_es_user_frac,
        seed=stage2_cfg.seed,
    )
    X_train = train_df[FEATURE_COLS]
    y_train = train_df["label"].to_numpy(dtype=np.int8)

    X_val_es = val_df.loc[es_mask, FEATURE_COLS]
    y_val_es = val_df.loc[es_mask, "label"].to_numpy(dtype=np.int8)

    print(
        f"[Stage 2] Training LightGBM ({stage2_cfg.objective}) | "
        f"train={len(X_train):,} rows (pos={int(y_train.sum()):,}) | "
        f"early_stop_val={len(X_val_es):,} rows ({stage2_cfg.val_es_user_frac:.0%} of VAL users)"
    )

    model = lgb.LGBMClassifier(
        objective=stage2_cfg.objective,
        learning_rate=stage2_cfg.learning_rate,
        num_leaves=stage2_cfg.num_leaves,
        n_estimators=stage2_cfg.n_estimators,
        min_child_samples=stage2_cfg.min_child_samples,
        subsample=stage2_cfg.subsample,
        subsample_freq=stage2_cfg.subsample_freq,
        colsample_bytree=stage2_cfg.colsample_bytree,
        reg_alpha=stage2_cfg.reg_alpha,
        reg_lambda=stage2_cfg.reg_lambda,
        random_state=stage2_cfg.seed,
        n_jobs=-1,
        verbose=-1,
    )

    evals_result: Dict[str, Dict[str, List[float]]] = {}
    t_fit = time.time()
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_train, y_train), (X_val_es, y_val_es)],
        eval_names=["train", "val_es"],
        eval_metric=["auc", "binary_logloss"],
        categorical_feature=CATEGORICAL_FEATURES,
        callbacks=[
            lgb.early_stopping(
                stopping_rounds=stage2_cfg.early_stopping_rounds,
                first_metric_only=True,
                verbose=True,
            ),
            lgb.log_evaluation(period=50),
            lgb.record_evaluation(evals_result),
        ],
    )
    fit_sec = round(time.time() - t_fit, 2)
    best_iter = int(model.best_iteration_ or stage2_cfg.n_estimators)
    print(f"[Stage 2] Finished training in {fit_sec:.1f}s | best_iteration={best_iter}")

    # Free training DataFrame before full 50M VAL prediction
    del train_df, X_train, y_train, X_val_es, y_val_es

    # Save trained model
    booster_path = paths.stage2_dir / "lgbm_baseline_v1.txt"
    pkl_path = paths.stage2_dir / "lgbm_baseline_v1.pkl"
    model.booster_.save_model(str(booster_path))
    with open(pkl_path, "wb") as f:
        pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)

    # 3. Predict on 100% of VAL (all ~50M candidate rows / 650k users)
    print(f"[Stage 2] Predicting on 100% of VAL ({len(val_df):,} rows)...")
    t_pred = time.time()
    val_preds = _predict_in_chunks(
        model, val_df, FEATURE_COLS, chunk_size=stage2_cfg.predict_chunk_size
    )
    pred_sec = round(time.time() - t_pred, 2)

    # Score distribution summary (for Phần B visualization)
    score_dist = _summarize_score_distributions(
        val_preds, val_df["label"].to_numpy(dtype=np.int8)
    )

    # 4. Extract Top-12 per user & evaluate with exact Stage 1 metric function
    print("[Stage 2] Extracting Top-12 per user & evaluating Recall/NDCG/MAP@10,12...")
    recs_dict, top12_df = _extract_topk_per_user(
        val_df["customer_id"].to_numpy(dtype=np.int32),
        val_df["item_idx"].to_numpy(dtype=np.int32),
        val_preds,
        top_k=12,
    )

    val_labels = pd.read_parquet(paths.splits_dir / "val_labels.parquet")
    val_pop = pd.read_parquet(paths.stage1_dir / "val_pop30d.parquet")
    val_alpha = pd.read_parquet(paths.stage1_dir / "val_user_alpha.parquet")
    warm_set = set(val_alpha["customer_id"].astype(int).tolist())
    pop_items = val_pop["item_idx"].to_numpy(dtype=np.int32)

    lgbm_metrics = _eval_ranked_lists(
        labels_df=val_labels,
        user_recs=recs_dict,
        default_recs=pop_items,
        warm_set=warm_set,
        ks=(10, 12),
    )

    # Save full Top-12 predictions + rich 200-user sample with Stage 1 & Stage 2 scores side-by-side
    top12_path = paths.stage2_dir / "val_top12_preds.parquet"
    top12_df.to_parquet(top12_path, index=False, compression=stage2_cfg.parquet_compression)

    sample_users = val_alpha["customer_id"].head(200).to_numpy(dtype=np.int32)
    sample_mask = val_df["customer_id"].isin(sample_users)
    sample_df = val_df.loc[
        sample_mask,
        [
            "customer_id",
            "item_idx",
            "m2_r_hat",
            "m2_p_ugp",
            "m2_s_tpi",
            "m2_alpha",
            "m2_rank",
            "pop_rank_30d",
            "ui_buy_count",
            "ui_days_since_last",
            "item_price",
            "sale_status",
            "label",
        ],
    ].copy()
    sample_df["lgbm_score"] = val_preds[sample_mask.to_numpy()]
    sample_df.sort_values(["customer_id", "lgbm_score"], ascending=[True, False], inplace=True)
    sample_df["lgbm_rank"] = sample_df.groupby("customer_id").cumcount().astype(np.int16) + 1
    sample_path = paths.stage2_dir / "val_rerank_sample.parquet"
    sample_df.to_parquet(sample_path, index=False, compression=stage2_cfg.parquet_compression)

    # 5. Feature importance (gain & split)
    booster = model.booster_
    imp_gain = booster.feature_importance(importance_type="gain")
    imp_split = booster.feature_importance(importance_type="split")
    total_gain = float(imp_gain.sum()) if imp_gain.sum() > 0 else 1.0
    fi_records = sorted(
        [
            {
                "feature": feat,
                "gain": round(float(g), 2),
                "gain_pct": round(float(g / total_gain * 100.0), 3),
                "split": int(s),
            }
            for feat, g, s in zip(FEATURE_COLS, imp_gain, imp_split)
        ],
        key=lambda x: x["gain"],
        reverse=True,
    )

    # 6. Load Stage 1 VAL report for direct benchmark comparison
    stage1_val_report_path = paths.stage1_dir / "val_stage1_report.json"
    stage1_benchmarks: Dict[str, Any] = {}
    delta_vs_m2: Dict[str, Dict[str, float]] = {}
    if stage1_val_report_path.exists():
        with open(stage1_val_report_path, "r", encoding="utf-8") as f:
            s1_rep = json.load(f)
        stage1_benchmarks = s1_rep.get("benchmarks", {})
        if "baseline_1_m2" in stage1_benchmarks:
            for grp in ("all", "warm", "cold"):
                m2_g = stage1_benchmarks["baseline_1_m2"][grp]
                lg_g = lgbm_metrics[grp]
                delta_vs_m2[grp] = {
                    metric: round(lg_g[metric] - m2_g[metric], 5)
                    for metric in ("recall@10", "precision@10", "ndcg@10", "map@10")
                }

    report: Dict[str, Any] = {
        "stage2_config": {
            "objective": stage2_cfg.objective,
            "learning_rate": stage2_cfg.learning_rate,
            "num_leaves": stage2_cfg.num_leaves,
            "n_estimators": stage2_cfg.n_estimators,
            "best_iteration": best_iter,
            "train_neg_per_pos": stage2_cfg.train_neg_per_pos,
            "val_es_user_frac": stage2_cfg.val_es_user_frac,
            "n_features": len(FEATURE_COLS),
            "feature_cols": FEATURE_COLS,
            "categorical_features": CATEGORICAL_FEATURES,
        },
        "feature_stats": {"train": train_feat_stats, "val": val_feat_stats},
        "training_history": evals_result,
        "feature_importance": fi_records,
        "score_distribution": score_dist,
        "benchmarks": {
            **stage1_benchmarks,
            "baseline_2_lgbm": lgbm_metrics,
        },
        "delta_vs_m2": delta_vs_m2,
        "timings_sec": {
            "fit": fit_sec,
            "predict_val": pred_sec,
            "total": round(time.time() - t_start, 2),
        },
        "artifacts": {
            "model_txt": str(booster_path),
            "model_pkl": str(pkl_path),
            "val_top12_preds": str(top12_path),
            "val_rerank_sample": str(sample_path),
        },
    }

    report_path = paths.stage2_dir / "stage2_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n=== STAGE 2 BENCHMARK SUMMARY (VAL — 100% USERS) ===")
    for grp in ("all", "warm", "cold"):
        m = lgbm_metrics[grp]
        d = delta_vs_m2.get(grp, {})
        d_str = (
            f" (vs M²: R@10 {d['recall@10']:+.4f}, NDCG@10 {d['ndcg@10']:+.4f})"
            if d
            else ""
        )
        print(
            f"  LGBM [{grp.upper():4s}] | R@10={m['recall@10']:.4f} | "
            f"P@10={m['precision@10']:.4f} | NDCG@10={m['ndcg@10']:.4f} | "
            f"MAP@10={m['map@10']:.4f}{d_str}"
        )
    print(f"Saved Stage 2 report to: {report_path} ({report['timings_sec']['total']}s)")
    return report
