"""Phase 2 (Step 2C) — Final Retrain (train + val) & Test Evaluation + Ablation Study.

Evaluates the complete proposed Two-Stage v2 system (`M² + ALS + Item-CF + Pop`
-> 44-feature LightGBM LambdaRank retrained on combined `train + val`) once on
the untouched external ground truth (`final_groundtruth.pkl`, Feb 2025, 644,970
users), alongside a comprehensive Ablation & Baseline comparison table:

  1. Pop 30d (Baseline 0 — single-stage popularity)
  2. POEP (Baseline 0.5 — personal order frequency)
  3. Item-CF 180d (single-stage co-occurrence)
  4. ALS (single-stage matrix factorization)
  5. M²-gp²t (Paper baseline — M² alone, single-stage)
  6. LightGBM Only — No M² (Stage 1 & Stage 2 completely without M²)
  7. Two-Stage v2 — LightGBM without M² features (keeps Stage 1 M² candidates,
     drops all 5 `m2_*` features in Stage 2)
  8. Two-Stage v1 Baseline (M² + Pop, 19 features, Binary — reused from `stage2/`)
  9. Two-Stage v2 Full (M² + 4 sources + 44-feat LambdaRank Final Retrain)

All outputs are written under `doan_processed/final_test/` without modifying
Baseline v1 (`stage1/`, `stage2/`) or VAL v2 (`stage2_v2/`) artifacts.
"""

from __future__ import annotations

import gc
import json
import pickle
import time
from typing import Any, Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd

from .candidates import _eval_ranked_lists
from .config import (
    FinalTestConfig,
    PathConfig,
    SplitConfig,
    Stage1V2Config,
    Stage2Config,
    Stage2V2Config,
)
from .features import FEATURE_COLS as FEATURE_COLS_V1
from .features import build_features_for_split, downsample_train_candidates
from .features_v2 import (
    CATEGORICAL_FEATURES_V2,
    FEATURE_COLS_V2,
    build_features_v2_for_split,
)
from .ranker import _extract_topk_per_user
from .stage1_v2 import run_stage1_v2_for_split

M2_FEATURE_NAMES: List[str] = [f for f in FEATURE_COLS_V2 if f.startswith("m2_")]
NO_M2_FEATURES: List[str] = [f for f in FEATURE_COLS_V2 if not f.startswith("m2_")]
NO_M2_CATEGORICAL: List[str] = [c for c in CATEGORICAL_FEATURES_V2 if c in NO_M2_FEATURES]


def _predict_in_chunks(
    model: Any,
    df: pd.DataFrame,
    feature_cols: List[str],
    chunk_size: int = 5_000_000,
) -> np.ndarray:
    """Predict scores in memory-friendly chunks for Booster or LGBMRanker."""
    n = len(df)
    preds = np.empty(n, dtype=np.float32)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        preds[start:end] = np.asarray(
            model.predict(df.iloc[start:end][feature_cols]), dtype=np.float32
        )
    return preds


def _prepare_combined_grouped_train_val(
    train_df: pd.DataFrame,
    val_df_downsampled: pd.DataFrame,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Combine `train` (T12) and downsampled `val` (T01) with distinct (split, user) groups.

    Using `group_key = customer_id * 2 + split_id` guarantees that a customer who
    bought in both T12 and T01 forms TWO separate monthly ranking queries rather
    than merging two different months into one group.
    """
    t_df = train_df.copy()
    t_df["_gkey"] = t_df["customer_id"].to_numpy(dtype=np.int64) * 2
    v_df = val_df_downsampled.copy()
    v_df["_gkey"] = v_df["customer_id"].to_numpy(dtype=np.int64) * 2 + 1

    combined = pd.concat([t_df, v_df], ignore_index=True)
    del t_df, v_df
    gc.collect()

    combined = combined.sort_values("_gkey", kind="mergesort")
    grp_pos = combined.groupby("_gkey", sort=False)["label"].transform("sum")
    combined = combined.loc[grp_pos > 0]
    group_sizes = combined.groupby("_gkey", sort=False).size().to_numpy(dtype=np.int32)
    combined = combined.drop(columns=["_gkey"])
    return combined, group_sizes


def _fit_locked_lambdarank(
    df_grouped: pd.DataFrame,
    group_sizes: np.ndarray,
    feature_cols: List[str],
    cat_cols: List[str],
    cfg: FinalTestConfig,
) -> Tuple[lgb.LGBMRanker, float]:
    """Train LGBMRanker with locked `n_estimators` (no val_es overhead)."""
    t0 = time.time()
    ranker = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        eval_at=[10],
        lambdarank_truncation_level=10,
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
    ranker.fit(
        df_grouped[feature_cols],
        df_grouped["label"].to_numpy(dtype=np.int8),
        group=group_sizes,
        categorical_feature=cat_cols,
    )
    return ranker, round(time.time() - t0, 2)


def _extract_feature_importance(model: Any, feature_cols: List[str]) -> List[Dict[str, Any]]:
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
            for feat, g, s in zip(feature_cols, imp_gain, imp_split)
        ],
        key=lambda x: x["gain"],
        reverse=True,
    )


def _compute_delta(
    target_metrics: Dict[str, Any], ref_metrics: Dict[str, Any]
) -> Dict[str, Dict[str, float]]:
    """Compute absolute and relative (%) delta across ALL/WARM/COLD segments."""
    out: Dict[str, Dict[str, float]] = {}
    for seg in ("all", "warm", "cold"):
        if seg not in target_metrics or seg not in ref_metrics:
            continue
        out[seg] = {}
        for k in ("recall@10", "precision@10", "ndcg@10", "map@10"):
            if k in target_metrics[seg] and k in ref_metrics[seg]:
                diff = float(target_metrics[seg][k] - ref_metrics[seg][k])
                base = float(ref_metrics[seg][k])
                out[seg][k] = round(diff, 5)
                out[seg][f"{k}_pct"] = round(diff / base * 100.0, 2) if base > 0 else 0.0
    return out


def _evaluate_v1_baseline_on_test(
    paths: PathConfig,
    split_cfg: SplitConfig,
    cfg: FinalTestConfig,
    test_labels: pd.DataFrame,
    pop_items: np.ndarray,
    warm_set: set,
) -> Optional[Dict[str, Any]]:
    """Evaluate already-trained Baseline v1 LightGBM model on 100% TEST (zero training)."""
    v1_model_path = paths.stage2_dir / "lgbm_baseline_v1.txt"
    v1_test_cand_path = paths.stage1_dir / "test_candidates.parquet"
    if not (v1_model_path.exists() and v1_test_cand_path.exists()):
        print(
            f"[Final Test — v1 Baseline] Skipped (missing {v1_model_path.name} or "
            f"{v1_test_cand_path.name})."
        )
        return None

    print("\n[Final Test — v1 Baseline] Scoring saved Baseline v1 LightGBM on 100% TEST...")
    t0 = time.time()
    v1_test_df, _ = build_features_for_split(
        "test",
        paths=paths,
        split_cfg=split_cfg,
        stage2_cfg=Stage2Config(),
        downsample_train=False,
        save_parquet=False,
    )
    booster = lgb.Booster(model_file=str(v1_model_path))
    preds = _predict_in_chunks(
        booster, v1_test_df, FEATURE_COLS_V1, chunk_size=cfg.predict_chunk_size
    )
    recs, _ = _extract_topk_per_user(
        v1_test_df["customer_id"].to_numpy(dtype=np.int32),
        v1_test_df["item_idx"].to_numpy(dtype=np.int32),
        preds,
        top_k=12,
    )
    metrics = _eval_ranked_lists(test_labels, recs, pop_items, warm_set, ks=(10, 12))
    elapsed = round(time.time() - t0, 2)
    print(
        f"  [Baseline v1 on TEST] ALL R@10={metrics['all']['recall@10']:.4f} | "
        f"NDCG@10={metrics['all']['ndcg@10']:.4f} | "
        f"WARM R@10={metrics['warm']['recall@10']:.4f} | "
        f"COLD R@10={metrics['cold']['recall@10']:.4f} ({elapsed}s)"
    )
    del v1_test_df, booster, preds, recs
    gc.collect()
    return {"metrics": metrics, "elapsed_sec": elapsed}


def run_final_test_evaluation(
    paths: Optional[PathConfig] = None,
    split_cfg: Optional[SplitConfig] = None,
    stage1_v2_cfg: Optional[Stage1V2Config] = None,
    stage2_v2_cfg: Optional[Stage2V2Config] = None,
    cfg: Optional[FinalTestConfig] = None,
    rebuild_stage1_test: bool = False,
    rebuild_test_features: bool = False,
) -> Dict[str, Any]:
    """Execute Step 2C: Stage 1 v2 (test) -> 44 Features -> Final Retrain -> Test & Ablation."""
    paths = paths or PathConfig()
    split_cfg = split_cfg or SplitConfig()
    stage1_v2_cfg = stage1_v2_cfg or Stage1V2Config()
    stage2_v2_cfg = stage2_v2_cfg or Stage2V2Config()
    cfg = cfg or FinalTestConfig()
    paths.ensure_dirs()

    t_total = time.time()
    print("\n================ STEP 2C: FINAL RETRAIN & TEST EVALUATION (FEB 2025) ================")

    # --- Step 1: Ensure Stage 1 v2 candidates for TEST exist (with evaluation on test_labels) ---
    test_cand_path = paths.stage1_v2_dir / "test_candidates.parquet"
    test_s1_v2_report_path = paths.stage1_v2_dir / "test_stage1_v2_report.json"
    need_s1_v2 = rebuild_stage1_test or not (test_cand_path.exists() and test_s1_v2_report_path.exists())
    if not need_s1_v2:
        s1_v2_test_report = json.loads(test_s1_v2_report_path.read_text(encoding="utf-8"))
        if "source_als_top30" not in s1_v2_test_report.get("benchmarks", {}):
            need_s1_v2 = True
    if need_s1_v2:
        s1_v2_test_report = run_stage1_v2_for_split(
            "test",
            paths=paths,
            split_cfg=split_cfg,
            cfg=stage1_v2_cfg,
            evaluate_labels=True,
        )
    else:
        print(f"[Final Test] Reusing existing Stage 1 v2 TEST candidates: {test_cand_path.name}")

    # --- Step 2: Build or load 44 v2 features for TEST (strictly <= 20250131) ---
    test_feat_path = paths.stage2_v2_dir / "test_features.parquet"
    if rebuild_test_features or not test_feat_path.exists():
        test_df, test_feat_stats = build_features_v2_for_split(
            "test",
            paths=paths,
            split_cfg=split_cfg,
            cfg=stage2_v2_cfg,
            downsample_train=False,
            save_parquet=True,
        )
    else:
        print(f"[Final Test] Loading cached TEST features: {test_feat_path.name}")
        test_df = pd.read_parquet(test_feat_path)
        test_feat_stats = {"loaded_from_cache": True, "n_rows": int(len(test_df))}

    # Reference TEST ground-truth labels & warm/cold mask
    test_labels = pd.read_parquet(paths.splits_dir / "test_labels.parquet")
    test_pop = pd.read_parquet(paths.stage1_v2_dir / "test_pop30d.parquet")
    test_alpha = pd.read_parquet(paths.stage1_v2_dir / "test_user_alpha.parquet")
    warm_set = set(test_alpha["customer_id"].astype(int).tolist())
    pop_items = test_pop["item_idx"].to_numpy(dtype=np.int32)

    # --- Step 3: Load cached train & val features and combine for Final Retrain ---
    train_feat_path = paths.stage2_v2_dir / "train_features.parquet"
    val_feat_path = paths.stage2_v2_dir / "val_features.parquet"
    if not train_feat_path.exists() or not val_feat_path.exists():
        raise FileNotFoundError(
            f"Missing cached train/val v2 features under {paths.stage2_v2_dir}. "
            "Run Notebook 05 (Stage 2 v2) first."
        )

    print("\n[Final Retrain] Loading cached TRAIN & VAL v2 features to build combined train+val...")
    train_df = pd.read_parquet(train_feat_path)
    val_full_df = pd.read_parquet(val_feat_path)
    val_ds_df, val_ds_stats = downsample_train_candidates(
        val_full_df, neg_per_pos=cfg.val_neg_per_pos, seed=cfg.seed
    )
    del val_full_df
    gc.collect()
    print(
        f"[Final Retrain] Downsampled VAL negatives: {val_ds_stats['raw_rows']:,} -> "
        f"{val_ds_stats['kept_rows']:,} rows (pos={val_ds_stats['pos_rows']:,}, "
        f"ratio={cfg.val_neg_per_pos}:1)"
    )

    combined_df, combined_groups = _prepare_combined_grouped_train_val(train_df, val_ds_df)
    del train_df, val_ds_df
    gc.collect()
    print(
        f"[Final Retrain] Combined train+val grouped matrix: {len(combined_df):,} rows "
        f"({len(combined_groups):,} user-month queries) | locked trees={cfg.n_estimators}"
    )

    # --- Model 1: Full Two-Stage v2 Final Retrain (44 features, LambdaRank) ---
    print("\n[Final Retrain — FULL v2 (44 features)] Training LambdaRank (no val_es)...")
    full_ranker, full_fit_sec = _fit_locked_lambdarank(
        combined_df, combined_groups, FEATURE_COLS_V2, CATEGORICAL_FEATURES_V2, cfg
    )
    full_ranker.booster_.save_model(str(paths.final_test_dir / "lgbm_v2_lambdarank_final.txt"))
    with open(paths.final_test_dir / "lgbm_v2_lambdarank_final.pkl", "wb") as f:
        pickle.dump(full_ranker, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"[Final Retrain — FULL v2] Predicting on 100% TEST ({len(test_df):,} rows)...")
    t_pred = time.time()
    full_preds = _predict_in_chunks(
        full_ranker, test_df, FEATURE_COLS_V2, chunk_size=cfg.predict_chunk_size
    )
    full_pred_sec = round(time.time() - t_pred, 2)

    recs_full, top12_full = _extract_topk_per_user(
        test_df["customer_id"].to_numpy(dtype=np.int32),
        test_df["item_idx"].to_numpy(dtype=np.int32),
        full_preds,
        top_k=12,
    )
    full_metrics = _eval_ranked_lists(test_labels, recs_full, pop_items, warm_set, ks=(10, 12))
    top12_full.to_parquet(
        paths.final_test_dir / "test_top12_final.parquet",
        index=False,
        compression=cfg.parquet_compression,
    )
    full_fi = _extract_feature_importance(full_ranker, FEATURE_COLS_V2)
    print(
        f"  [FULL Two-Stage v2] ALL R@10={full_metrics['all']['recall@10']:.4f} | "
        f"NDCG@10={full_metrics['all']['ndcg@10']:.4f} | "
        f"MAP@10={full_metrics['all']['map@10']:.4f} | "
        f"WARM R@10={full_metrics['warm']['recall@10']:.4f} | "
        f"COLD R@10={full_metrics['cold']['recall@10']:.4f} "
        f"(fit={full_fit_sec}s, pred={full_pred_sec}s)"
    )
    del full_ranker, recs_full, top12_full
    gc.collect()

    # --- Model 2: Ablation Study — LightGBM WITHOUT M² (39 features) ---
    ablation_no_m2_feat_metrics: Optional[Dict[str, Any]] = None
    ablation_lgbm_only_metrics: Optional[Dict[str, Any]] = None
    no_m2_fit_sec: Optional[float] = None
    no_m2_pred_sec: Optional[float] = None
    no_m2_preds: Optional[np.ndarray] = None

    if cfg.run_no_m2_ablation:
        print(
            f"\n[Ablation — NO M² ({len(NO_M2_FEATURES)} features, dropped {M2_FEATURE_NAMES})] "
            "Training LambdaRank on same train+val..."
        )
        no_m2_ranker, no_m2_fit_sec = _fit_locked_lambdarank(
            combined_df, combined_groups, NO_M2_FEATURES, NO_M2_CATEGORICAL, cfg
        )
        no_m2_ranker.booster_.save_model(
            str(paths.final_test_dir / "lgbm_v2_no_m2_ablation.txt")
        )

        print(f"[Ablation — NO M²] Predicting on 100% TEST ({len(test_df):,} rows)...")
        t_pred = time.time()
        no_m2_preds = _predict_in_chunks(
            no_m2_ranker, test_df, NO_M2_FEATURES, chunk_size=cfg.predict_chunk_size
        )
        no_m2_pred_sec = round(time.time() - t_pred, 2)

        # Ablation A: No M² features in Stage 2 (keeps full 4-source pool)
        recs_no_m2_feat, _ = _extract_topk_per_user(
            test_df["customer_id"].to_numpy(dtype=np.int32),
            test_df["item_idx"].to_numpy(dtype=np.int32),
            no_m2_preds,
            top_k=12,
        )
        ablation_no_m2_feat_metrics = _eval_ranked_lists(
            test_labels, recs_no_m2_feat, pop_items, warm_set, ks=(10, 12)
        )
        print(
            f"  [Ablation A — LGBM no-M² feats] ALL R@10={ablation_no_m2_feat_metrics['all']['recall@10']:.4f} | "
            f"NDCG@10={ablation_no_m2_feat_metrics['all']['ndcg@10']:.4f} | "
            f"WARM R@10={ablation_no_m2_feat_metrics['warm']['recall@10']:.4f} | "
            f"COLD R@10={ablation_no_m2_feat_metrics['cold']['recall@10']:.4f} "
            f"(fit={no_m2_fit_sec}s, pred={no_m2_pred_sec}s)"
        )

        # Ablation B: Pure LightGBM WITHOUT M² in EITHER Stage 1 OR Stage 2
        # Drop candidates that came exclusively from M² (not in ALS, Item-CF, Global/Local Pop).
        non_m2_mask = (
            (test_df["als_rank"].to_numpy(dtype=np.int16) >= 0)
            | (test_df["itemcf_rank"].to_numpy(dtype=np.int16) >= 0)
            | (test_df["pop_rank_30d"].to_numpy(dtype=np.int16) >= 0)
            | (test_df["loc_pop_rank_30d"].to_numpy(dtype=np.int16) >= 0)
        )
        recs_lgbm_only, _ = _extract_topk_per_user(
            test_df["customer_id"].to_numpy(dtype=np.int32)[non_m2_mask],
            test_df["item_idx"].to_numpy(dtype=np.int32)[non_m2_mask],
            no_m2_preds[non_m2_mask],
            top_k=12,
        )
        ablation_lgbm_only_metrics = _eval_ranked_lists(
            test_labels, recs_lgbm_only, pop_items, warm_set, ks=(10, 12)
        )
        print(
            f"  [Ablation B — Pure LGBM (Zero M²)] ALL R@10={ablation_lgbm_only_metrics['all']['recall@10']:.4f} | "
            f"NDCG@10={ablation_lgbm_only_metrics['all']['ndcg@10']:.4f} | "
            f"WARM R@10={ablation_lgbm_only_metrics['warm']['recall@10']:.4f} | "
            f"COLD R@10={ablation_lgbm_only_metrics['cold']['recall@10']:.4f}"
        )
        del no_m2_ranker, recs_no_m2_feat, recs_lgbm_only
        gc.collect()

    del combined_df, combined_groups
    gc.collect()

    # Save sample test users comparing M² rank vs No-M² LGBM vs Full Two-Stage v2
    sample_users = test_labels.loc[test_labels["n_items"] >= 3, "customer_id"].head(50).to_numpy()
    if len(sample_users) == 0:
        sample_users = test_labels["customer_id"].head(50).to_numpy()
    sample_mask = np.isin(test_df["customer_id"].to_numpy(dtype=np.int32), sample_users)
    sample_cols = [
        "customer_id",
        "item_idx",
        "m2_rank",
        "als_rank",
        "itemcf_rank",
        "pop_rank_30d",
        "num_sources",
        "ui_buy_count",
        "ui_days_since_last",
        "ui_recency_over_interval",
        "ub_buy_count",
        "uc2_buy_count",
        "item_price",
    ]
    if "label" in test_df.columns:
        sample_cols.append("label")
    sample_df = test_df.loc[sample_mask, sample_cols].copy()
    sample_df["full_v2_score"] = full_preds[sample_mask]
    sample_df["full_v2_rank"] = (
        sample_df.groupby("customer_id")["full_v2_score"]
        .rank(ascending=False, method="first")
        .astype(np.int16)
    )
    if no_m2_preds is not None:
        sample_df["no_m2_score"] = no_m2_preds[sample_mask]
        sample_df["no_m2_rank"] = (
            sample_df.groupby("customer_id")["no_m2_score"]
            .rank(ascending=False, method="first")
            .astype(np.int16)
        )
    sample_path = paths.final_test_dir / "test_rerank_sample.parquet"
    sample_df.to_parquet(sample_path, index=False, compression=cfg.parquet_compression)

    # --- Single-stage baselines on TEST (computed directly if stage1 test report skipped labels) ---
    s1_v1_test_path = paths.stage1_dir / "test_stage1_report.json"
    s1_v1 = (
        json.loads(s1_v1_test_path.read_text(encoding="utf-8"))
        if s1_v1_test_path.exists()
        else {}
    )
    benchmarks: Dict[str, Any] = {}
    for key in ("baseline_0_pop30d", "baseline_05_poep", "baseline_1_m2"):
        if key in s1_v1:
            benchmarks[key] = s1_v1[key]

    if "baseline_0_pop30d" not in benchmarks:
        benchmarks["baseline_0_pop30d"] = _eval_ranked_lists(
            test_labels, {}, pop_items, warm_set, ks=(10, 12)
        )
    if "baseline_05_poep" not in benchmarks:
        poep_mask = test_df["m2_p_ugp"].to_numpy(dtype=np.float32) > 0
        recs_poep, _ = _extract_topk_per_user(
            test_df["customer_id"].to_numpy(dtype=np.int32)[poep_mask],
            test_df["item_idx"].to_numpy(dtype=np.int32)[poep_mask],
            test_df["m2_p_ugp"].to_numpy(dtype=np.float32)[poep_mask],
            top_k=12,
        )
        benchmarks["baseline_05_poep"] = _eval_ranked_lists(
            test_labels, recs_poep, pop_items, warm_set, ks=(10, 12)
        )
        del recs_poep
    s1_v2_bm = s1_v2_test_report.get("benchmarks", {})
    if "baseline_1_m2" not in benchmarks:
        if "source_m2_top80" in s1_v2_bm:
            benchmarks["baseline_1_m2"] = s1_v2_bm["source_m2_top80"]
        else:
            m2_mask = test_df["m2_rank"].to_numpy(dtype=np.int16) >= 0
            recs_m2, _ = _extract_topk_per_user(
                test_df["customer_id"].to_numpy(dtype=np.int32)[m2_mask],
                test_df["item_idx"].to_numpy(dtype=np.int32)[m2_mask],
                test_df["m2_r_hat"].to_numpy(dtype=np.float32)[m2_mask],
                top_k=12,
            )
            benchmarks["baseline_1_m2"] = _eval_ranked_lists(
                test_labels, recs_m2, pop_items, warm_set, ks=(10, 12)
            )
            del recs_m2

    del test_df, full_preds, no_m2_preds
    gc.collect()

    # --- Model 3: Evaluate saved Baseline v1 LightGBM on 100% TEST ---
    v1_test_res = None
    if cfg.run_v1_test_eval:
        v1_test_res = _evaluate_v1_baseline_on_test(
            paths, split_cfg, cfg, test_labels, pop_items, warm_set
        )

    # --- Step 4: Assemble complete TEST Comparison & Ablation Table ---
    for src_key, dst_key in [
        ("source_als_top30", "stage1_v2_als_top30"),
        ("source_itemcf_top30", "stage1_v2_itemcf_top30"),
        ("source_m2_top80", "stage1_v2_m2_top80"),
    ]:
        if src_key in s1_v2_bm:
            benchmarks[dst_key] = s1_v2_bm[src_key]

    if ablation_lgbm_only_metrics is not None:
        benchmarks["ablation_lgbm_only_no_m2"] = ablation_lgbm_only_metrics
    if ablation_no_m2_feat_metrics is not None:
        benchmarks["ablation_lgbm_no_m2_features"] = ablation_no_m2_feat_metrics
    if v1_test_res is not None:
        benchmarks["baseline_v1_two_stage"] = v1_test_res["metrics"]
    benchmarks["final_v2_two_stage_lambdarank"] = full_metrics

    ablation_deltas: Dict[str, Any] = {}
    if "baseline_1_m2" in benchmarks:
        ablation_deltas["full_v2_vs_m2_only"] = _compute_delta(
            full_metrics, benchmarks["baseline_1_m2"]
        )
    if "ablation_lgbm_only_no_m2" in benchmarks:
        ablation_deltas["full_v2_vs_lgbm_only_no_m2"] = _compute_delta(
            full_metrics, benchmarks["ablation_lgbm_only_no_m2"]
        )
    if "ablation_lgbm_no_m2_features" in benchmarks:
        ablation_deltas["full_v2_vs_lgbm_no_m2_features"] = _compute_delta(
            full_metrics, benchmarks["ablation_lgbm_no_m2_features"]
        )
    if "baseline_v1_two_stage" in benchmarks:
        ablation_deltas["full_v2_vs_v1_two_stage"] = _compute_delta(
            full_metrics, benchmarks["baseline_v1_two_stage"]
        )

    total_sec = round(time.time() - t_total, 2)
    report: Dict[str, Any] = {
        "split": "test",
        "groundtruth": "final_groundtruth.pkl (Feb 2025)",
        "n_test_users": int(len(test_labels)),
        "n_warm_users": int(sum(int(u) in warm_set for u in test_labels["customer_id"])),
        "n_cold_users": int(sum(int(u) not in warm_set for u in test_labels["customer_id"])),
        "final_test_config": {
            "n_estimators": cfg.n_estimators,
            "learning_rate": cfg.learning_rate,
            "num_leaves": cfg.num_leaves,
            "min_child_samples": cfg.min_child_samples,
            "val_neg_per_pos": cfg.val_neg_per_pos,
            "n_features_full": len(FEATURE_COLS_V2),
            "n_features_no_m2": len(NO_M2_FEATURES),
            "dropped_m2_features": M2_FEATURE_NAMES,
        },
        "stage1_v2_test_pool": s1_v2_bm.get("stage1_v2_merged_pool", {}),
        "test_feature_stats": test_feat_stats,
        "timings_sec": {
            "full_v2_fit": full_fit_sec,
            "full_v2_predict": full_pred_sec,
            "no_m2_ablation_fit": no_m2_fit_sec,
            "no_m2_ablation_predict": no_m2_pred_sec,
            "v1_test_eval": v1_test_res["elapsed_sec"] if v1_test_res else None,
            "total": total_sec,
        },
        "benchmarks_test": benchmarks,
        "ablation_deltas": ablation_deltas,
        "feature_importance_final": full_fi,
        "artifacts": {
            "final_model_txt": str(paths.final_test_dir / "lgbm_v2_lambdarank_final.txt"),
            "test_top12_final": str(paths.final_test_dir / "test_top12_final.parquet"),
            "test_rerank_sample": str(sample_path),
        },
    }

    report_path = paths.final_test_dir / "final_test_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\n=== FINAL TEST EVALUATION COMPLETE ({total_sec}s) ===")
    for label, delta_key in [
        ("vs M²-gp²t Only (Paper)", "full_v2_vs_m2_only"),
        ("vs Pure LightGBM (Zero M²)", "full_v2_vs_lgbm_only_no_m2"),
        ("vs Baseline v1 Two-Stage", "full_v2_vs_v1_two_stage"),
    ]:
        if delta_key in ablation_deltas:
            d = ablation_deltas[delta_key]["all"]
            print(
                f"  Full Two-Stage v2 {label:28s}: "
                f"R@10 {d['recall@10']:+.4f} ({d['recall@10_pct']:+.2f}%) | "
                f"NDCG@10 {d['ndcg@10']:+.4f} ({d['ndcg@10_pct']:+.2f}%) | "
                f"MAP@10 {d['map@10']:+.4f} ({d['map@10_pct']:+.2f}%)"
            )
    print(f"Saved Final Test Report to: {report_path}")
    return report
