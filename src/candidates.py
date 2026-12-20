"""Step 3 — Stage 1 Candidate Generation & Global Monitoring.

Baseline v1 combines two complementary candidate sources:
  1. M²-gp²t (Top-50 per warm user, with decomposed r_hat, p, s, alpha)
  2. Popularity 30d (Top-50 most-bought items in the last 30 days before cutoff)

Also evaluates Baseline 0 (Pop 30d), Baseline 0.5 (POEP / UGP only),
Baseline 1 (M²-gp²t + Pop fallback), and Stage 1 Merged Recall@50/100
with Warm vs Cold-start breakdown, source hit contribution, catalog coverage,
and learned Gate-alpha diagnostics.
"""

from __future__ import annotations

import json
import pickle
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from scipy import sparse

from .config import PathConfig, SplitConfig, Stage1Config
from .m2_model import (
    build_inference_matrices,
    score_m2_topk,
    train_m2_model,
)
from .split import get_history


def _subtract_days_date_key(date_key: int, days: int) -> int:
    dt = datetime.strptime(str(int(date_key)), "%Y%m%d")
    return int((dt - timedelta(days=days)).strftime("%Y%m%d"))


def compute_popularity_30d(
    hist: pd.DataFrame,
    cutoff_date: int,
    window_days: int = 30,
    top_k: int = 50,
) -> pd.DataFrame:
    """Rank items by unique buyers in [cutoff_date - (window_days - 1), cutoff_date]."""
    start_key = _subtract_days_date_key(cutoff_date, window_days - 1)
    recent = hist.loc[(hist["date_key"] >= start_key) & (hist["date_key"] <= cutoff_date)]
    if recent.empty:
        recent = hist

    pop = (
        recent.groupby("item_idx", sort=False)
        .agg(
            pop_n_users=("customer_id", "nunique"),
            pop_n_rows=("customer_id", "size"),
        )
        .reset_index()
        .sort_values(["pop_n_users", "pop_n_rows"], ascending=[False, False])
        .head(top_k)
        .reset_index(drop=True)
    )
    pop["item_idx"] = pop["item_idx"].astype(np.int32)
    pop["pop_n_users"] = pop["pop_n_users"].astype(np.int32)
    pop["pop_n_rows"] = pop["pop_n_rows"].astype(np.int32)
    pop["pop_rank_30d"] = np.arange(1, len(pop) + 1, dtype=np.int16)
    return pop


def merge_candidates(
    target_customers: np.ndarray,
    m2_df: pd.DataFrame,
    pop_df: pd.DataFrame,
    user_alpha_df: pd.DataFrame,
) -> pd.DataFrame:
    """Union M² Top-K and Popularity 30d Top-K candidates per target customer."""
    users = np.unique(np.asarray(target_customers, dtype=np.int32))
    pop_items = pop_df["item_idx"].to_numpy(dtype=np.int32)
    pop_ranks = pop_df["pop_rank_30d"].to_numpy(dtype=np.int16)
    k_pop = len(pop_items)

    # Expand Pop30d to all target users
    pop_cands = pd.DataFrame(
        {
            "customer_id": np.repeat(users, k_pop).astype(np.int32),
            "item_idx": np.tile(pop_items, len(users)).astype(np.int32),
            "pop_rank_30d": np.tile(pop_ranks, len(users)).astype(np.int16),
            "from_pop": np.ones(len(users) * k_pop, dtype=np.int8),
        }
    )

    if m2_df.empty:
        merged = pop_cands
        merged["m2_r_hat"] = np.float32(0.0)
        merged["m2_p_ugp"] = np.float32(0.0)
        merged["m2_s_tpi"] = np.float32(0.0)
        merged["m2_alpha"] = np.float32(np.nan)
        merged["m2_rank"] = np.int16(-1)
        merged["from_m2"] = np.int8(0)
    else:
        m2_part = m2_df.copy()
        m2_part["from_m2"] = np.int8(1)

        # Outer merge on (customer_id, item_idx)
        merged = m2_part.merge(
            pop_cands, on=["customer_id", "item_idx"], how="outer", sort=False
        )
        merged["from_m2"] = merged["from_m2"].fillna(0).astype(np.int8)
        merged["from_pop"] = merged["from_pop"].fillna(0).astype(np.int8)
        merged["m2_rank"] = merged["m2_rank"].fillna(-1).astype(np.int16)
        merged["pop_rank_30d"] = merged["pop_rank_30d"].fillna(-1).astype(np.int16)
        for col in ("m2_r_hat", "m2_p_ugp", "m2_s_tpi"):
            merged[col] = merged[col].fillna(0.0).astype(np.float32)

        # Fill user-level m2_alpha for Pop-only candidates of warm users (NaN for cold users)
        if not user_alpha_df.empty:
            alpha_map = user_alpha_df.set_index("customer_id")["m2_alpha"]
            missing_alpha = merged["m2_alpha"].isna()
            merged.loc[missing_alpha, "m2_alpha"] = merged.loc[
                missing_alpha, "customer_id"
            ].map(alpha_map)
        merged["m2_alpha"] = merged["m2_alpha"].astype(np.float32)

    merged["customer_id"] = merged["customer_id"].astype(np.int32)
    merged["item_idx"] = merged["item_idx"].astype(np.int32)
    return merged[
        [
            "customer_id",
            "item_idx",
            "m2_r_hat",
            "m2_p_ugp",
            "m2_s_tpi",
            "m2_alpha",
            "m2_rank",
            "pop_rank_30d",
            "from_m2",
            "from_pop",
        ]
    ]


def attach_binary_labels(candidates: pd.DataFrame, labels_df: pd.DataFrame) -> pd.DataFrame:
    """Attach `label` (int8: 1 if bought in target month, else 0) to candidates."""
    exploded = labels_df[["customer_id", "item_idx"]].explode("item_idx")
    exploded = exploded.loc[exploded["item_idx"].notna()].copy()
    exploded["customer_id"] = exploded["customer_id"].astype(np.int64)
    exploded["item_idx"] = exploded["item_idx"].astype(np.int64)
    exploded = exploded.loc[exploded["item_idx"] >= 0]

    stride = np.int64(
        max(
            int(candidates["item_idx"].max()) if not candidates.empty else 0,
            int(exploded["item_idx"].max()) if not exploded.empty else 0,
        )
        + 2
    )
    pos_keys = (
        exploded["customer_id"].to_numpy(dtype=np.int64) * stride
        + exploded["item_idx"].to_numpy(dtype=np.int64)
    )
    cand_keys = (
        candidates["customer_id"].to_numpy(dtype=np.int64) * stride
        + candidates["item_idx"].to_numpy(dtype=np.int64)
    )
    out = candidates.copy()
    out["label"] = np.isin(cand_keys, pos_keys).astype(np.int8)
    return out


def _build_poep_topk(
    warm_users: np.ndarray,
    P_inf: sparse.csr_matrix,
    pop_items: np.ndarray,
    top_k: int = 10,
) -> Dict[int, List[int]]:
    """Build Top-K recommendations for POEP (UGP frequency only + Pop30d fallback)."""
    pop_list = [int(x) for x in pop_items[:top_k]]
    poep_map: Dict[int, List[int]] = {}
    indptr = P_inf.indptr
    indices = P_inf.indices
    data = P_inf.data

    for i, cust_id in enumerate(warm_users):
        start, end = indptr[i], indptr[i + 1]
        if start == end:
            poep_map[int(cust_id)] = pop_list
            continue
        row_items = indices[start:end]
        row_scores = data[start:end]
        order = np.argsort(-row_scores)[:top_k]
        recs = [int(row_items[j]) for j in order]
        if len(recs) < top_k:
            seen = set(recs)
            for p_it in pop_list:
                if p_it not in seen:
                    recs.append(p_it)
                    seen.add(p_it)
                    if len(recs) == top_k:
                        break
        poep_map[int(cust_id)] = recs
    return poep_map


def _eval_ranked_lists(
    labels_df: pd.DataFrame,
    user_recs: Dict[int, Sequence[int]],
    default_recs: Sequence[int],
    warm_set: set[int],
    ks: Sequence[int] = (10, 50),
) -> Dict[str, Dict[str, float]]:
    """Compute Recall@K, Precision@K, NDCG@K, MAP@K for All / Warm / Cold users."""
    max_k = max(ks)
    discounts = 1.0 / np.log2(np.arange(2, max_k + 2, dtype=np.float64))
    cum_discounts = np.cumsum(discounts)

    def _empty_acc() -> Dict[str, float]:
        acc: Dict[str, float] = {"n_users": 0.0}
        for k in ks:
            acc[f"recall@{k}"] = 0.0
            acc[f"precision@{k}"] = 0.0
            acc[f"ndcg@{k}"] = 0.0
            acc[f"map@{k}"] = 0.0
        return acc

    accs = {"all": _empty_acc(), "warm": _empty_acc(), "cold": _empty_acc()}
    default_list = list(default_recs[:max_k])

    for cust_id, gt_list in zip(labels_df["customer_id"].tolist(), labels_df["item_idx"].tolist()):
        gt_set = {int(x) for x in gt_list if int(x) >= 0}
        n_gt = len(gt_set)
        if n_gt == 0:
            continue

        recs = user_recs.get(int(cust_id), default_list)
        if len(recs) < max_k:
            # Pad with default popular items without duplicates
            seen = set(recs)
            recs = list(recs) + [x for x in default_list if x not in seen]
            recs = recs[:max_k]

        hits = np.fromiter((1.0 if int(it) in gt_set else 0.0 for it in recs[:max_k]), dtype=np.float64)
        group = "warm" if int(cust_id) in warm_set else "cold"

        for bucket in (accs["all"], accs[group]):
            bucket["n_users"] += 1.0
            for k in ks:
                hk = hits[:k]
                n_hits = float(hk.sum())
                bucket[f"recall@{k}"] += n_hits / n_gt
                bucket[f"precision@{k}"] += n_hits / k
                if n_hits > 0.0:
                    m_len = len(hk)
                    dcg = float((hk * discounts[:m_len]).sum())
                    idcg = float(cum_discounts[min(n_gt, k) - 1])
                    bucket[f"ndcg@{k}"] += dcg / idcg
                    prec_at_i = np.cumsum(hk) / np.arange(1, m_len + 1, dtype=np.float64)
                    bucket[f"map@{k}"] += float((prec_at_i * hk).sum()) / min(n_gt, k)

    out: Dict[str, Dict[str, float]] = {}
    for group, acc in accs.items():
        n = max(acc["n_users"], 1.0)
        out[group] = {"n_users": int(acc["n_users"])}
        for k in ks:
            for m in ("recall", "precision", "ndcg", "map"):
                out[group][f"{m}@{k}"] = round(acc[f"{m}@{k}"] / n, 5)
    return out


def _eval_merged_candidate_pool(
    candidates: pd.DataFrame,
    labels_df: pd.DataFrame,
    warm_set: set[int],
    n_catalog_items: int,
) -> Dict[str, Any]:
    """Compute Stage 1 union pool Recall, HitRate, imbalance, source hits, coverage."""
    gt_counts = labels_df.set_index("customer_id")["n_items"].astype(np.float64)
    user_hits = candidates.groupby("customer_id", sort=False)["label"].sum()
    user_cands = candidates.groupby("customer_id", sort=False)["label"].size()

    eval_df = pd.DataFrame({"n_gt": gt_counts}).join(
        pd.DataFrame({"n_hits": user_hits, "n_cands": user_cands}), how="left"
    )
    eval_df["n_hits"] = eval_df["n_hits"].fillna(0.0)
    eval_df["n_cands"] = eval_df["n_cands"].fillna(0.0)
    eval_df = eval_df.loc[eval_df["n_gt"] > 0]
    eval_df["recall"] = eval_df["n_hits"] / eval_df["n_gt"]
    eval_df["hit_any"] = (eval_df["n_hits"] > 0).astype(np.float64)
    eval_df["is_warm"] = eval_df.index.isin(warm_set)

    def _pool_stats(sub: pd.DataFrame) -> Dict[str, float]:
        if sub.empty:
            return {"n_users": 0, "pool_recall": 0.0, "hit_rate": 0.0, "avg_candidates": 0.0}
        return {
            "n_users": int(len(sub)),
            "pool_recall": round(float(sub["recall"].mean()), 5),
            "hit_rate": round(float(sub["hit_any"].mean()), 5),
            "avg_candidates": round(float(sub["n_cands"].mean()), 2),
        }

    # Source contribution on true positive hits
    pos_cands = candidates.loc[candidates["label"] == 1]
    n_pos = int(len(pos_cands))
    n_total = int(len(candidates))
    m2_only_hits = int(((pos_cands["from_m2"] == 1) & (pos_cands["from_pop"] == 0)).sum())
    pop_only_hits = int(((pos_cands["from_m2"] == 0) & (pos_cands["from_pop"] == 1)).sum())
    both_hits = int(((pos_cands["from_m2"] == 1) & (pos_cands["from_pop"] == 1)).sum())

    m2_unique_items = int(candidates.loc[candidates["from_m2"] == 1, "item_idx"].nunique())
    merged_unique_items = int(candidates["item_idx"].nunique())

    return {
        "all": _pool_stats(eval_df),
        "warm": _pool_stats(eval_df.loc[eval_df["is_warm"]]),
        "cold": _pool_stats(eval_df.loc[~eval_df["is_warm"]]),
        "total_candidate_rows": n_total,
        "positive_rows": n_pos,
        "positive_rate": round(n_pos / max(n_total, 1), 5),
        "neg_per_pos_ratio": round((n_total - n_pos) / max(n_pos, 1), 2),
        "source_hit_contribution": {
            "m2_only_hits": m2_only_hits,
            "pop_only_hits": pop_only_hits,
            "both_hits": both_hits,
            "m2_only_share": round(m2_only_hits / max(n_pos, 1), 4),
            "pop_only_share": round(pop_only_hits / max(n_pos, 1), 4),
            "both_share": round(both_hits / max(n_pos, 1), 4),
        },
        "catalog_coverage": {
            "m2_unique_items": m2_unique_items,
            "merged_unique_items": merged_unique_items,
            "total_catalog_items": int(n_catalog_items),
            "merged_coverage_rate": round(merged_unique_items / max(n_catalog_items, 1), 4),
        },
    }


def _summarize_alpha(user_alpha_df: pd.DataFrame) -> Dict[str, Any]:
    """Summarize learned Gate alpha globally and binned by user basket count."""
    if user_alpha_df.empty:
        return {}
    a = user_alpha_df["m2_alpha"].to_numpy(dtype=np.float64)
    quantiles = {str(q): round(float(np.quantile(a, q)), 4) for q in (0.1, 0.25, 0.5, 0.75, 0.9)}

    bins = [0, 1, 2, 5, 10, 20, 1_000_000]
    labels = ["1", "2", "3-5", "6-10", "11-20", "21+"]
    tmp = user_alpha_df.copy()
    tmp["basket_bin"] = pd.cut(tmp["user_n_baskets"], bins=bins, labels=labels)
    by_bin = (
        tmp.groupby("basket_bin", observed=False)["m2_alpha"]
        .agg(["count", "mean", "std"])
        .reset_index()
    )
    bin_records = [
        {
            "basket_bin": str(r["basket_bin"]),
            "n_users": int(r["count"]),
            "alpha_mean": round(float(r["mean"]), 4) if pd.notna(r["mean"]) else None,
            "alpha_std": round(float(r["std"]), 4) if pd.notna(r["std"]) else None,
        }
        for _, r in by_bin.iterrows()
    ]
    return {
        "n_warm_users": int(len(a)),
        "mean": round(float(a.mean()), 4),
        "std": round(float(a.std()), 4),
        "quantiles": quantiles,
        "by_basket_bin": bin_records,
    }


def run_stage1_for_split(
    split_name: str,
    paths: Optional[PathConfig] = None,
    split_cfg: Optional[SplitConfig] = None,
    stage1_cfg: Optional[Stage1Config] = None,
    device: Optional[torch.device] = None,
    evaluate_labels: Optional[bool] = None,
) -> Dict[str, Any]:
    """End-to-end Stage 1 for a single split: train M², score Top-K, merge Pop30d, evaluate."""
    paths = paths or PathConfig()
    split_cfg = split_cfg or SplitConfig()
    stage1_cfg = stage1_cfg or Stage1Config()
    paths.ensure_dirs()

    window = split_cfg.get(split_name)
    if evaluate_labels is None:
        evaluate_labels = split_name != "test"

    t_start = time.time()
    print(f"\n================ STAGE 1: SPLIT '{split_name.upper()}' ================")
    print(f"Input history: [{window.hist_start} -> {window.hist_end}]")

    purchases = pd.read_parquet(
        paths.purchases_clean_path, columns=["customer_id", "item_idx", "date_key"]
    )
    with open(paths.id_mappings_path, "rb") as f:
        id_mappings = pickle.load(f)
    n_items = int(id_mappings["n_items"])

    labels_path = paths.splits_dir / f"{split_name}_labels.parquet"
    labels_df = pd.read_parquet(labels_path)
    target_customers = labels_df["customer_id"].to_numpy(dtype=np.int32)

    hist = get_history(purchases, split_name, split_cfg)
    del purchases

    # 1. Train M²-gp²t strictly on `hist`
    ckpt_path = paths.stage1_dir / f"m2_{split_name}.pt"
    model, m2_history = train_m2_model(
        hist=hist,
        n_items=n_items,
        cfg=stage1_cfg,
        device=device,
        checkpoint_path=ckpt_path,
    )

    # 2. Score M² Top-K for warm target users
    print(f"[{split_name}] Building inference matrices & scoring M² Top-{stage1_cfg.m2_top_k}...")
    warm_users, P_inf, G_inf, user_n_baskets = build_inference_matrices(
        hist=hist,
        target_customers=target_customers,
        n_items=n_items,
        gamma=stage1_cfg.gamma,
    )
    m2_df, user_alpha_df = score_m2_topk(
        model=model,
        warm_users=warm_users,
        P_inf=P_inf,
        G_inf=G_inf,
        user_n_baskets=user_n_baskets,
        top_k=stage1_cfg.m2_top_k,
        batch_size=stage1_cfg.infer_batch_size,
        device=device,
    )

    # 3. Compute Popularity 30d strictly on [cutoff - 29d, cutoff]
    print(f"[{split_name}] Computing Popularity {stage1_cfg.pop_window_days}d Top-{stage1_cfg.pop_top_k}...")
    pop_df = compute_popularity_30d(
        hist=hist,
        cutoff_date=window.cutoff_date,
        window_days=stage1_cfg.pop_window_days,
        top_k=stage1_cfg.pop_top_k,
    )
    del hist

    # 4. Merge candidates (M² Top-50 union Pop30d Top-50)
    print(f"[{split_name}] Merging M² + Pop30d candidates...")
    candidates = merge_candidates(
        target_customers=target_customers,
        m2_df=m2_df,
        pop_df=pop_df,
        user_alpha_df=user_alpha_df,
    )
    if evaluate_labels:
        candidates = attach_binary_labels(candidates, labels_df)

    # 5. Save Stage 1 artifacts
    cand_path = paths.stage1_dir / f"{split_name}_candidates.parquet"
    alpha_path = paths.stage1_dir / f"{split_name}_user_alpha.parquet"
    pop_path = paths.stage1_dir / f"{split_name}_pop30d.parquet"

    candidates.to_parquet(cand_path, index=False, compression=stage1_cfg.parquet_compression)
    user_alpha_df.to_parquet(alpha_path, index=False, compression=stage1_cfg.parquet_compression)
    pop_df.to_parquet(pop_path, index=False, compression=stage1_cfg.parquet_compression)

    report: Dict[str, Any] = {
        "split": split_name,
        "input_period": f"{window.hist_start} -> {window.hist_end}",
        "m2_config": {
            "hidden_dim": stage1_cfg.hidden_dim,
            "gamma": stage1_cfg.gamma,
            "lr": stage1_cfg.lr,
            "weight_decay": stage1_cfg.weight_decay,
            "m2_top_k": stage1_cfg.m2_top_k,
            "pop_top_k": stage1_cfg.pop_top_k,
        },
        "m2_train_history": m2_history,
        "alpha_summary": _summarize_alpha(user_alpha_df),
        "artifacts": {
            "checkpoint": str(ckpt_path),
            "candidates": str(cand_path),
            "user_alpha": str(alpha_path),
            "pop30d": str(pop_path),
        },
    }

    # 6. Comprehensive Stage 1 Benchmarks (for train / val; optional for test)
    if evaluate_labels:
        print(f"[{split_name}] Evaluating Baseline 0 (Pop30d), POEP, Baseline 1 (M²), & Merged Pool...")
        warm_set = set(int(u) for u in warm_users)
        pop_items = pop_df["item_idx"].to_numpy(dtype=np.int32)

        # Baseline 0: Pop 30d only
        pop_metrics = _eval_ranked_lists(
            labels_df=labels_df,
            user_recs={},
            default_recs=pop_items,
            warm_set=warm_set,
            ks=(10, 50),
        )

        # Baseline 0.5: POEP (UGP frequency only + Pop fallback)
        poep_recs = _build_poep_topk(warm_users, P_inf, pop_items, top_k=10)
        poep_metrics = _eval_ranked_lists(
            labels_df=labels_df,
            user_recs=poep_recs,
            default_recs=pop_items,
            warm_set=warm_set,
            ks=(10,),
        )

        # Baseline 1: M²-gp²t (+ Pop30d fallback for cold-start)
        if len(warm_users) > 0 and not m2_df.empty:
            k_m2 = len(m2_df) // len(warm_users)
            m2_item_mat = m2_df["item_idx"].to_numpy(dtype=np.int32).reshape(len(warm_users), k_m2)
            m2_recs_dict = dict(zip(warm_users.tolist(), m2_item_mat.tolist()))
        else:
            m2_recs_dict = {}
        m2_metrics = _eval_ranked_lists(
            labels_df=labels_df,
            user_recs=m2_recs_dict,
            default_recs=pop_items,
            warm_set=warm_set,
            ks=(10, 50),
        )

        # Merged candidate pool recall / hit rate / class imbalance / source contribution
        pool_metrics = _eval_merged_candidate_pool(
            candidates=candidates,
            labels_df=labels_df,
            warm_set=warm_set,
            n_catalog_items=n_items,
        )

        report["benchmarks"] = {
            "baseline_0_pop30d": pop_metrics,
            "baseline_05_poep": poep_metrics,
            "baseline_1_m2": m2_metrics,
            "stage1_merged_pool": pool_metrics,
        }

        print(f"\n=== STAGE 1 SUMMARY ({split_name.upper()}) ===")
        print(
            f"  Pop30d  | R@10={pop_metrics['all']['recall@10']:.4f} "
            f"| NDCG@10={pop_metrics['all']['ndcg@10']:.4f} "
            f"| R@50={pop_metrics['all']['recall@50']:.4f}"
        )
        print(
            f"  POEP    | R@10={poep_metrics['all']['recall@10']:.4f} "
            f"| NDCG@10={poep_metrics['all']['ndcg@10']:.4f}"
        )
        print(
            f"  M²-gp²t | R@10={m2_metrics['all']['recall@10']:.4f} "
            f"| NDCG@10={m2_metrics['all']['ndcg@10']:.4f} "
            f"| R@50={m2_metrics['all']['recall@50']:.4f}"
        )
        print(
            f"  Merged  | PoolRecall={pool_metrics['all']['pool_recall']:.4f} "
            f"(Warm={pool_metrics['warm']['pool_recall']:.4f}, Cold={pool_metrics['cold']['pool_recall']:.4f}) "
            f"| AvgCands={pool_metrics['all']['avg_candidates']:.1f} "
            f"| PosRate={pool_metrics['positive_rate']:.4%}"
        )

    report["total_elapsed_sec"] = round(time.time() - t_start, 2)
    report_path = paths.stage1_dir / f"{split_name}_stage1_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"Saved Stage 1 report to: {report_path} ({report['total_elapsed_sec']}s)")
    return report
