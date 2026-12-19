"""PyTorch implementation of M²-gp²t (Peng et al., IEEE TKDE) with Sparse GPU optimization.

Reference:
    Bo Peng, Zhiyun Ren, Srinivasan Parthasarathy, and Xia Ning,
    "M2: Mixed Models with Preferences, Popularities and Transitions for
    Next-Basket Recommendation", IEEE TKDE (arXiv:2004.01646).

Architecture (M²-gp²t):
    - UGP (p): normalized historical purchase frequency per user (no parameters)
    - TPI + IGP (ed-Trans):
        g_j = sum_t gamma^(T - t) * 1(j in b(t))
        h   = tanh(g @ W)
        s   = softmax(h @ A + b)         # bias b captures IGP
    - Gate:
        alpha = sigmoid(p @ c + h @ q)
    - Output:
        r_hat = (1 - alpha) * p + alpha * s
    - Loss:
        L = mean_u( -sum_j r_{u,j} * log(r_hat_{u,j}) ) + lambda * ||Theta||_2^2

Performance note:
    Instead of converting CSR batches to dense arrays on CPU (`336 MB/batch`),
    we transfer only non-zero CSR indices/values (`~250 KB/batch`) to GPU and
    compute `g @ W` and `p @ c` via `F.embedding_bag` plus out-of-place
    `index_put(..., accumulate=True)` for `(1 - alpha) * p + alpha * s`.
    This cuts CPU->GPU traffic by >1,000x (~10-15x faster on Colab T4) while
    remaining mathematically identical to dense matrix multiplication.
"""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse

from .config import Stage1Config


def _csr_batch_to_gpu(
    mat: sparse.csr_matrix, batch_idx: np.ndarray, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Slice a CSR mini-batch and move only non-zero entries to `device`.

    Returns:
        indices: (nnz,) int64 item indices
        values : (nnz,) float32 weights
        offsets: (B,)   int64 starting offsets for F.embedding_bag
        rows   : (nnz,) int64 local row index in [0, B-1] per non-zero entry
    """
    sub = mat[batch_idx]
    indptr = np.asarray(sub.indptr, dtype=np.int64)
    lengths = np.diff(indptr)
    offsets = torch.from_numpy(indptr[:-1]).to(device, non_blocking=True)
    indices = torch.from_numpy(np.asarray(sub.indices, dtype=np.int64)).to(
        device, non_blocking=True
    )
    values = torch.from_numpy(np.asarray(sub.data, dtype=np.float32)).to(
        device, non_blocking=True
    )
    lengths_t = torch.from_numpy(lengths).to(device, non_blocking=True)
    rows = torch.repeat_interleave(
        torch.arange(len(batch_idx), device=device, dtype=torch.long), lengths_t
    )
    return indices, values, offsets, rows


class M2GP2T(nn.Module):
    """Full M²-gp²t model with UGP, ed-Trans (TPI + IGP bias), and personalized gate."""

    def __init__(self, n_items: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.n_items = n_items
        self.hidden_dim = hidden_dim

        self.W = nn.Parameter(torch.empty(n_items, hidden_dim))
        self.A = nn.Parameter(torch.empty(hidden_dim, n_items))
        self.b = nn.Parameter(torch.zeros(n_items))
        self.c = nn.Parameter(torch.zeros(n_items))
        self.q = nn.Parameter(torch.zeros(hidden_dim))

        nn.init.xavier_uniform_(self.W)
        nn.init.xavier_uniform_(self.A)

    def forward(
        self, p: torch.Tensor, g: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Dense forward pass returning (r_hat, s, alpha) — useful for verification."""
        h = torch.tanh(g @ self.W)
        s = torch.softmax(h @ self.A + self.b, dim=1)
        alpha = torch.sigmoid(p @ self.c + h @ self.q)
        r_hat = (1.0 - alpha.unsqueeze(1)) * p + alpha.unsqueeze(1) * s
        return r_hat, s, alpha

    def forward_sparse(
        self,
        p_idx: torch.Tensor,
        p_val: torch.Tensor,
        p_off: torch.Tensor,
        p_row: torch.Tensor,
        g_idx: torch.Tensor,
        g_val: torch.Tensor,
        g_off: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sparse forward pass avoiding dense CPU->GPU transfers of P and G."""
        h = torch.tanh(
            F.embedding_bag(g_idx, self.W, g_off, per_sample_weights=g_val, mode="sum")
        )
        p_dot_c = F.embedding_bag(
            p_idx, self.c.unsqueeze(1), p_off, per_sample_weights=p_val, mode="sum"
        ).squeeze(1)

        alpha = torch.sigmoid(p_dot_c + h @ self.q)
        s = torch.softmax(h @ self.A + self.b, dim=1)

        r_hat = alpha.unsqueeze(1) * s
        if p_idx.numel() > 0:
            p_contrib = (1.0 - alpha[p_row]) * p_val
            r_hat = r_hat.index_put((p_row, p_idx), p_contrib, accumulate=True)
        return r_hat, s, alpha


def _assign_basket_ranks(
    hist: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized computation of per-user basket rank (0..T-1) and total baskets T.

    Returns (cust_ids, item_idx, b_rank, n_baskets) aligned with `hist` rows.
    """
    cust = hist["customer_id"].to_numpy(dtype=np.int64)
    dkey = hist["date_key"].to_numpy(dtype=np.int64)
    item = hist["item_idx"].to_numpy(dtype=np.int32)

    # Composite key (customer_id, date_key) fits safely inside int64
    cd_key = cust * np.int64(100_000_000) + dkey
    uniq_cd, inv = np.unique(cd_key, return_inverse=True)

    uniq_cust = uniq_cd // np.int64(100_000_000)
    is_new = np.empty(len(uniq_cust), dtype=bool)
    is_new[0] = True
    is_new[1:] = uniq_cust[1:] != uniq_cust[:-1]
    starts = np.flatnonzero(is_new)
    counts = np.diff(np.append(starts, len(uniq_cust)))

    uniq_rank = (np.arange(len(uniq_cust), dtype=np.int32) - np.repeat(starts, counts)).astype(
        np.int32
    )
    uniq_n_baskets = np.repeat(counts, counts).astype(np.int32)

    return cust.astype(np.int32), item, uniq_rank[inv], uniq_n_baskets[inv]


def build_train_matrices(
    hist: pd.DataFrame, n_items: int, gamma: float
) -> Tuple[np.ndarray, sparse.csr_matrix, sparse.csr_matrix, sparse.csr_matrix]:
    """Build sparse (P_in, G_in, R_target) matrices for M² training.

    For every user with T >= 2 baskets in `hist`, baskets 0..T-2 form (P_in, G_in)
    and the last basket T-1 forms the binary target R_target.
    """
    cust, item, b_rank, n_baskets = _assign_basket_ranks(hist)

    multi_mask = n_baskets >= 2
    cust = cust[multi_mask]
    item = item[multi_mask]
    b_rank = b_rank[multi_mask]
    n_baskets = n_baskets[multi_mask]

    train_users, user_row = np.unique(cust, return_inverse=True)
    n_users = len(train_users)

    in_mask = b_rank < (n_baskets - 1)
    tgt_mask = ~in_mask

    # Input matrices P_in (row-normalized UGP) and G_in (gamma-decayed TPI)
    in_rows = user_row[in_mask]
    in_cols = item[in_mask]
    in_ones = np.ones(len(in_rows), dtype=np.float32)

    P_in = sparse.csr_matrix(
        (in_ones, (in_rows, in_cols)), shape=(n_users, n_items), dtype=np.float32
    )
    P_in.sum_duplicates()
    row_sums = np.asarray(P_in.sum(axis=1)).ravel()
    row_sums[row_sums == 0.0] = 1.0
    P_in = (sparse.diags(1.0 / row_sums, dtype=np.float32) @ P_in).tocsr()

    # For input sequence of length T_in = n_baskets - 1, last input basket has exponent 0
    exponents = (n_baskets[in_mask] - 2 - b_rank[in_mask]).astype(np.float32)
    g_weights = np.power(np.float32(gamma), exponents, dtype=np.float32)
    G_in = sparse.csr_matrix(
        (g_weights, (in_rows, in_cols)), shape=(n_users, n_items), dtype=np.float32
    )
    G_in.sum_duplicates()

    # Binary target matrix R_target for the last basket b(T)
    tgt_rows = user_row[tgt_mask]
    tgt_cols = item[tgt_mask]
    tgt_ones = np.ones(len(tgt_rows), dtype=np.float32)
    R_target = sparse.csr_matrix(
        (tgt_ones, (tgt_rows, tgt_cols)), shape=(n_users, n_items), dtype=np.float32
    )
    R_target.sum_duplicates()
    R_target.data[:] = 1.0

    return train_users.astype(np.int32), P_in, G_in, R_target


def build_inference_matrices(
    hist: pd.DataFrame,
    target_customers: np.ndarray,
    n_items: int,
    gamma: float,
) -> Tuple[np.ndarray, sparse.csr_matrix, sparse.csr_matrix, np.ndarray]:
    """Build sparse (P_inf, G_inf) over ALL history baskets for warm target users."""
    target_set = np.unique(np.asarray(target_customers, dtype=np.int32))
    hist_sub = hist.loc[hist["customer_id"].isin(target_set)]
    if hist_sub.empty:
        empty = sparse.csr_matrix((0, n_items), dtype=np.float32)
        return np.empty(0, dtype=np.int32), empty, empty, np.empty(0, dtype=np.int32)

    cust, item, b_rank, n_baskets = _assign_basket_ranks(hist_sub)
    warm_users, first_idx, user_row = np.unique(
        cust, return_index=True, return_inverse=True
    )
    n_users = len(warm_users)
    user_n_baskets = n_baskets[first_idx].astype(np.int32)

    ones = np.ones(len(user_row), dtype=np.float32)
    P_inf = sparse.csr_matrix(
        (ones, (user_row, item)), shape=(n_users, n_items), dtype=np.float32
    )
    P_inf.sum_duplicates()
    row_sums = np.asarray(P_inf.sum(axis=1)).ravel()
    row_sums[row_sums == 0.0] = 1.0
    P_inf = (sparse.diags(1.0 / row_sums, dtype=np.float32) @ P_inf).tocsr()

    exponents = (n_baskets - 1 - b_rank).astype(np.float32)
    g_weights = np.power(np.float32(gamma), exponents, dtype=np.float32)
    G_inf = sparse.csr_matrix(
        (g_weights, (user_row, item)), shape=(n_users, n_items), dtype=np.float32
    )
    G_inf.sum_duplicates()
    return warm_users.astype(np.int32), P_inf, G_inf, user_n_baskets


def _eval_m2_batch_metrics(
    model: M2GP2T,
    P: sparse.csr_matrix,
    G: sparse.csr_matrix,
    R: sparse.csr_matrix,
    indices: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> Dict[str, float]:
    """Compute validation loss, Recall@10, Recall@50, and alpha stats on sparse GPU batches."""
    model.eval()
    total_loss = 0.0
    total_recall10 = 0.0
    total_recall50 = 0.0
    alpha_sum = 0.0
    alpha_sq_sum = 0.0
    n_total = len(indices)

    with torch.no_grad():
        for start in range(0, n_total, batch_size):
            batch_idx = indices[start : start + batch_size]
            p_idx, p_val, p_off, p_row = _csr_batch_to_gpu(P, batch_idx, device)
            g_idx, g_val, g_off, _ = _csr_batch_to_gpu(G, batch_idx, device)
            r_idx, _, _, r_row = _csr_batch_to_gpu(R, batch_idx, device)

            r_hat, _, alpha = model.forward_sparse(
                p_idx, p_val, p_off, p_row, g_idx, g_val, g_off
            )

            if r_idx.numel() > 0:
                target_probs = r_hat[r_row, r_idx].clamp(min=1e-12)
                total_loss += float((-torch.log(target_probs)).sum().item())

            alpha_sum += float(alpha.sum().item())
            alpha_sq_sum += float((alpha * alpha).sum().item())

            # Construct binary target mask directly inside GPU VRAM (zero CPU .toarray())
            r_mask = torch.zeros_like(r_hat)
            if r_idx.numel() > 0:
                r_mask[r_row, r_idx] = 1.0
            k_max = min(50, r_hat.shape[1])
            top50 = torch.topk(r_hat, k=k_max, dim=1).indices
            hits50 = r_mask.gather(1, top50)
            n_pos = r_mask.sum(dim=1).clamp(min=1.0)
            total_recall50 += float((hits50.sum(dim=1) / n_pos).sum().item())
            total_recall10 += float((hits50[:, : min(10, k_max)].sum(dim=1) / n_pos).sum().item())

    mean_alpha = alpha_sum / max(n_total, 1)
    var_alpha = max(alpha_sq_sum / max(n_total, 1) - mean_alpha * mean_alpha, 0.0)
    return {
        "val_loss": round(total_loss / max(n_total, 1), 5),
        "val_recall@10": round(total_recall10 / max(n_total, 1), 5),
        "val_recall@50": round(total_recall50 / max(n_total, 1), 5),
        "alpha_mean": round(mean_alpha, 4),
        "alpha_std": round(float(np.sqrt(var_alpha)), 4),
    }


def train_m2_model(
    hist: pd.DataFrame,
    n_items: int,
    cfg: Stage1Config,
    device: Optional[torch.device] = None,
    checkpoint_path: Optional[Path] = None,
) -> Tuple[M2GP2T, List[Dict[str, Any]]]:
    """Train M²-gp²t on `hist` using Sparse GPU batches, Adagrad, and early stopping."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    t0 = time.time()
    train_users, P_all, G_all, R_all = build_train_matrices(hist, n_items=n_items, gamma=cfg.gamma)
    n_users = len(train_users)
    if n_users < 10:
        raise ValueError(f"Not enough multi-basket users to train M² (found {n_users}).")

    rng = np.random.default_rng(cfg.seed)
    perm = rng.permutation(n_users)
    n_val = max(1, int(round(n_users * cfg.internal_val_ratio)))
    val_idx = perm[:n_val]
    trn_idx = perm[n_val:]

    print(
        f"[M² Sparse] Device={device} | multi-basket users={n_users:,} "
        f"(train={len(trn_idx):,}, internal_val={len(val_idx):,}) | "
        f"matrix prep={time.time() - t0:.1f}s"
    )

    model = M2GP2T(n_items=n_items, hidden_dim=cfg.hidden_dim).to(device)
    optimizer = torch.optim.Adagrad(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )

    history: List[Dict[str, Any]] = []
    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0

    for epoch in range(1, cfg.epochs + 1):
        ep_t0 = time.time()
        model.train()
        shuffled = trn_idx[rng.permutation(len(trn_idx))]
        running_loss = 0.0
        n_seen = 0

        for start in range(0, len(shuffled), cfg.batch_size):
            batch_idx = shuffled[start : start + cfg.batch_size]
            bs = len(batch_idx)

            p_idx, p_val, p_off, p_row = _csr_batch_to_gpu(P_all, batch_idx, device)
            g_idx, g_val, g_off, _ = _csr_batch_to_gpu(G_all, batch_idx, device)
            r_idx, _, _, r_row = _csr_batch_to_gpu(R_all, batch_idx, device)

            optimizer.zero_grad(set_to_none=True)
            r_hat, _, _ = model.forward_sparse(
                p_idx, p_val, p_off, p_row, g_idx, g_val, g_off
            )
            target_probs = r_hat[r_row, r_idx].clamp(min=1e-12)
            loss = -torch.log(target_probs).sum() / bs
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * bs
            n_seen += bs

        train_loss = round(running_loss / max(n_seen, 1), 5)
        val_metrics = _eval_m2_batch_metrics(
            model, P_all, G_all, R_all, val_idx, cfg.infer_batch_size, device
        )
        ep_sec = round(time.time() - ep_t0, 2)

        row = {"epoch": epoch, "train_loss": train_loss, **val_metrics, "epoch_sec": ep_sec}
        history.append(row)
        print(
            f"  Epoch {epoch:02d}/{cfg.epochs} | train_loss={train_loss:.4f} | "
            f"val_loss={val_metrics['val_loss']:.4f} | "
            f"val_R@10={val_metrics['val_recall@10']:.4f} | "
            f"val_R@50={val_metrics['val_recall@50']:.4f} | "
            f"alpha={val_metrics['alpha_mean']:.3f}±{val_metrics['alpha_std']:.3f} | "
            f"{ep_sec:.1f}s"
        )

        if val_metrics["val_loss"] < best_val_loss - 1e-4:
            best_val_loss = val_metrics["val_loss"]
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= cfg.patience:
                print(f"  Early stopping at epoch {epoch} (best val_loss={best_val_loss:.4f}).")
                break

    model.load_state_dict(best_state)
    if checkpoint_path is not None:
        Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": model.state_dict(),
                "n_items": n_items,
                "hidden_dim": cfg.hidden_dim,
                "gamma": cfg.gamma,
                "history": history,
            },
            checkpoint_path,
        )
    return model, history


def score_m2_topk(
    model: M2GP2T,
    warm_users: np.ndarray,
    P_inf: sparse.csr_matrix,
    G_inf: sparse.csr_matrix,
    user_n_baskets: np.ndarray,
    top_k: int = 50,
    batch_size: int = 2048,
    device: Optional[torch.device] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generate Top-K M² candidates per warm user via sparse GPU inference."""
    device = device or next(model.parameters()).device
    model.eval()
    n_users = len(warm_users)
    k = min(top_k, model.n_items)

    if n_users == 0:
        empty_cands = pd.DataFrame(
            columns=[
                "customer_id",
                "item_idx",
                "m2_r_hat",
                "m2_p_ugp",
                "m2_s_tpi",
                "m2_alpha",
                "m2_rank",
            ]
        )
        empty_alpha = pd.DataFrame(columns=["customer_id", "m2_alpha", "user_n_baskets"])
        return empty_cands, empty_alpha

    out_items = np.empty((n_users, k), dtype=np.int32)
    out_rhat = np.empty((n_users, k), dtype=np.float32)
    out_p = np.empty((n_users, k), dtype=np.float32)
    out_s = np.empty((n_users, k), dtype=np.float32)
    out_alpha = np.empty(n_users, dtype=np.float32)

    all_idx = np.arange(n_users, dtype=np.int64)
    with torch.no_grad():
        for start in range(0, n_users, batch_size):
            end = min(start + batch_size, n_users)
            batch_idx = all_idx[start:end]

            p_idx, p_val, p_off, p_row = _csr_batch_to_gpu(P_inf, batch_idx, device)
            g_idx, g_val, g_off, _ = _csr_batch_to_gpu(G_inf, batch_idx, device)

            r_hat, s, alpha = model.forward_sparse(
                p_idx, p_val, p_off, p_row, g_idx, g_val, g_off
            )
            top_vals, top_idx = torch.topk(r_hat, k=k, dim=1)
            s_vals = s.gather(1, top_idx)

            # Populate P values directly in GPU VRAM to gather exact m2_p_ugp
            p_gpu = torch.zeros_like(s)
            if p_idx.numel() > 0:
                p_gpu[p_row, p_idx] = p_val
            p_vals = p_gpu.gather(1, top_idx)

            out_items[start:end] = top_idx.cpu().numpy().astype(np.int32)
            out_rhat[start:end] = top_vals.cpu().numpy().astype(np.float32)
            out_p[start:end] = p_vals.cpu().numpy().astype(np.float32)
            out_s[start:end] = s_vals.cpu().numpy().astype(np.float32)
            out_alpha[start:end] = alpha.cpu().numpy().astype(np.float32)

    ranks = np.tile(np.arange(1, k + 1, dtype=np.int16), n_users)
    m2_df = pd.DataFrame(
        {
            "customer_id": np.repeat(warm_users, k).astype(np.int32),
            "item_idx": out_items.ravel(),
            "m2_r_hat": out_rhat.ravel(),
            "m2_p_ugp": out_p.ravel(),
            "m2_s_tpi": out_s.ravel(),
            "m2_alpha": np.repeat(out_alpha, k).astype(np.float32),
            "m2_rank": ranks,
        }
    )
    user_alpha_df = pd.DataFrame(
        {
            "customer_id": warm_users.astype(np.int32),
            "m2_alpha": out_alpha.astype(np.float32),
            "user_n_baskets": user_n_baskets.astype(np.int32),
        }
    )
    return m2_df, user_alpha_df
