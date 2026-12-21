"""Central configuration for paths, data cleaning, and temporal splits."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple


@dataclass
class PathConfig:
    """Paths for raw Google Drive inputs and processed outputs."""

    raw_dir: Path = Path("/content/drive/MyDrive/doan")
    processed_dir: Path = Path("/content/drive/MyDrive/doan_processed")

    purchase_glob: str = "sales_pers.purchase_history_daily_chunk_*.parquet"
    item_glob: str = "sales_pers.item_chunk_*.parquet"
    user_glob: str = "sales_pers.user_chunk_*.parquet"
    jan2025_filename: str = "01-2025.pkl"
    groundtruth_filename: str = "final_groundtruth.pkl"
    raw_subdir: str = "giaodich2024"

    @property
    def raw_2024_dir(self) -> Path:
        return Path(self.raw_dir) / self.raw_subdir

    @property
    def jan2025_path(self) -> Path:
        return Path(self.raw_dir) / self.jan2025_filename

    @property
    def groundtruth_path(self) -> Path:
        return Path(self.raw_dir) / self.groundtruth_filename

    @property
    def purchases_clean_path(self) -> Path:
        return Path(self.processed_dir) / "purchases_clean.parquet"

    @property
    def items_clean_path(self) -> Path:
        return Path(self.processed_dir) / "items_clean.parquet"

    @property
    def users_clean_path(self) -> Path:
        return Path(self.processed_dir) / "users_clean.parquet"

    @property
    def id_mappings_path(self) -> Path:
        return Path(self.processed_dir) / "id_mappings.pkl"

    @property
    def data_report_path(self) -> Path:
        return Path(self.processed_dir) / "data_report.json"

    @property
    def splits_dir(self) -> Path:
        return Path(self.processed_dir) / "splits"

    @property
    def split_report_path(self) -> Path:
        return self.splits_dir / "split_report.json"

    @property
    def stage1_dir(self) -> Path:
        return Path(self.processed_dir) / "stage1"

    @property
    def stage2_dir(self) -> Path:
        return Path(self.processed_dir) / "stage2"

    @property
    def stage1_v2_dir(self) -> Path:
        return Path(self.processed_dir) / "stage1_v2"

    @property
    def stage2_v2_dir(self) -> Path:
        return Path(self.processed_dir) / "stage2_v2"

    @property
    def final_test_dir(self) -> Path:
        return Path(self.processed_dir) / "final_test"

    def ensure_dirs(self) -> None:
        Path(self.processed_dir).mkdir(parents=True, exist_ok=True)
        self.splits_dir.mkdir(parents=True, exist_ok=True)
        self.stage1_dir.mkdir(parents=True, exist_ok=True)
        self.stage2_dir.mkdir(parents=True, exist_ok=True)
        self.stage1_v2_dir.mkdir(parents=True, exist_ok=True)
        self.stage2_v2_dir.mkdir(parents=True, exist_ok=True)
        self.final_test_dir.mkdir(parents=True, exist_ok=True)


@dataclass
class CleaningConfig:
    """Rules and constants for Step 1 (Data Engineering & Cleaning)."""

    min_date_key: int = 20240101
    max_date_key: int = 20250131
    include_jan2025: bool = True
    valid_event_type: str = "Purchase"
    unknown_label: str = "UNKNOWN"
    unknown_tokens: Tuple[str, ...] = (
        "",
        "Không xác định",
        "không xác định",
        "KHÔNG XÁC ĐỊNH",
        "None",
        "null",
        "NULL",
        "nan",
        "NaN",
        "N/A",
        "n/a",
    )
    # Optional upper cap for extreme wholesale quantities. Kept None by default
    # so the first run reports quantiles without silently altering values.
    quantity_cap: Optional[int] = None
    # Note: Do NOT drop sale_status == 0. ~16.5% of sampled groundtruth purchases
    # belong to items with sale_status == 0; keep it as a feature for Stage 2.
    drop_inactive_items: bool = False
    parquet_compression: str = "snappy"


@dataclass
class SplitWindow:
    """Single temporal window defined by inclusive YYYYMMDD date_key bounds."""

    name: str
    hist_start: int
    hist_end: int
    label_start: Optional[int] = None
    label_end: Optional[int] = None
    use_external_groundtruth: bool = False

    @property
    def cutoff_date(self) -> int:
        return self.hist_end


@dataclass
class SplitConfig:
    """Three-window temporal split matching the verified 13-month history.

    Verified via `01-2025.pkl` vs `final_groundtruth.pkl` (only 52.64% user
    overlap): `01-2025.pkl` is the latest history month and `final_groundtruth.pkl`
    represents February 2025.
    """

    train: SplitWindow = field(
        default_factory=lambda: SplitWindow(
            name="train",
            hist_start=20240101,
            hist_end=20241130,
            label_start=20241201,
            label_end=20241231,
        )
    )
    val: SplitWindow = field(
        default_factory=lambda: SplitWindow(
            name="val",
            hist_start=20240101,
            hist_end=20241231,
            label_start=20250101,
            label_end=20250131,
        )
    )
    test: SplitWindow = field(
        default_factory=lambda: SplitWindow(
            name="test",
            hist_start=20240101,
            hist_end=20250131,
            use_external_groundtruth=True,
        )
    )
    parquet_compression: str = "snappy"

    def all_windows(self) -> Tuple[SplitWindow, SplitWindow, SplitWindow]:
        return (self.train, self.val, self.test)

    def get(self, name: str) -> SplitWindow:
        mapping = {"train": self.train, "val": self.val, "test": self.test}
        if name not in mapping:
            raise ValueError(f"Unknown split name '{name}'. Expected one of {list(mapping)}.")
        return mapping[name]


@dataclass
class Stage1Config:
    """Hyperparameters for Step 3 — Stage 1 Candidate Generation (Baseline v1)."""

    # M²-gp²t architecture & optimization (Peng et al., IEEE TKDE)
    hidden_dim: int = 64          # d: hidden dimension of ed-Trans
    gamma: float = 0.7            # time-decay factor for TPI input vector g
    lr: float = 0.05              # Adagrad learning rate
    weight_decay: float = 1e-4    # lambda: L2 regularization
    batch_size: int = 1024        # mini-batch size for GPU/CPU training
    infer_batch_size: int = 2048  # mini-batch size for Top-K inference
    epochs: int = 15              # max training epochs
    patience: int = 3             # early stopping patience on internal val loss
    internal_val_ratio: float = 0.05  # hold-out user fraction for M² early stopping
    seed: int = 42

    # Candidate generation sizes (Baseline v1: M² Top-50 union Pop30d Top-50)
    m2_top_k: int = 50
    pop_top_k: int = 50
    pop_window_days: int = 30
    parquet_compression: str = "snappy"


@dataclass
class Stage2Config:
    """Hyperparameters for Step 4 & 5 — Feature Engineering & LightGBM Baseline v1."""

    # Controlled negative downsampling on TRAIN only (VAL/TEST always stay 100%)
    train_neg_per_pos: Optional[float] = 10.0

    # Fraction of VAL users used as LightGBM early-stopping eval_set (full 100%
    # of VAL is always used for final Top-K ranking evaluation).
    val_es_user_frac: float = 0.2

    # LightGBM Binary Classifier Baseline hyperparameters
    objective: str = "binary"
    learning_rate: float = 0.05
    num_leaves: int = 63
    n_estimators: int = 1000
    min_child_samples: int = 50
    subsample: float = 0.8
    subsample_freq: int = 1
    colsample_bytree: float = 0.8
    reg_alpha: float = 0.0
    reg_lambda: float = 1.0
    early_stopping_rounds: int = 50
    predict_chunk_size: int = 5_000_000
    seed: int = 42
    parquet_compression: str = "snappy"


@dataclass
class Stage1V2Config:
    """Hyperparameters for Phase 2 (Step 2A) — Multi-Source Stage 1 Candidate Generation.

    Preserves Baseline v1 untouched under `stage1/` and writes upgraded outputs
    under `stage1_v2/`. Reuses trained `m2_{split}.pt` checkpoints by default.
    """

    # Source 1: M²-gp²t (reuse saved checkpoint from stage1/ by default)
    m2_top_k: int = 80
    reuse_m2_checkpoint: bool = True
    infer_batch_size: int = 2048

    # Source 2: Implicit ALS (Matrix Factorization)
    als_factors: int = 64
    als_regularization: float = 0.05
    als_iterations: int = 15
    als_alpha: float = 20.0
    als_top_k: int = 30

    # Source 3: Item-CF / Basket Co-occurrence Cosine Similarity
    itemcf_window_days: int = 180
    itemcf_neighbors: int = 50
    itemcf_top_k: int = 30
    itemcf_batch_size: int = 4096

    # Source 4: Popularity 30d (Global + Local store/province for Cold-start)
    pop_window_days: int = 30
    pop_global_warm_k: int = 30
    pop_global_cold_k: int = 50
    pop_local_cold_k: int = 50
    pop_local_min_items: int = 20

    seed: int = 42
    parquet_compression: str = "snappy"


@dataclass
class Stage2V2Config:
    """Hyperparameters for Phase 2 (Step 2B) — Upgraded Features & Stage 2 v2 Rankers.

    Writes all outputs under `doan_processed/stage2_v2/` without touching v1.
    Supports training and comparing both `binary` and `lambdarank` on v2 features.
    """

    # Negative downsampling on TRAIN only (VAL/TEST always stay 100%)
    train_neg_per_pos: Optional[float] = 10.0

    # Fraction of VAL users for early-stopping eval_set (full 100% VAL for final eval)
    val_es_user_frac: float = 0.2

    # Which objectives to train and compare
    run_binary: bool = True
    run_lambdarank: bool = True

    # Shared LightGBM hyperparameters (tuned for speed & generalization on ~14M rows)
    learning_rate: float = 0.06
    num_leaves: int = 63
    n_estimators: int = 1200
    min_child_samples: int = 100
    subsample: float = 0.8
    subsample_freq: int = 1
    colsample_bytree: float = 0.75
    reg_alpha: float = 0.5
    reg_lambda: float = 2.0
    early_stopping_rounds: int = 50
    predict_chunk_size: int = 5_000_000
    seed: int = 42
    parquet_compression: str = "snappy"


@dataclass
class FinalTestConfig:
    """Hyperparameters for Step 2C — Final Retrain (train+val) & Test Evaluation.

    Writes all final outputs under `doan_processed/final_test/` without touching
    any Baseline v1 (`stage1/`, `stage2/`) or Stage 2 v2 VAL (`stage2_v2/`) artifacts.
    """

    # Locked LambdaRank tree count chosen on VAL (Notebook 05 best_iteration=675)
    n_estimators: int = 675
    learning_rate: float = 0.06
    num_leaves: int = 63
    min_child_samples: int = 100
    subsample: float = 0.8
    subsample_freq: int = 1
    colsample_bytree: float = 0.75
    reg_alpha: float = 0.5
    reg_lambda: float = 2.0

    # Downsampling ratio applied to VAL features when combining train + val
    val_neg_per_pos: float = 10.0

    # Ablation & baseline comparisons on 100% TEST (644,970 users)
    run_no_m2_ablation: bool = True
    run_v1_test_eval: bool = True

    predict_chunk_size: int = 5_000_000
    seed: int = 42
    parquet_compression: str = "snappy"





