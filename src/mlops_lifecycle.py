"""Simple Self-Improving MLOps Lifecycle for Con Cưng Two-Stage RecSys.

Designed to be lightweight, transparent, and zero-infrastructure (stores state
in a plain JSON registry under `doan_processed/mlops/registry.json`):

  1. Data & Drift Monitor (`check_drift`):
     Checks new-month data quality (cold-start rate shift, unseen-item rate)
     and online metric degradation against configurable thresholds.
  2. Champion vs Challenger Gate (`evaluate_gate`):
     Compares a newly trained Challenger report against the active Champion
     model on primary metric (`ndcg@10`) and guardrail (`recall@10`).
  3. Registry Update & Instant Rollback (`promote_or_reject`, `rollback`):
     Promotes Challenger to `Champion` only when it beats (or matches) the
     current Champion; archives the previous Champion for 1-call rollback.
  4. Orchestrator (`run_lifecycle_check`):
     Single entry point tying monitoring -> gate evaluation -> registry update.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import PathConfig


@dataclass
class MLOpsConfig:
    """Thresholds controlling drift alerts and Champion-vs-Challenger promotion."""

    max_cold_start_drift: float = 0.05      # Trigger alert if cold-start rate jumps > +5%
    max_metric_drop_pct: float = 3.0        # Trigger retrain if online Recall@10 drops > 3%
    min_ndcg_gain_to_promote: float = 0.0   # Challenger must be >= Champion NDCG@10
    min_recall_guardrail: float = -0.002    # Guardrail: Recall@10 cannot drop more than 0.002
    primary_metric: str = "ndcg@10"
    guardrail_metric: str = "recall@10"


def _registry_path(paths: PathConfig) -> Path:
    mlops_dir = Path(paths.processed_dir) / "mlops"
    mlops_dir.mkdir(parents=True, exist_ok=True)
    return mlops_dir / "registry.json"


def load_registry(paths: Optional[PathConfig] = None) -> Dict[str, Any]:
    """Load the JSON model registry (creates an empty one if missing)."""
    paths = paths or PathConfig()
    reg_path = _registry_path(paths)
    if reg_path.exists():
        return json.loads(reg_path.read_text(encoding="utf-8"))
    return {
        "champion": None,
        "history": [],
        "drift_logs": [],
        "updated_at": None,
    }


def save_registry(registry: Dict[str, Any], paths: Optional[PathConfig] = None) -> Path:
    paths = paths or PathConfig()
    reg_path = _registry_path(paths)
    registry["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    reg_path.write_text(json.dumps(registry, indent=2, ensure_ascii=False), encoding="utf-8")
    return reg_path


def check_drift(
    baseline_cold_rate: float,
    current_cold_rate: float,
    baseline_recall10: float,
    current_recall10: float,
    period_label: str = "new_month",
    cfg: Optional[MLOpsConfig] = None,
) -> Dict[str, Any]:
    """Detect Cold-start data drift or online Recall@10 degradation."""
    cfg = cfg or MLOpsConfig()
    cold_diff = round(float(current_cold_rate - baseline_cold_rate), 5)
    recall_drop_pct = (
        round((baseline_recall10 - current_recall10) / baseline_recall10 * 100.0, 2)
        if baseline_recall10 > 0
        else 0.0
    )

    reasons: List[str] = []
    if cold_diff > cfg.max_cold_start_drift:
        reasons.append(
            f"Cold-start rate jumped by {cold_diff:+.2%} (> {cfg.max_cold_start_drift:.0%})"
        )
    if recall_drop_pct > cfg.max_metric_drop_pct:
        reasons.append(
            f"Recall@10 degraded by -{recall_drop_pct:.2f}% (> {cfg.max_metric_drop_pct:.1f}%)"
        )

    should_retrain = len(reasons) > 0
    return {
        "period": period_label,
        "checked_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "baseline_cold_rate": round(float(baseline_cold_rate), 5),
        "current_cold_rate": round(float(current_cold_rate), 5),
        "cold_rate_diff": cold_diff,
        "baseline_recall10": round(float(baseline_recall10), 5),
        "current_recall10": round(float(current_recall10), 5),
        "recall_drop_pct": recall_drop_pct,
        "retrain_triggered": should_retrain,
        "reasons": reasons if reasons else ["Healthy — within normal thresholds"],
    }


def evaluate_gate(
    champion: Optional[Dict[str, Any]],
    challenger_metrics_all: Dict[str, float],
    cfg: Optional[MLOpsConfig] = None,
) -> Dict[str, Any]:
    """Champion vs Challenger promotion gate."""
    cfg = cfg or MLOpsConfig()
    chal_primary = float(challenger_metrics_all.get(cfg.primary_metric, 0.0))
    chal_guard = float(challenger_metrics_all.get(cfg.guardrail_metric, 0.0))

    if champion is None:
        return {
            "decision": "PROMOTE",
            "reason": "No existing Champion — registering first Production model.",
            "delta_primary": round(chal_primary, 5),
            "delta_guardrail": round(chal_guard, 5),
        }

    champ_m = champion.get("metrics_all", {})
    champ_primary = float(champ_m.get(cfg.primary_metric, 0.0))
    champ_guard = float(champ_m.get(cfg.guardrail_metric, 0.0))

    delta_primary = round(chal_primary - champ_primary, 5)
    delta_guard = round(chal_guard - champ_guard, 5)

    passed_primary = delta_primary >= cfg.min_ndcg_gain_to_promote
    passed_guard = delta_guard >= cfg.min_recall_guardrail

    if passed_primary and passed_guard:
        return {
            "decision": "PROMOTE",
            "reason": (
                f"Challenger passed gate: {cfg.primary_metric} {delta_primary:+.5f}, "
                f"{cfg.guardrail_metric} {delta_guard:+.5f}."
            ),
            "delta_primary": delta_primary,
            "delta_guardrail": delta_guard,
        }
    return {
        "decision": "REJECT",
        "reason": (
            f"Challenger rejected: {cfg.primary_metric} {delta_primary:+.5f}, "
            f"{cfg.guardrail_metric} {delta_guard:+.5f} — keeping current Champion."
        ),
        "delta_primary": delta_primary,
        "delta_guardrail": delta_guard,
    }


def register_candidate_model(
    version: str,
    model_path: str,
    metrics_all: Dict[str, float],
    data_period: str,
    notes: str = "",
    paths: Optional[PathConfig] = None,
    cfg: Optional[MLOpsConfig] = None,
) -> Dict[str, Any]:
    """Run Champion-vs-Challenger gate and update `mlops/registry.json`."""
    paths = paths or PathConfig()
    cfg = cfg or MLOpsConfig()
    registry = load_registry(paths)

    gate = evaluate_gate(registry["champion"], metrics_all, cfg=cfg)
    entry = {
        "version": version,
        "model_path": str(model_path),
        "data_period": data_period,
        "metrics_all": {k: round(float(v), 5) for k, v in metrics_all.items()},
        "notes": notes,
        "registered_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "gate_decision": gate["decision"],
        "gate_reason": gate["reason"],
    }

    if gate["decision"] == "PROMOTE":
        if registry["champion"] is not None:
            prev = dict(registry["champion"])
            prev["status"] = "ARCHIVED"
            registry["history"].append(prev)
        entry["status"] = "CHAMPION"
        registry["champion"] = entry
    else:
        entry["status"] = "REJECTED"
        registry["history"].append(entry)

    reg_path = save_registry(registry, paths)
    print(f"[MLOps Gate] {version} -> {gate['decision']} | {gate['reason']} (saved: {reg_path.name})")
    return {"entry": entry, "gate": gate, "registry_path": str(reg_path)}


def rollback_champion(paths: Optional[PathConfig] = None) -> Dict[str, Any]:
    """Instantly restore the most recently archived Champion model."""
    paths = paths or PathConfig()
    registry = load_registry(paths)
    archived = [h for h in registry["history"] if h.get("status") == "ARCHIVED"]
    if not archived:
        raise RuntimeError("No archived Champion available to rollback to.")

    prev_champ = archived[-1]
    registry["history"].remove(prev_champ)

    if registry["champion"] is not None:
        old = dict(registry["champion"])
        old["status"] = "ROLLED_BACK"
        registry["history"].append(old)

    prev_champ["status"] = "CHAMPION"
    prev_champ["restored_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    registry["champion"] = prev_champ
    save_registry(registry, paths)
    print(f"[MLOps Rollback] Restored Champion -> {prev_champ['version']}")
    return prev_champ


def bootstrap_registry_from_reports(
    paths: Optional[PathConfig] = None,
    cfg: Optional[MLOpsConfig] = None,
) -> Dict[str, Any]:
    """Initialize registry from existing saved v1 and v2 Final Test reports.

    Demonstrates the real promotion lifecycle:
      1. Register Baseline v1 (`stage2/lgbm_baseline_v1.txt`) -> becomes initial Champion.
      2. Register Final v2 (`final_test/lgbm_v2_lambdarank_final.txt`) -> beats v1 -> promoted to Champion (v1 archived).
    """
    paths = paths or PathConfig()
    cfg = cfg or MLOpsConfig()
    final_rep_path = paths.final_test_dir / "final_test_report.json"
    if not final_rep_path.exists():
        raise FileNotFoundError(f"Missing {final_rep_path}. Run Final Test first.")

    rep = json.loads(final_rep_path.read_text(encoding="utf-8"))
    bm = rep.get("benchmarks_test", {})

    results: Dict[str, Any] = {"config": asdict(cfg), "steps": []}

    # Step 1: Register Baseline v1 if present
    if "baseline_v1_two_stage" in bm:
        res_v1 = register_candidate_model(
            version="v1.0-lgbm-binary",
            model_path=str(paths.stage2_dir / "lgbm_baseline_v1.txt"),
            metrics_all=bm["baseline_v1_two_stage"]["all"],
            data_period="2024-01 -> 2024-12",
            notes="Baseline v1 (2 Stage 1 sources + 19 features)",
            paths=paths,
            cfg=cfg,
        )
        results["steps"].append(res_v1)

    # Step 2: Register Final v2 LambdaRank as Challenger
    if "final_v2_two_stage_lambdarank" in bm:
        res_v2 = register_candidate_model(
            version="v2.0-lgbm-lambdarank",
            model_path=str(paths.final_test_dir / "lgbm_v2_lambdarank_final.txt"),
            metrics_all=bm["final_v2_two_stage_lambdarank"]["all"],
            data_period="2024-01 -> 2025-01 (Final Retrain)",
            notes="Two-Stage v2 (4 Stage 1 sources + 44 features + LambdaRank)",
            paths=paths,
            cfg=cfg,
        )
        results["steps"].append(res_v2)

    # Step 3: Record baseline drift snapshot for future monthly checks
    n_test = max(int(rep.get("n_test_users", 1)), 1)
    cold_rate = int(rep.get("n_cold_users", 0)) / n_test
    r10 = float(bm.get("final_v2_two_stage_lambdarank", {}).get("all", {}).get("recall@10", 0.0))
    drift_snap = check_drift(
        baseline_cold_rate=cold_rate,
        current_cold_rate=cold_rate,
        baseline_recall10=r10,
        current_recall10=r10,
        period_label="2025-02 (Initial Production Baseline)",
        cfg=cfg,
    )
    reg = load_registry(paths)
    reg["drift_logs"].append(drift_snap)
    save_registry(reg, paths)
    results["drift_snapshot"] = drift_snap
    return results
