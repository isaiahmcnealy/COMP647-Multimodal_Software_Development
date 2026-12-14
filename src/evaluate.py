import argparse
import numpy as np
import pandas as pd
from scipy.stats import chi2


def _pick_col(df: pd.DataFrame, candidates: list[str], label: str) -> str:
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    raise KeyError(f"Could not find {label} column among {list(df.columns)}")


def _extract_correct_and_closed(df: pd.DataFrame):
    gt_col = _pick_col(df, ["gt_answer", "true_answer", "ground_truth", "answer", "target", "label"], "ground-truth")
    gt_norm = df[gt_col].astype(str).str.strip().str.lower()

    if "correct" in {c.lower() for c in df.columns}:
        corr_col = _pick_col(df, ["correct"], "correct")
        corr = df[corr_col].astype(bool).to_numpy()
    elif "is_correct" in {c.lower() for c in df.columns}:
        corr_col = _pick_col(df, ["is_correct"], "is_correct")
        corr = df[corr_col].astype(bool).to_numpy()
    else:
        pred_col = _pick_col(df, ["pred_answer", "predicted_answer", "prediction", "pred"], "prediction")
        pred_norm = df[pred_col].astype(str).str.strip().str.lower()
        corr = (pred_norm == gt_norm).to_numpy()

    if "question_type" in {c.lower() for c in df.columns}:
        qtype_col = _pick_col(df, ["answer_type", "question_type"], "question_type")
        is_closed = df[qtype_col].astype(str).str.strip().str.lower().isin(["closed", "yes/no", "binary"]).to_numpy()
    else:
        is_closed = gt_norm.isin(["yes", "no"]).to_numpy()

    return corr, is_closed


def mcnemar_test(correct_a: np.ndarray, correct_b: np.ndarray):
    b = int(np.sum((correct_a == 1) & (correct_b == 0)))
    c = int(np.sum((correct_a == 0) & (correct_b == 1)))
    denom = b + c
    if denom == 0:
        return 0.0, 1.0, b, c
    stat = ((abs(b - c) - 1) ** 2) / denom
    p_val = float(chi2.sf(stat, df=1))
    return float(stat), p_val, b, c


def bootstrap_ci(correct_a: np.ndarray, correct_b: np.ndarray, n_boot: int = 10000, seed: int = 42):
    rng = np.random.default_rng(seed)
    diffs = correct_b.astype(np.float64) - correct_a.astype(np.float64)
    n = len(diffs)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[idx].mean(axis=1) * 100.0
    return float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))


def evaluate_csv_pair(csv_a: str, csv_b: str):
    df_a = pd.read_csv(csv_a)
    df_b = pd.read_csv(csv_b)

    corr_a, is_closed = _extract_correct_and_closed(df_a)
    corr_b, _ = _extract_correct_and_closed(df_b)

    for name, mask in [
        ("Overall", np.ones_like(corr_a, dtype=bool)),
        ("Closed-Ended (yes/no)", is_closed),
        ("Open-Ended", ~is_closed),
    ]:
        acc_a = corr_a[mask].mean() * 100.0
        acc_b = corr_b[mask].mean() * 100.0
        stat, p_val, b, c = mcnemar_test(corr_a[mask], corr_b[mask])
        lo, hi = bootstrap_ci(corr_a[mask], corr_b[mask])
        print(
            f"[{name}] N={mask.sum()} | Model A: {acc_a:.2f}% -> Model B: {acc_b:.2f}% "
            f"(Delta: {acc_b - acc_a:+.2f}%, 95% CI [{lo:+.2f}%, {hi:+.2f}%]) | "
            f"McNemar chi2={stat:.2f}, p={p_val:.3e} (A-only={b}, B-only={c})"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Paired statistical evaluation on PathVQA prediction CSVs.")
    parser.add_argument("--csv_a", default="results/option1_pathvqa_test_predictions.csv")
    parser.add_argument("--csv_b", default="results/option2_pathvqa_test_predictions.csv")
    args = parser.parse_args()
    evaluate_csv_pair(args.csv_a, args.csv_b)
