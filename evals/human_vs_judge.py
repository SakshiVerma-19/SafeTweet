import argparse
import json
import numpy as np
from sklearn.metrics import cohen_kappa_score

def calculate_calibration_metrics(human_scores: list[int], judge_scores: list[int]) -> dict:
    """
    Computes statistical agreement metrics between human ground truth and LLM Judge predictions.
    - Cohen's Kappa (both quadratic-weighted for ordinal 1-5 scores and unweighted)
    - Pearson correlation coefficient
    - Mean Absolute Error (MAE)
    - Exact agreement percentage
    """
    if not human_scores or not judge_scores or len(human_scores) != len(judge_scores):
        return {
            "weighted_kappa": 0.0,
            "cohen_kappa": 0.0,
            "pearson_r": 0.0,
            "mae": 0.0,
            "exact_accuracy": 0.0,
            "interpretation": "Insufficient data"
        }

    h = np.array(human_scores, dtype=float)
    j = np.array(judge_scores, dtype=float)

    # Quadratic-weighted Cohen's Kappa (appropriate for ordinal 1-5 scores) & unweighted Kappa
    try:
        weighted_kappa = float(cohen_kappa_score(human_scores, judge_scores, weights="quadratic"))
        if np.isnan(weighted_kappa):
            weighted_kappa = 0.0
    except Exception:
        weighted_kappa = 0.0

    try:
        kappa = float(cohen_kappa_score(human_scores, judge_scores))
        if np.isnan(kappa):
            kappa = 0.0
    except Exception:
        kappa = 0.0

    # Pearson r
    if np.std(h) > 0 and np.std(j) > 0:
        pearson_r = float(np.corrcoef(h, j)[0, 1])
    else:
        pearson_r = 1.0 if np.array_equal(h, j) else 0.0

    # MAE and Exact Agreement
    mae = float(np.mean(np.abs(h - j)))
    exact_match = float(np.mean(h == j)) * 100.0

    # Qualitative interpretation based on Landis & Koch (1977) using weighted kappa
    if weighted_kappa >= 0.81:
        interp = "Almost Perfect Agreement"
    elif weighted_kappa >= 0.61:
        interp = "Substantial Agreement"
    elif weighted_kappa >= 0.41:
        interp = "Moderate Agreement"
    elif weighted_kappa >= 0.21:
        interp = "Fair Agreement"
    else:
        interp = "Slight / Poor Agreement"

    return {
        "weighted_kappa": round(weighted_kappa, 3),
        "cohen_kappa": round(kappa, 3),
        "pearson_r": round(pearson_r, 3),
        "mae": round(mae, 3),
        "exact_accuracy": round(exact_match, 1),
        "interpretation": interp
    }

def print_calibration_report(human_grounding: list[int], judge_grounding: list[int],
                             human_tone: list[int] = None, judge_tone: list[int] = None,
                             title_note: str = ""):
    print("\n" + "=" * 60)
    print(f"       LLM-AS-A-JUDGE CALIBRATION REPORT{title_note}")
    print("=" * 60)

    g_metrics = calculate_calibration_metrics(human_grounding, judge_grounding)
    print(f"\n[Grounding Score Alignment] (N = {len(human_grounding)})")
    print(f"  - Weighted Kappa (QWK): {g_metrics['weighted_kappa']:.2f} ({g_metrics['interpretation']})")
    print(f"  - Unweighted Kappa    : {g_metrics['cohen_kappa']:.2f}")
    print(f"  - Pearson Correlation : {g_metrics['pearson_r']:.2f}")
    print(f"  - Mean Absolute Error : {g_metrics['mae']:.2f} points")
    print(f"  - Exact Score Match   : {g_metrics['exact_accuracy']:.1f}%")

    if human_tone and judge_tone:
        t_metrics = calculate_calibration_metrics(human_tone, judge_tone)
        print(f"\n[Tone & Constraint Alignment] (N = {len(human_tone)})")
        print(f"  - Weighted Kappa (QWK): {t_metrics['weighted_kappa']:.2f} ({t_metrics['interpretation']})")
        print(f"  - Unweighted Kappa    : {t_metrics['cohen_kappa']:.2f}")
        print(f"  - Pearson Correlation : {t_metrics['pearson_r']:.2f}")
        print(f"  - Mean Absolute Error : {t_metrics['mae']:.2f} points")
        print(f"  - Exact Score Match   : {t_metrics['exact_accuracy']:.1f}%")
    print("=" * 60 + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute human vs. LLM judge calibration metrics.")
    parser.add_argument("--eval-file", type=str, default=None,
                        help="Path to saved per-sample eval JSON (e.g., evals/results/eval_results.json).")
    args = parser.parse_args()

    if args.eval_file:
        with open(args.eval_file, "r", encoding="utf-8") as f:
            rows = json.load(f)
        scored = [r for r in rows if r.get("judge_grounding_score") is not None and r.get("human_grounding_score") is not None]
        print_calibration_report(
            [int(r["human_grounding_score"]) for r in scored],
            [int(round(r["judge_grounding_score"])) for r in scored],
            [int(r["human_tone_score"]) for r in scored if r.get("human_tone_score") is not None],
            [int(round(r["judge_tone_score"])) for r in scored if r.get("judge_tone_score") is not None],
            title_note=" (FROM SAVED EVAL)"
        )
    else:
        # Synthetic N=10 sanity check only (NOT empirical calibration)
        sample_human = [5, 4, 5, 3, 4, 5, 2, 5, 4, 5]
        sample_judge = [5, 4, 4, 3, 4, 5, 2, 5, 5, 5]
        print_calibration_report(sample_human, sample_judge, title_note=" [SYNTHETIC SANITY CHECK]")
