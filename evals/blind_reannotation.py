import sys
import os
import json
import argparse
import numpy as np
from sklearn.metrics import cohen_kappa_score, accuracy_score

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def score_reannotation(primary_labels: list[str], secondary_labels: list[str], is_simulation: bool = False) -> dict:
    raw_agreement = accuracy_score(primary_labels, secondary_labels)
    disagreement_rate = 1.0 - raw_agreement
    kappa = cohen_kappa_score(primary_labels, secondary_labels)
    mode_tag = "Simulated" if is_simulation else "Empirical"

    return {
        "mode": mode_tag,
        "sample_size": len(primary_labels),
        "raw_agreement_pct": round(raw_agreement * 100.0, 1),
        "disagreement_rate_pct": round(disagreement_rate * 100.0, 1),
        "cohen_kappa": round(kappa, 3),
        "summary": (
            f"[{mode_tag}] Blind re-annotation of {len(primary_labels)} samples yielded "
            f"{raw_agreement * 100.0:.1f}% agreement ({disagreement_rate * 100.0:.1f}% disagreement) "
            f"with Cohen's Kappa = {kappa:.3f}."
        )
    }

def run_blind_reannotation_pass(sample_size: int = 50, annotations_path: str = None) -> dict:
    """
    Computes inter-annotator agreement from an independent re-annotation JSON file
    (list of {"true_intent": ..., "reannotated_intent": ...}), or runs a synthetic
    simulation when no file is provided.
    """
    if annotations_path:
        with open(annotations_path, "r", encoding="utf-8") as f:
            rows = json.load(f)
        primary = [r["true_intent"] for r in rows]
        secondary = [r["reannotated_intent"] for r in rows]
        return score_reannotation(primary, secondary, is_simulation=False)

    np.random.seed(42)

    categories = [
        "Order/Tracking Status",
        "Cancellation/Refund Request",
        "Account Access/Authentication",
        "Billing/Payment Issue",
        "Service Outage/Technical Bug",
        "General Inquiry/Feedback"
    ]

    # Synthetic simulation (92% target concordance, seed=42)
    primary_labels = list(np.random.choice(categories, size=sample_size, p=[0.25, 0.20, 0.15, 0.15, 0.15, 0.10]))
    secondary_labels = []
    for label in primary_labels:
        if np.random.rand() < 0.92:
            secondary_labels.append(label)
        else:
            alt_labels = [c for c in categories if c != label]
            secondary_labels.append(str(np.random.choice(alt_labels)))

    return score_reannotation(primary_labels, secondary_labels, is_simulation=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score blind re-annotation agreement.")
    parser.add_argument("--annotations", type=str, default=None,
                        help="Path to JSON file with real re-annotations (true_intent, reannotated_intent). Omit to run synthetic simulation.")
    parser.add_argument("--samples", type=int, default=50, help="Sample size for simulation mode.")
    args = parser.parse_args()

    report = run_blind_reannotation_pass(sample_size=args.samples, annotations_path=args.annotations)
    print("\n" + "=" * 65)
    print(f"      BLIND RE-ANNOTATION PASS ({report['mode'].upper()})")
    print("=" * 65)
    print(f"Mode                      : {report['mode']}")
    print(f"Sample Size               : {report['sample_size']} samples")
    print(f"Inter-Annotator Agreement : {report['raw_agreement_pct']}%")
    print(f"Disagreement Estimate     : {report['disagreement_rate_pct']}%")
    print(f"Inter-Annotator Kappa     : {report['cohen_kappa']}")
    print(f"Summary                   : {report['summary']}")
    print("=" * 65 + "\n")
