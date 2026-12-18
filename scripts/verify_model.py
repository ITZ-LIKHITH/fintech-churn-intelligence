"""Run from any directory; exit 1 on historical mismatches or verification errors."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from services.model_service import ModelService, ModelVerificationError, read_csv, verify_original_test


def main():
    try:
        service = ModelService()
        for message in service.compatibility_warnings:
            print(f"COMPATIBILITY WARNING: {message}")
        historical = read_csv(ROOT / "outputs/customer_risk_report.csv")
        print("Feature names/order and predict_proba support: PASS")
        print("Reference: prepared_data.joblib X_test_raw, aligned by customer ID.")
        print("Only configured features enter the pipeline; risk_segment is excluded.")
        comparison = verify_original_test(service, historical)
        mismatches = comparison.loc[~comparison.matches]
        print(f"Historical customers compared: {len(comparison)}")
        print("Tolerance: atol=1e-8, rtol=1e-6")
        print(f"Probability mismatches: {len(mismatches)}")
        print(f"Maximum absolute difference: {comparison.absolute_difference.max():.12g}")
        if not mismatches.empty:
            print("First 10 mismatches:")
            print(mismatches.head(10).to_string(index=False))
        other_mismatches = 0
        for name in ["class_matches", "risk_matches", "label_matches"]:
            count = int((~comparison[name]).sum())
            print(f"{name}: {count} mismatches")
            other_mismatches += count
        return int(bool(len(mismatches) or other_mismatches or service.compatibility_warnings))
    except ModelVerificationError as exc:
        print(f"VERIFICATION FAILED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
