import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from storage import load_all_metrics_df, load_all_red_flags_df
from synthesis_agents import run_research_agent


GROUND_TRUTH_KPIS = [
    ("Apex Cloud Corp", "Revenue", 1420.0, 2),
    ("Apex Cloud Corp", "EBITDA", 385.0, 2),
    ("Apex Cloud Corp", "Net Debt", 120.0, 2),
    ("NovaGrid Energy Ltd", "Revenue", 980.0, 2),
    ("NovaGrid Energy Ltd", "Net Debt", 1150.0, 2),
    ("NovaGrid Energy Ltd", "Operating Margin", 5.8, 2),
]


def run_evaluation_suite() -> None:
    print("=== FinSightAI Automated Evaluation Suite ===\n")
    metrics_df = load_all_metrics_df()
    flags_df = load_all_red_flags_df()

    if metrics_df.empty:
        print("FAIL: No extracted metrics found in SQLite. Run `python src/analysis_agents.py` first.")
        sys.exit(1)

    # 1. Numerical & Page Citation Accuracy Check
    passed_kpis = 0
    for company, metric_name, expected_val, expected_page in GROUND_TRUTH_KPIS:
        row = metrics_df[
            (metrics_df["company_name"] == company) & (metrics_df["metric_name"] == metric_name)
        ]
        if not row.empty:
            actual_val = float(row.iloc[0]["value"])
            actual_page = int(row.iloc[0]["page_number"])
            if abs(actual_val - expected_val) < 0.01 and actual_page == expected_page:
                passed_kpis += 1
                print(f"[PASS] {company} | {metric_name}: {actual_val} (Page {actual_page})")
            else:
                print(
                    f"[FAIL] {company} | {metric_name}: expected {expected_val} (p.{expected_page}), "
                    f"got {actual_val} (p.{actual_page})"
                )
        else:
            print(f"[FAIL] {company} | {metric_name}: missing from extracted KPIs")

    kpi_acc = (passed_kpis / len(GROUND_TRUTH_KPIS)) * 100
    print(f"\n-> KPI Extraction & Citation Accuracy: {kpi_acc:.1f}% ({passed_kpis}/{len(GROUND_TRUTH_KPIS)})")

    # 2. High-Severity Risk Detection Recall Check
    novagrid_high = flags_df[
        (flags_df["company_name"] == "NovaGrid Energy Ltd") & (flags_df["severity"] == "HIGH")
    ]
    print(f"-> NovaGrid HIGH Severity Red Flags Caught: {len(novagrid_high)} (Expected >= 2)")

    # 3. Hallucination Refusal Guardrail Test
    answer, _ = run_research_agent("What was Apex Cloud Corp's revenue in FY2029?")
    refusal_passed = "cannot verify" in answer.lower()
    print(f"-> Hallucination Refusal Test (Out-of-Scope FY2029 Query): {'PASS' if refusal_passed else 'FAIL'}")
    print(f"   Model Output: {answer}\n")


if __name__ == "__main__":
    run_evaluation_suite()