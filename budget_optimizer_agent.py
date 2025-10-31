# ============================================================
# 📘 AI Campaign Budget Optimization Agent
# ============================================================

import pandas as pd
import numpy as np
from scipy.optimize import linprog

# ============================================================
# 1️⃣ Load and Prepare Data
# ============================================================

def load_and_prepare_data(file_path):
    """Load dataset and compute derived metrics"""
    df = pd.read_csv(file_path)

    # Compute key performance metrics
    df["CTR"] = df["clicks"] / df["impressions"]
    df["CVR"] = df["conversions"] / df["clicks"]
    df["CPC"] = df["spend"] / df["clicks"]
    df["CPA"] = df["spend"] / df["conversions"]
    df["ROAS"] = df["revenue"] / df["spend"]
    df["ROI"] = (df["revenue"] - df["spend"]) / df["spend"]

    return df

# ============================================================
# 2️⃣ Analyze ROI by Channel
# ============================================================

def analyze_roi(df):
    """Summarize ROI and conversions by channel"""
    summary = df.groupby("channel").agg({
        "spend": "sum",
        "conversions": "sum",
        "CPA": "mean",
        "ROI": "mean",
        "ROAS": "mean"
    }).reset_index()

    summary["Conversion_Rate"] = summary["conversions"] / summary["spend"]
    print("\n📊 ROI Summary by Channel:\n", summary)
    return summary

# ============================================================
# 3️⃣ Retrieve Benchmarks
# ============================================================

def get_benchmarks(df):
    """Derive performance benchmarks for each channel"""
    benchmarks = df.groupby("channel").agg({
        "ROI": "mean",
        "ROAS": "mean",
        "CVR": "mean"
    }).reset_index()
    benchmarks.columns = ["channel", "benchmark_ROI", "benchmark_ROAS", "benchmark_CVR"]
    print("\n📈 Channel Benchmarks:\n", benchmarks)
    return benchmarks

# ============================================================
# 4️⃣ Perform Constrained Optimization
# ============================================================

def optimize_budget(df, total_budget):
    """
    Linear programming optimization:
    maximize conversions within total_budget constraint
    """
    channels = df["channel"].values
    cpa = df["CPA"].values  # Cost per acquisition
    avg_conv = df["conversions"].values / df["spend"].values  # conversion efficiency

    # Objective: minimize total CPA cost (maximize conversions)
    c = cpa

    # Constraint: total spend <= total_budget
    A = [np.ones(len(cpa))]
    b = [total_budget]

    # Spend bounds (each channel must get at least 5% and max 40% of budget)
    bounds = [(0.05 * total_budget, 0.4 * total_budget) for _ in channels]

    result = linprog(c=c, A_ub=A, b_ub=b, bounds=bounds, method='highs')

    if result.success:
        allocation = pd.DataFrame({
            "channel": channels,
            "recommended_spend": result.x
        })
        return allocation
    else:
        raise ValueError(f"Optimization failed: {result.message}")

# ============================================================
# 5️⃣ Generate Final Recommendations
# ============================================================

def generate_recommendations(roi_summary, benchmarks, allocations, output_path="recommended_budget_allocation.csv"):
    """Combine ROI insights + optimization output

    Args:
        roi_summary: DataFrame with channel-level ROI summary
        benchmarks: DataFrame with channel benchmarks
        allocations: DataFrame with recommended_spend per channel
        output_path: string path to write output CSV
    """
    df = roi_summary.merge(benchmarks, on="channel", how="left")
    df = df.merge(allocations, on="channel", how="left")

    total_budget = df["recommended_spend"].sum()
    df["Budget_%"] = (df["recommended_spend"] / total_budget) * 100

    df["Expected_Conversions"] = df["recommended_spend"] / df["CPA"]
    df["Expected_Revenue"] = df["Expected_Conversions"] * df["CPA"] * df["ROAS"]

    print("\n✅ Final Recommended Budget Allocation:\n", df)
    # ensure output folder exists and save
    out_path = output_path
    df.to_csv(out_path, index=False)
    print(f"\n📁 Saved results → {out_path}")
    return df

# ============================================================
# 6️⃣ Run Agent
# ============================================================

def main():
    import argparse
    import os

    parser = argparse.ArgumentParser(description="Run budget optimizer agent")
    parser.add_argument("--input", "-i", default="marketing_performance_basic.csv",
                        help="Input CSV file with marketing performance data")
    parser.add_argument("--budget", "-b", type=float, default=5000,
                        help="Total budget to allocate")
    parser.add_argument("--output", "-o", default=os.path.join("results", "recommended_budget_allocation.csv"),
                        help="Output CSV path for recommendations")

    args = parser.parse_args()

    # ensure output directory exists
    out_dir = os.path.dirname(args.output)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    df = load_and_prepare_data(args.input)
    roi_summary = analyze_roi(df)
    benchmarks = get_benchmarks(df)
    allocations = optimize_budget(roi_summary, args.budget)
    # pass output path to save function
    recommendations = generate_recommendations(roi_summary, benchmarks, allocations, output_path=args.output)

if __name__ == "__main__":
    main()
