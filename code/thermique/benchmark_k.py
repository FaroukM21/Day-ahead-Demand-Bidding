import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.optimize import differential_evolution

from multi_step_prediction import evaluate_model, simulate_day

DAY = "2026-02-18"
CSV = Path(__file__).resolve().parent / "donnees" / "mwfr_hist.csv"
OUTPUT_HTML = Path(__file__).resolve().parent / "resultats" / "benchmark_k_day.html"
K_VALUES = [1, 2, 4, 6, 12, 24, 48, 96]


def build_dataset(df, K, before=None):
    df = df.copy()
    if before is not None:
        df = df[df["interval_start"].astype(str) < before]
    df.rename(columns={
        "energy_kWh": "E_t", "temp_exterior": "T_e_t",
        "temp_interior": "T_i_t", "irr_sol": "irr_sol_t"}, inplace=True)

    df[f"T_i_t+{K}"] = df["T_i_t"].shift(-K)
    for k in range(1, K):
        df[f"E_t+{k}"] = df["E_t"].shift(-k)
        df[f"irr_sol_t+{k}"] = df["irr_sol_t"].shift(-k)
        df[f"T_e_t+{k}"] = df["T_e_t"].shift(-k)

    columns = ["T_i_t"]
    for k in range(K):
        columns.append("E_t" if k == 0 else f"E_t+{k}")
    for k in range(K):
        columns.append("T_e_t" if k == 0 else f"T_e_t+{k}")
    for k in range(K):
        columns.append("irr_sol_t" if k == 0 else f"irr_sol_t+{k}")
    target = f"T_i_t+{K}"

    data = df[columns + [target]].dropna()
    return (data[columns].to_numpy(dtype=np.float64),
            data[target].to_numpy(dtype=np.float64))


def day_arrays(df):
    day_df = df[df["interval_start"].astype(str).str.startswith(DAY)]
    day_df = day_df.sort_values("interval_start").reset_index(drop=True)
    return (day_df["temp_interior"].to_numpy(dtype=np.float64),
            day_df["temp_exterior"].to_numpy(dtype=np.float64),
            day_df["energy_kWh"].to_numpy(dtype=np.float64),
            day_df["irr_sol"].to_numpy(dtype=np.float64))


def fit_de(X, Y, K):
    bounds = [(0, 1), (0, 1), (0, 1), (-10, 10)]
    result = differential_evolution(
        evaluate_model, bounds, args=(X, Y, K), seed=0, polish=True)
    return result.x, result.fun


def main():
    df = pd.read_csv(CSV)
    Ti, Te, E, Irr = day_arrays(df)
    persistence = np.sqrt(np.mean((Ti[0] - Ti) ** 2))
    print(f"day {DAY}: {len(Ti)} samples | persistence RMSE = {persistence:.3f} K\n")

    rows = []
    for K in K_VALUES:
        X, Y = build_dataset(df, K, before=DAY)
        theta, fit_rmse = fit_de(X, Y, K)
        a1, a2, a3, b = theta
        est = simulate_day(Ti, Te, E, Irr, a1, a2, a3, b)
        day_rmse = float(np.sqrt(np.mean((est - Ti) ** 2)))
        rows.append((K, a1, a2, a3, b, fit_rmse, day_rmse, est))
        print(f"K={K:3d}  a1={a1:.5f} a2={a2:.5f} a3={a3:.5f} b={b:+.5f}"
              f" | fit RMSE={fit_rmse:.3f} | DAY RMSE={day_rmse:.3f} K")

    best = min(rows, key=lambda r: r[6])
    K_best, a1, a2, a3, b, fit_rmse, day_rmse, est = best
    print(f"\nbest K = {K_best} (day RMSE {day_rmse:.3f} K vs persistence {persistence:.3f} K)")

    times = pd.date_range(DAY + " 00:00", periods=len(Ti), freq="15min")
    figure = go.Figure()
    figure.add_trace(go.Scatter(x=times, y=Te, name="Te (exterior)",
                                line=dict(color="#2ca02c", width=1.5, dash="dot"),
                                yaxis="y2"))
    figure.add_trace(go.Scatter(x=times, y=Ti, name="Ti measured",
                                line=dict(color="black", width=2.4, dash="dot")))
    figure.add_trace(go.Scatter(x=times, y=np.full_like(Ti, Ti[0]),
                                name="persistence",
                                line=dict(color="gray", width=1.6, dash="dash")))
    figure.add_trace(go.Scatter(x=times, y=est,
                                name=f"Ti pred (K={K_best}, RMSE {day_rmse:.2f} K)",
                                line=dict(color="#1f77b4", width=2.6)))
    figure.update_layout(
        title=f"Day simulation {DAY} - best K={K_best}",
        xaxis_title="time (UTC)", yaxis_title="temperature (degC)",
        yaxis2=dict(title="Te (degC)", overlaying="y", side="right",
                    showgrid=False),
        hovermode="x unified", width=1000, height=500)
    figure.write_html(OUTPUT_HTML)
    print(f"figure -> {OUTPUT_HTML}")
    figure.show()


if __name__ == "__main__":
    main()
