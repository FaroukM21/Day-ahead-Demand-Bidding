import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CSV = ROOT / "donnees" / "mwfr_hist.csv"
OUT = ROOT / "resultats"
DAY = "2026-02-18"
HORIZON = 96
STEP_H = 0.25
NLIN_COLS = ["temp_interior", "temp_exterior", "energy_kWh", "irr_sol",
             "delta_t_heat_t", "delta_t_not_heat_t"]


def load_raw():
    return pd.read_csv(CSV)


def day_arrays(df, cols):
    day_df = df[df["interval_start"].astype(str).str.startswith(DAY)].sort_values("interval_start")
    return [day_df[c].to_numpy(dtype=np.float64) for c in cols]


def persistence_rmse(Ti):
    return float(np.sqrt(np.mean((Ti[0] - Ti) ** 2)))


def fit_linear(df=None):
    sys.path.insert(0, str(ROOT))
    import thermal_data as data

    dataset = data.load(minutes=15)
    signals = data.signals(dataset)
    index = dataset.index
    train_end = int(np.searchsorted(index.values, np.datetime64(DAY + " 00:00:00")))
    features, target = data.design_matrix(dataset)
    t0 = time.perf_counter()
    coefs = np.linalg.lstsq(features[:train_end], target[:train_end], rcond=None)[0]
    dt = time.perf_counter() - t0

    ti, te, g, e = signals
    origin = train_end
    est = np.empty(HORIZON)
    est[0] = ti[origin]
    for t in range(1, HORIZON):
        i = origin + t - 1
        est[t] = (est[t - 1] + coefs[0] * (te[i] - est[t - 1])
                  + coefs[1] * e[i] + coefs[2] * g[i] + coefs[3])
    measured = ti[origin: origin + HORIZON]
    rmse = float(np.sqrt(np.mean((est - measured) ** 2)))

    return dict(params=coefs.tolist(), train_end=int(train_end),
                rmse_day=rmse, time_s=dt, path=est.tolist(), measured=measured.tolist())


def k96_dataset(df):
    K = HORIZON
    d = df.copy()
    d = d[d["interval_start"].astype(str) < DAY]
    d.rename(columns={"energy_kWh": "E_t", "temp_exterior": "T_e_t",
                      "temp_interior": "T_i_t", "irr_sol": "irr_sol_t"}, inplace=True)
    d[f"T_i_t+{K}"] = d["T_i_t"].shift(-K)
    for k in range(1, K):
        d[f"E_t+{k}"] = d["E_t"].shift(-k)
        d[f"irr_sol_t+{k}"] = d["irr_sol_t"].shift(-k)
        d[f"T_e_t+{k}"] = d["T_e_t"].shift(-k)
    columns = ["T_i_t"]
    for k in range(K):
        columns.append("E_t" if k == 0 else f"E_t+{k}")
    for k in range(K):
        columns.append("T_e_t" if k == 0 else f"T_e_t+{k}")
    for k in range(K):
        columns.append("irr_sol_t" if k == 0 else f"irr_sol_t+{k}")
    data = d[columns + [f"T_i_t+{K}"]].dropna()
    return (data[columns].to_numpy(dtype=np.float64),
            data[f"T_i_t+{K}"].to_numpy(dtype=np.float64))


def fit_k96(df):
    sys.path.insert(0, str(ROOT))
    from scipy.optimize import differential_evolution
    from multi_step_prediction import evaluate_model, simulate_day

    X, Y = k96_dataset(df)
    bounds = [(0, 1), (0, 1), (0, 1), (-10, 10)]
    t0 = time.perf_counter()
    res = differential_evolution(evaluate_model, bounds, args=(X, Y, HORIZON),
                                 seed=0, polish=True)
    dt = time.perf_counter() - t0
    a1, a2, a3, b = res.x

    Ti, Te, E, Irr = day_arrays(df, ["temp_interior", "temp_exterior",
                                     "energy_kWh", "irr_sol"])
    est = simulate_day(Ti, Te, E, Irr, a1, a2, a3, b)
    rmse = float(np.sqrt(np.mean((est - Ti) ** 2)))
    return dict(params=[a1, a2, a3, b], rmse_train=float(res.fun),
                nfev=int(res.nfev), rmse_day=rmse, time_s=dt,
                path=est.tolist(), measured=Ti.tolist())


from numba import njit


@njit
def _exp_model_rmse(params, Ti, Te, E, irr, dt_heat, dt_notheat):
    a1, a2, a3, a4, a5, a6, a7, b = params
    n = len(Ti)
    if n < HORIZON:
        return 1e100
    n_origins = n - HORIZON + 1
    sqerr = 0.0
    count = 0
    for t in range(n_origins):
        est = Ti[t]
        for j in range(1, HORIZON):
            idx = t + j - 1
            exph = np.exp(np.minimum(-a5 * dt_heat[idx], 1000.0))
            expnh = np.exp(np.minimum(-a7 * dt_notheat[idx], 1000.0))
            est = (est + a1 * (Te[idx] - est)
                   + a2 * E[idx] + a3 * irr[idx]
                   - a4 * exph + a6 * E[idx] * expnh + b)
            err = est - Ti[idx + 1]
            sqerr += err * err
            count += 1
    r = np.sqrt(sqerr / count)
    return r if np.isfinite(r) else 1e100


def evaluate_nlin(params, train):
    x = [train[c].to_numpy(dtype=np.float64) for c in NLIN_COLS]
    return float(_exp_model_rmse(params, *x))


def simulate_day_exp(params, day):
    a1, a2, a3, a4, a5, a6, a7, b = params
    Ti = day["temp_interior"].to_numpy()
    Te = day["temp_exterior"].to_numpy()
    E = day["energy_kWh"].to_numpy()
    irr = day["irr_sol"].to_numpy()
    dh = day["delta_t_heat_t"].to_numpy()
    dn = day["delta_t_not_heat_t"].to_numpy()
    n = len(Ti)
    est = np.empty(n)
    est[0] = Ti[0]
    for t in range(1, n):
        est[t] = (est[t - 1] + a1 * (Te[t - 1] - est[t - 1])
                  + a2 * E[t - 1] + a3 * irr[t - 1]
                  - a4 * np.exp(-a5 * dh[t - 1])
                  + a6 * E[t - 1] * np.exp(-a7 * dn[t - 1]) + b)
    return est


def fit_nlin(df):
    from scipy.optimize import differential_evolution

    train = df[df["interval_start"].astype(str) < DAY][NLIN_COLS].dropna().reset_index(drop=True)
    day = df[df["interval_start"].astype(str).str.startswith(DAY)][NLIN_COLS].reset_index(drop=True)
    bounds = [(0, 1), (0, 5), (0, 1), (0, 10), (0, 10), (0, 10), (0, 10), (-5, 5)]
    t0 = time.perf_counter()
    res = differential_evolution(evaluate_nlin, bounds, args=(train,),
                                 seed=0, tol=1e-3, maxiter=250, popsize=10, polish=True)
    dt = time.perf_counter() - t0
    est = simulate_day_exp(res.x, day)
    rmse = float(np.sqrt(np.mean((est - day["temp_interior"].to_numpy()) ** 2)))
    return dict(params=res.x.tolist(), rmse_train=float(res.fun),
                nfev=int(res.nfev), rmse_day=rmse, time_s=dt,
                path=est.tolist(), measured=day["temp_interior"].to_numpy().tolist())


FITTERS = {"lin": fit_linear, "k96": fit_k96, "nlin": fit_nlin}


def do_fit(name):
    out = FITTERS[name](load_raw())
    np.save(OUT / f"params_{name}.npy", np.asarray(out["params"], dtype=float))
    np.save(OUT / f"path_{name}.npy", np.asarray(out["path"], dtype=float))
    meta = {k: v for k, v in out.items() if k not in ("params", "path", "measured")}
    meta["params"] = out["params"]
    (OUT / f"fit_{name}.json").write_text(json.dumps(meta, indent=2))
    print(f"[{name}] {meta}")


def coord_block(xs, ys, fmt=".2f"):
    pts = [f"({x:.2f},{y:.3f})" for x, y in zip(xs, ys)]
    return "\n".join("  " + " ".join(pts[i:i + 8]) for i in range(0, len(pts), 8))


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_raw()
    Ti_all, Te_all, E_all, Irr_all = day_arrays(
        df, ["temp_interior", "temp_exterior", "energy_kWh", "irr_sol"])
    pers = persistence_rmse(Ti_all)
    if np.isnan(Ti_all).any() or np.isnan(Te_all).any():
        print("WARNING: NaN in day input arrays")

    hours = (np.arange(HORIZON) + 1) * STEP_H
    t_idx = np.arange(1, HORIZON + 1)

    curves = {"t": t_idx.tolist(), "hour": hours.tolist(), "Ti": Ti_all.tolist(), "Te": Te_all.tolist()}
    rmses = {"persistence": pers}
    paths = {}

    for name in ("lin", "k96", "nlin"):
        meta = json.loads((OUT / f"fit_{name}.json").read_text())
        path = np.load(OUT / f"path_{name}.npy")
        rmse = float(np.sqrt(np.mean((path - Ti_all) ** 2)))
        meta["rmse_day"] = rmse
        (OUT / f"fit_{name}.json").write_text(json.dumps(meta, indent=2))
        rmses[name] = rmse
        paths[name] = path
        curves[name] = path.tolist()
        print(f"[{name}] day RMSE (re-scored) = {rmse:.4f}  K  (reported {meta['rmse_day']:.4f})")

    curves["pers"] = np.full_like(Ti_all, Ti_all[0]).tolist()
    pd.DataFrame(curves).to_csv(OUT / f"day_{DAY}_curves.csv", index=False)

    metadata = {
        "day": DAY, "steps": HORIZON, "step_hours": STEP_H,
        "rmse_K": rmses,
        "config": {
            "lin": "OLS strict before day, open-loop 96-step from midnight",
            "k96": "DE K=96 closed-form, fit strict before day, simulate_day",
            "nlin": "DE 8-params exp-memory, fit strict before day, simulate_day_exp",
        },
    }
    (OUT / "metadata.json").write_text(json.dumps(metadata, indent=2))

    ti_pts = coord_block(hours, Ti_all)
    te_pts = coord_block(hours, Te_all)
    pers_pts = f"({hours[0]:.2f},{Ti_all[0]:.3f}) ({hours[-1]:.2f},{Ti_all[0]:.3f})"

    def figure(label, caption, extra):
        return ("\\begin{figure}[htbp]\n\\centering\n\\begin{tikzpicture}\n"
                "\\begin{axis}[width=0.92\\linewidth,height=5.4cm,\n"
                "  xlabel={heure (UTC)}, ylabel={$T_i$ (\\textdegree C)},\n"
                "  grid=major, legend pos=south east,\n"
                "  xtick={0,4,8,12,16,20,24},\n"
                "  every axis plot/.append style={line width=1.1pt}]\n"
                + extra + "\n"
                "\\end{axis}\n\\end{tikzpicture}\n"
                f"\\caption{{{caption}}}\n"
                f"\\label{{{label}}}\n\\end{{figure}}")

    fig_linear = figure(
        "fig:linear",
        f"Indoor-temperature estimate obtained with the one-step 1R1C model "
        f"(RMSE {rmses['lin']:.2f}~°C; 96-step open-loop forecast launched at midnight), "
        f"together with the persistence predictor (RMSE {pers:.2f}~°C).",
        f"\\addplot[color=black, densely dashed] coordinates {{\n{ti_pts}\n}};\n"
        f"\\addplot[color=blue!70!black] coordinates {{\n{coord_block(hours, paths['lin'])}\n}};\n"
        f"\\addplot[color=black!40, densely dotted] coordinates {{{pers_pts}}};\n"
        f"\\legend{{measured $T_i$, one-step 1R1C, persistence}}")

    fig_k96 = figure(
        "fig:k96",
        f"Temperature evolution with multi-step identification at $K=96$ against "
        f"the persistence predictor (RMSE {rmses['k96']:.2f}~°C vs "
        f"persistence {pers:.2f}~°C).",
        f"\\addplot[color=black, densely dashed] coordinates {{\n{ti_pts}\n}};\n"
        f"\\addplot[color=red!70!black] coordinates {{\n{coord_block(hours, paths['k96'])}\n}};\n"
        f"\\addplot[color=black!40, densely dotted] coordinates {{{pers_pts}}};\n"
        f"\\legend{{measured $T_i$, multi-step $K=96$, persistence}}")

    fig_nlin = figure(
        "fig:nlin",
        f"Indoor-temperature evolution with the nonlinear exponential model "
        f"(RMSE {rmses['nlin']:.2f}~°C), together with the persistence "
        f"predictor (RMSE {pers:.2f}~°C).",
        f"\\addplot[color=black, densely dashed] coordinates {{\n{ti_pts}\n}};\n"
        f"\\addplot[color=green!50!black] coordinates {{\n{coord_block(hours, paths['nlin'])}\n}};\n"
        f"\\addplot[color=black!40, densely dotted] coordinates {{{pers_pts}}};\n"
        f"\\legend{{measured $T_i$, nonlinear exponential, persistence}}")

    (OUT / "fig_linear.tex").write_text(fig_linear, encoding="utf-8")
    (OUT / "fig_k96.tex").write_text(fig_k96, encoding="utf-8")
    (OUT / "fig_nlin.tex").write_text(fig_nlin, encoding="utf-8")
    print("wrote csv, metadata.json, fig_linear.tex, fig_k96.tex, fig_nlin.tex")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit").add_argument("method", choices=list(FITTERS))
    sub.add_parser("build")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.cmd == "fit":
        do_fit(args.method)
    elif args.cmd == "build":
        build()


if __name__ == "__main__":
    main()
