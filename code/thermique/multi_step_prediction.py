from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import differential_evolution


@njit
def evaluate_model(params, Xdata, Ydata, K):
    a1, a2, a3, b = params

    n = Xdata.shape[0]
    pred = np.zeros(n)

    for i in range(n):
        x = Xdata[i]

        T_i = x[0]
        E = x[1:K+1]
        T_e = x[K+1:2*K+1]
        irr_sol = x[2*K+1:3*K+1]

        w = np.empty(K)
        for k in range(K):
            w[k] = (1 - a1) ** (K - k - 1)

        y_pred = (1 - a1) ** (K - 1) * T_i + a1 * w[0] * (T_e[0] - T_i)

        for k in range(K):
            y_pred += a2 * w[k] * E[k]
            y_pred += a3 * w[k] * irr_sol[k]

        for k in range(1, K):
            y_pred += a1 * w[k] * T_e[k]

        for k in range(K):
            y_pred += b * (1 - a1) ** k

        pred[i] = y_pred

    return np.sqrt(np.mean((pred - Ydata)**2))


def train(df: pd.DataFrame, K):
    df = df.copy()

    df.rename(
        columns={
            "energy_kWh": "E_t",
            "temp_exterior": "T_e_t",
            "temp_interior": "T_i_t",
            "irr_sol": "irr_sol_t"
        },
        inplace=True
    )

    df[f"T_i_t+{K}"] = df["T_i_t"].shift(-K)

    for k in range(1, K):
        df[f"E_t+{k}"] = df["E_t"].shift(-k)
        df[f"irr_sol_t+{k}"] = df["irr_sol_t"].shift(-k)
        df[f"T_e_t+{k}"] = df["T_e_t"].shift(-k)

    columns = ["T_i_t"]

    for k in range(K):
        if k == 0:
            columns.append("E_t")
        else:
            columns.append(f"E_t+{k}")

    for k in range(K):
        if k == 0:
            columns.append("T_e_t")
        else:
            columns.append(f"T_e_t+{k}")

    for k in range(K):
        if k == 0:
            columns.append("irr_sol_t")
        else:
            columns.append(f"irr_sol_t+{k}")

    target = f"T_i_t+{K}"

    data = df[columns + [target]].dropna()

    Xdata = data[columns].to_numpy(dtype=np.float64)
    Ydata = data[target].to_numpy(dtype=np.float64)

    bounds = [
        (0, 1),
        (0, 1),
        (0, 1),
        (-10, 10)
    ]

    result = differential_evolution(
        evaluate_model,
        bounds=bounds,
        args=(Xdata, Ydata, K),
        polish=True
    )

    return result

@njit
def simulate_day(T_i_t, T_e_t, E_t, irr_sol_t, a1, a2, a3, b):
    T = len(T_i_t)
    temp_estimated_day = np.zeros(T)
    temp_estimated_day[0] = T_i_t[0]

    for t in range(1, T):
        prev_temp = temp_estimated_day[t-1]

        term1 = a1 * (T_e_t[t-1] - prev_temp)
        if term1 < -1000.0: term1 = -1000.0
        elif term1 > 1000.0: term1 = 1000.0

        term2 = a2 * E_t[t-1]
        if term2 < 0.0: term2 = 0.0
        elif term2 > 1000.0: term2 = 1000.0

        term3 = a3 * irr_sol_t[t-1]
        if term3 < 0.0: term3 = 0.0
        elif term3 > 1000.0: term3 = 1000.0


        temp_estimated_day[t] = prev_temp + term1 + term2 + term3 + b

    return temp_estimated_day

if __name__ == "__main__":
    df = pd.read_csv(Path(__file__).resolve().parent / "donnees" / "mwfr_hist.csv")
    result = train(df, 25)
    print(result)
    a1,a2,a3,b = result.x

    day = "2026-02-18"

    day_df = df[df["interval_start"].astype(str).str.startswith(day)]
    day_df = day_df.sort_values("interval_start").reset_index(drop=True)

    T_i_t = day_df["temp_interior"].to_numpy(dtype=np.float64)
    T_e_t = day_df["temp_exterior"].to_numpy(dtype=np.float64)
    E_t = day_df["energy_kWh"].to_numpy(dtype=np.float64)
    irr_sol_t = day_df["irr_sol"].to_numpy(dtype=np.float64)

    temp_estimated_day = simulate_day(T_i_t, T_e_t, E_t, irr_sol_t, a1, a2, a3, b)

    rmse = np.sqrt(np.mean((temp_estimated_day - T_i_t) ** 2))
    print(f"RMSE jour {day} (simulate_day) : {rmse:.3f} K")

    temp_persistence = np.full_like(T_i_t, T_i_t[0])
    rmse_persist = np.sqrt(np.mean((temp_persistence - T_i_t) ** 2))
    print(f"RMSE jour {day} (persistance)   : {rmse_persist:.3f} K")
