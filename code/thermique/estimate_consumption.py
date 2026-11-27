import json
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CSV = HERE / "donnees" / "mwfr_hist.csv"
OUT = HERE / "resultats"
DAY = "2026-02-18"
HORIZON = 96
STEP_MIN = 15

E_ON = 0.6308
ON_THRESHOLD = 0.2
WINDOW = 20
NEVER = 10000.0

MODELS = ("lin", "k96", "nlin")
VARIANTS = ("bangbang", "graduated")


def load_day():
    df = pd.read_csv(CSV)
    df["t"] = pd.to_datetime(df["interval_start"].str.replace(" UTC", "", regex=False))
    df = df.sort_values("t").reset_index(drop=True)
    mask = df["t"].dt.strftime("%Y-%m-%d") == DAY
    day = df.loc[mask].reset_index(drop=True)
    pre_E = df.loc[~mask, "energy_kWh"].to_numpy(float)[-WINDOW:]
    return day, pre_E


def load_params(name):
    return np.load(OUT / f"params_{name}.npy")


def step_linear(est, t, Te, E, irr, p):
    a1, a2, a3, b = p
    return est + a1 * (Te[t] - est) + a2 * E[t] + a3 * irr[t] + b


def step_nlin(est, t, Te, E, irr, dh, dn, p):
    a1, a2, a3, a4, a5, a6, a7, b = p
    exph = np.exp(-a5 * dh[t])
    expnh = np.exp(-a7 * dn[t])
    return (est + a1 * (Te[t] - est) + a2 * E[t] + a3 * irr[t]
            - a4 * exph + a6 * E[t] * expnh + b)


def command_bangbang(Ti, tmin, tmax, prev, e_on=None):
    e_on = E_ON if e_on is None else e_on
    if Ti > tmax:
        return 0, 0.0
    if Ti < tmin:
        return 1, e_on
    return prev, (e_on if prev else 0.0)


def command_graduated(Ti, tmin, tmax, prev, delta_T, e_on=None):
    e_on = E_ON if e_on is None else e_on
    if Ti > tmax:
        return 0, 0.0
    if Ti < tmin:
        return 1, e_on
    if prev:
        if delta_T > 0 and Ti >= tmax - delta_T:
            e = -(e_on / delta_T) * (Ti - tmax + delta_T) + e_on
            e = float(np.clip(e, 0.0, e_on))
            return (1 if e > 0 else 0), e
        return 1, e_on
    return 0, 0.0


def simulate(model, variant, day, pre_E, delta_T=None):
    p = load_params(model)
    Ti = day["temp_interior"].to_numpy(float)
    Te = day["temp_exterior"].to_numpy(float)
    irr = day["irr_sol"].to_numpy(float)
    tmin = day["Tmin"].to_numpy(float)
    tmax = day["Tmax"].to_numpy(float)
    real_E = day["energy_kWh"].to_numpy(float)
    real_dh = day["delta_t_heat_t"].to_numpy(float)

    n = HORIZON
    est = np.zeros(n)
    E = np.zeros(n)
    on = np.zeros(n, dtype=int)
    dh = np.zeros(n)
    dn = np.zeros(n)
    est[0] = Ti[0]

    hist = deque(pre_E[-WINDOW:], maxlen=WINDOW)
    if real_dh[0] >= NEVER - 1e-6:
        last_on = 0
    else:
        last_on = -int(round(real_dh[0] / STEP_MIN))
    prev = 1 if real_E[0] > ON_THRESHOLD else 0

    for t in range(n):
        if variant == "bangbang":
            state, e = command_bangbang(est[t], tmin[t], tmax[t], prev)
        else:
            dT = (tmax[t] - tmin[t]) if delta_T is None else delta_T
            state, e = command_graduated(est[t], tmin[t], tmax[t], prev, dT)
        E[t], on[t] = e, state

        if state:
            dh[t] = NEVER
            last_on = t
        else:
            dh[t] = min(NEVER, STEP_MIN * (t - last_on))
        hist.append(e)
        dn[t] = float(np.sum(hist))

        if t + 1 < n:
            if model == "nlin":
                est[t + 1] = step_nlin(est[t], t, Te, E, irr, dh, dn, p)
            else:
                est[t + 1] = step_linear(est[t], t, Te, E, irr, p)
        prev = state

    return dict(est=est, E=E, on=on, dh=dh, dn=dn, Ti=Ti, real_E=real_E,
                tmin=tmin, tmax=tmax)


def main():
    day, pre_E = load_day()
    Ti = day["temp_interior"].to_numpy(float)
    real_E = day["energy_kWh"].to_numpy(float)
    real_total = float(np.sum(real_E))
    real_on = int(np.sum(real_E > ON_THRESHOLD))
    print(f"day {DAY}: measured consumption = {real_total:.3f} kWh "
          f"over {real_on} ON steps (of {len(Ti)})\n")

    hours = (np.arange(HORIZON) + 1) * 0.25
    out = {"t": list(range(1, HORIZON + 1)), "hour": hours.tolist(),
           "Tmin": day["Tmin"].tolist(), "Tmax": day["Tmax"].tolist(),
           "real_E": real_E.tolist(), "Ti": Ti.tolist(),
           "Te": day["temp_exterior"].tolist()}
    totals = {}
    print(f"{'model':6s} {'variant':10s} {'kWh_est':>8s} {'ONsteps':>8s} "
          f"{'duty %':>7s} {'dE kWh':>8s} {'corr(E)':>8s}")
    for model in MODELS:
        for variant in VARIANTS:
            s = simulate(model, variant, day, pre_E)
            tot = float(np.sum(s["E"]))
            nons = int(np.sum(s["on"]))
            corr = (np.corrcoef(s["E"], real_E)[0, 1]
                    if np.std(s["E"]) > 0 else float("nan"))
            totals[f"{model}_{variant}"] = dict(total_kWh=tot, on_steps=nons,
                                                delta_kWh=tot - real_total,
                                                corr_energy=float(corr))
            out[f"{model}_{variant}"] = s["E"].tolist()
            print(f"{model:6s} {variant:10s} {tot:8.3f} {nons:8d} "
                  f"{100*nons/HORIZON:7.1f} {tot-real_total:8.3f} {corr:8.3f}")

    pd.DataFrame(out).to_csv(OUT / f"day_{DAY}_consumption.csv", index=False)
    meta = {"day": DAY, "E_on_kWh": E_ON, "P_on_kW": E_ON * 4,
            "window_not_heat_steps": WINDOW, "on_threshold_kWh": ON_THRESHOLD,
            "measured_total_kWh": real_total, "measured_on_steps": real_on,
            "results": totals}
    (OUT / "consumption.json").write_text(json.dumps(meta, indent=2))
    print(f"\nwrote day_{DAY}_consumption.csv and consumption.json")


if __name__ == "__main__":
    main()
