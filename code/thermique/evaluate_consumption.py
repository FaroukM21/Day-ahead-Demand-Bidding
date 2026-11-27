import argparse
import hashlib
import json
import sys
import warnings
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import differential_evolution, minimize_scalar

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from estimate_consumption import (
    E_ON, ON_THRESHOLD, WINDOW, NEVER, STEP_MIN, HORIZON,
    step_linear, step_nlin, command_bangbang, command_graduated,
)

CSV = HERE / "donnees" / "mwfr_hist.csv"
OUT_BASE = HERE / "resultats"
OUT = OUT_BASE
SEED = 42
TRAIN_FRAC = 0.70
HEAT_KWH = 0.5

MODELS = ("lin", "k96", "nlin", "physnet")
VARIANTS = ("bangbang", "graduated")
PHYS_VARIANT = "closed"
NEEDED = ["temp_interior", "temp_exterior", "irr_sol", "energy_kWh",
          "delta_t_heat_t", "delta_t_not_heat_t", "Tmin", "Tmax"]
NLIN_COLS = ["temp_interior", "temp_exterior", "energy_kWh", "irr_sol",
             "delta_t_heat_t", "delta_t_not_heat_t"]

PHYS_DEPTH = 24
PHYS_ENERGY2W = 4000.0
PHYS_THRESH_KWH = 0.1
PHYS_EPOCHS = 75
PHYS_SEED = 1

PHYS_NET = {
    "lr": 0.001, "batch_size": 2048, "lambda_value": 0.5,
    "action_loss_weight": 10, "burst_weight": 20, "delta_t": 15 * 60,
    "physics_init": {"c11": 2.0e-05, "c12": 1.7e-05, "c21": 4.0e-06,
                     "c22": 4.0e-06, "b1": 8.0e-07, "d11": 4e-08,
                     "d12": 4e-08, "d13": 2.0e-07, "d21": 2.5e-09,
                     "d22": 2.5e-09, "d23": 0.0},
    "encoding_network": {"input_size": 2 * PHYS_DEPTH, "fc": [64] * 2,
                         "output_size": 1, "activation": "tanh",
                         "dropout_rate": 0.01},
    "mdp_network": {"input_size": 8, "fc": [128] * 1, "output_size": 2,
                    "activation": "tanh", "dropout_rate": 0.05}}

_PHYS_IMPORTED = False


def _physnet_paths():
    global _PHYS_IMPORTED
    if not _PHYS_IMPORTED:
        sys.path.insert(0, str(HERE / "physnet"))
        _PHYS_IMPORTED = True
    return OUT / "physnet_ckpt" / "heater.ckpt"


def load_frame():
    df = pd.read_csv(CSV)
    df["time"] = pd.to_datetime(df["interval_start"].str.replace(" UTC", "", regex=False))
    df = df.sort_values("time").reset_index(drop=True)
    df["day"] = df["time"].dt.strftime("%Y-%m-%d")
    df = df.dropna(subset=NEEDED).reset_index(drop=True)
    df["temp_setpoint"] = df["temp_setpoint"].ffill().fillna(0.0)
    df["temp_sensitivity"] = df["temp_sensitivity"].fillna(0.5)
    df["tod"] = df["time"].dt.hour * 60 + df["time"].dt.minute
    counts = df.groupby("day").size()
    full = set(counts[counts == HORIZON].index)
    df = df[df["day"].isin(full)].reset_index(drop=True)
    return df


def split_days(frame):
    days = sorted(frame["day"].unique())
    day_kwh = frame.groupby("day")["energy_kWh"].sum()
    rng = np.random.default_rng(SEED)
    train, test = [], []
    strata = {"heating": 0, "no_heating": 0}
    for label, heating in (("heating", True), ("no_heating", False)):
        pool = [d for d in days if (day_kwh[d] > HEAT_KWH) == heating]
        rng.shuffle(pool)
        ntr = int(round(TRAIN_FRAC * len(pool)))
        train += pool[:ntr]
        test += pool[ntr:]
        strata[label] = {"n": len(pool), "train": ntr, "test": len(pool) - ntr}
    return set(train), set(test), strata


def fit_linear(frame, train):
    Ti = frame["temp_interior"].to_numpy(float)
    Te = frame["temp_exterior"].to_numpy(float)
    E = frame["energy_kWh"].to_numpy(float)
    G = frame["irr_sol"].to_numpy(float)
    day = frame["day"].to_numpy()
    feat = np.column_stack([Te[:-1] - Ti[:-1], E[:-1], G[:-1], np.ones(len(Ti) - 1)])
    tgt = Ti[1:] - Ti[:-1]
    m = np.isin(day[:-1], list(train)) & np.isin(day[1:], list(train))
    coef = np.linalg.lstsq(feat[m], tgt[m], rcond=None)[0]
    pred = feat[m] @ coef
    rmse = float(np.sqrt(np.mean((pred - tgt[m]) ** 2)))
    return coef, {"rmse_train_1step": rmse, "n_samples": int(m.sum())}


def _k96_windows(frame, train):
    K = HORIZON
    tr = np.array(sorted(train))
    Ti = frame["temp_interior"].to_numpy(float)
    Te = frame["temp_exterior"].to_numpy(float)
    E = frame["energy_kWh"].to_numpy(float)
    G = frame["irr_sol"].to_numpy(float)
    day = frame["day"].to_numpy()
    n = len(Ti)
    idx = np.arange(0, n - K)
    Ew = np.column_stack([E[idx + k] for k in range(K)])
    Tw = np.column_stack([Te[idx + k] for k in range(K)])
    Gw = np.column_stack([G[idx + k] for k in range(K)])
    m = np.isin(day[idx], tr) & np.isin(day[idx + K], tr)
    return Ti[idx][m], Ew[m], Tw[m], Gw[m], Ti[idx + K][m], Te[idx][m]


def fit_k96(frame, train):
    K = HORIZON
    Ti0, Ew, Tw, Gw, Y, _ = _k96_windows(frame, train)
    kk = np.arange(K)

    def obj(a1):
        b1 = 1.0 - a1
        w = b1 ** (K - 1 - kk)
        fixed = b1 ** (K - 1) * Ti0 + a1 * b1 ** (K - 1) * (Tw[:, 0] - Ti0) + a1 * (Tw[:, 1:] @ w[1:])
        A = np.column_stack([Ew @ w, Gw @ w, np.full(len(Y), np.sum(b1 ** kk))])
        beta, *_ = np.linalg.lstsq(A, Y - fixed, rcond=None)
        r = Y - fixed - A @ beta
        return float(np.mean(r * r)), beta

    grid = np.linspace(1e-4, 0.5, 2001)
    sse = np.array([obj(a)[0] for a in grid])
    j = int(np.argmin(sse))
    lo, hi = grid[max(j - 1, 0)], grid[min(j + 1, len(grid) - 1)]
    res = minimize_scalar(lambda a: obj(a)[0], bounds=(lo, hi), method="bounded",
                          options={"xatol": 1e-8})
    a1 = float(res.x)
    sse, beta = obj(a1)
    a2, a3, b = beta
    return np.array([a1, a2, a3, b]), {"rmse_train_k96": float(np.sqrt(sse)),
                                       "n_windows": int(len(Y)), "a1": a1}


@njit
def _eval_nlin(params, Ti, Te, E, irr, dh, dn, origins, K):
    a1, a2, a3, a4, a5, a6, a7, b = params
    sq = 0.0
    count = 0
    for oi in range(len(origins)):
        t = origins[oi]
        est = Ti[t]
        for j in range(1, K):
            idx = t + j - 1
            exph = np.exp(np.minimum(-a5 * dh[idx], 1000.0))
            expnh = np.exp(np.minimum(-a7 * dn[idx], 1000.0))
            est = (est + a1 * (Te[idx] - est) + a2 * E[idx] + a3 * irr[idx]
                   - a4 * exph + a6 * E[idx] * expnh + b)
            err = est - Ti[idx + 1]
            sq += err * err
            count += 1
    r = np.sqrt(sq / count)
    return r if np.isfinite(r) else 1e100


def fit_nlin(frame, train):
    arrs = [frame[c].to_numpy(float) for c in NLIN_COLS]
    day = frame["day"].to_numpy()
    K = HORIZON
    tr = np.array(sorted(train))
    n = len(day)
    idx = np.arange(0, n - K)
    origins = idx[np.isin(day[idx], tr) & np.isin(day[idx + K], tr)]
    bounds = [(0, 1), (0, 5), (0, 1), (0, 10), (0, 10), (0, 10), (0, 10), (-5, 5)]
    res = differential_evolution(_eval_nlin, bounds, args=(*arrs, origins, K),
                                 seed=0, tol=1e-3, maxiter=250, popsize=10, polish=True)
    return np.asarray(res.x), {"rmse_train_nlin": float(res.fun),
                               "n_origins": int(len(origins)), "nfev": int(res.nfev)}


def physnet_samples(frame, train):
    tr = np.array(sorted(train))
    day = frame["day"].to_numpy()
    Ti = frame["temp_interior"].to_numpy(float)
    E = frame["energy_kWh"].to_numpy(float)
    U = np.where(E < PHYS_THRESH_KWH, 0.0, E * PHYS_ENERGY2W)
    tod = frame["tod"].to_numpy(float)
    irr = frame["irr_sol"].to_numpy(float)
    Te = frame["temp_exterior"].to_numpy(float)
    sp = frame["temp_setpoint"].to_numpy(float)
    se = frame["temp_sensitivity"].to_numpy(float)
    d = PHYS_DEPTH
    n = len(Ti)
    X = np.zeros((n, 7 + 2 * d))
    Y = np.zeros((n, 2))
    cnt = 0
    for i in range(d, n - 1):
        if not np.isin(day[i - d:i + 2], tr).all():
            continue
        X[cnt, 0] = tod[i]
        X[cnt, 1] = Ti[i]
        X[cnt, 2:2 + d] = Ti[i - d:i][::-1]
        X[cnt, 2 + d] = U[i]
        X[cnt, 3 + d:3 + 2 * d] = U[i - d:i][::-1]
        X[cnt, 3 + 2 * d] = irr[i]
        X[cnt, 4 + 2 * d] = Te[i]
        X[cnt, 5 + 2 * d] = sp[i]
        X[cnt, 6 + 2 * d] = se[i]
        Y[cnt, 0] = Ti[i + 1]
        Y[cnt, 1] = U[i]
        cnt += 1
    return X[:cnt], Y[:cnt]


def load_physnet(path):
    _physnet_paths()
    from PhysNet_Heater import PhysNetHeater
    m = PhysNetHeater.load_from_checkpoint(path, parameter_dict=PHYS_NET)
    m.eval()
    return m


def fit_physnet(frame, train):
    _physnet_paths()
    import torch
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import ModelCheckpoint
    from train_heater import prepare_data
    from utils.support_functions import inverse_transform_action, inverse_transform_temp
    from PhysNet_Heater import PhysNetHeater

    X, Y = physnet_samples(frame, train)
    data = prepare_data({"x_agg_k": X, "label_k": Y, "depth": PHYS_DEPTH,
                         "heater_id": np.ones(len(X))})
    torch.manual_seed(PHYS_SEED)
    net = PhysNetHeater(PHYS_NET)
    net.add_training_data(data)
    ckpt_dir = OUT / "physnet_ckpt"
    cb = ModelCheckpoint(dirpath=ckpt_dir, filename="heater", save_top_k=1,
                         monitor="loss", mode="min")
    trainer = pl.Trainer(max_epochs=PHYS_EPOCHS, min_epochs=1, accelerator="cpu",
                         devices=1, callbacks=[cb], logger=False,
                         enable_progress_bar=False, enable_model_summary=False,
                         num_sanity_val_steps=0)
    trainer.fit(net)
    best = str(ckpt_dir / "heater.ckpt")
    m = load_physnet(best)
    pred = m.predict(data["x_agg_k"])
    pt = inverse_transform_temp(pred[:, 0:1])
    lt = inverse_transform_temp(data["label_k"][:, 0:1])
    pc = inverse_transform_action(pred[:, 1:2])
    lc = inverse_transform_action(data["label_k"][:, 1:2])
    return best, {
        "rmse_temp_1step": float(np.sqrt(np.mean((pt - lt) ** 2))),
        "rmse_consump_w": float(np.sqrt(np.mean((pc - lc) ** 2))),
        "n_samples": int(len(X))}


def simulate_physnet(model, day_frame, pre):
    _physnet_paths()
    from train_heater import scale_inputs
    from utils.support_functions import inverse_transform_action, inverse_transform_temp
    d = PHYS_DEPTH
    Ti = day_frame["temp_interior"].to_numpy(float)
    Te = day_frame["temp_exterior"].to_numpy(float)
    irr = day_frame["irr_sol"].to_numpy(float)
    sp = day_frame["temp_setpoint"].to_numpy(float)
    se = day_frame["temp_sensitivity"].to_numpy(float)
    tod = day_frame["tod"].to_numpy(float)
    real_E = day_frame["energy_kWh"].to_numpy(float)

    pre_T = pre["temp_interior"].to_numpy(float)
    pre_E = pre["energy_kWh"].to_numpy(float)
    pre_U = np.where(pre_E < PHYS_THRESH_KWH, 0.0, pre_E * PHYS_ENERGY2W)

    n = HORIZON
    est = np.zeros(n)
    E = np.zeros(n)
    on = np.zeros(n, dtype=int)
    est[0] = Ti[0]

    Twin = pre_T[-d:].copy()
    Uwin = pre_U[-d:].copy()
    Ucur = pre_U[-1]
    row = np.zeros(7 + 2 * d)
    for t in range(n):
        row[0] = tod[t]
        row[1] = est[t]
        row[2:2 + d] = Twin
        row[2 + d] = Ucur
        row[3 + d:3 + 2 * d] = Uwin
        row[3 + 2 * d] = irr[t]
        row[4 + 2 * d] = Te[t]
        row[5 + 2 * d] = sp[t]
        row[6 + 2 * d] = se[t]
        out = model.predict(scale_inputs(row[None, :], d))[0]
        u_w = max(float(inverse_transform_action(out[1:2])[0]), 0.0)
        E[t] = u_w / PHYS_ENERGY2W
        on[t] = 1 if E[t] > ON_THRESHOLD else 0
        if t + 1 < n:
            est[t + 1] = float(inverse_transform_temp(out[0:1])[0])
            Twin = np.concatenate([Twin[1:], [est[t + 1]]])
            Uwin = np.concatenate([Uwin[1:], [Ucur]])
            Ucur = u_w
    return est, E, on, real_E


def simulate(model, variant, day_frame, params, pre, e_on=None, delta_T=None):
    if model == "physnet":
        return simulate_physnet(params, day_frame, pre)
    pre_E = pre["energy_kWh"].to_numpy(float)[-WINDOW:]
    Ti = day_frame["temp_interior"].to_numpy(float)
    Te = day_frame["temp_exterior"].to_numpy(float)
    irr = day_frame["irr_sol"].to_numpy(float)
    tmin = day_frame["Tmin"].to_numpy(float)
    tmax = day_frame["Tmax"].to_numpy(float)
    real_E = day_frame["energy_kWh"].to_numpy(float)
    real_dh = day_frame["delta_t_heat_t"].to_numpy(float)
    n = HORIZON

    est = np.zeros(n)
    E = np.zeros(n)
    on = np.zeros(n, dtype=int)
    dh = np.zeros(n)
    dn = np.zeros(n)
    est[0] = Ti[0]
    hist = deque(pre_E[-WINDOW:], maxlen=WINDOW)
    last_on = 0 if real_dh[0] >= NEVER - 1e-6 else -int(round(real_dh[0] / STEP_MIN))
    prev = 1 if real_E[0] > ON_THRESHOLD else 0

    for t in range(n):
        if variant == "bangbang":
            state, e = command_bangbang(est[t], tmin[t], tmax[t], prev, e_on)
        else:
            dT = (tmax[t] - tmin[t]) if delta_T is None else delta_T
            state, e = command_graduated(est[t], tmin[t], tmax[t], prev, dT, e_on)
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
                est[t + 1] = step_nlin(est[t], t, Te, E, irr, dh, dn, params)
            else:
                est[t + 1] = step_linear(est[t], t, Te, E, irr, params)
        prev = state
    return est, E, on, real_E


def evaluate(frame, test_days, params, e_on, delta_T_by):
    day_arr = frame["day"].to_numpy()
    pos = {d: np.where(day_arr == d)[0] for d in test_days}
    acc = {f"{m}_{v}": {"se_T": 0.0, "nn": 0, "e_est": 0.0, "se_E": 0.0,
                        "on": 0, "daily": [], "day_T": [], "day_E": []}
           for m in MODELS for v in (("closed",) if m == "physnet" else VARIANTS)}
    real_total = 0.0
    real_on = 0
    n_days = 0
    for d in sorted(test_days):
        p = pos[d]
        if p[0] < PHYS_DEPTH:
            continue
        n_days += 1
        day_frame = frame.iloc[p]
        pre = frame.iloc[p[0] - PHYS_DEPTH:p[0]]
        real_E = day_frame["energy_kWh"].to_numpy(float)
        Ti = day_frame["temp_interior"].to_numpy(float)
        real_total += float(real_E.sum())
        real_on += int((real_E > ON_THRESHOLD).sum())
        for m in MODELS:
            for v in (("closed",) if m == "physnet" else VARIANTS):
                dT = None if v in ("bangbang", "closed") else delta_T_by[m]
                est, E, on, _ = simulate(m, v, day_frame, params[m], pre, e_on, dT)
                a = acc[f"{m}_{v}"]
                a["se_T"] += float(np.sum((est - Ti) ** 2))
                a["nn"] += len(Ti)
                a["e_est"] += float(E.sum())
                a["se_E"] += float(np.sum((E - real_E) ** 2))
                a["on"] += int(on.sum())
                a["daily"].append(E.sum() - real_E.sum())
                a["day_T"].append(float(np.sqrt(np.mean((est - Ti) ** 2))))
                a["day_E"].append(float(np.sqrt(np.mean((E - real_E) ** 2))))
    rows = []
    for m in MODELS:
        for v in (("closed",) if m == "physnet" else VARIANTS):
            a = acc[f"{m}_{v}"]
            bias = a["e_est"] - real_total
            day_T = np.asarray(a["day_T"])
            day_E = np.asarray(a["day_E"])
            rows.append({
                "model": m, "variant": v,
                "rmse_T_K": float(np.sqrt(a["se_T"] / a["nn"])),
                "e_est_kWh": a["e_est"], "bias_kWh": bias,
                "bias_pct": 100.0 * bias / real_total,
                "rmse_E_step_kWh": float(np.sqrt(a["se_E"] / a["nn"])),
                "on_est_perday": a["on"] / n_days,
                "mae_daily_kWh": float(np.mean(np.abs(a["daily"]))),
                "day_T_min": float(day_T.min()), "day_T_mean": float(day_T.mean()),
                "day_T_max": float(day_T.max()),
                "day_E_min": float(day_E.min()), "day_E_mean": float(day_E.mean()),
                "day_E_max": float(day_E.max()),
            })
    return rows, {"n_days": n_days, "real_total_kWh": real_total,
                  "real_on_perday": real_on / n_days}


def write_tex(rows, info, path, e_on, dTs):
    real = info["real_total_kWh"]
    dT_txt = ", ".join(f"{k} {v:.3f}~C" for k, v in dTs.items())
    lines = [r"\begin{table}[htbp]", r"\centering",
             r"\caption{Closed-loop consumption estimation on the test days "
             r"(" + str(info["n_days"]) + r" days, measured total "
             + f"{real:.1f}" + r"\,kWh). $P_N$ = mean ON-step energy and "
             r"$\delta_T$ = mean positive 15-min full-power indoor temperature "
             r"rise of the train.}",
             r"\label{tab:consumption-eval}",
             r"\small\setlength{\tabcolsep}{6pt}\begin{tabular}{llrr}",
             r"\hline",
             r"Model & Variant & RMSE $T_i$ (K) & RMSE $E$ (kWh) \\",
             r"\hline"]
    names = {"lin": "1R1C one-step", "k96": "1R1C $K{=}96$", "nlin": "nonlinear",
             "physnet": "PhysNet"}
    vars_ = {"bangbang": "on/off", "graduated": "graduated",
             "closed": "closed loop"}
    for r in rows:
        lines.append(
            f"{names[r['model']]} & {vars_[r['variant']]} & "
            f"{r['rmse_T_K']:.2f} & {r['rmse_E_step_kWh']:.3f} \\\\")
    lines += [r"\hline",
              r"\multicolumn{4}{l}{\footnotesize RMSEs pooled over the "
              + f"{info['n_days'] * HORIZON}" + r" test steps ($96$ per day); "
              r"measured total "
              + f"{real:.1f}" + r"\,kWh.}\\" + "\n",
              r"\multicolumn{4}{l}{\footnotesize $E_{\rm ON}$=" + f"{e_on:.3f}"
              + r"\,kWh, $\delta_T$=" + dT_txt + r".}\\",
              r"\end{tabular}", r"\end{table}"]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def train_delta_T(frame, train, full_power_kWh=0.5):
    sub = frame[frame["day"].isin(train)]
    Ti = sub["temp_interior"].to_numpy(float)
    e = sub["energy_kWh"].to_numpy(float)
    r = np.diff(Ti)[e[1:] > full_power_kWh]
    return float(r[r > 0].mean())


def train_on_energy(frame, train):
    sub = frame[frame["day"].isin(train)]
    return float(sub.loc[sub["energy_kWh"] > ON_THRESHOLD, "energy_kWh"].mean())


def split_signature(train):
    return hashlib.sha1("|".join(sorted(train)).encode()).hexdigest()[:16]


def cache_valid(sig, force=False):
    if force:
        return False
    files = [OUT / f"params_eval_{m}.npy" for m in MODELS if m != "physnet"]
    files += [OUT / "eval_refit.json"]
    files += [_physnet_paths()]
    if not all(f.exists() for f in files):
        return False
    meta = json.loads((OUT / "eval_refit.json").read_text())
    return (meta.get("seed") == SEED and meta.get("split_signature") == sig
            and "physnet" in meta)


def main():
    global OUT
    if args.out:
        OUT = OUT_BASE / args.out
    OUT.mkdir(parents=True, exist_ok=True)
    frame = load_frame()
    train, test, strata = split_days(frame)
    day_kwh = frame.groupby("day")["energy_kWh"].sum()
    if args.heating_only:
        keep = {d for d in day_kwh.index if day_kwh[d] > HEAT_KWH}
        train = {d for d in train if d in keep}
        test = {d for d in test if d in keep}
        print(f"[heating-only] keeping the {len(train)}/{len(test)} train/test "
              f"days with daily energy > {HEAT_KWH} kWh")
    sig = split_signature(train)
    print(f"days: {len(train) + len(test)} | train {len(train)} | test {len(test)} | strata {strata}")

    if args.heating_only_test:
        test = {d for d in test if day_kwh[d] > HEAT_KWH}
        print(f"[heating-only test] keeping {len(test)} test days with daily energy > {HEAT_KWH} kWh")

    if cache_valid(sig, args.force):
        params = {m: np.load(OUT / f"params_eval_{m}.npy") for m in MODELS if m != "physnet"}
        params["physnet"] = load_physnet(_physnet_paths())
        refit = json.loads((OUT / "eval_refit.json").read_text())
        print("reusing cached fit (no training)")
        for m in MODELS:
            key = {"nlin": "rmse_train_nlin", "k96": "rmse_train_k96",
                   "lin": "rmse_train_1step", "physnet": "rmse_temp_1step"}[m]
            if m == "physnet":
                print(f"[physnet] cached ckpt {refit[m]['rmse_temp_1step']:.4f} C "
                      f"| {refit[m]['rmse_consump_w']:.2f} W  n_samples {refit[m]['n_samples']}")
            else:
                print(f"[{m}] cached rmse_train = {refit[m][key]:.5f}  params {np.round(params[m], 5)}")
    else:
        flin, mlin = fit_linear(frame, train)
        fk96, mk96 = fit_k96(frame, train)
        fnlin, mnlin = fit_nlin(frame, train)
        pphys, mphys = fit_physnet(frame, train)
        params = {"lin": flin, "k96": fk96, "nlin": fnlin,
                  "physnet": load_physnet(pphys)}
        print("[lin ]", mlin, np.round(flin, 5))
        print("[k96 ]", mk96, np.round(fk96, 5))
        print("[nlin]", mnlin, np.round(fnlin, 5))
        print("[physnet]", mphys)
        refit = {"lin": {**mlin, "params": flin.tolist()},
                 "k96": {**mk96, "params": fk96.tolist()},
                 "nlin": {**mnlin, "params": fnlin.tolist()},
                 "physnet": {**mphys, "checkpoint": pphys}}
        refit["seed"] = SEED
        refit["split_signature"] = sig
        (OUT / "eval_refit.json").write_text(json.dumps(refit, indent=2))
        for m in MODELS:
            if m != "physnet":
                np.save(OUT / f"params_eval_{m}.npy", params[m])
        print("cached coefficients -> params_eval_*.npy + eval_refit.json")
        print("cached physnet -> physnet_ckpt/heater.ckpt")

    (OUT / "eval_split.json").write_text(json.dumps(
        {"seed": SEED, "train_frac": TRAIN_FRAC, "heat_kwh": HEAT_KWH,
         "strata": strata, "n_train": len(train), "n_test": len(test),
         "train_days": sorted(train), "test_days": sorted(test)}, indent=2))

    e_on = train_on_energy(frame, train)
    dT = train_delta_T(frame, train)
    dTs = {m: dT for m in MODELS}
    print(f"\ncalibration (train): E_ON = {e_on:.3f} kWh | delta_T graduated = {dT:.3f} C (mean positive full-power rise)")

    rows, info = evaluate(frame, test, params, e_on, dTs)
    print(f"\ntest: {info['n_days']} usable days | measured {info['real_total_kWh']:.2f} kWh "
          f"| {info['real_on_perday']:.2f} ON/day")
    hdr = (f"{'model':8s} {'variant':10s} {'RMSE_T':>7s} {'RMSE_E':>7s} "
           f"{'dT_min':>7s} {'dT_mean':>8s} {'dT_max':>7s} "
           f"{'dE_min':>7s} {'dE_mean':>8s} {'dE_max':>7s}")
    print(hdr)
    for r in rows:
        print(f"{r['model']:8s} {r['variant']:10s} {r['rmse_T_K']:7.2f} {r['rmse_E_step_kWh']:7.3f} "
              f"{r['day_T_min']:7.2f} {r['day_T_mean']:8.2f} {r['day_T_max']:7.2f} "
              f"{r['day_E_min']:7.3f} {r['day_E_mean']:8.3f} {r['day_E_max']:7.3f}")

    pd.DataFrame(rows).to_csv(OUT / "eval_metrics.csv", index=False)
    write_tex(rows, info, OUT / "eval_metrics.tex", e_on, dTs)
    print("\nwrote eval_split.json, eval_refit.json, eval_metrics.csv, eval_metrics.tex")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-train even if a cache exists")
    ap.add_argument("--heating-only-test", action="store_true",
                    help="evaluate only on the test days whose daily energy exceeds "
                    "HEAT_KWH (no-heating days excluded from the test)")
    ap.add_argument("--heating-only", action="store_true",
                    help="train AND test only on the days whose daily energy exceeds "
                    "HEAT_KWH")
    ap.add_argument("--out", default=None, metavar="SUBDIR",
                    help="write outputs to resultats/<SUBDIR> instead of resultats/")
    args = ap.parse_args()
    main()
