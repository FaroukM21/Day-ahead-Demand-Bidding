from pathlib import Path

import numpy as np
import pandas as pd

CSV_PATH = Path(__file__).resolve().parent / "donnees" / "mwfr_hist.csv"
COLUMNS = ["temp_interior", "temp_exterior", "irr_sol", "energy_kWh"]


def load_raw(csv_path=CSV_PATH):
    df = pd.read_csv(csv_path)
    df["time"] = pd.to_datetime(df["interval_start"].str.replace(" UTC", "", regex=False))
    df = df.sort_values("time").set_index("time")
    return df[COLUMNS].dropna()


def resample(df, minutes=15):
    if minutes <= 15:
        return df
    factor = minutes // 15
    return df.rolling(factor).mean().iloc[::factor].dropna()


def load(csv_path=CSV_PATH, minutes=15):
    return resample(load_raw(csv_path), minutes)


def signals(df):
    return (df.temp_interior.to_numpy(float),
            df.temp_exterior.to_numpy(float),
            df.irr_sol.to_numpy(float),
            df.energy_kWh.to_numpy(float))


def design_matrix(df, use_levels=False):
    ti, te, g, energy = signals(df)
    constant = np.ones(len(ti) - 1)
    if use_levels:
        features = np.column_stack([ti[:-1], te[:-1], energy[:-1], g[:-1], constant])
    else:
        features = np.column_stack([te[:-1] - ti[:-1], energy[:-1], g[:-1], constant])
    return features, ti[1:] - ti[:-1]
