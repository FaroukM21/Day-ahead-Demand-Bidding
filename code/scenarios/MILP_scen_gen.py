import os

import gurobipy as gb
import pandas as pd
import numpy as np
from getCurtailmentWindow import getPlneModulationWindows
from window_metric import window_distance, windows_to_seq
from scenario_methods import load_history

def getOptScenarios(X, BVF=75.0, k=24, verbose=True, time_limit=None,
                    filter_no_window=True, max_windows=3):
    windows = np.zeros(X.shape, dtype=int)
    for i in range(X.shape[0]):
        windows[i] = windows_to_seq(getPlneModulationWindows(
            X[i], BVF=BVF, max_windows=max_windows), T=X.shape[1])

    if filter_no_window:
        has_win = np.array([int((w == 0).sum()) > 0 for w in windows])
        n_out = int((~has_win).sum())
        if n_out:
            if verbose:
                print(f"[MILP] {n_out} jour(s) sans fenetre d'effacement "
                      f"ecarte(s) sur {len(has_win)}")
            X = X[has_win]
            windows = windows[has_win]
        if len(X) < k:
            raise ValueError(f"seulement {len(X)} jour(s) avec fenetre pour "
                             f"k={k}")

    dist = np.zeros((X.shape[0], X.shape[0]))
    for i in range(X.shape[0]):
        for j in range(i + 1, X.shape[0]):
            dist[i,j] = (windows[i] != windows[j]).sum()
            dist[j,i] = dist[i,j]

    M = X.shape[0]
    m = gb.Model("scenario_selection")
    m.Params.LogToConsole = 1 if verbose else 0
    if time_limit is not None:
        m.Params.TimeLimit = time_limit
    x = m.addVars(M, vtype=gb.GRB.BINARY)
    a = m.addVars(M, M, vtype=gb.GRB.BINARY)
    min_d = m.addVars(M, vtype=gb.GRB.CONTINUOUS, lb=0.0)
    m.setObjective(gb.quicksum(1/M * min_d[i] for i in range(M)), gb.GRB.MINIMIZE)
    Mbig = float(dist.max())
    m.addConstrs(gb.quicksum(a[i, j] for j in range(M)) == 1 for i in range(M))
    m.addConstrs(a[i, j] <= x[j] for i in range(M) for j in range(M))
    m.addConstrs(min_d[i] >= dist[i, j] - Mbig * (1 - a[i, j])
                 for i in range(M) for j in range(M))
    m.addConstr(x.sum() == k)
    m.optimize()
    if m.Status not in (gb.GRB.OPTIMAL, gb.GRB.SUBOPTIMAL):
        return None, None
    return X[np.array([i for i in range(M) if x[i].X > 0.5])], None


if __name__ == "__main__":
    BVF=75.0
    X,_=load_history(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "WholeSalePrices.json"), BVF)
    S,_ = getOptScenarios(X,BVF,24)
    print(S)
