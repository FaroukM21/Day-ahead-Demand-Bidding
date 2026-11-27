import gurobipy as gp
from gurobipy import GRB

def getPlneWindows(prices, BVF=None, max_windows=3):
    T = len(prices)

    if BVF is not None:
        g = {
            (t, e): sum(prices[j] - BVF for j in range(t, t + e))
            for t in range(T)
            for e in range(1, min(4, T - t) + 1)
        }
    else:
        g = {
            (t, e): sum(prices[j] for j in range(t, t + e))
            for t in range(T)
            for e in range(1, min(4, T - t) + 1)
        }

    D = {
        t: list(range(1, min(4, T - t) + 1))
        for t in range(T)
    }

    m = gp.Model("PLNE_Windows")

    x = {
        (t, e): m.addVar(
            vtype=GRB.BINARY,
            name=f"x_{t}_{e}"
        )
        for t in range(T)
        for e in D[t]
    }

    m.setObjective(
        gp.quicksum(
            g[t, e] * x[t, e]
            for t in range(T)
            for e in D[t]
        ),
        GRB.MAXIMIZE
    )

    m.addConstrs(
        gp.quicksum(x[t, e] for e in D[t]) <= 1
        for t in range(T)
    )

    for t in range(T):
        for e in D[t]:
            followers = [(tp, ep)
                         for tp in range(t + 1, min(T, t + e + 4))
                         for ep in D[tp]]
            if followers:
                m.addConstr(
                    gp.quicksum(x[tp, ep] for tp, ep in followers)
                    <= len(followers) * (1 - x[t, e])
                )

    m.addConstrs(
        x[t, e] == 0
        for t in range(min(2, T))
        for e in D[t]
    )

    if max_windows is not None:
        m.addConstr(
            gp.quicksum(
                x[t, e]
                for t in range(T)
                for e in D[t]
            ) <= max_windows
        )

    m.setParam("OutputFlag", 0)
    m.optimize()

    curtail = sorted(
        [
            (t, e)
            for (t, e), var in x.items()
            if var.X > 0.5
        ],
        key=lambda k: k[0]
    )

    state = [0] * T

    for t, e in curtail:
        for tt in range(t, t + e):
            state[tt] = -1

    windows = {}
    t = 0

    while t < T:
        start = t
        value = state[t]

        while t < T and state[t] == value:
            t += 1

        windows[start] = (value, t - start)

    return windows

def getPlneModulationWindows(spot, preheat=2, BVF=None, max_windows=3):
    plne = getPlneWindows(list(spot), BVF=BVF, max_windows=max_windows)
    T = len(spot)
    state = [-1] * T
    for start, (attr, dur) in plne.items():
        if attr == -1:
            for t in range(start, start + dur):
                state[t] = 0
            for t in range(max(0, start - preheat), start):
                state[t] = 1

    windows = {}
    t = 0
    while t < T:
        s = state[t]
        start = t
        while t < T and state[t] == s:
            t += 1
        windows[start] = (s, t - start)
    return windows
