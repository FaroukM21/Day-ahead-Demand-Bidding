import argparse
import csv
import json
import os
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn import metrics as skm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import scenario_methods as sm
from window_metric import SeqCache, min_distance

HERE = os.path.dirname(os.path.abspath(__file__))
BVF = 75.0
T = 96


def structural(X, scen, BVF):
    D = np.linalg.norm(X[:, None, :] - scen[None, :, :], axis=2)
    lab = D.argmin(axis=1)
    d = D.min(axis=1)
    cc = np.linalg.norm(scen[:, None, :] - scen[None, :, :], axis=2)
    return dict(
        wcss2=float((d ** 2).mean()),
        silhouette=float(skm.silhouette_score(X, lab, metric="euclidean")),
        div=float(cc[np.triu_indices(len(scen), 1)].mean()),
        cmax=float(scen.max()),
        mae_prof=float(np.abs(scen.mean(axis=0) - X.mean(axis=0)).mean()),
        ecart_type=float(abs(scen.std() - X.std()) / X.std()),
        p_above=float((scen > BVF).mean() - (X > BVF).mean()),
    )


def fmt_table(rows, headers, aligns=None):
    widths = [max(len(str(h)), *(len(str(r[i])) for r in rows))
              for i, h in enumerate(headers)]
    aligns = aligns or ["<"] * len(headers)
    out = ["  ".join(f"{str(h):>{w}}" if a == ">" else f"{str(h):<{w}}"
                      for h, w, a in zip(headers, widths, aligns))]
    for r in rows:
        out.append("  ".join(f"{str(c):>{w}}" if a == ">" else f"{str(c):<{w}}"
                             for c, w, a in zip(r, widths, aligns)))
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=24)
    ap.add_argument("--methods", default=",".join(sm.METHODS))
    ap.add_argument("--preheat", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--n-seeds", type=int, default=1,
                    help="repetitions par graine, pour la variance")
    ap.add_argument("--seeds-only", default="",
                    help="limiter les repetitions a ces methodes "
                         "(defaut: toutes)")
    ap.add_argument("--hist", default=os.path.join(HERE, "data",
                                                   "WholeSalePrices.json"))
    ap.add_argument("--spot-csv", default=os.path.join(HERE, "data",
                                                      "spot_21-09_02-10.csv"))
    ap.add_argument("--test-frac", type=float, default=0.0,
                    help="fraction de l'historique en test (hold-out aleatoire "
                         "seedé, sans fuite) ; 0 = utilise --spot-csv")
    ap.add_argument("--tag", default="",
                    help="suffixe des fichiers de sortie "
                         "(ex. holdout20 -> benchmark_methods_holdout20.*)")
    ap.add_argument("--max-windows", type=int, default=0,
                    help="plafond de creneaux d'effacement par jour (C5) ; "
                         "0 = sans plafond (defaut)")
    args = ap.parse_args()

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]

    if args.test_frac and args.test_frac > 0.0:
        Xfull, fulllabels = sm.load_history(args.hist, BVF)
        rng = np.random.default_rng(args.seed)
        n_test = int(round(len(Xfull) * args.test_frac))
        idx = sorted(rng.choice(len(Xfull), n_test, replace=False).tolist())
        mask = np.zeros(len(Xfull), dtype=bool)
        mask[idx] = True
        test = Xfull[mask]
        test_labels = [fulllabels[i] for i in idx]
        X = Xfull[~mask]
        hist_labels = [fulllabels[i] for i in range(len(Xfull))
                       if not mask[i]]
    else:
        test, test_labels = sm.load_test_days(args.spot_csv)
        X, hist_labels = sm.load_history(args.hist, BVF,
                                         exclude_dates=test_labels)
    print(f"historique (hors jours de test) : {X.shape[0]} jours x {T} pas")
    print(f"jours de test : {len(test)}  "
          f"({test_labels[0]} -> {test_labels[-1]})")
    print(f"chevauchement dates : "
          f"{len(set(test_labels) & set(hist_labels))} jour(s)")

    mw = None if args.max_windows == 0 else args.max_windows
    print(f"plafond creneaux/jour : {mw if mw is not None else 'sans plafond'}")

    cache = SeqCache(BVF, preheat=args.preheat, max_windows=mw)

    def score_set(S):
        ds = [min_distance(cache.get(spot), S)[0] for spot in test]
        return float(np.mean(ds)), float(np.max(ds))

    def run_method(m, seed):
        mi = {}
        return sm.METHODS[m](X, BVF, args.k, random_state=seed,
                             max_windows=mw)[0], mi

    print("\n==== generation des scenarios ====")
    scen, freq, info, struct = {}, {}, {}, {}
    for m in methods:
        t0 = perf_counter()
        s, _ = run_method(m, args.seed)
        s = np.asarray(s, dtype=np.float64)
        assert s.shape == (args.k, T), f"{m} : forme {s.shape}"
        scen[m], freq[m] = s, np.ones(len(s)) / len(s)
        struct[m] = structural(X, s, BVF)
        print(f"  {m:16s} {args.k} scenarios  "
              f"max={s.max():6.1f} min={s.min():7.1f}  "
              f"p>BVF={(s > BVF).mean():.3f}  "
              f"({perf_counter() - t0:5.1f} s)")

    print("\n==== metrique de fenetres (PLNE resolu par profil) ====")
    t0 = perf_counter()
    seqs = {m: [cache.get(s) for s in scen[m]] for m in methods}
    print(f"  {cache.n_solved} profils resolus en "
          f"{perf_counter() - t0:.1f} s")
    for m in methods:
        struct[m]["nb_fen_court"] = float(np.mean([sm._nb_runs(s, 0)
                                                   for s in seqs[m]]))
        struct[m]["pas_court"] = float(np.mean([(s == 0).sum()
                                                for s in seqs[m]]))

    per_day = []
    for spot, lab in zip(test, test_labels):
        tgt = cache.get(spot)
        row = {"jour": lab, "n_win_curtail": int((tgt == 0).sum()),
               "n_win_preheat": int((tgt == 1).sum())}
        best_d = {}
        for m in methods:
            d, i, det = min_distance(tgt, seqs[m])
            row[m] = d
            row[m + "_scen"] = i
            row[m + "_curtail"] = det["curtail"]
            row[m + "_preheat"] = det["preheat"]
            row[m + "_confort"] = det["confort"]
            best_d[m] = d
        win = min(best_d.values())
        winners = [m for m in methods if best_d[m] == win]
        for m in methods:
            row[m + "_win"] = 1.0 / len(winners) if m in winners else 0.0
        per_day.append(row)
        print(f"  {lab}  curtail={row['n_win_curtail']:2d} "
              f"preheat={row['n_win_preheat']:2d}  "
              + "  ".join(f"{m}={row[m]:3d}" for m in methods)
              + f"   <- {','.join(winners)}")

    print("\n==== RESULTATS : 3 mesures (distance de fenetres, en pas) ====")
    rows = []
    for m in methods:
        ds = np.array([r[m] for r in per_day], dtype=float)
        rows.append(dict(
            methode=m, libelle=sm.LABELS[m],
            moyenne=float(ds.mean()), pire=float(ds.max()),
            med=float(np.median(ds)), nb1=float(sum(r[m + "_win"]
                                                    for r in per_day)),
            moy_curtail=float(np.mean([r[m + "_curtail"] for r in per_day])),
            moy_preheat=float(np.mean([r[m + "_preheat"] for r in per_day])),
            moy_confort=float(np.mean([r[m + "_confort"] for r in per_day])),
            worst_day=per_day[int(np.argmax(ds))]["jour"],
            **struct[m]))
    rows.sort(key=lambda r: r["moyenne"])
    print(fmt_table(
        [[f"{r['libelle']}", f"{r['moyenne']:.2f}", f"{r['pire']:.2f}",
          f"{r['med']:.1f}", f"{r['nb1']:.1f}", f"{r['moy_curtail']:.1f}",
          f"{r['moy_preheat']:.1f}", f"{r['moy_confort']:.1f}",
          r["worst_day"]] for r in rows],
        ["methode", "moyenne", "pire", "med", "nb1", "curtail", "preheat",
         "confort", "pire jour"], [">", ">", ">", ">", ">", ">", ">", ">", ">"]))
    print("  (moyenne / pire / med : plus petit = mieux ; "
          "nb1 = nb de 1ers rangs, ex aequo partage)")

    ms = {}
    if args.n_seeds > 1:
        only = [x.strip() for x in args.seeds_only.split(",") if x.strip()]
        print(f"\n==== robustesse : {args.n_seeds} graines "
              f"({args.seed}..{args.seed + args.n_seeds - 1}) ====")
        rep = []
        for m in methods:
            if only and m not in only:
                continue
            a = []
            for i in range(args.n_seeds):
                s2, _ = run_method(m, args.seed + i)
                a.append(score_set([cache.get(p) for p in s2]))
            a = np.array(a)
            ms[m] = (float(a[:, 0].mean()), float(a[:, 0].std()),
                     float(a[:, 0].min()), float(a[:, 0].max()))
            rep.append((sm.LABELS[m], a))
            print(f"  {sm.LABELS[m]:26s} moyenne={a[:, 0].mean():5.2f}"
                  f" +- {a[:, 0].std():4.2f}"
                  f"  [{a[:, 0].min():5.2f}, {a[:, 0].max():5.2f}]"
                  f"   pire={a[:, 1].max():5.2f}")
        if rep:
            lo = min(a[:, 0].min() for _, a in rep)
            hi = max(a[:, 0].mean() for _, a in rep)
            print(f"  -> etendue des moyennes : {lo:.2f} .. {hi:.2f} ; "
                  f"un ecart inferieur a l'ecart-type n'est pas "
                  f"significatif")

    print("\n==== volet structurel (vs historique) ====")
    print(fmt_table(
        [[r["libelle"], f"{r['wcss2']:.3g}", f"{r['silhouette']:.3f}",
          f"{r['div']:.1f}", f"{r['cmax']:.1f}", f"{r['mae_prof']:.2f}",
          f"{r['ecart_type']:.3f}", f"{r['p_above']:+.3f}"] for r in rows],
        ["methode", "wcss2", "silhouette", "diversite", "max scen",
         "MAE profil", "ecart-type", "d(p>BVF)"],
        [">", ">", ">", ">", ">", ">", ">", ">"]))

    out_dir = os.path.join(HERE, "resultats")
    os.makedirs(out_dir, exist_ok=True)
    suffix = ("_" + args.tag) if args.tag else ""
    with open(os.path.join(out_dir, f"benchmark_methods{suffix}.json"),
              "w") as f:
        json.dump(dict(bvf=BVF, k=args.k, n_hist=X.shape[0],
                       n_test=len(test), per_type="L1 attr",
                       resultats=rows, structurel=struct,
                       multi_graines=ms,
                       par_jour=per_day), f, indent=2)
    with open(os.path.join(out_dir, f"benchmark_methods{suffix}.csv"), "w",
              newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out_dir, f"benchmark_methods{suffix}_day.csv"),
              "w", newline="") as f:
        cols = ["jour", "n_win_curtail", "n_win_preheat"] \
            + [c for m in methods for c in
               (m, m + "_scen", m + "_curtail", m + "_preheat",
                m + "_confort", m + "_win")]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(per_day)
    print(f"\nsauvegardes dans {out_dir}/benchmark_methods{suffix}.{{json,csv}} "
          f"et benchmark_methods{suffix}_day.csv")

    best = rows[0]
    if args.n_seeds > 1 and ms:
        ranked = sorted(ms.items(), key=lambda kv: kv[1][0])
        m0, (mu0, sd0, *_) = ranked[0]
        print(f"\n=> meilleure methode ({args.n_seeds} graines) : "
              f"{sm.LABELS[m0]} ({mu0:.2f} +- {sd0:.2f} pas)")
        print(f"   (classement ci-dessus = graine {args.seed} seule, "
              f"a ne pas utiliser pour conclure)")
        ties = [sm.LABELS[m] for m, (mu, sd, *_) in ranked
                if mu - mu0 <= sd0]
        if len(ties) > 1:
            print(f"   non significatif vs {sm.LABELS[m0]} : "
                  + ", ".join(ties))
    else:
        print(f"\n=> meilleure methode (moyenne la plus faible) : "
              f"{best['libelle']} ({best['moyenne']:.2f} pas)")
    b1 = max(rows, key=lambda r: r["nb1"])
    print(f"=> plus de 1ers rangs (graine {args.seed}) : {b1['libelle']} "
          f"({b1['nb1']:.1f} / {len(test)})")


if __name__ == "__main__":
    main()
