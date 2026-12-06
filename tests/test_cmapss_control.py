import numpy as np
import pandas as pd
import pytest

from src.cmapss_control import (
    MAIN,
    ControlResult,
    condition_table,
    operating_conditions,
    passes,
    run_regime_control,
)

OPS = [(0.0, 0.0, 100.0), (10.0, 0.25, 100.0), (20.0, 0.70, 100.0),
       (25.0, 0.62, 60.0), (35.0, 0.84, 100.0), (42.0, 0.84, 100.0)]


def synthetic_cmapss(n_units=20, n_cycles=60, n_sensors=6, seed=0):
    """FD002 synthétique : 6 conditions tirées au hasard à chaque cycle, chacune décale
    nettement les capteurs ; ``op_*`` portent un petit bruit comme dans les vraies données."""
    rng = np.random.default_rng(seed)
    centers = 30.0 * np.eye(len(OPS), n_sensors)  # chaque condition décale son propre capteur
    rows = []
    for u in range(1, n_units + 1):
        cond = rng.integers(0, len(OPS), size=n_cycles)
        for c in range(n_cycles):
            op = np.array(OPS[cond[c]]) + rng.normal(scale=[0.002, 0.0003, 0.0], size=3)
            s = 100 + centers[cond[c]] + rng.normal(size=n_sensors)
            rows.append([u, c + 1, *op, *s])
    cols = ["unit", "cycle", "op_1", "op_2", "op_3"] + [f"s_{i}" for i in range(1, n_sensors + 1)]
    df = pd.DataFrame(rows, columns=cols)
    df["rul"] = df.groupby("unit")["cycle"].transform("max") - df["cycle"]
    return df


def test_operating_conditions_arrondit_et_numerote():
    df = pd.DataFrame({"op_1": [42.0012, 0.0004, 34.9983, 42.0], "op_2": [0.8402, 0.0001, 0.8400, 0.84],
                       "op_3": [100.0, 100.0, 100.0, 100.0]})
    c = operating_conditions(df)
    assert c.tolist() == [2, 0, 1, 2]
    t = condition_table(df, c)
    assert t["n_cycles"].tolist() == [1, 1, 2]
    assert t.loc[1, "op_1"] == 35.0


def test_operating_conditions_retrouve_les_6_conditions():
    df = synthetic_cmapss()
    assert operating_conditions(df).nunique() == 6


def test_passes():
    ok = pd.DataFrame({"k": [6] * 5, "ari": [0.95, 0.92, 0.88, 0.97, 0.91]})
    assert passes(ok)
    assert not passes(ok.assign(k=[6, 6, 5, 6, 6]))
    assert not passes(ok.assign(ari=[0.8] * 5))


def test_les_conditions_ne_sont_jamais_donnees_au_modele():
    df = synthetic_cmapss(n_units=5)
    with pytest.raises(ValueError):
        run_regime_control(df, sensors=["s_1", "op_1"])


def test_run_regime_control_retrouve_des_conditions_franches():
    df = synthetic_cmapss()
    res = run_regime_control(df, n_splits=4, healthy_rul=10)
    f = res.folds
    assert set(f["variante"]) == {MAIN, "k_6_impose", "k_2_10"}
    assert len(f) == 3 * 4
    # Conditions franches : la silhouette choisit 6 et la partition est quasi parfaite.
    main = f[f["variante"] == MAIN]
    assert (main["k"] == 6).all() and main["ari"].min() > 0.95
    assert (f.loc[f["variante"] == "k_6_impose", "k"] == 6).all()
    assert (f["hors_regime_pct"] < 5).all()
    # Moteurs disjoints : chaque moteur est testé une fois.
    assert main["moteurs_test"].sum() == 20 and main["n_test"].sum() == len(df)
    # Entraînement sur les cycles sains seulement (rul > 10 : 49 cycles sur 60 par moteur).
    assert (main["n_train"] == main["moteurs_test"].rsub(20) * 49).all()

    s = res.summary()
    assert s.loc[MAIN, "critere_atteint"]
    assert pd.isna(s.loc["k_2_10", "critere_atteint"])
    assert s.loc[MAIN, "plis_k6"] == 4

    # Matrice de confusion par pli : chaque pli compte tous ses cycles de test.
    conf = res.confusion[MAIN]
    assert conf.index.names == ["pli", "regime"] and list(conf.columns) == list(range(6))
    per_fold = conf.groupby(level="pli").sum().sum(axis=1)
    assert per_fold.tolist() == main["n_test"].tolist()
    # Silhouettes publiées pour chaque k testé.
    sil = res.silhouettes
    assert set(sil.loc[sil["variante"] == "k_2_10", "k"]) == set(range(2, 11))


def test_un_seul_regime_reel_nest_pas_un_succes():
    """Sans structure (une seule condition), le critère ne doit pas être atteint."""
    df = synthetic_cmapss(n_units=10)
    df[["op_1", "op_2", "op_3"]] = [42.0, 0.84, 100.0]
    res = run_regime_control(df, variants={MAIN: {}}, n_splits=3, healthy_rul=10)
    assert not res.summary().loc[MAIN, "critere_atteint"]
    assert isinstance(res, ControlResult)
