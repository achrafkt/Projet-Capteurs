import numpy as np
import pandas as pd
import pytest

from src.detection import default_detectors
from src.evaluation import (
    FoldContext,
    alarm_load,
    choose_threshold,
    count_episodes,
    episode_bounds,
    evaluate_fold,
    merge_steps_for,
    protocol_at_resolution,
    quantile_grid,
    rank_detectors,
    run_lofo,
    summarise,
)
from src.events import FailureEvent, extract_failure_events
from src.filtering import FilterConfig, ablation_configs

STEP = pd.Timedelta("10min")


def b(s: str) -> np.ndarray:
    return np.array([c == "1" for c in s])


# ----------------------------------------------------------------------------- épisodes

def test_merge_steps_for():
    assert merge_steps_for(STEP, "30min") == 3
    assert merge_steps_for(pd.Timedelta("1min"), "30min") == 30


def test_episode_bounds_fusionne_les_alertes_proches():
    # 2 pas vides (20 min < 30 min) : fusion. 3 pas vides (30 min) : deux épisodes.
    starts, ends = episode_bounds(b("11001000111000100"), 3)
    assert starts.tolist() == [0, 8, 14]
    assert ends.tolist() == [4, 10, 14]
    assert count_episodes(b("0000"), 3) == 0
    assert count_episodes(b("1010101"), 3) == 1


# ------------------------------------------------------------------------ un pli à la main

def _handmade_fold():
    """60 pas de 10 min. t_f au pas 42, fenêtre pré-panne de 2 h = pas 30 à 41."""
    idx = pd.date_range("2018-04-01", periods=60, freq="10min")
    zones = np.array(["normal"] * 30 + ["pre_failure"] * 12 + ["excluded"] * 18, dtype=object)
    event = FailureEvent(1, idx[42], idx[43], idx[50])
    test = np.ones(60, dtype=bool)
    ctx = FoldContext(
        k=1, train=np.zeros(60, dtype=bool), test=test, exceed=np.zeros(60),
        labels={2: np.zeros(60, dtype=int)}, transitions={2: np.zeros(60, dtype=bool)},
    )
    return idx, zones, event, ctx


def test_evaluate_fold_classe_tp_fp_et_alerte_precoce():
    idx, zones, event, ctx = _handmade_fold()
    score = np.zeros(60)
    score[5] = 5            # FP loin de la panne
    score[20] = 5           # FP « précoce » : dans [t_f - 2W, t_f - W[ = pas 18 à 29
    score[[36, 37, 38]] = 5  # TP
    score[[50, 51]] = 5     # en zone excluded : ignorés
    m, alerts = evaluate_fold(score, 1.0, ctx, FilterConfig("brut"), zones, idx, event, STEP, 3, window="2h")
    assert (m["tp"], m["fp"], m["early_fp"], m["detectee"]) == (1, 2, 1, 1)
    assert m["delai_h"] == pytest.approx(1.0)  # alerte au pas 36 : t_f - 60 min
    assert alerts.sum() == 5
    assert m["jours_normal"] == pytest.approx(30 * 10 / 1440)
    assert m["prevalence"] == pytest.approx(12 / 42)
    assert 0 < m["pr_auc"] <= 1


def test_evaluate_fold_delai_borne_a_la_fenetre_et_panne_manquee():
    idx, zones, event, ctx = _handmade_fold()
    score = np.zeros(60)
    score[25:40] = 5  # épisode qui commence en zone normal, 17 pas avant t_f (> fenêtre de 12 pas)
    m, _ = evaluate_fold(score, 1.0, ctx, FilterConfig("brut"), zones, idx, event, STEP, 3, window="2h")
    assert m["tp"] == 1 and m["fp"] == 0
    assert m["delai_h"] == pytest.approx(2.0)  # borné à W

    m, _ = evaluate_fold(np.zeros(60), 1.0, ctx, FilterConfig("brut"), zones, idx, event, STEP, 3, window="2h")
    assert m["detectee"] == 0 and np.isnan(m["delai_h"]) and m["tp"] == 0


def test_episode_long_compte_une_fausse_alerte_par_jour_entame():
    one_day = 144
    assert alarm_load(b("1" * 3), 3, STEP) == 1                      # 30 min : 1
    assert alarm_load(np.ones(one_day, dtype=bool), 3, STEP) == 1     # 24 h pile : 1
    assert alarm_load(np.ones(one_day + 1, dtype=bool), 3, STEP) == 2  # 24 h 10 : 2
    assert alarm_load(np.ones(28 * one_day, dtype=bool), 3, STEP) == 28


def test_alerte_deja_en_cours_avant_2w_n_est_pas_un_tp():
    """Un épisode qui touche la fenêtre mais commence plus de 2 W avant t_f est un FP."""
    idx, zones, event, ctx = _handmade_fold()  # W = 12 pas, 2 W avant t_f = pas 18
    score = np.zeros(60)
    score[10:40] = 5  # commence au pas 10, avant le pas 18
    m, _ = evaluate_fold(score, 1.0, ctx, FilterConfig("brut"), zones, idx, event, STEP, 3, window="2h")
    assert m["tp"] == 0 and m["detectee"] == 0 and m["fp"] == 1
    assert m["jours_alerte_normal"] == pytest.approx(20 * 10 / 1440)


def test_fausse_alerte_continue_pesee_par_sa_duree():
    """Une alerte continue de 3 jours en zone normale coûte 3 fausses alertes, pas 1."""
    n = 6 * 144
    idx = pd.date_range("2018-04-01", periods=n, freq="10min")
    zones = np.array(["normal"] * (n - 12) + ["pre_failure"] * 12, dtype=object)
    event = FailureEvent(1, idx[-1] + STEP, idx[-1] + 2 * STEP, idx[-1] + 3 * STEP)
    ctx = FoldContext(1, np.zeros(n, dtype=bool), np.ones(n, dtype=bool), np.zeros(n),
                      {2: np.zeros(n, dtype=int)}, {2: np.zeros(n, dtype=bool)})
    score = np.zeros(n)
    score[144:4 * 144] = 5
    m, _ = evaluate_fold(score, 1.0, ctx, FilterConfig("brut"), zones, idx, event, STEP, 3, window="2h")
    assert m["fp"] == 3 and m["tp"] == 0


def test_evaluate_fold_ignore_les_scores_nan():
    idx, zones, event, ctx = _handmade_fold()
    score = np.full(60, np.nan)
    m, alerts = evaluate_fold(score, 1.0, ctx, FilterConfig("brut"), zones, idx, event, STEP, 3, window="2h")
    assert alerts.sum() == 0 and m["tp"] == 0 and np.isnan(m["pr_auc"])


# --------------------------------------------------------------------------------- seuils

def test_quantile_grid_croissante_dans_la_queue():
    g = quantile_grid((0.90, 0.9999, 50))
    assert g[0] == pytest.approx(0.90) and g[-1] == pytest.approx(0.9999)
    assert np.all(np.diff(g) > 0)


def test_choose_threshold_respecte_la_contrainte_sur_l_entrainement():
    rng = np.random.default_rng(0)
    n = 4000  # ≈ 27,8 jours
    score = rng.normal(size=n)
    train = np.ones(n, dtype=bool)
    ctx = FoldContext(1, train, ~train, np.zeros(n), {2: np.zeros(n, dtype=int)}, {2: np.zeros(n, dtype=bool)})
    q, thr, rate, ok = choose_threshold(score, ctx, FilterConfig("brut"), quantile_grid(), 3, STEP, max_fa=1.0)
    assert ok and rate <= 1.0
    # Plus on durcit la contrainte, plus le seuil monte.
    _, thr_strict, _, _ = choose_threshold(score, ctx, FilterConfig("brut"), quantile_grid(), 3, STEP, max_fa=0.2)
    assert thr_strict >= thr


def test_choose_threshold_signale_une_contrainte_impossible():
    n = 1000
    score = np.ones(n)  # tout est « anormal » au même niveau : aucun seuil ne sépare
    train = np.ones(n, dtype=bool)
    ctx = FoldContext(1, train, ~train, np.zeros(n), {2: np.zeros(n, dtype=int)}, {2: np.zeros(n, dtype=bool)})
    # score constant et seuil strict (>) : aucune alerte, donc la contrainte est respectée.
    assert choose_threshold(score, ctx, FilterConfig("brut"), quantile_grid(), 3, STEP)[3]
    alt = np.where(np.arange(n) % 8 == 0, 5.0, 0.0)  # une alerte isolée toutes les 80 min : 18 épisodes/jour
    _, _, rate, ok = choose_threshold(alt, ctx, FilterConfig("brut"), quantile_grid((0.5, 0.6, 5)), 3, STEP)
    assert not ok and rate > 1.0


def test_seuil_par_regime_apprend_un_seuil_par_regime():
    rng = np.random.default_rng(1)
    n = 6000
    labels = np.where(np.arange(n) % 1000 < 500, 0, 1)
    score = rng.normal(size=n) + 5 * labels  # le régime 1 a un niveau de score plus haut
    train = np.ones(n, dtype=bool)
    ctx = FoldContext(1, train, ~train, np.zeros(n), {2: labels}, {2: np.zeros(n, dtype=bool)})
    cfg_global, cfg_regime = FilterConfig("g"), FilterConfig("r", regime_k=2)
    _, thr_g, _, _ = choose_threshold(score, ctx, cfg_global, quantile_grid(), 3, STEP)
    _, thr_r, _, _ = choose_threshold(score, ctx, cfg_regime, quantile_grid(), 3, STEP)
    assert np.isscalar(thr_g)
    assert thr_r[labels == 1][0] > thr_r[labels == 0][0] + 3  # un seuil par régime


# ------------------------------------------------------------------------------ agrégation

def test_summarise_additionne_les_plis_avant_les_ratios():
    folds = pd.DataFrame({
        "detecteur": ["d"] * 3, "config": ["c"] * 3, "pli": [1, 2, 3],
        "tp": [2, 0, 1], "fp": [1, 3, 0], "early_fp": [0, 1, 0],
        "detectee": [1, 0, 1], "delai_h": [10.0, np.nan, 30.0],
        "jours_normal": [4.0, 4.0, 2.0], "jours_alerte_normal": [0.5, 1.5, 0.0],
        "pr_auc": [0.4, 0.1, 0.3], "prevalence": [0.1, 0.1, 0.1],
        "contrainte_ok": [True, True, False],
    })
    s = summarise(folds, max_fa=0.5).loc[("d", "c")]
    # Précision par panne : 2 pannes détectées, 4 FP (les 2 épisodes TP du pli 1 comptent une fois).
    assert s["precision"] == pytest.approx(2 / 6)
    assert s["rappel"] == pytest.approx(2 / 3)
    assert s["f1"] == pytest.approx(2 * (2 / 6) * (2 / 3) / (2 / 6 + 2 / 3))
    assert s["alerte_normal_pct"] == pytest.approx(20.0)
    assert s["fa_par_jour"] == pytest.approx(0.4)
    assert bool(s["respecte_contrainte"]) is True
    assert s["delai_med_h"] == pytest.approx(20.0)
    assert s["pr_auc"] == pytest.approx(0.2666667, abs=1e-6)
    assert s["plis_contrainte_train"] == 2


def test_summarise_sans_alerte_donne_un_f1_nul():
    folds = pd.DataFrame({
        "detecteur": ["d"], "config": ["c"], "pli": [1], "tp": [0], "fp": [0], "early_fp": [0],
        "detectee": [0], "delai_h": [np.nan], "jours_normal": [3.0], "jours_alerte_normal": [0.0],
        "pr_auc": [0.1],
        "prevalence": [0.1], "contrainte_ok": [True],
    })
    s = summarise(folds).loc[("d", "c")]
    assert s["f1"] == 0.0 and s["fa_par_jour"] == 0.0


def test_rank_detectors_filtre_la_contrainte_puis_trie():
    summary = pd.DataFrame({
        "f1": [0.8, 0.6, 0.6, 0.9], "delai_med_h": [10, 30, 20, 5], "pr_auc": [0.3, 0.2, 0.4, 0.9],
        "respecte_contrainte": [True, True, True, False],
    }, index=pd.MultiIndex.from_tuples([("a", "x"), ("b", "x"), ("c", "x"), ("d", "x")],
                                       names=["detecteur", "config"]))
    ranked = rank_detectors(summary, "x")
    assert ranked["detecteur"].tolist() == ["a", "b", "c"]  # d exclu ; b devant c à F1 égal (délai)


# --------------------------------------------------------------------------- bout en bout

def synthetic_study(n_days=60, failures_day=(10, 22, 34, 46), seed=0):
    """Pump synthétique à 10 min : 6 capteurs, 4 pannes précédées d'une dérive de 3 capteurs."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2018-04-01", periods=n_days * 144, freq="10min")
    n = len(idx)
    common = rng.normal(size=(n, 1))
    X = 100 + 8 * common + rng.normal(scale=2.0, size=(n, 6))
    status = np.array(["NORMAL"] * n, dtype=object)
    for d in failures_day:
        f = d * 144
        ramp = np.clip((np.arange(n) - (f - 36 * 6)) / (36 * 6), 0, 1)  # dérive sur les 36 h avant la panne
        ramp[f:] = 0
        X[:, :3] += 40 * ramp[:, None]
        status[f] = "BROKEN"
        status[f + 1:f + 13] = "RECOVERING"
        X[f:f + 13] = 0.0
    cols = [f"sensor_{i:02d}" for i in range(6)]
    return pd.DataFrame(X, index=idx, columns=cols), pd.Series(status, index=idx)


def test_protocol_at_resolution():
    X, status = synthetic_study()
    events = extract_failure_events(status)
    zones, cycles = protocol_at_resolution(status, events, "10min", "48h")
    assert zones.index.equals(X.index) and cycles.index.equals(X.index)
    assert (zones == "pre_failure").sum() == 4 * 288
    assert set(cycles.unique()) == {1, 2, 3, 4, 5}


def test_run_lofo_de_bout_en_bout_sur_donnees_synthetiques():
    X, status = synthetic_study()
    events = extract_failure_events(status)
    zones, cycles = protocol_at_resolution(status, events, "10min", "48h")
    detectors = {k: v for k, v in default_detectors(list(X.columns)).items()
                 if k in ("mad", "cusum", "pca_spe", "iforest")}
    configs = ablation_configs()
    res = run_lofo(X, zones, cycles, events, detectors, configs, verbose=False)

    assert len(res.folds) == len(detectors) * len(configs) * 4
    assert set(res.folds["pli"]) == {1, 2, 3, 4}
    s = res.summary
    assert s.index.nlevels == 2 and len(s) == len(detectors) * len(configs)
    assert (s["pannes"] == 4).all()
    # La dérive est franche : la PCA la voit avant chaque panne, avec peu de fausses alertes.
    best = s.loc[("pca_spe", "complet")]
    assert best["rappel"] >= 0.75 and best["precision"] > 0.5
    assert 0 < best["delai_med_h"] <= 48
    assert best["pr_auc"] > 3 * best["prevalence"]
    # La contrainte du protocole est tenue en entraînement.
    assert res.folds["contrainte_ok"].all()
    # Le détail sert aux figures.
    d = res.detail[("pca_spe", "complet", 1)]
    assert d["alertes"].index.equals(d["score"].index)
    # Le filtre ne peut que retirer des alertes : jamais plus d'épisodes que « brut » à seuil égal.
    for det in detectors:
        brut, complet = s.loc[(det, "brut")], s.loc[(det, "complet")]
        assert complet["fp"] <= brut["fp"] + 1


def test_controle_chronologique_saute_le_premier_pli():
    X, status = synthetic_study()
    events = extract_failure_events(status)
    zones, cycles = protocol_at_resolution(status, events, "10min", "48h")
    res = run_lofo(X, zones, cycles, events, {"mad": default_detectors(list(X.columns))["mad"]},
                   [FilterConfig("brut")], chronological=True, verbose=False)
    assert set(res.folds["pli"]) == {2, 3, 4}
