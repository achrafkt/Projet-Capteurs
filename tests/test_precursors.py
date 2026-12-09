import numpy as np
import pandas as pd
import pytest

from src.evaluation import protocol_at_resolution
from src.events import extract_failure_events
from src.events import FailureEvent
from src.precursors import (
    alert_episodes,
    precursor_mask,
    precursor_name,
    regime_entries,
    run_precursor_lofo,
    target_regimes,
)
from src.regimes import HORS_REGIME, MANQUANT


def lab(values, freq="10min") -> pd.Series:
    idx = pd.date_range("2018-04-01", periods=len(values), freq=freq)
    return pd.Series(values, index=idx, dtype="int64")


def ones(mask: pd.Series) -> list[int]:
    return np.flatnonzero(mask.to_numpy()).tolist()


# ------------------------------------------------------------------------ régimes cibles

def test_target_regimes():
    assert target_regimes(2) == (1,)
    assert target_regimes(3) == (1, 2)


# ------------------------------------------------------------------------------ entrées

def test_entrees_simples():
    labels = lab([0, 0, 1, 1, 0, 1, 1, 0])
    assert ones(regime_entries(labels, (1,))) == [2, 5]


def test_debut_des_donnees_en_regime_cible_nest_pas_une_entree():
    labels = lab([1, 1, 0, 0, 1])
    assert ones(regime_entries(labels, (1,))) == [4]


def test_hors_regime_et_manquant_ne_rompent_pas_la_sequence():
    # 1 → HORS_REGIME → 1 : pas de nouvelle entrée. 0 → MANQUANT → 1 : une entrée au retour.
    labels = lab([0, 1, HORS_REGIME, 1, 0, MANQUANT, 1])
    assert ones(regime_entries(labels, (1,))) == [1, 6]


def test_k3_un_passage_entre_regimes_cibles_est_une_entree():
    labels = lab([0, 1, 1, 2, 2, 1, 0, 2])
    assert ones(regime_entries(labels, (1, 2))) == [1, 3, 5, 7]
    # Avec la seule cible 1 (k = 2), 2 n'est pas une cible.
    assert ones(regime_entries(labels, (1,))) == [1, 5]


# ------------------------------------------------------------------------- définition A

def test_definition_a_dure_jusquau_retour_au_nominal():
    labels = lab([0, 0, 1, 1, HORS_REGIME, 1, 0, 0])
    assert ones(precursor_mask(labels, (1,), "A")) == [2, 3, 4, 5]


def test_definition_a_ignore_le_sejour_initial_sans_entree():
    labels = lab([1, 1, 0, 1, 1, 0])
    assert ones(precursor_mask(labels, (1,), "A")) == [3, 4]


def test_definition_a_k3_continue_entre_regimes_cibles():
    labels = lab([0, 1, 2, 2, 1, 0, 0])
    assert ones(precursor_mask(labels, (1, 2), "A")) == [1, 2, 3, 4]


# ------------------------------------------------------------------------- définition B

def test_definition_b_dure_24h_apres_chaque_entree():
    # Pas d'une heure : 24 h = 24 pas, de l'entrée incluse à t + 24 h exclu.
    values = [0] * 5 + [1] * 40 + [0] * 5
    labels = lab(values, freq="1h")
    assert ones(precursor_mask(labels, (1,), "B", "24h")) == list(range(5, 29))


def test_definition_b_entrees_rapprochees_se_recouvrent():
    values = [0, 1, 0, 1, 0, 0, 0, 0, 0, 0]
    labels = lab(values, freq="1h")
    assert ones(precursor_mask(labels, (1,), "B", "3h")) == [1, 2, 3, 4, 5]


def test_definition_b_tronquee_a_la_fin_des_donnees():
    labels = lab([0, 0, 0, 1], freq="1h")
    assert ones(precursor_mask(labels, (1,), "B", "24h")) == [3]


def test_definition_inconnue():
    with pytest.raises(ValueError):
        precursor_mask(lab([0, 1]), (1,), "C")


@pytest.mark.parametrize("definition", ["A", "B"])
def test_masque_causal(definition):
    """Le masque au pas t ne change pas quand on ajoute des pas après t."""
    rng = np.random.default_rng(1)
    values = np.repeat(rng.choice([0, 0, 1, 2, HORS_REGIME], size=60), rng.integers(1, 12, size=60))
    labels = lab(values)
    full = precursor_mask(labels, (1, 2), definition, "2h").to_numpy()
    for n in (10, 57, 123, len(values) // 2):
        part = precursor_mask(labels.iloc[:n], (1, 2), definition, "2h").to_numpy()
        assert (part == full[:n]).all()


def test_alert_episodes_en_heures_avant_la_panne():
    idx = pd.date_range("2018-04-01", periods=12, freq="1h")
    alerts = pd.Series([0, 1, 1, 0, 0, 0, 0, 1, 1, 1, 0, 0], index=idx, dtype=bool)
    event = FailureEvent(1, idx[11], None, None)
    ep = alert_episodes(alerts, event, merge_gap="30min")
    assert ep["debut_h_avant_tf"].tolist() == [10.0, 4.0]
    assert ep["fin_h_avant_tf"].tolist() == [8.0, 1.0]
    assert ep["duree_h"].tolist() == [2.0, 3.0]


# ------------------------------------------------------------------------- de bout en bout

def synthetic_block_study(n_days=60, failures_day=(10, 22, 34, 46), seed=0):
    """Pump synthétique à 10 min : un bloc (sensor_14–17) chute 30 h avant chaque panne,
    et une fois en zone normale (12 h) au milieu de chaque cycle, pour que le régime existe
    aussi à l'entraînement."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2018-04-01", periods=n_days * 144, freq="10min")
    n = len(idx)
    cols = ["sensor_10", "sensor_11", "sensor_14", "sensor_15", "sensor_16", "sensor_17"]
    X = 100 + rng.normal(scale=2.0, size=(n, len(cols)))
    status = np.array(["NORMAL"] * n, dtype=object)
    for d in failures_day:
        f = d * 144
        X[f - 30 * 6:f, 2:] -= 60          # chute du bloc sur les 30 h avant la panne
        m = (d - 6) * 144
        X[m:m + 12 * 6, 2:] -= 60          # épisode en zone normale, 6 jours avant
        status[f] = "BROKEN"
        status[f + 1:f + 13] = "RECOVERING"
        X[f:f + 13] = 0.0
    return pd.DataFrame(X, index=idx, columns=cols), pd.Series(status, index=idx)


def test_run_precursor_lofo_de_bout_en_bout():
    X, status = synthetic_block_study()
    events = extract_failure_events(status)
    zones, cycles = protocol_at_resolution(status, events, "10min", "48h")
    res = run_precursor_lofo(X, zones, cycles, events, regime_ks=(2,), verbose=False)

    assert set(res.folds["pli"]) == {1, 2, 3, 4}
    s = res.summary
    a = s.loc[(precursor_name(2, "A"), "brut")]
    b = s.loc[(precursor_name(2, "B"), "brut")]
    # Chaque chute pré-panne est vue : entrée confirmée 1 h après la chute, soit 29 h avant t_f.
    for row in (a, b):
        assert row["rappel"] == 1.0 and row["pannes"] == 4
        assert row["delai_med_h"] == pytest.approx(29.0, abs=0.5)
    # L'épisode en zone normale de chaque cycle testé compte une fausse alerte (12 h, un jour entamé).
    assert b["fp"] == 4
    # A en compte 3 de plus : la chute dure jusqu'à la panne, l'arrêt (HORS_REGIME) prolonge le
    # régime cible, et l'alerte reste allumée au redémarrage des cycles 2 à 4 le temps que la
    # confirmation de 1 h ramène l'étiquette au nominal. C'est le comportement déclaré.
    assert a["fp"] == 7
    f = res.folds[res.folds["detecteur"] == precursor_name(2, "A")].set_index("pli")
    assert f["fp"].tolist() == [1, 2, 2, 2]
    # Le régime cible est bien le bloc bas : la vérification le montre sans servir à le choisir.
    p = res.profiles
    assert (p.loc[p["cible"], "bloc_14_33_z_median"] < -3).all()
    assert (p.loc[~p["cible"], "bloc_14_33_z_median"].abs() < 1).all()
    d = res.detail[(precursor_name(2, "A"), "brut", 1)]
    assert d["alertes"].index.equals(d["regimes"].index)


def test_run_precursor_lofo_chronologique_saute_le_premier_pli():
    X, status = synthetic_block_study()
    events = extract_failure_events(status)
    zones, cycles = protocol_at_resolution(status, events, "10min", "48h")
    res = run_precursor_lofo(X, zones, cycles, events, regime_ks=(2,), definitions=("A",),
                             chronological=True, verbose=False)
    assert set(res.folds["pli"]) == {2, 3, 4}


# ================================================================== capteurs choisis dans le pli

from src.precursors import in_block, rank_sensors, run_selected_sensors_lofo, selected_sensors_name  # noqa: E402


def test_in_block():
    assert in_block("sensor_14") and in_block("sensor_33")
    assert not in_block("sensor_13") and not in_block("sensor_34")


def _ranking_frame(n=400, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2018-04-01", periods=n, freq="10min")
    pre = np.zeros(n, dtype=bool)
    pre[300:] = True
    X = pd.DataFrame(100 + rng.normal(size=(n, 5)), index=idx,
                     columns=["sensor_03", "sensor_01", "sensor_02", "sensor_20", "sensor_40"])
    X.loc[pre, "sensor_20"] += 30   # très net
    X.loc[pre, "sensor_40"] += 3    # net
    X.loc[pre, "sensor_01"] += 1    # faible
    return X, ~pre, pre


def test_rank_sensors_ordonne_par_pr_auc():
    X, normal, pre = _ranking_frame()
    r = rank_sensors(X, normal, pre)
    assert r["capteur"].tolist()[:3] == ["sensor_20", "sensor_40", "sensor_01"]
    assert r["rang"].tolist() == [1, 2, 3, 4, 5]
    assert r["pr_auc"].iloc[0] == pytest.approx(1.0)
    assert r["bloc_14_33"].tolist()[:2] == [True, False]
    assert (r["n_pos"] == 100).all() and (r["n_neg"] == 300).all()


def test_rank_sensors_ex_aequo_par_nom_et_capteur_vide_en_dernier():
    X, normal, pre = _ranking_frame()
    X["sensor_02"] = X["sensor_03"]          # deux capteurs identiques : ex æquo
    X["sensor_01"] = np.nan                  # aucun pas valide : PR-AUC manquante
    r = rank_sensors(X, normal, pre).set_index("capteur")
    assert r.loc["sensor_02", "rang"] == r.loc["sensor_03", "rang"] - 1
    assert r.loc["sensor_01", "rang"] == 5 and np.isnan(r.loc["sensor_01", "pr_auc"])


def test_rank_sensors_ignore_les_pas_manquants():
    X, normal, pre = _ranking_frame()
    X.loc[X.index[:50], "sensor_40"] = np.nan
    r = rank_sensors(X, normal, pre).set_index("capteur")
    assert r.loc["sensor_40", "n_neg"] == 250 and r.loc["sensor_40", "n_pos"] == 100


def _drift_study():
    from tests.test_evaluation import synthetic_study
    X, status = synthetic_study()
    events = extract_failure_events(status)
    zones, cycles = protocol_at_resolution(status, events, "10min", "48h")
    return X, status, events, zones, cycles


def test_run_selected_sensors_lofo_de_bout_en_bout():
    X, status, events, zones, cycles = _drift_study()
    res = run_selected_sensors_lofo(X, zones, cycles, events, verbose=False)
    name = selected_sensors_name()
    # La dérive touche sensor_00 à 02 : ce sont les capteurs retenus dans chaque pli.
    sel = res.selection
    assert set(sel["pli"]) == {1, 2, 3, 4}
    for _, g in sel.groupby("pli"):
        assert sorted(g["capteur"]) == ["sensor_00", "sensor_01", "sensor_02"]
        assert (g["n_pos"] > 0).all()
    s = res.summary
    assert set(s.index.get_level_values("config")) == {"complet", "brut"}
    best = s.loc[(name, "complet")]
    assert best["rappel"] >= 0.75 and 0 < best["delai_med_h"] <= 48
    assert res.folds["contrainte_ok"].all()
    assert (res.folds["capteurs_bloc_14_33"] == 0).all()


def test_selection_ne_voit_pas_la_fenetre_du_cycle_de_test():
    """Changer les données pré-panne du cycle de test ne change ni le classement ni les positifs."""
    X, status, events, zones, cycles = _drift_study()
    ref = run_selected_sensors_lofo(X, zones, cycles, events, config_names=("brut",), verbose=False)
    X2 = X.copy()
    test_pre = ((cycles == 2) & (zones == "pre_failure")).to_numpy()
    X2.loc[test_pre, "sensor_05"] += 500     # signal énorme, mais seulement dans le cycle testé
    alt = run_selected_sensors_lofo(X2, zones, cycles, events, config_names=("brut",), verbose=False)
    a = ref.selection[ref.selection["pli"] == 2].reset_index(drop=True)
    b = alt.selection[alt.selection["pli"] == 2].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_score_du_precurseur_capteurs_non_plafonne():
    """Comme le MAD de la phase 4, le score (max des |z| retenus) n'est pas borné à DETECT_CLIP."""
    from src.config import DETECT_CLIP

    X, status, events, zones, cycles = _drift_study()
    X2 = X.copy()
    step = X.index[((cycles == 2) & (zones == "normal")).to_numpy()][10]
    X2.loc[step, "sensor_00"] += 1e4          # capteur retenu dans tous les plis
    res = run_selected_sensors_lofo(X2, zones, cycles, events, config_names=("brut",), verbose=False)
    score = res.detail[(selected_sensors_name(), "brut", 2)]["score"]
    assert score.loc[step] > DETECT_CLIP


def test_selection_chronologique_ne_voit_que_les_cycles_anterieurs():
    X, status, events, zones, cycles = _drift_study()
    res = run_selected_sensors_lofo(X, zones, cycles, events, config_names=("brut",),
                                    chronological=True, verbose=False)
    sel = res.selection
    assert set(sel["pli"]) == {2, 3, 4}
    n_pos = sel.groupby("pli")["n_pos"].first()
    # Une fenêtre de 48 h (288 pas) par panne antérieure, moins la purge du pli testé.
    assert n_pos.loc[2] <= 288 and n_pos.loc[3] > n_pos.loc[2] and n_pos.loc[4] > n_pos.loc[3]
