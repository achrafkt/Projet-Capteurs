import numpy as np

from src.filtering import (
    FilterConfig,
    ablation_configs,
    apply_filter,
    coherent,
    outside,
    persistence_steps,
    persistent,
)


def b(s: str) -> np.ndarray:
    return np.array([c == "1" for c in s])


def test_persistent_est_causal_et_retarde_de_n_moins_un_pas():
    a = b("0110111100")
    assert persistent(a, 3).astype(int).tolist() == [0, 0, 0, 0, 0, 0, 1, 1, 0, 0]
    # Le passé ne dépend pas du futur.
    assert np.array_equal(persistent(a[:7], 3), persistent(a, 3)[:7])


def test_persistent_cas_limites():
    assert np.array_equal(persistent(b("0101"), 1), b("0101"))
    assert persistent(b("1111"), 4).tolist() == [False, False, False, True]
    assert persistent(np.array([], dtype=bool), 3).size == 0
    assert not persistent(b("1111"), 5).any()


def test_coherent():
    a = b("1111")
    count = np.array([0, 2, 3, 10])
    assert coherent(a, count, 3).tolist() == [False, False, True, True]
    assert np.array_equal(coherent(a, count, 0), a)


def test_outside():
    a = b("1111")
    assert outside(a, b("0110")).tolist() == [True, False, False, True]
    assert np.array_equal(outside(a, None), a)


def test_apply_filter_supprime_d_abord_les_zones_non_evaluables():
    raw = b("11111111")
    evaluable = b("00111111")
    cfg = FilterConfig("p", persistence=3)
    # Sans suppression préalable, la série démarrée pendant l'arrêt compterait dès le pas 2.
    out = apply_filter(raw, cfg, np.zeros(8), None, evaluable)
    assert out.astype(int).tolist() == [0, 0, 0, 0, 1, 1, 1, 1]


def test_apply_filter_combine_les_regles():
    raw = b("11111111")
    count = np.array([0, 0, 5, 5, 5, 5, 5, 5])
    transitions = b("00001100")
    cfg = FilterConfig("complet", persistence=2, coherence_min=3, mask_transitions=True)
    out = apply_filter(raw, cfg, count, transitions, np.ones(8, dtype=bool))
    # cohérence : pas 2..7 ; transitions : retire 4 et 5 ; persistance 2 : garde 3 (2 et 3 consécutifs), puis 7 (6 et 7)
    assert out.astype(int).tolist() == [0, 0, 0, 1, 0, 0, 0, 1]


def test_filter_config_transition_k():
    assert FilterConfig("a").transition_k == 2
    assert FilterConfig("b", regime_k=3).transition_k == 3


def test_ablation_configs_et_persistance():
    assert persistence_steps("30min", "10min") == 3
    assert persistence_steps("25min", "10min") == 3
    assert persistence_steps("1min", "10min") == 1
    cfgs = ablation_configs()
    assert [c.name for c in cfgs] == [
        "brut", "persistance", "persistance+coherence", "complet",
        "complet+seuil_regime_k2", "complet+seuil_regime_k3",
    ]
    assert cfgs[0].persistence == 1 and cfgs[0].coherence_min == 0 and not cfgs[0].mask_transitions
    assert cfgs[-1].regime_k == 3 and cfgs[-1].mask_transitions
