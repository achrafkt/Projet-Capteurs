import numpy as np
import pandas as pd
import pytest

from src.detection import (
    CUSUMDetector,
    IForestDetector,
    LOFDetector,
    MADDetector,
    PCADetector,
    RobustZ,
    default_detectors,
    sensor_exceedance,
    split_blocks,
)


def _normal_frame(n=1500, p=6, seed=0, freq="10min"):
    """Capteurs corrélés (un facteur commun) autour de niveaux différents."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2018-04-01", periods=n, freq=freq)
    common = rng.normal(size=(n, 1))
    X = 100 + 10 * common + rng.normal(scale=1.0, size=(n, p)) * 2
    return pd.DataFrame(X, index=idx, columns=[f"sensor_{i:02d}" for i in range(p)])


def test_robust_z_plancher_sur_capteur_tres_stable():
    idx = pd.date_range("2018-04-01", periods=500, freq="10min")
    rng = np.random.default_rng(1)
    # médiane 420, dispersion minuscule (MAD ≈ 0,3) : sans plancher, un écart de 2 % vaudrait z ≈ 28.
    X = pd.DataFrame({"sensor_14": 420 + rng.normal(scale=0.4, size=500)}, index=idx)
    z = RobustZ().fit(X)
    assert z.scale_["sensor_14"] >= 0.01 * abs(z.median_["sensor_14"]) - 1e-9
    shifted = X.copy()
    shifted["sensor_14"] = 411.6  # -2 %
    assert abs(z.transform(shifted).iloc[0, 0]) < 3


def test_robust_z_bornes_et_valeurs_manquantes():
    X = _normal_frame()
    z = RobustZ(clip=5).fit(X)
    Y = X.iloc[:3].copy()
    Y.iloc[0] = 1e6
    Y.iloc[1, :4] = np.nan  # 4 capteurs sur 6 manquants : invalide
    Y.iloc[2, 0] = np.nan   # 1 capteur manquant : valide, z = 0 pour ce capteur
    Z = z.transform(Y)
    assert Z.abs().to_numpy().max() <= 5
    assert z.valid(Y).tolist() == [True, False, True]
    assert Z.iloc[2, 0] == 0.0


def test_sensor_exceedance_et_blocs():
    Z = pd.DataFrame({"a": [0, 4, 4], "b": [0, 0, -5], "c": [0, 0, 9]})
    valid = pd.Series([True, True, False])
    assert sensor_exceedance(Z, valid, 3.5).tolist() == [0, 1, 0]
    feats = ["sensor_00", "sensor_14", "sensor_20", "sensor_33", "sensor_34"]
    assert split_blocks(feats) == [["sensor_14", "sensor_20", "sensor_33"], ["sensor_00", "sensor_34"]]
    assert split_blocks(["sensor_00", "sensor_01"]) == [["sensor_00", "sensor_01"]]


def test_mad_score_monte_sur_un_point_aberrant_et_nan_sur_pas_invalide():
    X = _normal_frame()
    det = MADDetector().fit(X)
    Y = X.iloc[:3].copy()
    Y.iloc[0, 2] = 400.0
    Y.iloc[1, :] = np.nan
    s = det.score(Y)
    assert s.iloc[0] > 10 * s.iloc[2]
    assert np.isnan(s.iloc[1])
    assert s.index.equals(Y.index)


def test_mad_non_plafonne_les_autres_detecteurs_restent_bornes():
    from src.config import DETECT_CLIP

    X = _normal_frame()
    Y = X.iloc[:2].copy()
    Y.iloc[0, 2] = 1e4  # déviation énorme d'un seul capteur : |z| bien au-delà de 20
    # MAD par défaut : |z| non plafonné, le score dépasse la borne.
    assert MADDetector().fit(X).score(Y).iloc[0] > DETECT_CLIP
    # Ancien comportement (précurseur de la phase 5) : score saturé à la borne.
    assert MADDetector(clip=DETECT_CLIP).fit(X).score(Y).iloc[0] == pytest.approx(DETECT_CLIP)
    # Les autres détecteurs gardent DETECT_CLIP sur leurs z-scores.
    for det in (CUSUMDetector(), PCADetector("spe"), IForestDetector(), LOFDetector()):
        det.fit(X)
        assert det.z_.clip == DETECT_CLIP
        assert det.z_.transform(Y).abs().to_numpy().max() <= DETECT_CLIP


def test_cusum_cumule_une_derive_lente_et_se_remet_a_zero():
    X = _normal_frame()
    det = CUSUMDetector().fit(X)
    Y = X.iloc[:400].copy()
    Y.iloc[200:, 0] += 20  # décalage modeste (z ≈ 2) mais durable sur un capteur
    s = det.score(Y)
    assert s.iloc[300] > s.iloc[100] * 3
    assert s.iloc[230] > s.iloc[205]  # monte pas à pas après le décalage
    reset = np.zeros(len(Y), dtype=bool)
    reset[300] = True
    s_reset = det.score(Y, reset=reset)
    assert s_reset.iloc[300] < s.iloc[300] / 3
    assert s_reset.iloc[:300].equals(s.iloc[:300])


def test_cusum_ne_reste_pas_sature_sur_un_long_changement_de_niveau():
    """Régime inhabituel qui dure (comme le régime 1) : saut vu, puis la référence le rattrape."""
    X = _normal_frame(n=2500)
    det = CUSUMDetector().fit(X)
    Y = X.copy()
    Y.iloc[300:, :3] -= 60  # niveau durablement différent, 2 200 pas de 10 min
    s = det.score(Y)
    assert s.iloc[312] > 20
    assert s.iloc[1500:].max() < 15


def test_cusum_continue_de_cumuler_sur_une_derive_lente():
    X = _normal_frame(n=800)
    det = CUSUMDetector().fit(X)
    Y = X.iloc[:600].copy()
    Y.iloc[200:, 0] += np.linspace(0, 150, 400)  # rampe lente, la référence ne la rattrape pas
    s = det.score(Y)
    assert s.iloc[:200].max() < 15
    assert s.iloc[599] > 30


def test_cusum_exclut_les_pas_d_arret_de_sa_reference():
    X = _normal_frame(n=700)
    det = CUSUMDetector().fit(X)
    Y = X.iloc[:600].copy()
    Y.iloc[:200] = 1e4  # arrêt machine : valeurs sans rapport avec le service normal
    reset = np.zeros(600, dtype=bool)
    reset[:200] = True
    s = det.score(Y, reset=reset)
    assert s.iloc[200:300].max() < 15  # la référence n'est pas polluée par l'arrêt


def test_cusum_est_causal():
    X = _normal_frame(n=600)
    det = CUSUMDetector().fit(X)
    full = det.score(X)
    prefix = det.score(X.iloc[:350])
    np.testing.assert_allclose(prefix.to_numpy(), full.iloc[:350].to_numpy())


def test_cusum_redescend_apres_un_pic_grace_a_l_oubli():
    """Après un écart bref mais fort, la somme doit revenir près de zéro en moins de 2 jours."""
    X = _normal_frame(n=1200)
    Y = X.iloc[:800].copy()
    Y.iloc[200:230, :3] += 300  # 5 h de forte anomalie, puis retour à la normale
    oubli = CUSUMDetector().fit(X).score(Y)
    classique = CUSUMDetector(half_life=None).fit(X).score(Y)
    pic = oubli.iloc[200:240].max()
    assert pic > 20
    assert oubli.iloc[230 + 288] < 0.05 * pic          # 48 h plus tard : quasi revenu à zéro
    assert classique.iloc[230 + 288] > 0.5 * classique.iloc[200:240].max()  # sans oubli : bloqué


def test_cusum_plafonne():
    X = _normal_frame()
    det = CUSUMDetector(cap=10.0).fit(X)
    Y = X.iloc[:300].copy()
    Y.iloc[:, 0] += 500
    assert det.score(Y).max() <= 10.0


def test_pca_spe_voit_une_rupture_de_correlation_que_mad_ne_voit_pas():
    X = _normal_frame()
    spe = PCADetector("spe", variance=0.5).fit(X)
    mad = MADDetector().fit(X)
    Y = X.iloc[:200].copy()
    # Chaque capteur reste dans sa plage habituelle, mais la corrélation commune casse.
    Y.iloc[100:, 0] = X["sensor_00"].median() + 8
    Y.iloc[100:, 1] = X["sensor_01"].median() - 8
    s_spe, s_mad = spe.score(Y), mad.score(Y)
    assert s_spe.iloc[100:].median() > 3 * s_spe.iloc[:100].median()
    assert s_spe.iloc[100:].median() / s_spe.iloc[:100].median() > s_mad.iloc[100:].median() / s_mad.iloc[:100].median()


def test_pca_t2_et_groupes():
    X = _normal_frame()
    t2 = PCADetector("t2", variance=0.9).fit(X)
    assert t2.name == "pca_t2"
    Y = X.iloc[:50].copy()
    Y.iloc[25:] += 200
    s = t2.score(Y)
    assert s.iloc[25:].min() > s.iloc[:25].max()

    groups = [["sensor_00", "sensor_01", "sensor_02"], ["sensor_03", "sensor_04", "sensor_05"]]
    blocs = PCADetector("spe", groups=groups, variance=0.8).fit(X)
    assert blocs.name == "pca_spe_blocs"
    assert len(blocs.models_) == 2
    assert blocs.score(X).notna().all()
    with pytest.raises(ValueError):
        PCADetector("autre")


@pytest.mark.parametrize("cls", [IForestDetector, LOFDetector])
def test_detecteurs_non_supervises_classent_un_point_aberrant_en_tete(cls):
    X = _normal_frame()
    det = cls().fit(X)
    Y = X.iloc[:100].copy()
    Y.iloc[50] += 60
    s = det.score(Y)
    assert s.idxmax() == Y.index[50]


def test_les_detecteurs_gerent_les_nan_et_gardent_l_index():
    X = _normal_frame()
    X.iloc[10:20, :5] = np.nan  # pas invalides
    for name, make in default_detectors(list(X.columns)).items():
        s = make().fit(X).score(X)
        assert s.index.equals(X.index), name
        assert s.iloc[10:20].isna().all(), name
        assert s.drop(s.index[10:20]).notna().all(), name


def test_default_detectors():
    names = list(default_detectors([f"sensor_{i:02d}" for i in range(40)]))
    assert names == ["mad", "cusum", "pca_t2", "pca_spe", "pca_spe_blocs", "iforest", "lof"]
