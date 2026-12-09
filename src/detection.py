"""Phase 4 : détecteurs d'anomalies (Pump).

Chaque détecteur est appris **uniquement sur la zone ``normal`` du pli d'entraînement**
(``fit(X[train])``) puis produit un **score continu** par pas de temps (``score(X)``) :
plus il est grand, plus le point est anormal. Le seuillage, le filtre anomalie/bruit et
l'évaluation sont dans ``src/filtering.py`` et ``src/evaluation.py``.

Détecteurs :
- ``MADDetector``      : plus grand écart robuste (MAD) parmi les capteurs ;
- ``CUSUMDetector``    : somme cumulée des écarts, sensible aux dérives lentes ;
- ``PCADetector``      : T² de Hotelling et/ou SPE (erreur de reconstruction), avec
  option de PCA séparées par groupes de capteurs (le bloc ``sensor_14``–``33`` bascule en bloc) ;
- ``IForestDetector``  : Isolation Forest ;
- ``LOFDetector``      : Local Outlier Factor.

Les données d'entrée sont les capteurs nettoyés et agrégés (médiane sur ``DETECT_RESAMPLE``).
Un pas qui manque de plus de la moitié de ses capteurs reçoit un score NaN : il ne déclenche
jamais d'alerte. Les NaN restants sont imputés par la médiane d'entraînement (z = 0).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

from src.config import (
    BLOCK_RANGE,
    COHERENCE_Z,
    CUSUM_BASELINE,
    CUSUM_CAP,
    CUSUM_DRIFT,
    CUSUM_HALF_LIFE,
    DETECT_CLIP,
    IFOREST_TREES,
    LOF_NEIGHBORS,
    PCA_LIMIT_Q,
    PCA_VARIANCE,
    RANDOM_STATE,
    SCALE_FLOOR_FRAC,
)

MAD_TO_SIGMA = 1.4826  # rend le MAD comparable à un écart-type pour une loi normale


# ------------------------------------------------------------------------------ échelle

class RobustZ:
    """Z-score robuste : ``(x - médiane) / échelle``, borné à ``±clip``.

    L'échelle est le MAD (×1,4826) ; si le MAD est nul, on prend l'IQR/1,349, puis l'écart-type.
    Elle est **plancher à ``floor_frac × |médiane|``** : un capteur très stable (IQR de 2 à 5
    pour une médiane de 420) ne sature pas sur un écart de 2 %, ce que la phase 3 a mis en évidence.
    """

    def __init__(self, clip: float = DETECT_CLIP, floor_frac: float = SCALE_FLOOR_FRAC):
        self.clip = clip
        self.floor_frac = floor_frac

    def fit(self, X: pd.DataFrame) -> "RobustZ":
        self.features_ = list(X.columns)
        med = X.median().fillna(0.0)
        mad = (X - med).abs().median() * MAD_TO_SIGMA
        iqr = (X.quantile(0.75) - X.quantile(0.25)) / 1.349
        scale = mad.where(mad > 0, iqr)
        scale = scale.where(scale > 0, X.std()).fillna(0.0)
        scale = np.maximum(scale, self.floor_frac * med.abs())
        self.median_ = med
        self.scale_ = scale.where(scale > 0, 1.0)
        return self

    def valid(self, X: pd.DataFrame) -> pd.Series:
        """``True`` si au moins la moitié des capteurs du pas sont présents."""
        return X[self.features_].notna().mean(axis=1) > 0.5

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Z-scores bornés ; les valeurs manquantes valent 0 (médiane d'entraînement)."""
        X = X[self.features_]
        Z = ((X - self.median_) / self.scale_).clip(-self.clip, self.clip)
        return Z.fillna(0.0)


def sensor_exceedance(Z: pd.DataFrame, valid: pd.Series, threshold: float = COHERENCE_Z) -> pd.Series:
    """Nombre de capteurs dont ``|z| > threshold`` à chaque pas (0 si le pas est invalide)."""
    count = (Z.abs() > threshold).sum(axis=1)
    return count.where(valid, 0).astype(int)


def split_blocks(features: list[str], block_range: tuple[int, int] = BLOCK_RANGE) -> list[list[str]]:
    """Sépare les capteurs en deux groupes : le bloc ``sensor_<lo>``–``sensor_<hi>`` et le reste."""
    lo, hi = block_range

    def number(name: str) -> int:
        return int(name.rsplit("_", 1)[1])

    block = [f for f in features if lo <= number(f) <= hi]
    rest = [f for f in features if f not in block]
    return [g for g in (block, rest) if g]


# ------------------------------------------------------------------------------- base

class Detector:
    """Interface commune : ``fit(X_train)`` puis ``score(X)`` (Series alignée sur ``X``)."""

    name = "base"

    def fit(self, X: pd.DataFrame) -> "Detector":
        self.z_ = RobustZ().fit(X)
        self._fit(X, self.z_.transform(X)[self.z_.valid(X)])
        return self

    def score(self, X: pd.DataFrame, reset: np.ndarray | None = None) -> pd.Series:
        """Score par pas ; NaN là où le pas est invalide. ``reset`` n'est utilisé que par CUSUM."""
        valid = self.z_.valid(X)
        Z = self.z_.transform(X)
        out = pd.Series(np.nan, index=X.index, dtype=float, name=self.name)
        if valid.any():
            out[valid] = self._score(Z, valid, reset)
        return out

    # à surcharger
    def _fit(self, X: pd.DataFrame, Z: pd.DataFrame) -> None:  # pragma: no cover
        raise NotImplementedError

    def _score(self, Z: pd.DataFrame, valid: pd.Series, reset) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError


# ---------------------------------------------------------------------------- détecteurs

class MADDetector(Detector):
    """Score = plus grand écart robuste ``max_j |z_j|`` : un seul capteur suffit à le faire monter.

    Par défaut, ``|z|`` **n'est pas plafonné** (``clip=inf`` ; le plancher d'échelle reste appliqué).
    Avec la borne ``DETECT_CLIP``, le score saturait à 20 sur une part des pas d'entraînement :
    le seuil valait ce plafond et aucune alerte n'était possible (journal du 2026-12-09).
    ``clip=DETECT_CLIP`` redonne l'ancien comportement (non utilisé : phase 4 et précurseur
    « capteurs choisis dans le pli » de la phase 5 utilisent tous deux le score non plafonné).
    """

    name = "mad"

    def __init__(self, clip: float = np.inf):
        self.clip = clip

    def fit(self, X: pd.DataFrame) -> "MADDetector":
        self.z_ = RobustZ(clip=self.clip).fit(X)
        return self

    def _fit(self, X, Z):
        pass

    def _score(self, Z, valid, reset):
        return Z[valid].abs().max(axis=1).to_numpy()


class CUSUMDetector(Detector):
    """CUSUM bilatéral par capteur sur l'écart à une référence glissante ; score = plus grande somme.

    Un CUSUM détecte un *changement* de niveau, pas un niveau. Calculé sur les z-scores bruts,
    il reste saturé tout le temps que dure un régime inhabituel (le régime 1 de la phase 3
    dure jusqu'à 9 jours) : la somme se bloque au plafond, le quantile d'entraînement vaut le
    plafond, et aucune alerte n'est jamais possible. On cumule donc l'écart entre le z-score et
    sa **médiane des ``baseline`` dernières heures** (causale : le pas courant n'y entre pas).
    Après un saut de niveau, la référence rattrape le nouveau niveau en une demi-fenêtre et la
    somme redescend ; une dérive lente, qui garde un écart à sa référence, continue de cumuler.

    ``S+ <- max(0, λ·S+ + e - drift)`` et ``S- <- max(0, λ·S- - e - drift)``, plafonnées à ``cap``.

    **Oubli** ``λ = 0,5^(pas / half_life)``. Sans lui, la somme ne redescend que de ``drift``
    par pas : après un pic à 3 700 (pli 3 de la phase 4), il faut plus de 50 jours pour revenir
    à zéro, et le détecteur reste en alerte pendant des semaines. Avec une demi-vie de 6 h, une
    somme revient sous 1 % de son pic en environ 40 h. ``half_life=None`` rend le CUSUM classique.
    ``reset`` (booléen par pas) remet les sommes à zéro et exclut ces pas de la référence : on
    l'utilise pour les arrêts machine (BROKEN / RECOVERING), dont les valeurs n'ont rien à voir
    avec le service normal. Sans historique, la référence vaut 0 (la médiane d'entraînement).
    """

    name = "cusum"

    def __init__(self, drift: float = CUSUM_DRIFT, cap: float = CUSUM_CAP, baseline: str = CUSUM_BASELINE,
                 half_life: str | None = CUSUM_HALF_LIFE):
        self.drift = drift
        self.cap = cap
        self.baseline = baseline
        self.half_life = half_life

    def _forget(self, Z: pd.DataFrame) -> float:
        """Facteur d'oubli par pas (1 = aucun oubli)."""
        if self.half_life is None:
            return 1.0
        step = Z.index.to_series().diff().median()
        return float(0.5 ** (step / pd.Timedelta(self.half_life)))

    def _fit(self, X, Z):
        pass

    def _innovations(self, Z: pd.DataFrame, reset: np.ndarray) -> np.ndarray:
        """Écart du z-score à la médiane glissante causale (décalée d'un pas) des pas hors arrêt."""
        step = Z.index.to_series().diff().median()
        window = max(2, int(round(pd.Timedelta(self.baseline) / step)))
        usable = Z.where(np.broadcast_to(~reset[:, None], Z.shape))
        reference = usable.rolling(window, min_periods=max(2, window // 4)).median().shift(1).fillna(0.0)
        return (Z - reference).to_numpy(dtype=float)

    def _score(self, Z, valid, reset):
        # On parcourt toute la série (le CUSUM est séquentiel), puis on garde les pas valides.
        n, p = Z.shape
        reset = np.zeros(n, dtype=bool) if reset is None else np.asarray(reset, dtype=bool)
        values = self._innovations(Z, reset)
        lam = self._forget(Z)
        pos = np.zeros(p)
        neg = np.zeros(p)
        out = np.empty(n)
        for i in range(n):
            if reset[i]:  # arrêt machine : on repart de zéro et le pas n'alimente pas la somme
                pos[:] = 0.0
                neg[:] = 0.0
                out[i] = 0.0
                continue
            e = values[i]
            pos = np.minimum(np.maximum(0.0, lam * pos + e - self.drift), self.cap)
            neg = np.minimum(np.maximum(0.0, lam * neg - e - self.drift), self.cap)
            out[i] = max(pos.max(), neg.max())
        return out[valid.to_numpy()]


class PCADetector(Detector):
    """PCA sur les z-scores : T² de Hotelling (écart dans le sous-espace) et/ou SPE (hors sous-espace).

    - ``statistic`` : ``"t2"``, ``"spe"`` ou ``"both"`` (le plus grand des deux rapports).
    - ``groups`` : liste de groupes de capteurs, chacun avec sa propre PCA. Le score est le
      plus grand rapport parmi les groupes : une anomalie du reste de la machine n'est plus
      noyée par le bloc qui bascule (conséquence 6 de la phase 3).
    Chaque statistique est divisée par son quantile ``PCA_LIMIT_Q`` d'entraînement.
    """

    def __init__(self, statistic: str = "spe", groups: list[list[str]] | None = None,
                 variance: float = PCA_VARIANCE, limit_q: float = PCA_LIMIT_Q):
        if statistic not in ("t2", "spe", "both"):
            raise ValueError("statistic doit valoir 't2', 'spe' ou 'both'")
        self.statistic = statistic
        self.groups = groups
        self.variance = variance
        self.limit_q = limit_q
        self.name = f"pca_{statistic}" + ("_blocs" if groups else "")

    def _stats(self, model: PCA, Zg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        T = model.transform(Zg)
        t2 = ((T ** 2) / model.explained_variance_).sum(axis=1)
        spe = ((Zg - model.inverse_transform(T)) ** 2).sum(axis=1)
        return t2, spe

    def _fit(self, X, Z):
        groups = self.groups or [list(Z.columns)]
        self.models_ = []
        for g in groups:
            cols = [c for c in g if c in Z.columns]
            Zg = Z[cols].to_numpy(dtype=float)
            model = PCA(n_components=self.variance, random_state=RANDOM_STATE).fit(Zg)
            t2, spe = self._stats(model, Zg)
            limits = (max(np.quantile(t2, self.limit_q), 1e-12), max(np.quantile(spe, self.limit_q), 1e-12))
            self.models_.append((cols, model, limits))

    def _score(self, Z, valid, reset):
        parts = []
        for cols, model, (lim_t2, lim_spe) in self.models_:
            t2, spe = self._stats(model, Z.loc[valid, cols].to_numpy(dtype=float))
            ratios = {"t2": t2 / lim_t2, "spe": spe / lim_spe}
            if self.statistic == "both":
                parts.append(np.maximum(ratios["t2"], ratios["spe"]))
            else:
                parts.append(ratios[self.statistic])
        return np.max(parts, axis=0)


class IForestDetector(Detector):
    """Isolation Forest : score = ``-score_samples`` (grand = isolé = anormal)."""

    name = "iforest"

    def __init__(self, n_estimators: int = IFOREST_TREES):
        self.n_estimators = n_estimators

    def _fit(self, X, Z):
        self.model_ = IsolationForest(
            n_estimators=self.n_estimators, random_state=RANDOM_STATE, n_jobs=-1
        ).fit(Z.to_numpy(dtype=float))

    def _score(self, Z, valid, reset):
        return -self.model_.score_samples(Z[valid].to_numpy(dtype=float))


class LOFDetector(Detector):
    """Local Outlier Factor en mode « nouveauté » : score = ``-score_samples``."""

    name = "lof"

    def __init__(self, n_neighbors: int = LOF_NEIGHBORS):
        self.n_neighbors = n_neighbors

    def _fit(self, X, Z):
        k = max(2, min(self.n_neighbors, len(Z) - 1))
        self.model_ = LocalOutlierFactor(n_neighbors=k, novelty=True, n_jobs=-1).fit(
            Z.to_numpy(dtype=float)
        )

    def _score(self, Z, valid, reset):
        return -self.model_.score_samples(Z[valid].to_numpy(dtype=float))


def default_detectors(features: list[str]) -> dict:
    """Fabriques des détecteurs comparés en phase 4 (une instance neuve par pli)."""
    blocks = split_blocks(features)
    return {
        "mad": MADDetector,
        "cusum": CUSUMDetector,
        "pca_t2": lambda: PCADetector("t2"),
        "pca_spe": lambda: PCADetector("spe"),
        "pca_spe_blocs": lambda: PCADetector("spe", groups=blocks),
        "iforest": IForestDetector,
        "lof": LOFDetector,
    }
