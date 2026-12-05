"""Phase 4 : filtre anomalie / bruit.

Un détecteur produit un score ; le seuillage donne des alertes brutes ; la couche de
filtrage écarte celles qui ressemblent à du bruit de mesure. Trois règles, toutes **causales**
(l'alerte à l'instant t ne dépend que du passé) :

1. **cohérence entre capteurs** : au moins ``coherence_min`` capteurs déviants en même temps.
   Une pointe isolée sur un seul capteur est probablement du bruit de mesure ;
2. **masquage des transitions** : pas d'alerte dans la zone qui suit un changement de régime
   confirmé (``src/regimes.py::transition_mask``) ;
3. **persistance** : une alerte n'est retenue qu'après ``persistence`` pas d'alerte continue.
   Le prix de la causalité est un retard de ``persistence - 1`` pas.

Le **seuil par régime** (un seuil par régime au lieu d'un seuil global) fait aussi partie de
la couche : il n'est pas le défaut (voir le journal du protocole) mais une variante d'ablation.

Toutes les fonctions travaillent sur des tableaux numpy booléens alignés sur l'index temporel.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import COHERENCE_MIN_SENSORS, DETECT_RESAMPLE, PERSISTENCE


def persistent(alerts: np.ndarray, n: int) -> np.ndarray:
    """Garde une alerte seulement si elle termine une série d'au moins ``n`` alertes consécutives."""
    a = np.asarray(alerts, dtype=bool)
    if n <= 1 or a.size == 0:
        return a.copy()
    idx = np.arange(a.size)
    last_false = np.maximum.accumulate(np.where(~a, idx, -1))
    run_length = idx - last_false  # longueur de la série d'alertes en cours (0 si pas d'alerte)
    return a & (run_length >= n)


def coherent(alerts: np.ndarray, exceed_count: np.ndarray, min_sensors: int) -> np.ndarray:
    """Garde une alerte seulement si au moins ``min_sensors`` capteurs dévient au même pas."""
    a = np.asarray(alerts, dtype=bool)
    if min_sensors <= 0:
        return a.copy()
    return a & (np.asarray(exceed_count) >= min_sensors)


def outside(alerts: np.ndarray, masked: np.ndarray | None) -> np.ndarray:
    """Retire les alertes situées dans une zone masquée (transitions de régime)."""
    a = np.asarray(alerts, dtype=bool)
    if masked is None:
        return a.copy()
    return a & ~np.asarray(masked, dtype=bool)


@dataclass(frozen=True)
class FilterConfig:
    """Une configuration de la couche de filtrage (une ligne de l'ablation).

    - ``persistence`` : nombre de pas d'alerte continue exigés (1 = pas de filtre) ;
    - ``coherence_min`` : capteurs déviants minimaux (0 = pas de filtre) ;
    - ``mask_transitions`` : écarte les alertes des zones de transition ;
    - ``regime_k`` : ``None`` = seuil global ; ``2`` ou ``3`` = un seuil par régime, avec ce
      nombre de régimes appris dans le pli.
    """

    name: str
    persistence: int = 1
    coherence_min: int = 0
    mask_transitions: bool = False
    regime_k: int | None = None

    @property
    def transition_k(self) -> int:
        """Nombre de régimes utilisé pour repérer les transitions (2 par défaut)."""
        return self.regime_k or 2


def apply_filter(
    raw: np.ndarray,
    cfg: FilterConfig,
    exceed_count: np.ndarray,
    transitions: np.ndarray | None,
    evaluable: np.ndarray,
) -> np.ndarray:
    """Applique la couche de filtrage à des alertes brutes.

    ``evaluable`` : pas où une alerte a un sens (zones ``normal`` et ``pre_failure`` du test,
    ou zone d'entraînement). Les alertes ailleurs sont supprimées **avant** la persistance, pour
    qu'une série commencée pendant un arrêt machine ne compte pas.
    """
    alerts = np.asarray(raw, dtype=bool) & np.asarray(evaluable, dtype=bool)
    alerts = coherent(alerts, exceed_count, cfg.coherence_min)
    if cfg.mask_transitions:
        alerts = outside(alerts, transitions)
    return persistent(alerts, cfg.persistence)


def persistence_steps(duration: str = PERSISTENCE, step: str = DETECT_RESAMPLE) -> int:
    """Nombre de pas de ``step`` contenus dans ``duration`` (arrondi au-dessus)."""
    return max(1, int(np.ceil(pd.Timedelta(duration) / pd.Timedelta(step))))


def ablation_configs(
    persistence: int | None = None, coherence_min: int = COHERENCE_MIN_SENSORS
) -> list[FilterConfig]:
    """Les six configurations de l'ablation obligatoire (protocole, section 5).

    Les trois premières ajoutent les règles une à une ; les deux dernières ajoutent le seuil
    par régime (k = 2 puis k = 3) à la couche complète.
    """
    p = persistence if persistence is not None else persistence_steps()
    return [
        FilterConfig("brut"),
        FilterConfig("persistance", persistence=p),
        FilterConfig("persistance+coherence", persistence=p, coherence_min=coherence_min),
        FilterConfig("complet", persistence=p, coherence_min=coherence_min, mask_transitions=True),
        FilterConfig("complet+seuil_regime_k2", persistence=p, coherence_min=coherence_min,
                     mask_transitions=True, regime_k=2),
        FilterConfig("complet+seuil_regime_k3", persistence=p, coherence_min=coherence_min,
                     mask_transitions=True, regime_k=3),
    ]
