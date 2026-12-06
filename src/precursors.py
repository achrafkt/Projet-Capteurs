"""Phase 5 : précurseur « entrée en régime non nominal » (journal du protocole, 2026-12-06).

Les régimes sont appris dans chaque pli (``RegimeModel(n_regimes=k).fit(X[train])``) puis
confirmés (``confirm_regimes``, 1 h), comme en phase 4. Le régime nominal est le régime 0,
le plus fréquent sur l'entraînement du pli ; les **régimes cibles** sont tous les autres.

Une **entrée** est un pas où l'étiquette confirmée passe d'un autre régime valide à un régime
cible. ``HORS_REGIME`` et ``MANQUANT`` ne rompent pas la séquence (le dernier régime valide est
prolongé). Avec k = 3, un passage direct 1 → 2 ou 2 → 1 est une entrée.

Deux définitions de l'alerte, toutes deux publiées :

- **A (principale)** : alerte tant que l'étiquette confirmée reste dans un régime cible, de
  l'entrée jusqu'au retour au régime nominal. Aucun paramètre ;
- **B (secondaire)** : alerte pendant ``[t_entrée, t_entrée + 24 h[`` après chaque entrée.

Les deux masques sont **causaux** : les étiquettes confirmées ne dépendent que du passé, et le
masque au pas t ne dépend que des étiquettes jusqu'à t.

L'évaluation réutilise ``src/evaluation.py`` sans modification : le masque devient un score
binaire seuillé à 0,5 avec la configuration « brut ». Aucun seuil n'est choisi.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.config import (
    ALERT_MERGE_GAP,
    BLOCK_RANGE,
    MAX_FALSE_ALARMS_PER_DAY,
    PRE_FAILURE_WINDOW,
    PRECURSOR_ALERT,
    PRECURSOR_REGIME_KS,
)
from src.evaluation import (
    ONE_DAY,
    FoldContext,
    StudyResult,
    alarm_load,
    episode_bounds,
    evaluate_fold,
    merge_steps_for,
    summarise,
)
from src.events import FailureEvent, lofo_folds
from src.filtering import FilterConfig
from src.regimes import RegimeModel, confirm_regimes

NOMINAL = 0
DEFINITIONS = ("A", "B")
RAW = FilterConfig("brut")


def target_regimes(n_regimes: int) -> tuple[int, ...]:
    """Régimes cibles : tous sauf le nominal (régime 0, le plus fréquent à l'entraînement)."""
    return tuple(r for r in range(n_regimes) if r != NOMINAL)


def _valid(labels: pd.Series) -> pd.Series:
    """Dernier régime valide connu (``HORS_REGIME`` et ``MANQUANT`` prolongent le précédent)."""
    return labels.where(labels >= 0).ffill()


def regime_entries(labels: pd.Series, targets: tuple[int, ...]) -> pd.Series:
    """``True`` aux pas où l'étiquette confirmée entre dans un régime cible depuis un autre régime valide."""
    valid = _valid(labels)
    prev = valid.shift()
    return (valid.isin(targets) & prev.notna() & valid.ne(prev)).rename("entree")


def precursor_mask(
    labels: pd.Series,
    targets: tuple[int, ...],
    definition: str = "A",
    duration: str = PRECURSOR_ALERT,
) -> pd.Series:
    """Masque d'alertes du précurseur à partir d'étiquettes de régime **confirmées**.

    - ``"A"`` : de chaque entrée jusqu'au retour au régime nominal. Un séjour en régime cible
      déjà en cours au début des données n'a pas d'entrée observée : il ne déclenche rien ;
    - ``"B"`` : ``[t_entrée, t_entrée + duration[`` après chaque entrée.
    """
    entries = regime_entries(labels, targets)
    if definition == "A":
        in_target = _valid(labels).isin(targets)
        run = in_target.ne(in_target.shift()).cumsum()
        started_by_entry = entries.groupby(run).transform("first")
        mask = in_target & started_by_entry
    elif definition == "B":
        index = labels.index
        starts = np.flatnonzero(entries.to_numpy())
        ends = index.searchsorted(index[starts] + pd.Timedelta(duration), side="left")
        delta = np.zeros(len(index) + 1, dtype=int)
        np.add.at(delta, starts, 1)
        np.add.at(delta, ends, -1)
        mask = pd.Series(np.cumsum(delta[:-1]) > 0, index=index)
    else:
        raise ValueError(f"définition inconnue : {definition!r} (attendu : 'A' ou 'B')")
    return mask.astype(bool).rename(f"precurseur_{definition}")


def precursor_name(n_regimes: int, definition: str) -> str:
    return f"entree_regime_k{n_regimes}_{definition}"


def block_profile(model: RegimeModel, X: pd.DataFrame, labels: pd.Series) -> pd.Series:
    """Médiane, par régime, du z-score robuste des capteurs du bloc 14–33 (vérification seulement)."""
    lo, hi = BLOCK_RANGE
    block = [c for c in model.features_ if lo <= int(c.rsplit("_", 1)[1]) <= hi]
    prof = model.profile(X, labels)
    if not block:
        return pd.Series(np.nan, index=prof.columns)
    return prof.loc[block].median()


def alert_episodes(
    alerts: pd.Series, event: FailureEvent, merge_gap: str = ALERT_MERGE_GAP
) -> pd.DataFrame:
    """Épisodes d'un masque d'alertes du cycle de test, en heures avant ``t_f`` (diagnostic).

    ``alerts`` : la série ``alertes`` de ``StudyResult.detail`` (déjà restreinte aux zones
    évaluées). ``fin_h_avant_tf`` est la fin du dernier pas en alerte.
    """
    step = alerts.index.to_series().diff().median()
    starts, ends = episode_bounds(alerts.to_numpy(dtype=bool), merge_steps_for(step, merge_gap))
    hour = pd.Timedelta(1, "h")
    t0, t1 = alerts.index[starts], alerts.index[ends] + step
    return pd.DataFrame({
        "debut": t0,
        "fin": t1,
        "debut_h_avant_tf": (event.failure_time - t0) / hour,
        "fin_h_avant_tf": (event.failure_time - t1) / hour,
        "duree_h": (t1 - t0) / hour,
    })


# ----------------------------------------------------------------------------- pipeline

@dataclass
class PrecursorResult(StudyResult):
    profiles: pd.DataFrame = field(default_factory=pd.DataFrame)  # vérification des régimes cibles


def run_precursor_lofo(
    X: pd.DataFrame,
    zones: pd.Series,
    cycles: pd.Series,
    events: list[FailureEvent],
    regime_ks: tuple[int, ...] = PRECURSOR_REGIME_KS,
    definitions: tuple[str, ...] = DEFINITIONS,
    chronological: bool = False,
    window: str = PRE_FAILURE_WINDOW,
    duration: str = PRECURSOR_ALERT,
    merge_gap: str = ALERT_MERGE_GAP,
    max_fa: float = MAX_FALSE_ALARMS_PER_DAY,
    verbose: bool = True,
) -> PrecursorResult:
    """Évalue le précurseur en LOFO (ou en contrôle chronologique), avec le comptage de la phase 4.

    Pour chaque pli : régimes appris sur ``X[train]``, étiquettes confirmées sur toute la série,
    masque d'alertes, puis ``evaluate_fold`` avec un score binaire, un seuil fixe de 0,5 et la
    configuration « brut ». La charge d'alerte sur l'entraînement est publiée à titre indicatif.
    """
    step = X.index.to_series().diff().median()
    merge_steps = merge_steps_for(step, merge_gap)
    zone_values = zones.to_numpy()
    n = len(X)

    rows, profiles, detail = [], [], {}
    for k, train_s, test_s in lofo_folds(zones, cycles, events, chronological=chronological):
        train, test = train_s.to_numpy(), test_s.to_numpy()
        event = events[k - 1]
        if verbose:
            print(f"pli {k} : {int(train.sum())} pas d'entraînement, {int(test.sum())} pas de test")

        labels = {}
        for kk in regime_ks:
            model = RegimeModel(n_regimes=kk).fit(X[train])
            lab = confirm_regimes(model.predict(X))
            labels[kk] = lab
            bp = block_profile(model, X[train], lab[train])
            share = lab[train].value_counts(normalize=True)
            for r in range(kk):
                profiles.append({
                    "pli": k, "k": kk, "regime": r, "cible": r in target_regimes(kk),
                    "part_entrainement_pct": 100 * float(share.get(r, 0.0)),
                    "bloc_14_33_z_median": float(bp.get(r, np.nan)),
                })

        ctx = FoldContext(
            k, train, test, exceed=np.zeros(n),
            labels={kk: lab.to_numpy() for kk, lab in labels.items()},
            transitions={RAW.transition_k: np.zeros(n, dtype=bool)},
        )
        train_days = max(train.sum() * step / ONE_DAY, 1e-9)
        for kk in regime_ks:
            targets = target_regimes(kk)
            for d in definitions:
                mask = precursor_mask(labels[kk], targets, d, duration).to_numpy()
                score = mask.astype(float)
                metrics, alerts = evaluate_fold(
                    score, 0.5, ctx, RAW, zone_values, X.index, event, step, merge_steps, window
                )
                train_rate = alarm_load(mask & train, merge_steps, step) / train_days
                name = precursor_name(kk, d)
                rows.append({
                    "detecteur": name, "config": RAW.name, "pli": k, **metrics,
                    "quantile": np.nan, "fa_entrainement_par_jour": train_rate,
                    "contrainte_ok": train_rate <= max_fa,
                    "entrees_test": int(regime_entries(labels[kk], targets).to_numpy()[test].sum()),
                })
                detail[(name, RAW.name, k)] = {
                    "score": pd.Series(score[test], index=X.index[test]),
                    "seuil": 0.5,
                    "alertes": pd.Series(alerts, index=X.index[test]),
                    "regimes": labels[kk][test],
                }

    folds = pd.DataFrame(rows)
    return PrecursorResult(
        folds=folds, summary=summarise(folds, max_fa), detail=detail,
        profiles=pd.DataFrame(profiles),
    )
