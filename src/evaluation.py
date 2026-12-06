"""Phase 4 : évaluation événementielle en leave-one-failure-out (protocole, sections 3 à 5).

Pour chaque pli (une panne k testée) et chaque détecteur :
1. le détecteur, les régimes et le z-score sont appris sur la zone ``normal`` d'entraînement ;
2. pour chaque configuration du filtre, le **seuil est choisi sur l'entraînement uniquement** :
   c'est le plus petit quantile q des scores d'entraînement tel que la charge d'alerte
   reste ≤ ``MAX_FALSE_ALARMS_PER_DAY`` par jour ;
3. le cycle de test est évalué **par épisodes** : TP, FP, délai d'anticipation, PR-AUC par point.

Règles de comptage (journal du protocole, 2026-12-06) :
- un épisode est TP s'il touche la fenêtre pré-panne **et** commence au plus ``2 W`` avant t_f ;
- un épisode FP compte une fausse alerte **par jour entamé** de durée (``episode_load``) ;
- la précision se calcule par panne : pannes détectées / (pannes détectées + FP) ;
- la part du temps normal passée en alerte (``alerte_normal_pct``) est publiée à côté.

Les épisodes, métriques et agrégations suivent la lettre du protocole. Rien n'est ajusté
sur un cycle de test.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.config import (
    ALERT_MERGE_GAP,
    COHERENCE_Z,
    DETECT_RESAMPLE,
    MAX_FALSE_ALARMS_PER_DAY,
    MIN_REGIME_TRAIN_POINTS,
    PRE_FAILURE_WINDOW,
    THRESHOLD_GRID,
)
from src.detection import RobustZ, sensor_exceedance
from src.events import FailureEvent, failure_cycles, lofo_folds, time_zones
from src.filtering import FilterConfig, apply_filter
from src.regimes import RegimeModel, confirm_regimes, transition_mask

ONE_DAY = pd.Timedelta(1, "D")


# ------------------------------------------------------------------------ préparation

def protocol_at_resolution(
    status: pd.Series,
    events: list[FailureEvent],
    freq: str = DETECT_RESAMPLE,
    window: str = PRE_FAILURE_WINDOW,
) -> tuple[pd.Series, pd.Series]:
    """Zones du protocole et numéros de cycle ramenés au pas ``freq`` (zone majoritaire, cycle max)."""
    zones = time_zones(status, events, window).resample(freq).agg(lambda s: s.mode().iat[0])
    cycles = failure_cycles(status.index, events).resample(freq).max()
    return zones, cycles


# --------------------------------------------------------------------------- épisodes

def merge_steps_for(step: pd.Timedelta, merge_gap: str = ALERT_MERGE_GAP) -> int:
    """Nombre de pas sans alerte à partir duquel deux alertes forment deux épisodes distincts.

    Deux alertes séparées de *moins* de ``merge_gap`` sont fusionnées : à 10 min de pas et
    30 min de fenêtre, 2 pas vides fusionnent, 3 pas vides séparent.
    """
    return max(1, int(np.ceil(pd.Timedelta(merge_gap) / step)))


def episode_bounds(mask: np.ndarray, merge_steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Positions (début, fin incluses) des épisodes d'alerte, après fusion des alertes proches."""
    idx = np.flatnonzero(np.asarray(mask, dtype=bool))
    if idx.size == 0:
        return idx, idx
    empty_steps = np.diff(idx) - 1  # pas sans alerte entre deux alertes successives
    cut = np.flatnonzero(empty_steps >= merge_steps)
    starts = idx[np.concatenate(([0], cut + 1))]
    ends = idx[np.concatenate((cut, [idx.size - 1]))]
    return starts, ends


def count_episodes(mask: np.ndarray, merge_steps: int) -> int:
    return int(episode_bounds(mask, merge_steps)[0].size)


def episode_load(starts: np.ndarray, ends: np.ndarray, step: pd.Timedelta, unit: pd.Timedelta = ONE_DAY) -> int:
    """Charge d'alerte : chaque épisode compte pour une alerte **par jour entamé** de durée.

    Un épisode de 20 min compte 1, un épisode continu de 4 semaines compte 28. Sans cette règle,
    un détecteur en alerte permanente ne produit qu'un épisode et paraît presque sans fausse
    alerte (constat de la phase 4 sur CUSUM). Opérationnellement, une alarme qui reste allumée
    est reconsidérée chaque jour par l'opérateur : elle lui coûte une alerte par jour.
    """
    if starts.size == 0:
        return 0
    durations = (ends - starts + 1) * step
    return int(np.sum(np.ceil(durations / unit)))


def alarm_load(mask: np.ndarray, merge_steps: int, step: pd.Timedelta) -> int:
    """``episode_load`` des épisodes d'un masque d'alertes."""
    starts, ends = episode_bounds(mask, merge_steps)
    return episode_load(starts, ends, step)


# ------------------------------------------------------------------------------ plis

@dataclass
class FoldContext:
    """Tout ce qui est appris sur l'entraînement du pli et partagé par les détecteurs."""

    k: int
    train: np.ndarray
    test: np.ndarray
    exceed: np.ndarray                       # capteurs déviants par pas
    labels: dict[int, np.ndarray]            # étiquettes de régime confirmées, par nombre de régimes
    transitions: dict[int, np.ndarray]       # masque de transition, par nombre de régimes


def build_context(
    X: pd.DataFrame,
    k: int,
    train: np.ndarray,
    test: np.ndarray,
    regime_ks: tuple[int, ...] = (2, 3),
    coherence_z: float = COHERENCE_Z,
) -> FoldContext:
    """Apprend, sur ``X[train]`` uniquement, le z-score de cohérence et les modèles de régimes."""
    z = RobustZ().fit(X[train])
    exceed = sensor_exceedance(z.transform(X), z.valid(X), coherence_z).to_numpy()
    labels, transitions = {}, {}
    for kk in regime_ks:
        model = RegimeModel(n_regimes=kk).fit(X[train])
        lab = confirm_regimes(model.predict(X))
        labels[kk] = lab.to_numpy()
        transitions[kk] = transition_mask(lab).to_numpy()
    return FoldContext(k, train, test, exceed, labels, transitions)


# ------------------------------------------------------------------------------ seuils

def quantile_grid(spec: tuple[float, float, int] = THRESHOLD_GRID) -> np.ndarray:
    """Quantiles candidats, resserrés vers 1 (les seuils utiles sont dans la queue)."""
    lo, hi, n = spec
    return 1.0 - np.logspace(np.log10(1.0 - lo), np.log10(1.0 - hi), n)


def _threshold_table(score, train, labels, grid, min_points):
    """Fonction ``j -> seuil`` (scalaire, ou tableau par pas si ``labels`` est donné)."""
    finite = np.isfinite(score)
    pool = score[train & finite]
    glob = np.quantile(pool, grid)
    if labels is None:
        return lambda j: glob[j]
    per = {}
    for r in np.unique(labels[labels >= 0]):
        sel = train & finite & (labels == r)
        if sel.sum() >= min_points:
            per[r] = (labels == r, np.quantile(score[sel], grid))

    def get(j):
        thr = np.full(score.shape, glob[j])
        for in_regime, values in per.values():
            thr[in_regime] = values[j]
        return thr

    return get


def choose_threshold(
    score: np.ndarray,
    ctx: FoldContext,
    cfg: FilterConfig,
    grid: np.ndarray,
    merge_steps: int,
    step: pd.Timedelta,
    max_fa: float = MAX_FALSE_ALARMS_PER_DAY,
    min_points: int = MIN_REGIME_TRAIN_POINTS,
):
    """Plus petit quantile dont la charge d'alerte d'entraînement est ≤ ``max_fa`` par jour.

    La charge compte une alerte par jour entamé de chaque épisode (``episode_load``), comme
    les fausses alertes du test : le seuil et l'évaluation mesurent la même chose.

    Retourne ``(q, seuil, taux_entrainement_par_jour, contrainte_respectee)``. Si aucun
    quantile de la grille ne respecte la contrainte, on garde le plus élevé et on le signale.
    """
    finite = np.isfinite(score)
    evaluable = ctx.train & finite
    days = max(ctx.train.sum() * step / ONE_DAY, 1e-9)
    labels = ctx.labels[cfg.regime_k] if cfg.regime_k else None
    transitions = ctx.transitions[cfg.transition_k]
    table = _threshold_table(score, ctx.train, labels, grid, min_points)
    for j, q in enumerate(grid):
        thr = table(j)
        with np.errstate(invalid="ignore"):
            raw = finite & (score > thr)
        alerts = apply_filter(raw, cfg, ctx.exceed, transitions, evaluable)
        rate = alarm_load(alerts, merge_steps, step) / days
        if rate <= max_fa:
            return q, thr, rate, True
    return grid[-1], thr, rate, False


# ----------------------------------------------------------------------------- métriques

def evaluate_fold(
    score: np.ndarray,
    thr,
    ctx: FoldContext,
    cfg: FilterConfig,
    zones: np.ndarray,
    times: pd.DatetimeIndex,
    event: FailureEvent,
    step: pd.Timedelta,
    merge_steps: int,
    window: str = PRE_FAILURE_WINDOW,
):
    """Épisodes TP / FP du cycle de test et indicateurs du pli. Retourne ``(métriques, alertes)``."""
    window = pd.Timedelta(window)
    finite = np.isfinite(score)
    evaluable = ctx.test & finite & np.isin(zones, ("normal", "pre_failure"))
    with np.errstate(invalid="ignore"):
        raw = finite & (score > thr)
    alerts = apply_filter(raw, cfg, ctx.exceed, ctx.transitions[cfg.transition_k], evaluable)

    sl = np.flatnonzero(ctx.test)
    a, z, t = alerts[sl], zones[sl], times[sl]
    starts, ends = episode_bounds(a, merge_steps)

    early = (t >= event.failure_time - 2 * window) & (t < event.failure_time - window)
    early_cum = np.concatenate(([0], np.cumsum(early)))
    earliest_tp_start = event.failure_time - 2 * window
    tp = fp = early_fp = 0
    first_tp_start = None
    for s, e in zip(starts, ends):
        span = z[s:e + 1]
        # TP : l'épisode touche la fenêtre ET commence au plus W avant elle (soit 2 W avant t_f).
        # Un épisode déjà en cours plus tôt n'annonce pas cette panne : il était là avant.
        if (span == "pre_failure").any() and t[s] >= earliest_tp_start:
            tp += 1
            first_tp_start = t[s] if first_tp_start is None else min(first_tp_start, t[s])
        elif (span == "normal").any():
            fp += episode_load(np.array([s]), np.array([e]), step)
            early_fp += int(early_cum[e + 1] - early_cum[s] > 0)

    detected = tp > 0
    delay_h = np.nan
    if detected:
        delay_h = min(event.failure_time - first_tp_start, window) / pd.Timedelta(1, "h")

    in_eval = np.isin(z, ("normal", "pre_failure")) & finite[sl]
    y = (z == "pre_failure")[in_eval]
    pr_auc = average_precision_score(y, score[sl][in_eval]) if 0 < y.sum() < y.size else np.nan

    normal = z == "normal"
    metrics = {
        "tp": tp,
        "fp": fp,
        "early_fp": early_fp,
        "detectee": int(detected),
        "delai_h": delay_h,
        "jours_normal": float(normal.sum() * step / ONE_DAY),
        "jours_alerte_normal": float((a & normal).sum() * step / ONE_DAY),
        "pr_auc": pr_auc,
        "prevalence": float(y.mean()) if y.size else np.nan,
    }
    return metrics, alerts[sl]


# ----------------------------------------------------------------------------- pipeline

@dataclass
class StudyResult:
    folds: pd.DataFrame                                   # une ligne par (détecteur, config, pli)
    summary: pd.DataFrame                                 # agrégation sur les plis
    detail: dict = field(default_factory=dict)            # (détecteur, config, pli) -> score, seuil, alertes


def run_lofo(
    X: pd.DataFrame,
    zones: pd.Series,
    cycles: pd.Series,
    events: list[FailureEvent],
    detectors: dict,
    configs: list[FilterConfig],
    chronological: bool = False,
    window: str = PRE_FAILURE_WINDOW,
    merge_gap: str = ALERT_MERGE_GAP,
    max_fa: float = MAX_FALSE_ALARMS_PER_DAY,
    verbose: bool = True,
) -> StudyResult:
    """Évalue chaque détecteur et chaque configuration du filtre en LOFO (ou en contrôle chronologique)."""
    step = X.index.to_series().diff().median()
    merge_steps = merge_steps_for(step, merge_gap)
    grid = quantile_grid()
    zone_values = zones.to_numpy()
    excluded = zone_values == "excluded"
    regime_ks = tuple(sorted({c.transition_k for c in configs} | {c.regime_k for c in configs if c.regime_k}))

    rows, detail = [], {}
    for k, train_s, test_s in lofo_folds(zones, cycles, events, chronological=chronological):
        train, test = train_s.to_numpy(), test_s.to_numpy()
        ctx = build_context(X, k, train, test, regime_ks=regime_ks)
        event = events[k - 1]
        if verbose:
            print(f"pli {k} : {int(train.sum())} pas d'entraînement, {int(test.sum())} pas de test")
        for det_name, make in detectors.items():
            detector = make().fit(X[train])
            score = detector.score(X, reset=excluded).to_numpy()
            for cfg in configs:
                q, thr, train_rate, ok = choose_threshold(score, ctx, cfg, grid, merge_steps, step, max_fa)
                metrics, alerts = evaluate_fold(
                    score, thr, ctx, cfg, zone_values, X.index, event, step, merge_steps, window
                )
                rows.append({
                    "detecteur": det_name, "config": cfg.name, "pli": k, **metrics,
                    "quantile": q, "fa_entrainement_par_jour": train_rate, "contrainte_ok": ok,
                })
                sl = ctx.test
                detail[(det_name, cfg.name, k)] = {
                    "score": pd.Series(score[sl], index=X.index[sl]),
                    "seuil": thr if np.isscalar(thr) else pd.Series(np.asarray(thr)[sl], index=X.index[sl]),
                    "alertes": pd.Series(alerts, index=X.index[sl]),
                }
    folds = pd.DataFrame(rows)
    return StudyResult(folds=folds, summary=summarise(folds, max_fa), detail=detail)


# ----------------------------------------------------------------------------- agrégation

def summarise(folds: pd.DataFrame, max_fa: float = MAX_FALSE_ALARMS_PER_DAY) -> pd.DataFrame:
    """Agrège sur les plis (protocole, section 5) : épisodes et durées additionnés avant les ratios."""
    g = folds.groupby(["detecteur", "config"], sort=False)
    s = g.agg(
        tp=("tp", "sum"),
        fp=("fp", "sum"),
        early_fp=("early_fp", "sum"),
        detectees=("detectee", "sum"),
        pannes=("detectee", "size"),
        jours_normal=("jours_normal", "sum"),
        jours_alerte_normal=("jours_alerte_normal", "sum"),
        delai_med_h=("delai_h", "median"),
        delai_min_h=("delai_h", "min"),
        delai_max_h=("delai_h", "max"),
        pr_auc=("pr_auc", "mean"),
        prevalence=("prevalence", "mean"),
        plis_contrainte_train=("contrainte_ok", "sum"),
    )
    # Précision par panne : plusieurs épisodes dans la même fenêtre ne comptent qu'une fois,
    # sinon un filtre qui découpe une alerte en morceaux gonfle la précision.
    s["precision"] = s["detectees"] / (s["detectees"] + s["fp"]).replace(0, np.nan)
    s["rappel"] = s["detectees"] / s["pannes"]
    denom = (s["precision"] + s["rappel"]).replace(0, np.nan)
    s["f1"] = (2 * s["precision"] * s["rappel"] / denom).fillna(0.0)
    s["fa_par_jour"] = s["fp"] / s["jours_normal"]
    s["alerte_normal_pct"] = 100 * s["jours_alerte_normal"] / s["jours_normal"].replace(0, np.nan)
    s["respecte_contrainte"] = s["fa_par_jour"] <= max_fa
    columns = ["precision", "rappel", "f1", "fa_par_jour", "alerte_normal_pct", "respecte_contrainte",
               "tp", "fp", "early_fp",
               "detectees", "pannes", "delai_med_h", "delai_min_h", "delai_max_h", "pr_auc",
               "prevalence", "jours_normal", "plis_contrainte_train"]
    return s[columns]


def rank_detectors(summary: pd.DataFrame, config: str | None = None) -> pd.DataFrame:
    """Classement du protocole : F1 sous contrainte de fausses alertes, puis délai, puis PR-AUC."""
    s = summary.reset_index()
    if config is not None:
        s = s[s["config"] == config]
    s = s[s["respecte_contrainte"]]
    return s.sort_values(["f1", "delai_med_h", "pr_auc"], ascending=False).reset_index(drop=True)
