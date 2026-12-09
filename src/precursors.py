"""Phase 5 : signaux précurseurs (journal du protocole, 2026-12-06).

Deux précurseurs : « entrée en régime non nominal » (ci-dessous) et « capteurs choisis dans le
pli » (fin du module).

**Entrée en régime non nominal.**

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
from sklearn.metrics import average_precision_score

from src.config import (
    ALERT_MERGE_GAP,
    BLOCK_RANGE,
    DETECT_CLIP,
    MAX_FALSE_ALARMS_PER_DAY,
    PRE_FAILURE_WINDOW,
    PRECURSOR_ALERT,
    PRECURSOR_N_SENSORS,
    PRECURSOR_REGIME_KS,
    PRECURSOR_SENSOR_CONFIGS,
)
from src.detection import MADDetector, RobustZ
from src.evaluation import (
    ONE_DAY,
    FoldContext,
    StudyResult,
    alarm_load,
    build_context,
    choose_threshold,
    episode_bounds,
    evaluate_fold,
    merge_steps_for,
    quantile_grid,
    summarise,
)
from src.events import FailureEvent, lofo_folds
from src.filtering import FilterConfig, ablation_configs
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


def in_block(sensor: str, block_range: tuple[int, int] = BLOCK_RANGE) -> bool:
    """``True`` si le capteur appartient au bloc ``sensor_14``–``sensor_33``."""
    lo, hi = block_range
    return lo <= int(sensor.rsplit("_", 1)[1]) <= hi


def block_profile(model: RegimeModel, X: pd.DataFrame, labels: pd.Series) -> pd.Series:
    """Médiane, par régime, du z-score robuste des capteurs du bloc 14–33 (vérification seulement)."""
    block = [c for c in model.features_ if in_block(c)]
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


# ======================================================================================
# Second précurseur : capteurs choisis dans le pli (journal du protocole, 2026-12-06)
# ======================================================================================
#
# Dans chaque pli, les capteurs sont classés par PR-AUC de |z| (fenêtres pré-panne contre zone
# normale des cycles d'entraînement), les ``n`` meilleurs sont retenus, et le score est le
# max de leur |z| : c'est le détecteur MAD de la phase 4 restreint à ces capteurs. Le seuil
# est choisi comme en phase 4 (``choose_threshold``). Écart assumé à la section 3 : les
# fenêtres pré-panne des cycles d'entraînement servent au classement ; celle du cycle de test
# n'est jamais vue.


def rank_sensors(X: pd.DataFrame, normal: np.ndarray, pre: np.ndarray) -> pd.DataFrame:
    """Classe les capteurs par PR-AUC de |z| : ``pre`` (positifs) contre ``normal`` (négatifs).

    Le z-score (``RobustZ`` de la phase 4) est ajusté sur ``X[normal]`` uniquement. Les pas
    manquants d'un capteur sont ignorés pour ce capteur (pas d'imputation à 0, qui fabriquerait
    des négatifs parfaits). Ordre : PR-AUC décroissante, puis nom (ex æquo). Un capteur sans
    positif ou sans négatif valide a une PR-AUC manquante et passe en dernier.
    """
    normal, pre = np.asarray(normal, dtype=bool), np.asarray(pre, dtype=bool)
    z = RobustZ().fit(X[normal])
    Z = ((X[z.features_] - z.median_) / z.scale_).clip(-z.clip, z.clip).abs()
    rows = []
    for c in z.features_:
        ok = Z[c].notna().to_numpy()
        pos, neg = ok & pre, ok & normal & ~pre
        y = np.concatenate([np.ones(pos.sum()), np.zeros(neg.sum())])
        s = np.concatenate([Z[c].to_numpy()[pos], Z[c].to_numpy()[neg]])
        ap = average_precision_score(y, s) if pos.any() and neg.any() else np.nan
        rows.append({"capteur": c, "pr_auc": ap, "prevalence": y.mean() if y.size else np.nan,
                     "n_pos": int(pos.sum()), "n_neg": int(neg.sum())})
    out = pd.DataFrame(rows)
    out["_na"] = out["pr_auc"].isna()
    out = out.sort_values(["_na", "pr_auc", "capteur"], ascending=[True, False, True], kind="stable")
    out = out.drop(columns="_na").reset_index(drop=True)
    out.insert(0, "rang", np.arange(1, len(out) + 1))
    out["bloc_14_33"] = out["capteur"].map(in_block)
    return out


def selected_sensors_name(n: int = PRECURSOR_N_SENSORS) -> str:
    return f"capteurs_pli_top{n}"


@dataclass
class SelectionResult(StudyResult):
    selection: pd.DataFrame = field(default_factory=pd.DataFrame)  # capteurs retenus, par pli


def run_selected_sensors_lofo(
    X: pd.DataFrame,
    zones: pd.Series,
    cycles: pd.Series,
    events: list[FailureEvent],
    n_sensors: int = PRECURSOR_N_SENSORS,
    config_names: tuple[str, ...] = PRECURSOR_SENSOR_CONFIGS,
    chronological: bool = False,
    window: str = PRE_FAILURE_WINDOW,
    merge_gap: str = ALERT_MERGE_GAP,
    max_fa: float = MAX_FALSE_ALARMS_PER_DAY,
    verbose: bool = True,
) -> SelectionResult:
    """Évalue le précurseur « capteurs choisis dans le pli » en LOFO (ou en chronologique).

    Le pool de classement est obtenu avec ``lofo_folds`` en comptant les fenêtres pré-panne comme
    zone d'entraînement : il a donc exactement la purge de 24 h et la règle chronologique du
    protocole. Le z-score, le seuil, les régimes et le filtre restent appris sur la zone
    ``normal`` d'entraînement seule, comme en phase 4.
    """
    by_name = {c.name: c for c in ablation_configs()}
    configs = [by_name[n] for n in config_names]
    step = X.index.to_series().diff().median()
    merge_steps = merge_steps_for(step, merge_gap)
    grid = quantile_grid()
    zone_values = zones.to_numpy()
    excluded = zone_values == "excluded"
    regime_ks = tuple(sorted({c.transition_k for c in configs} | {c.regime_k for c in configs if c.regime_k}))
    name = selected_sensors_name(n_sensors)
    pooled = zones.replace("pre_failure", "normal")

    rows, selection, detail = [], [], {}
    folds = lofo_folds(zones, cycles, events, chronological=chronological)
    pools = lofo_folds(pooled, cycles, events, chronological=chronological)
    for (k, train_s, test_s), (k2, pool_s, _) in zip(folds, pools):
        assert k == k2
        train, test = train_s.to_numpy(), test_s.to_numpy()
        pre = pool_s.to_numpy() & (zone_values == "pre_failure")
        event = events[k - 1]
        if verbose:
            print(f"pli {k} : {int(train.sum())} pas normaux, {int(pre.sum())} pas pré-panne d'entraînement")

        ranking = rank_sensors(X, train, pre)
        chosen = ranking["capteur"].head(n_sensors).tolist()
        selection.append(ranking.head(n_sensors).assign(pli=k))

        ctx = build_context(X, k, train, test, regime_ks=regime_ks)
        # Borne gardée : précurseur fixé et exécuté avec elle (journal du 2026-12-09).
        detector = MADDetector(clip=DETECT_CLIP).fit(X.loc[train, chosen])
        score = detector.score(X[chosen], reset=excluded).to_numpy()
        for cfg in configs:
            q, thr, train_rate, ok = choose_threshold(score, ctx, cfg, grid, merge_steps, step, max_fa)
            metrics, alerts = evaluate_fold(
                score, thr, ctx, cfg, zone_values, X.index, event, step, merge_steps, window
            )
            rows.append({
                "detecteur": name, "config": cfg.name, "pli": k, **metrics,
                "quantile": q, "fa_entrainement_par_jour": train_rate, "contrainte_ok": ok,
                "capteurs": " ".join(chosen),
                "capteurs_bloc_14_33": int(sum(in_block(c) for c in chosen)),
            })
            detail[(name, cfg.name, k)] = {
                "score": pd.Series(score[test], index=X.index[test]),
                "seuil": thr if np.isscalar(thr) else pd.Series(np.asarray(thr)[test], index=X.index[test]),
                "alertes": pd.Series(alerts, index=X.index[test]),
            }

    folds_df = pd.DataFrame(rows)
    sel = pd.concat(selection, ignore_index=True)
    sel = sel[["pli", "rang", "capteur", "bloc_14_33", "pr_auc", "prevalence", "n_pos", "n_neg"]]
    return SelectionResult(folds=folds_df, summary=summarise(folds_df, max_fa), detail=detail, selection=sel)
