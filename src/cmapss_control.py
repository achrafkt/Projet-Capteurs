"""Phase 6 : contrôle de la segmentation des régimes sur C-MAPSS FD002 (protocole, section 6).

FD002 a 6 conditions opératoires connues (``op_1``–``op_3``). On applique ``RegimeModel`` tel
quel, avec les réglages de la phase 3, aux 21 capteurs seuls, et on compare les régimes trouvés
aux conditions réelles. Journal du protocole, 2026-12-06 :

- vérité terrain : ``op_1`` arrondi à l'unité, ``op_2`` au centième, ``op_3`` à l'unité ;
- validation : ``GroupKFold(5)`` par moteur, ajustement sur les cycles sains (RUL > 125) des
  moteurs d'entraînement, prédiction sur tous les cycles des moteurs de test ;
- pas de ``confirm_regimes`` : la condition change d'un cycle à l'autre ;
- trois variantes : k par silhouette sur 2–6 (principale), k imposé à 6, k par silhouette sur 2–10 ;
- critère (variante principale) : k = 6 dans tous les plis et ARI médian ≥ 0,9.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import GroupKFold

from src.config import (
    CMAPSS_HEALTHY_RUL,
    CMAPSS_K_RANGE_WIDE,
    CMAPSS_N_CONDITIONS,
    CMAPSS_N_SPLITS,
    CMAPSS_PASS_ARI,
)
from src.data_loading import CMAPSS_SENSOR_COLS
from src.regimes import HORS_REGIME, RegimeModel

MAIN = "k_2_6"

# Variantes déclarées au journal : nom -> arguments de RegimeModel.
VARIANTS: dict[str, dict] = {
    MAIN: {},                                          # réglages de la phase 3 (k de 2 à 6)
    "k_6_impose": {"n_regimes": CMAPSS_N_CONDITIONS},  # analyse secondaire (a)
    "k_2_10": {"k_range": CMAPSS_K_RANGE_WIDE},        # analyse secondaire (b)
}


def operating_conditions(df: pd.DataFrame) -> pd.Series:
    """Condition opératoire de chaque cycle (0 à n-1), d'après ``op_1``–``op_3`` arrondis.

    Les conditions sont numérotées dans l'ordre croissant de ``(op_1, op_2, op_3)``.
    """
    key = pd.DataFrame({
        "op_1": df["op_1"].round(0),
        "op_2": df["op_2"].round(2),
        "op_3": df["op_3"].round(0),
    })
    codes = key.apply(tuple, axis=1)
    order = {c: i for i, c in enumerate(sorted(codes.unique()))}
    return codes.map(order).astype("int64").rename("condition")


def condition_table(df: pd.DataFrame, conditions: pd.Series) -> pd.DataFrame:
    """Valeurs arrondies de ``op_1``–``op_3`` et nombre de cycles, par condition."""
    key = pd.DataFrame({
        "op_1": df["op_1"].round(0), "op_2": df["op_2"].round(2), "op_3": df["op_3"].round(0),
        "condition": conditions,
    })
    return key.groupby("condition").agg(
        op_1=("op_1", "first"), op_2=("op_2", "first"), op_3=("op_3", "first"),
        n_cycles=("op_1", "size"),
    )


@dataclass
class ControlResult:
    folds: pd.DataFrame                                    # une ligne par (variante, pli)
    confusion: dict = field(default_factory=dict)          # variante -> (pli, régime) × conditions
    silhouettes: pd.DataFrame = field(default_factory=pd.DataFrame)  # (variante, pli, k) -> silhouette

    def summary(self) -> pd.DataFrame:
        g = self.folds.groupby("variante", sort=False)
        s = g.agg(
            k_choisis=("k", lambda k: " ".join(str(int(x)) for x in k)),
            plis_k6=("k", lambda k: int((k == CMAPSS_N_CONDITIONS).sum())),
            ari_median=("ari", "median"),
            ari_min=("ari", "min"),
            ari_max=("ari", "max"),
            hors_regime_pct_median=("hors_regime_pct", "median"),
            hors_regime_pct_max=("hors_regime_pct", "max"),
            plis=("pli", "size"),
        )
        # Le critère du journal ne s'applique qu'à la variante principale (k de 2 à 6).
        s["critere_atteint"] = pd.Series(
            {name: passes(f) for name, f in self.folds.groupby("variante") if name == MAIN},
            dtype=object,
        )
        return s


def passes(folds: pd.DataFrame, n_conditions: int = CMAPSS_N_CONDITIONS, min_ari: float = CMAPSS_PASS_ARI) -> bool:
    """Critère du journal : k = 6 dans tous les plis et ARI médian ≥ ``min_ari``."""
    return bool((folds["k"] == n_conditions).all() and folds["ari"].median() >= min_ari)


def run_regime_control(
    df: pd.DataFrame,
    variants: dict[str, dict] | None = None,
    sensors: list[str] | None = None,
    n_splits: int = CMAPSS_N_SPLITS,
    healthy_rul: int = CMAPSS_HEALTHY_RUL,
) -> ControlResult:
    """Ajuste ``RegimeModel`` sur les cycles sains des moteurs d'entraînement, prédit les moteurs de test.

    ``sensors`` : par défaut les capteurs ``s_1``–``s_21`` présents dans ``df``. Les colonnes ``op_*`` ne sont
    jamais données au modèle ; elles ne servent qu'à la vérité terrain.
    """
    variants = VARIANTS if variants is None else variants
    if sensors is None:  # les 21 capteurs s_1–s_21 (load_cmapss les garantit tous)
        sensors = [c for c in CMAPSS_SENSOR_COLS if c in df.columns]
    if any(c.startswith("op_") for c in sensors):
        raise ValueError("les conditions opératoires ne doivent pas être données au modèle")
    X = df[sensors]
    truth = operating_conditions(df)
    healthy = (df["rul"] > healthy_rul).to_numpy()
    splits = list(GroupKFold(n_splits=n_splits).split(X, groups=df["unit"]))

    rows, sil, conf = [], [], {}
    for name, params in variants.items():
        tables = []
        for i, (tr, te) in enumerate(splits, start=1):
            train = np.zeros(len(df), dtype=bool)
            train[tr] = True
            train &= healthy
            model = RegimeModel(**params).fit(X[train])
            pred = model.predict(X.iloc[te])
            y = truth.iloc[te]
            ok = (pred >= 0).to_numpy()
            rows.append({
                "variante": name, "pli": i, "k": model.k_,
                "n_train": int(train.sum()), "n_test": len(te),
                "moteurs_test": int(df["unit"].iloc[te].nunique()),
                "ari": adjusted_rand_score(y[ok], pred[ok]) if ok.any() else np.nan,
                "hors_regime_pct": 100 * float((pred == HORS_REGIME).mean()),
            })
            for k, s in model.silhouette_.items():
                sil.append({"variante": name, "pli": i, "k": k, "silhouette": s})
            tables.append(pd.crosstab(pred.rename("regime"), y)
                          .reindex(columns=sorted(truth.unique()), fill_value=0))
        # Une matrice par pli : les régimes sont numérotés par taille dans chaque pli, et
        # cinq conditions ont presque la même taille, donc « régime j » change de sens d'un pli
        # à l'autre. Les sommer mélangerait des régimes différents (journal, 2026-12-06).
        conf[name] = pd.concat(tables, keys=range(1, len(tables) + 1), names=["pli"])
    return ControlResult(folds=pd.DataFrame(rows), confusion=conf, silhouettes=pd.DataFrame(sil))
