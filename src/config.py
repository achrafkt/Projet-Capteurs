"""Chemins et paramètres partagés par tout le projet.

Les valeurs par défaut du protocole d'évaluation (reports/protocole_evaluation.md)
sont définies ici et nulle part ailleurs.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
TABLES = REPORTS / "tables"

PUMP_CSV = DATA_RAW / "sensor.csv"
CMAPSS_DIR = DATA_RAW / "CMAPSS"

# États machine du dataset Pump
STATUS_NORMAL = "NORMAL"
STATUS_BROKEN = "BROKEN"
STATUS_RECOVERING = "RECOVERING"
STATUSES = (STATUS_NORMAL, STATUS_RECOVERING, STATUS_BROKEN)

# Protocole d'évaluation — Pump
PRE_FAILURE_WINDOW = "48h"
LOFO_PURGE = "24h"
ALERT_MERGE_GAP = "30min"
MAX_FALSE_ALARMS_PER_DAY = 1.0

# Protocole d'évaluation — C-MAPSS
CMAPSS_PRE_FAILURE_CYCLES = 30
CMAPSS_HEALTHY_RUL = 125

# Contrôle des régimes sur C-MAPSS FD002 (notebook 06, journal du 2026-12-06)
CMAPSS_N_SPLITS = 5             # GroupKFold par moteur
CMAPSS_N_CONDITIONS = 6         # conditions opératoires réelles de FD002
CMAPSS_K_RANGE_WIDE = (2, 10)   # analyse secondaire (b) : plage de k élargie
CMAPSS_PASS_ARI = 0.9           # critère : ARI médian minimal (et k = 6 dans tous les plis)

# Critères de qualité capteur (notebook 01)
DEAD_NAN_RATIO = 0.50       # capteur mort si >= 50 % de NaN
DEAD_MODE_RATIO = 0.95      # capteur mort si une seule valeur couvre >= 95 % des mesures
SUSPECT_NAN_RATIO = 0.20    # capteur suspect si >= 20 % de NaN
SUSPECT_FROZEN = "24h"      # capteur suspect si figé pendant >= 24 h d'affilée
STATIONARITY_RESAMPLE = "1h"
STATIONARITY_ALPHA = 0.05

# Nettoyage (notebook 02)
FROZEN_MIN = SUSPECT_FROZEN  # une séquence identique au moins aussi longue est masquée
FFILL_LIMIT = 5              # nombre maximal de minutes remplies par la dernière valeur connue
FEATURE_MAX_NAN_FRAC = 0.20  # au-delà, le capteur n'est pas utilisé comme variable

# Segmentation des régimes (notebook 03)
REGIME_RESAMPLE = "10min"     # pas d'agrégation (médiane) avant segmentation
REGIME_K_RANGE = (2, 6)       # nombres de régimes testés (silhouette)
REGIME_PCA_VARIANCE = 0.90    # part de variance conservée par la PCA
REGIME_CLIP = 10.0            # borne des z-scores robustes avant PCA
REGIME_ENVELOPE_Q = 0.995     # quantile de distance au centre : au-delà, « hors régime »
REGIME_MIN_DURATION = "1h"    # un changement de régime n'est confirmé qu'après cette durée
REGIME_TRANSITION = "30min"   # zone masquée après chaque changement de régime confirmé

# Détection et filtre anomalie / bruit (notebook 04)
# Tous ces réglages sont fixés a priori : aucun n'est ajusté sur un cycle de test.
DETECT_RESAMPLE = REGIME_RESAMPLE  # les détecteurs travaillent sur les mêmes médianes de 10 min
DETECT_CLIP = 20.0           # borne des z-scores robustes (plus large que pour les régimes)
SCALE_FLOOR_FRAC = 0.01      # échelle minimale d'un capteur : 1 % de |médiane| (évite la saturation)
PCA_VARIANCE = REGIME_PCA_VARIANCE
PCA_LIMIT_Q = 0.99           # quantile d'entraînement qui normalise T² et SPE
BLOCK_RANGE = (14, 33)       # bloc de capteurs qui bascule en bloc (phase 3), pour la PCA séparée
CUSUM_DRIFT = 0.5            # dérive tolérée par pas (en écarts robustes)
CUSUM_CAP = float("inf")     # pas de plafond : un plafond crée des ex æquo au maximum
CUSUM_HALF_LIFE = "6h"       # oubli : sans nouvel écart, la somme est divisée par 2 toutes les 6 h
CUSUM_BASELINE = "24h"       # le CUSUM mesure l'écart à la médiane des dernières 24 h
IFOREST_TREES = 200
LOF_NEIGHBORS = 35
PERSISTENCE = "30min"        # une alerte n'est retenue qu'après cette durée d'alerte continue
COHERENCE_Z = 3.5            # un capteur « dévie » si |z| dépasse ce seuil
COHERENCE_MIN_SENSORS = 3    # nombre minimal de capteurs déviants simultanément
MIN_REGIME_TRAIN_POINTS = 100  # en dessous, un régime utilise le seuil global
THRESHOLD_GRID = (0.50, 0.99995, 150)  # quantiles testés pour le seuil : début, fin, nombre

# Signaux précurseurs (notebook 05) : fixés a priori (journal du protocole, 2026-12-06)
PRECURSOR_REGIME_KS = (2, 3)  # nombres de régimes appris dans chaque pli
PRECURSOR_ALERT = "24h"       # durée de l'alerte après chaque entrée (définition B)
PRECURSOR_N_SENSORS = 3       # capteurs retenus dans chaque pli (précurseur « capteurs choisis »)
PRECURSOR_SENSOR_CONFIGS = ("complet", "brut")  # configuration principale, puis secondaire

RANDOM_STATE = 42