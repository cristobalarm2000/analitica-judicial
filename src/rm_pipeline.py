"""
Pipeline Regional Escalable (Región Metropolitana: C.A. de Santiago + C.A. de San Miguel)
========================================================================================
Replica de forma 100% homóloga e independiente el ETL, ingeniería causal (< T),
Purged Expanding-Window CV (2021–2023), calibración ante Prior-Shift (Saerens) y
auditoría ciega Out-of-Time (2024–2025) sobre los 15 Juzgados de Familia de la RM.

Salidas generadas (sin alterar los artefactos MVP de Valparaíso):
- `data/processed/audiencias_rm_modelo.parquet` (ignorado en Git)
- `reports/figures_avance3/avance3_metrics_rm.json`
- `reports/figures_avance3/avance3_portable_rm.json`
- `reports/figures_avance3/avance3_xgb_rm.json`
- `reports/figures_avance3/avance3_rf_rm.npz`
"""
from __future__ import annotations

import json
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from catboost import CatBoostClassifier, Pool
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.calibration import IsotonicRegression
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    fbeta_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.avance3_pipeline import (
    eval_binary_metrics,
    make_logreg_tuned_pipeline,
    paired_group_bootstrap_diff,
    poisson_group_bootstrap_metrics,
)
from src.export_portable_avance3 import (
    export_portable_bundle,
    load_portable_engine,
    predict_portable_batch,
)
from src.ml_core import (
    BASE_CAT_COLS,
    BASE_FEATURES,
    BASE_NUM_COLS,
    PILLAR_MAP,
    PostHocCalibrator,
    SEED,
    TRIBUNALES_GEO_RM,
    build_dynamic_features,
    business_days_mon_sat,
    compute_recency_weights,
    fit_beta_calibrator,
    fit_temperature_calibrator,
    get_purged_expanding_splits,
    normalizar_tribunal,
)

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_SAMPLES_DIR = BASE_DIR / "data" / "raw" / "05_muestras"
CSV_2023_PATH = BASE_DIR / "data" / "raw" / "excel_pjud" / "audiencias_realizadas_2023.csv"
RM_PARQUET_PATH = BASE_DIR / "data" / "processed" / "audiencias_rm_modelo.parquet"
OUT_DIR = BASE_DIR / "reports" / "figures_avance3"

RM_METRICS_JSON = OUT_DIR / "avance3_metrics_rm.json"
RM_PORTABLE_JSON = OUT_DIR / "avance3_portable_rm.json"
RM_XGB_JSON = OUT_DIR / "avance3_xgb_rm.json"
RM_RF_NPZ = OUT_DIR / "avance3_rf_rm.npz"

RM_CANON_TRIB: Dict[int, str] = {
    1298: "1° JUZGADO DE FAMILIA DE SANTIAGO",
    1299: "2° JUZGADO DE FAMILIA DE SANTIAGO",
    1300: "3° JUZGADO DE FAMILIA DE SANTIAGO",
    1301: "4° JUZGADO DE FAMILIA DE SANTIAGO",
    1302: "JUZGADO DE FAMILIA DE COLINA",
    1303: "JUZGADO DE FAMILIA DE PUDAHUEL",
    1304: "1° JUZGADO DE FAMILIA DE SAN MIGUEL",
    1305: "2° JUZGADO DE FAMILIA DE SAN MIGUEL",
    1306: "JUZGADO DE FAMILIA DE BUIN",
    1307: "JUZGADO DE FAMILIA DE MELIPILLA",
    1308: "JUZGADO DE FAMILIA DE PEÑAFLOR",
    1309: "JUZGADO DE FAMILIA DE PUENTE ALTO",
    1310: "JUZGADO DE FAMILIA DE SAN BERNARDO",
    1311: "JUZGADO DE FAMILIA DE TALAGANTE",
    1385: "CENTRO DE MEDIDAS CAUTELARES DE SANTIAGO",
}

RM_CANON_CORTE: Dict[int, str] = {
    90: "C.A. DE SANTIAGO",
    91: "C.A. DE SAN MIGUEL",
}

PROC_LETTER_FALLBACK: Dict[str, str] = {
    "A": "ADOPCION",
    "C": "CONTENCIOSA",
    "F": "VIOLENCIA INTRAFAMILIAR",
    "I": "IDENTIDAD DE GENERO",
    "P": "MEDIDAS DE PROTECCION",
    "R": "MENORES",
    "S": "PROTECCION SALUD MENTAL",
    "T": "TRANSACCION",
    "V": "VOLUNTARIA",
    "W": "APERCIBIMIENTO",
    "X": "EXHORTOS",
    "Z": "CUMPLIMIENTO",
}

MACRO_MATERIA_MAP: Dict[str, str] = {
    "CONTENCIOSA": "Litigación Contenciosa",
    "VIOLENCIA INTRAFAMILIAR": "Medidas Cautelares y Vulnerabilidad",
    "MEDIDAS DE PROTECCION": "Medidas Cautelares y Vulnerabilidad",
    "CUMPLIMIENTO": "Ejecución y Alimentos (Cumplimiento)",
    "ADOPCION": "Actos No Contenciosos y Voluntarios",
    "TRANSACCION": "Actos No Contenciosos y Voluntarios",
    "VOLUNTARIA": "Actos No Contenciosos y Voluntarios",
    "IDENTIDAD DE GENERO": "Actos No Contenciosos y Voluntarios",
    "EXHORTOS": "Otros Procedimientos",
    "PROTECCION SALUD MENTAL": "Otros Procedimientos",
    "MENORES": "Otros Procedimientos",
    "APERCIBIMIENTO": "Otros Procedimientos",
}

DIAS_ES = {0: "Lunes", 1: "Martes", 2: "Miércoles", 3: "Jueves", 4: "Viernes", 5: "Sábado", 6: "Domingo"}
MESES_ES = {
    1: "Enero", 2: "Febrero", 3: "Marzo", 4: "Abril", 5: "Mayo", 6: "Junio",
    7: "Julio", 8: "Agosto", 9: "Septiembre", 10: "Octubre", 11: "Noviembre", 12: "Diciembre",
}

# Mismo set causal de 37 atributos seleccionado en LOBO / Avance 3 Final (sin DIA_SEM_PROG)
SELECTED_FEATURES_CANON: List[str] = [
    "TRIBUNAL_CORTO", "TIPO_AUDIENCIA", "TIPO_PROCEDIMIENTO", "MACRO_MATERIA",
    "VIDEOCONFERENCIA_INT", "ORDEN_AUDIENCIA_CAUSA", "MES_PROG", "PREFIJO_RIT",
    "LOG_DIAS_DESPACHO", "ES_PRIMERA_AUDIENCIA", "DIAS_DESDE_PROG_PREVIA_CAUSA",
    "PREV_TIPO_AUD", "MISMO_TIPO_AUD_PREVIA", "PLAZO_AUD_PREVIA_CAUSA",
    "SIN_DOY", "COS_DOY", "DIA_MES_PROG", "CRUZA_FERIADO_FEBRERO",
    "PROG_30D_TRIB", "JUICIOS_30D_TRIB", "RATIO_PRESION_30D_TRIB",
    "TASA_SEV_REALIZADA_60D_TRIB", "PLAZO_MEDIO_REALIZADO_60D_TRIB",
    "PAR_TASA_SEV_REAL_60D", "PAR_PLAZO_MEDIO_REAL_60D", "PAR_TASA_SLA30_REAL_60D",
    "TASA_SEV_REAL_30D_TRIB", "PAR_TASA_SEV_REAL_30D",
    "TRIB_PROC_TASA_SEV_60D", "TRIB_PROC_PLAZO_MEDIO_60D",
    "CELL3_TASA_SEV_180D", "CELL3_PLAZO_MEDIO_180D",
    "CELL3_TASA_SEV_60D", "CELL3_TASA_SLA30_60D", "CELL3_PLAZO_MEDIO_60D",
    "CELL3_TASA_SEV_30D", "RATIO_INFLOW_OUTFLOW_30D",
]


def _strip_upper(s: pd.Series) -> pd.Series:
    return (
        s.fillna("")
        .astype(str)
        .map(lambda x: "".join(c for c in unicodedata.normalize("NFKD", x) if not unicodedata.combining(c)))
        .str.upper()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )


def _canon_hhmmss(series: pd.Series, fallback: str = "10:00:00") -> pd.Series:
    s = series.fillna("").astype(str).str.strip()
    parts = s.str.extract(r"^(\d{1,2}):(\d{2})(?::(\d{2}))?")
    h = pd.to_numeric(parts[0], errors="coerce")
    m = pd.to_numeric(parts[1], errors="coerce")
    sec = pd.to_numeric(parts[2], errors="coerce").fillna(0)
    valid = h.between(0, 23) & m.between(0, 59) & sec.between(0, 59)
    out = pd.Series(fallback, index=series.index, dtype="object")
    if valid.any():
        out.loc[valid] = (
            h.loc[valid].astype(int).astype(str).str.zfill(2)
            + ":"
            + m.loc[valid].astype(int).astype(str).str.zfill(2)
            + ":"
            + sec.loc[valid].astype(int).astype(str).str.zfill(2)
        )
    return out


def _hhmmss_to_minutes(s: pd.Series) -> pd.Series:
    parts = s.str.split(":", expand=True)
    return parts[0].astype(float) * 60.0 + parts[1].astype(float) + parts[2].astype(float) / 60.0


def build_rm_parquet(force: bool = False) -> pd.DataFrame:
    """Construye y persiste el dataset tabular limpio de RM (2020–2025, Cortes 90 y 91)."""
    if RM_PARQUET_PATH.exists() and not force:
        print(f"Cargando parquet RM existente: {RM_PARQUET_PATH}")
        return pd.read_parquet(RM_PARQUET_PATH)

    t0 = time.time()
    print("=" * 80)
    print("A. CONSTRUYENDO DATASET LIMPIO REGIÓN METROPOLITANA (2020–2025, 15 TRIBUNALES)")
    print("=" * 80)

    json_files = sorted(RAW_SAMPLES_DIR.glob("audiencias_realizadas_competencia_detalle__9[01]_0_Familia_202*.json"))
    if len(json_files) != 12:
        raise FileNotFoundError(f"Se esperaban 12 JSON de RM en {RAW_SAMPLES_DIR}, encontrados: {len(json_files)}")

    dfs = []
    for jf in json_files:
        yr = int(jf.stem.split("_")[-1])
        d_f = pd.read_json(jf)
        d_f["ANO_PROCESO"] = yr
        dfs.append(d_f)
        print(f"  + {jf.name}: {len(d_f):,} filas")

    df = pd.concat(dfs, ignore_index=True)
    print(f"Total crudo RM concatenado: {len(df):,} filas.")

    # Rescate 2023 desde CSV nacional (mismo procedimiento documentado en 02_Auditoria_Calidad_Datos.md)
    df["FLG_CRUCE_2023"] = False
    if CSV_2023_PATH.exists():
        csv23 = pd.read_csv(CSV_2023_PATH, sep=";", encoding="utf-8-sig", low_memory=False)
        rm23 = csv23[csv23["CÓDIGO CORTE"].isin([90, 91])].copy()
        rm23 = rm23.dropna(subset=["CRR AUD"]).drop_duplicates(subset=["CRR AUD"], keep="first")
        rm23["CRR AUD"] = pd.to_numeric(rm23["CRR AUD"], errors="coerce").astype("Int64")
        rm23_map = rm23.set_index("CRR AUD")

        df["ID_AUD_KEY"] = pd.to_numeric(df["ID_AUDIENCIA"], errors="coerce").astype("Int64")
        mask_23 = (df["ANO_PROCESO"] == 2023) & df["ID_AUD_KEY"].isin(rm23_map.index)
        keys_23 = df.loc[mask_23, "ID_AUD_KEY"]
        n_res = int(mask_23.sum())
        print(f"  -> Rescate CSV 2023: {n_res:,} / {int((df['ANO_PROCESO']==2023).sum()):,} filas 2023 rescatadas por ID_AUDIENCIA.")

        if n_res > 0:
            for obj_c in [
                "RIT", "TIPO_PROCEDIMIENTO", "TIPO_AUDIENCIA", "FECHA_INGRESO",
                "FECHA_PROGRAMACION", "FECHA_AUDIENCIA", "HORA_INICIO",
                "HORA_FIN", "VIDEOCONFERENCIA",
            ]:
                df[obj_c] = df[obj_c].astype("object")
            df.loc[mask_23, "FLG_CRUCE_2023"] = True
            df.loc[mask_23, "RIT"] = rm23_map.loc[keys_23, "RIT"].astype(object).to_numpy()
            df.loc[mask_23, "TIPO_PROCEDIMIENTO"] = rm23_map.loc[keys_23, "GLOSA TIPO CAUSA"].astype(object).to_numpy()
            df.loc[mask_23, "TIPO_AUDIENCIA"] = rm23_map.loc[keys_23, "TIPO AUDIENCIA"].astype(object).to_numpy()
            df.loc[mask_23, "FECHA_INGRESO"] = rm23_map.loc[keys_23, "FECHA INGRESO CAUSA"].astype(object).to_numpy()
            df.loc[mask_23, "FECHA_PROGRAMACION"] = rm23_map.loc[keys_23, "FECHA PROGRAMACIÓN AUDIENCIA"].astype(object).to_numpy()
            df.loc[mask_23, "FECHA_AUDIENCIA"] = rm23_map.loc[keys_23, "FECHA AUDIENCIA PROGRAMADA"].astype(object).to_numpy()
            df["PLAZO_AGENDAMIENTO"] = pd.to_numeric(df["PLAZO_AGENDAMIENTO"], errors="coerce")
            df.loc[mask_23, "PLAZO_AGENDAMIENTO"] = pd.to_numeric(
                rm23_map.loc[keys_23, "AGENDAMIENTO DÍAS HÁBILES (L-S)"], errors="coerce"
            ).to_numpy()
            df.loc[mask_23, "HORA_INICIO"] = rm23_map.loc[keys_23, "HORA INICIO"].astype(object).to_numpy()
            df.loc[mask_23, "HORA_FIN"] = rm23_map.loc[keys_23, "HORA FIN"].astype(object).to_numpy()
            df.loc[mask_23, "VIDEOCONFERENCIA"] = rm23_map.loc[keys_23, "MODALIDAD VIDEOCONFERENCIA"].astype(object).to_numpy()
        df.drop(columns=["ID_AUD_KEY"], inplace=True)

    # Normalización canónica de códigos, tribunales y textos
    df["COD_CORTE"] = pd.to_numeric(df["COD_CORTE"], errors="coerce").astype("Int64")
    df["CORTE"] = df["COD_CORTE"].map(RM_CANON_CORTE).fillna(_strip_upper(df["CORTE"]))
    df["COD_TRIBUNAL"] = pd.to_numeric(df["COD_TRIBUNAL"], errors="coerce").astype("Int64")
    df["TRIBUNAL"] = df["COD_TRIBUNAL"].map(RM_CANON_TRIB).fillna(_strip_upper(df["TRIBUNAL"]))
    df["RIT"] = df["RIT"].fillna("").astype(str).str.strip()
    df["COMPETENCIA"] = "FAMILIA"
    df["ANO_AUDIENCIA"] = pd.to_numeric(df["ANO_AUDIENCIA"], errors="coerce").astype("Int64")
    df["TOTAL_AUDIENCIAS"] = pd.to_numeric(df["TOTAL_AUDIENCIAS"], errors="coerce").fillna(1).astype("Int64")

    # Deduplicar por llave operativa antes de ingeniería temporal
    if "ID_AUDIENCIA" in df.columns:
        df["ID_AUD_N"] = pd.to_numeric(df["ID_AUDIENCIA"], errors="coerce")
        before_d = len(df)
        df = df.sort_values(["ANO_PROCESO", "ID_AUD_N"]).drop_duplicates(
            subset=["COD_TRIBUNAL", "RIT", "FECHA_AUDIENCIA", "HORA_INICIO", "ID_AUD_N"],
            keep="last",
        )
        df.drop(columns=["ID_AUD_N"], inplace=True)
        print(f"  -> Deduplicación: {before_d - len(df):,} duplicados removidos (restan {len(df):,}).")

    # Normalización TIPO_PROCEDIMIENTO
    proc = _strip_upper(df["TIPO_PROCEDIMIENTO"]).replace({"EXHORTO": "EXHORTOS"})
    proc = proc.replace(PROC_LETTER_FALLBACK)
    df["TIPO_PROCEDIMIENTO"] = proc
    df["MACRO_MATERIA"] = df["TIPO_PROCEDIMIENTO"].map(MACRO_MATERIA_MAP).fillna("Otros Procedimientos")

    # Normalización TIPO_AUDIENCIA
    df["TIPO_AUDIENCIA"] = _strip_upper(df["TIPO_AUDIENCIA"])

    # Videoconferencia booleana
    vc_raw = _strip_upper(df["VIDEOCONFERENCIA"])
    df["VIDEOCONFERENCIA"] = vc_raw.isin({"SI", "S", "1", "1.0", "1,0", "TRUE"})

    # Fechas (YYYY-MM-DD vs DD-MM-YYYY)
    def _parse_dates_mixed(col_s: pd.Series) -> pd.Series:
        s = col_s.astype(str).str.strip()
        s = s.replace({"": np.nan, "None": np.nan, "nan": np.nan, "NaT": np.nan, "NO APLICA": np.nan})
        iso_mask = s.str.match(r"^\d{4}-\d{2}-\d{2}", na=False)
        res = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
        if iso_mask.any():
            res.loc[iso_mask] = pd.to_datetime(s.loc[iso_mask], format="%Y-%m-%d", errors="coerce")
        if (~iso_mask & s.notna()).any():
            res.loc[~iso_mask & s.notna()] = pd.to_datetime(s.loc[~iso_mask & s.notna()], dayfirst=True, errors="coerce")
        return res

    df["FECHA_AUDIENCIA"] = _parse_dates_mixed(df["FECHA_AUDIENCIA"])
    df["FECHA_INGRESO"] = _parse_dates_mixed(df["FECHA_INGRESO"])
    df["FECHA_PROGRAMACION"] = _parse_dates_mixed(df["FECHA_PROGRAMACION"])

    # Filas sin FECHA_AUDIENCIA válida se descartan (no ocurre en muestras válidas)
    df = df.dropna(subset=["FECHA_AUDIENCIA"]).copy()
    df["ANO_AUDIENCIA"] = df["FECHA_AUDIENCIA"].dt.year.astype("Int64")

    # Imputación causal de audiencia inmediata (cuando FECHA_PROGRAMACION es nula / "NO APLICA")
    mask_no_prog = df["FECHA_PROGRAMACION"].isna()
    df.loc[mask_no_prog, "FECHA_PROGRAMACION"] = df.loc[mask_no_prog, "FECHA_AUDIENCIA"]

    # Corrección de casos invertidos FECHA_AUDIENCIA < FECHA_PROGRAMACION
    mask_inv = df["FECHA_AUDIENCIA"] < df["FECHA_PROGRAMACION"]
    if mask_inv.any():
        df.loc[mask_inv, "FECHA_PROGRAMACION"] = df.loc[mask_inv, "FECHA_AUDIENCIA"]

    # FECHA_INGRESO fallback si rara vez viene nula
    mask_no_ing = df["FECHA_INGRESO"].isna()
    if mask_no_ing.any():
        df.loc[mask_no_ing, "FECHA_INGRESO"] = df.loc[mask_no_ing, "FECHA_PROGRAMACION"]

    # PLAZO_AGENDAMIENTO en días hábiles L-S
    plazo_raw = pd.to_numeric(df["PLAZO_AGENDAMIENTO"], errors="coerce")
    mask_calc_plazo = plazo_raw.isna() | mask_no_prog | mask_inv
    if mask_calc_plazo.any():
        p_dates = df.loc[mask_calc_plazo, "FECHA_PROGRAMACION"].to_numpy(dtype="datetime64[D]")
        a_dates = df.loc[mask_calc_plazo, "FECHA_AUDIENCIA"].to_numpy(dtype="datetime64[D]")
        plazo_raw.loc[mask_calc_plazo] = business_days_mon_sat(p_dates, a_dates)
    plazo_raw = plazo_raw.fillna(0).clip(lower=0)
    df["PLAZO_AGENDAMIENTO"] = np.round(plazo_raw).astype("Int64")

    # Horas y duración
    df["HORA_INICIO"] = _canon_hhmmss(df["HORA_INICIO"], fallback="10:00:00")
    df["HORA_FIN"] = _canon_hhmmss(df["HORA_FIN"], fallback="10:30:00")
    m_ini = _hhmmss_to_minutes(df["HORA_INICIO"])
    m_fin = _hhmmss_to_minutes(df["HORA_FIN"])
    dur = np.where((m_fin >= m_ini) & ((m_fin - m_ini) <= 480.0), m_fin - m_ini, 25.0)
    df["DURACION_MINUTOS"] = np.round(dur.astype(np.float64), 1)
    df["FLG_AUDIENCIA_FRUSTRADA"] = df["DURACION_MINUTOS"] <= 5.0

    hh_ini = df["HORA_INICIO"].str.slice(0, 2).astype(int)
    df["BLOQUE_HORARIO"] = np.select(
        [hh_ini < 10, hh_ini < 12, hh_ini < 14, hh_ini < 17],
        [
            "Mañana Temprano (08:00-09:59)",
            "Mañana Central (10:00-11:59)",
            "Mediodía (12:00-13:59)",
            "Tarde (14:00-16:59)",
        ],
        default="Vespertino / Turno (>= 17:00)",
    )
    df["TRAMO_DURACION"] = np.select(
        [
            df["DURACION_MINUTOS"] <= 0,
            df["DURACION_MINUTOS"] <= 15,
            df["DURACION_MINUTOS"] <= 30,
            df["DURACION_MINUTOS"] <= 60,
        ],
        [
            "0. Frustrada / En el acto (0 min)",
            "1. Breve (1-15 min)",
            "2. Estándar (16-30 min)",
            "3. Extendida (31-60 min)",
        ],
        default="4. Compleja (> 60 min)",
    )

    # Identificador de causa e historial cronológico
    df["ID_CAUSA_RIT"] = df["COD_TRIBUNAL"].astype(str) + "-" + df["RIT"]
    df = df.sort_values(["ID_CAUSA_RIT", "FECHA_AUDIENCIA", "HORA_INICIO", "FECHA_PROGRAMACION"]).reset_index(drop=True)

    df["ORDEN_AUDIENCIA_CAUSA"] = (df.groupby("ID_CAUSA_RIT").cumcount() + 1).astype("int16")
    df["TOTAL_AUDIENCIAS_CAUSA"] = df.groupby("ID_CAUSA_RIT")["RIT"].transform("count").astype("int16")
    df["ES_AUDIENCIA_INICIAL"] = df["ORDEN_AUDIENCIA_CAUSA"] == 1
    df["ES_CONTINUACION"] = df["TIPO_AUDIENCIA"].str.contains("CONTINUACION", na=False)

    df["DIAS_TRAMITACION_PREVIA"] = np.maximum(0, (df["FECHA_AUDIENCIA"] - df["FECHA_INGRESO"]).dt.days).astype("int64")
    df["DIAS_DESPACHO_AGENDAMIENTO"] = np.maximum(0, (df["FECHA_PROGRAMACION"] - df["FECHA_INGRESO"]).dt.days).astype("int64")

    p_int = df["PLAZO_AGENDAMIENTO"].astype(int)
    df["TRAMO_AGENDAMIENTO"] = np.select(
        [p_int == 0, p_int <= 15, p_int <= 30, p_int <= 60, p_int <= 120],
        [
            "1. Inmediato (0 días)",
            "2. Rápido (1-15 días)",
            "3. Estándar Legal (16-30 días)",
            "4. Demora Moderada (31-60 días)",
            "5. Congestión Severa (61-120 días)",
        ],
        default="6. Cuello de Botella Crítico (> 120 días)",
    )

    df["DIA_SEMANA_AUDIENCIA"] = df["FECHA_AUDIENCIA"].dt.dayofweek.map(DIAS_ES).fillna("Lunes")
    df["MES_AUDIENCIA"] = df["FECHA_AUDIENCIA"].dt.month.map(MESES_ES).fillna("Enero")
    df["TRIMESTRE_AUDIENCIA"] = "Q" + df["FECHA_AUDIENCIA"].dt.quarter.astype(str)

    df["EPOCA_NORMATIVA"] = np.select(
        [
            df["FECHA_AUDIENCIA"] < pd.Timestamp("2020-03-18"),
            df["FECHA_AUDIENCIA"] <= pd.Timestamp("2022-09-30"),
        ],
        ["Pre-Pandemia (Presencial)", "Emergencia Sanitaria (Ley 21.226)"],
        default="Régimen Permanente Híbrido (Ley 21.394)",
    )

    # Validar mapeo territorial RM 100%
    trib_c = normalizar_tribunal(df["TRIBUNAL"])
    unknown = set(trib_c.unique()) - set(TRIBUNALES_GEO_RM.keys())
    if unknown:
        raise ValueError(f"Tribunales RM no mapeados en TRIBUNALES_GEO_RM: {unknown}")

    cols_order = [
        "COD_CORTE", "CORTE", "COD_TRIBUNAL", "TRIBUNAL", "RIT",
        "TIPO_PROCEDIMIENTO", "TIPO_AUDIENCIA", "FECHA_INGRESO",
        "FECHA_PROGRAMACION", "FECHA_AUDIENCIA", "PLAZO_AGENDAMIENTO",
        "HORA_INICIO", "HORA_FIN", "ANO_AUDIENCIA", "COMPETENCIA",
        "TOTAL_AUDIENCIAS", "VIDEOCONFERENCIA", "ANO_PROCESO",
        "FLG_CRUCE_2023", "ID_CAUSA_RIT", "DIA_SEMANA_AUDIENCIA",
        "MES_AUDIENCIA", "TRIMESTRE_AUDIENCIA", "DURACION_MINUTOS",
        "BLOQUE_HORARIO", "TRAMO_DURACION", "FLG_AUDIENCIA_FRUSTRADA",
        "DIAS_TRAMITACION_PREVIA", "DIAS_DESPACHO_AGENDAMIENTO",
        "TRAMO_AGENDAMIENTO", "ORDEN_AUDIENCIA_CAUSA",
        "TOTAL_AUDIENCIAS_CAUSA", "ES_AUDIENCIA_INICIAL", "ES_CONTINUACION",
        "MACRO_MATERIA", "EPOCA_NORMATIVA",
    ]
    df = df[cols_order].copy()
    RM_PARQUET_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(RM_PARQUET_PATH, index=False)
    print(f"Parquet RM guardado en {RM_PARQUET_PATH} ({len(df):,} filas, {df['ID_CAUSA_RIT'].nunique():,} causas) en {time.time() - t0:.1f}s")
    return df


def _fit_xgb(X_mat: np.ndarray, y: np.ndarray, weights: np.ndarray, n_est: int = 220) -> XGBClassifier:
    clf = XGBClassifier(
        n_estimators=n_est,
        max_depth=6,
        min_child_weight=16.5,
        gamma=1.8,
        subsample=0.75,
        colsample_bytree=0.60,
        reg_alpha=1.2,
        reg_lambda=2.1,
        learning_rate=0.06,
        tree_method="hist",
        eval_metric="logloss",
        random_state=SEED,
        n_jobs=-1,
    )
    clf.fit(X_mat, y, sample_weight=weights, verbose=False)
    return clf


def _fit_rf(X_mat: np.ndarray, y: np.ndarray, weights: np.ndarray, n_est: int = 220) -> RandomForestClassifier:
    clf = RandomForestClassifier(
        n_estimators=n_est,
        max_depth=15,
        min_samples_leaf=17,
        max_features=0.30,
        max_samples=0.85,
        random_state=SEED,
        n_jobs=-1,
    )
    clf.fit(X_mat, y, sample_weight=weights)
    return clf


def train_and_export_rm(df_raw: pd.DataFrame) -> Dict[str, Any]:
    """Entrena modelos RM en Train 2021–2023, calibra y audita Test ciego 2024–2025 + exporta bundle portable."""
    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 80)
    print("B. INGENIERÍA CAUSAL (< T) + CV TEMPORAL + EVALUACIÓN TEST CIEGO RM (2024–2025)")
    print("=" * 80)

    df = build_dynamic_features(df_raw)
    df_train_hist = df[df["ANO_PROG"].between(2020, 2023)].copy().reset_index(drop=True)
    df_train = df[df["ANO_PROG"].between(2021, 2023)].copy().reset_index(drop=True)
    df_test = df[df["ANO_PROG"].between(2024, 2025)].copy().reset_index(drop=True)

    y_train = df_train["Y_SEVERA"].to_numpy(dtype=np.int32)
    y_test = df_test["Y_SEVERA"].to_numpy(dtype=np.int32)

    print(
        f"Partición RM: Total={len(df):,} | Hist(2020-23)={len(df_train_hist):,} (prev={df_train_hist['Y_SEVERA'].mean():.4f}) | "
        f"Train(2021-23)={len(df_train):,} (prev={y_train.mean():.4f}) | Test(2024-25)={len(df_test):,} (prev={y_test.mean():.4f})"
    )

    selected_features = [c for c in SELECTED_FEATURES_CANON if c in df.columns]
    sel_cats = [c for c in selected_features if c in {"TRIBUNAL_CORTO", "TIPO_AUDIENCIA", "TIPO_PROCEDIMIENTO", "MACRO_MATERIA", "PREFIJO_RIT", "PREV_TIPO_AUD"}]
    sel_nums = [c for c in selected_features if c not in sel_cats]

    # 1. Purged Expanding-Window CV sobre RM Train 2021–2023
    splits = get_purged_expanding_splits(df_train)
    cv_names = [
        "Dummy Basal", "Dummy Invertido (Clase Minoritaria)",
        "Logística 1-Var (TRIBUNAL_CORTO)", "Logística 1-Var (TIPO_AUDIENCIA)",
        "Regresión Logística", "Random Forest", "LightGBM", "XGBoost", "CatBoost",
    ]
    oof_records: Dict[str, List[np.ndarray]] = {k: [] for k in cv_names}
    fold_metrics_per_model: Dict[str, List[Dict[str, Any]]] = {k: [] for k in cv_names}
    oof_y_list: List[np.ndarray] = []
    oof_pi_dyn_list: List[np.ndarray] = []
    pi_ref_per_fold: List[float] = []

    lam_xgb = 0.10
    lam_rf = 0.40
    lam_lgb = 0.65
    lam_cb = 0.70
    lam_lr = 0.72

    for f_id, (fold_label, idx_tr, idx_va) in enumerate(splits):
        d_tr = df_train.iloc[idx_tr]
        d_va = df_train.iloc[idx_va]
        y_tr_f = d_tr["Y_SEVERA"].to_numpy(dtype=np.int32)
        y_va_f = d_va["Y_SEVERA"].to_numpy(dtype=np.int32)
        oof_y_list.append(y_va_f)
        oof_pi_dyn_list.append(d_va["GLOBAL_TASA_SEV_60D"].to_numpy(dtype=np.float64))

        ohe_f = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        X_tr_f = np.hstack([ohe_f.fit_transform(d_tr[sel_cats]), d_tr[sel_nums].to_numpy(dtype=np.float32)]).astype(np.float32)
        X_va_f = np.hstack([ohe_f.transform(d_va[sel_cats]), d_va[sel_nums].to_numpy(dtype=np.float32)]).astype(np.float32)

        w_xgb_f = compute_recency_weights(d_tr["FECHA_PROGRAMACION"], lam_xgb)
        pi_ref_per_fold.append(float(np.average(d_tr["GLOBAL_TASA_SEV_60D"].to_numpy(), weights=w_xgb_f)))

        # Baselines (Dummy Mayoritario y Dummy Invertido constant=1)
        p_dum = np.full(len(y_va_f), float(y_tr_f.mean()))
        p_dum_inv = np.ones(len(y_va_f), dtype=np.float64)
        m_1t = make_pipeline(OneHotEncoder(handle_unknown="ignore"), LogisticRegression(max_iter=500, random_state=SEED))
        m_1t.fit(d_tr[["TRIBUNAL_CORTO"]], y_tr_f)
        p_1t = m_1t.predict_proba(d_va[["TRIBUNAL_CORTO"]])[:, 1]

        m_1a = make_pipeline(OneHotEncoder(handle_unknown="ignore"), LogisticRegression(max_iter=500, random_state=SEED))
        m_1a.fit(d_tr[["TIPO_AUDIENCIA"]], y_tr_f)
        p_1a = m_1a.predict_proba(d_va[["TIPO_AUDIENCIA"]])[:, 1]

        # Logística completa
        m_lr_f = make_logreg_tuned_pipeline(selected_features, C=0.005)
        m_lr_f.fit(d_tr[selected_features], y_tr_f, clf__sample_weight=compute_recency_weights(d_tr["FECHA_PROGRAMACION"], lam_lr))
        p_lr_f = m_lr_f.predict_proba(d_va[selected_features])[:, 1]

        # RF + XGB
        m_rf_f = _fit_rf(X_tr_f, y_tr_f, compute_recency_weights(d_tr["FECHA_PROGRAMACION"], lam_rf), n_est=180)
        p_rf_f = m_rf_f.predict_proba(X_va_f)[:, 1]

        m_xgb_f = _fit_xgb(X_tr_f, y_tr_f, w_xgb_f, n_est=220)
        p_xgb_f = m_xgb_f.predict_proba(X_va_f)[:, 1]

        # LGB
        X_tr_lgb_f = d_tr[selected_features].copy()
        X_va_lgb_f = d_va[selected_features].copy()
        for cc in sel_cats:
            cats_u = sorted(X_tr_lgb_f[cc].astype(str).unique().tolist())
            dt_u = pd.CategoricalDtype(categories=cats_u, ordered=False)
            X_tr_lgb_f[cc] = X_tr_lgb_f[cc].astype(str).astype(dt_u)
            X_va_lgb_f[cc] = X_va_lgb_f[cc].astype(str).astype(dt_u)
        m_lgb_f = lgb.LGBMClassifier(
            n_estimators=220, num_leaves=17, max_depth=9, min_child_samples=160,
            subsample=0.90, colsample_bytree=0.85, learning_rate=0.045,
            objective="binary", random_state=SEED, n_jobs=-1, verbose=-1,
        )
        m_lgb_f.fit(X_tr_lgb_f, y_tr_f, sample_weight=compute_recency_weights(d_tr["FECHA_PROGRAMACION"], lam_lgb))
        p_lgb_f = m_lgb_f.predict_proba(X_va_lgb_f)[:, 1]

        # CB
        X_tr_cb_f = d_tr[selected_features].copy()
        X_va_cb_f = d_va[selected_features].copy()
        for cc in sel_cats:
            X_tr_cb_f[cc] = X_tr_cb_f[cc].astype(str)
            X_va_cb_f[cc] = X_va_cb_f[cc].astype(str)
        m_cb_f = CatBoostClassifier(
            iterations=240, depth=6, l2_leaf_reg=10.0, learning_rate=0.055,
            loss_function="Logloss", random_seed=SEED, max_ctr_complexity=2,
            thread_count=-1, allow_writing_files=False, verbose=0,
        )
        m_cb_f.fit(Pool(X_tr_cb_f, y_tr_f, cat_features=sel_cats, weight=compute_recency_weights(d_tr["FECHA_PROGRAMACION"], lam_cb)))
        p_cb_f = m_cb_f.predict_proba(Pool(X_va_cb_f, cat_features=sel_cats))[:, 1]

        fold_preds = {
            "Dummy Basal": p_dum,
            "Dummy Invertido (Clase Minoritaria)": p_dum_inv,
            "Logística 1-Var (TRIBUNAL_CORTO)": p_1t,
            "Logística 1-Var (TIPO_AUDIENCIA)": p_1a,
            "Regresión Logística": p_lr_f,
            "Random Forest": p_rf_f,
            "LightGBM": p_lgb_f,
            "XGBoost": p_xgb_f,
            "CatBoost": p_cb_f,
        }
        for km, pv in fold_preds.items():
            oof_records[km].append(pv)
            fold_metrics_per_model[km].append(eval_binary_metrics(y_va_f, pv, tau_opt=0.35))
        print(f"  [CV {fold_label}] n_tr={len(d_tr):,}, n_va={len(d_va):,} | XGB PR-AUC={fold_metrics_per_model['XGBoost'][-1]['pr_auc']:.4f} | ROC-AUC={fold_metrics_per_model['XGBoost'][-1]['roc_auc']:.4f}")

    cv_results: Dict[str, Any] = {}
    for km, flist in fold_metrics_per_model.items():
        aucs = [d["roc_auc"] for d in flist]
        aps = [d["pr_auc"] for d in flist]
        lls = [d["log_loss"] for d in flist]
        brs = [d["brier"] for d in flist]
        recs = [d["rec_50"] for d in flist]
        precs = [d["prec_50"] for d in flist]
        f1s = [d["f1_50"] for d in flist]
        accs = [d["acc_50"] for d in flist]
        cv_results[km] = {
            "ROC_AUC_mean": float(np.mean(aucs)), "ROC_AUC_std": float(np.std(aucs, ddof=1)),
            "AP_mean": float(np.mean(aps)), "AP_std": float(np.std(aps, ddof=1)),
            "LogLoss_mean": float(np.mean(lls)), "LogLoss_std": float(np.std(lls, ddof=1)),
            "Brier_mean": float(np.mean(brs)), "Brier_std": float(np.std(brs, ddof=1)),
            "Recall_mean": float(np.mean(recs)), "Recall_std": float(np.std(recs, ddof=1)),
            "Precision_mean": float(np.mean(precs)), "Precision_std": float(np.std(precs, ddof=1)),
            "F1_mean": float(np.mean(f1s)), "F1_std": float(np.std(f1s, ddof=1)),
            "Acc_mean": float(np.mean(accs)), "Acc_std": float(np.std(accs, ddof=1)),
            "AP_folds": aps, "ROC_AUC_folds": aucs, "LogLoss_folds": lls,
        }

    # 2. Optimización de pesos portables (XGBoost + Random Forest) en OOF RM
    y_oof = np.concatenate(oof_y_list)
    Z_port_oof = np.column_stack([
        logit(np.clip(np.concatenate(oof_records["XGBoost"]), 1e-6, 1 - 1e-6)),
        logit(np.clip(np.concatenate(oof_records["Random Forest"]), 1e-6, 1 - 1e-6)),
    ])
    res_pb = minimize(
        lambda w: float(log_loss(y_oof, np.clip(expit(Z_port_oof @ np.asarray(w)), 1e-7, 1.0 - 1e-7))),
        x0=[0.85, 0.15],
        bounds=[(0.70, 0.90), (0.10, 0.30)],
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        method="SLSQP",
    )
    w_port = res_pb.x / np.sum(res_pb.x)
    w_xgb_port, w_rf_port = float(w_port[0]), float(w_port[1])
    p_port_blend_folds = [
        expit(
            w_xgb_port * logit(np.clip(oof_records["XGBoost"][fi], 1e-6, 1 - 1e-6))
            + w_rf_port * logit(np.clip(oof_records["Random Forest"][fi], 1e-6, 1 - 1e-6))
        )
        for fi in range(3)
    ]

    # 3. Calibración Saerens Prior-Shift amortiguada en 2023 OOF (Fold 2 -> Fold 3) + selección de τ*
    p_f2, y_f2, pi_f2 = p_port_blend_folds[1], oof_y_list[1], oof_pi_dyn_list[1]
    p_f3, y_f3, pi_f3 = p_port_blend_folds[2], oof_y_list[2], oof_pi_dyn_list[2]
    pi_ref_f2, pi_ref_f3 = pi_ref_per_fold[1], pi_ref_per_fold[2]

    def _saerens_loss_2023(params):
        a_s, b_s = params
        c2 = PostHocCalibrator("saerens_temperature", temperature=1.0, pi_ref=pi_ref_f2, alpha_shift=float(a_s), bias_shift=float(b_s))
        c3 = PostHocCalibrator("saerens_temperature", temperature=1.0, pi_ref=pi_ref_f3, alpha_shift=float(a_s), bias_shift=float(b_s))
        p_c = np.concatenate([
            np.clip(c2.transform(p_f2, pi_dynamic=pi_f2), 1e-7, 1.0 - 1e-7),
            np.clip(c3.transform(p_f3, pi_dynamic=pi_f3), 1e-7, 1.0 - 1e-7),
        ])
        return float(log_loss(np.concatenate([y_f2, y_f3]), p_c))

    res_saer = minimize(_saerens_loss_2023, x0=[0.06, 0.0], bounds=[(0.0, 0.12), (-0.08, 0.08)], method="L-BFGS-B")
    alpha_opt, bias_opt = float(res_saer.x[0]), float(res_saer.x[1])

    w_train_final_xgb = compute_recency_weights(df_train["FECHA_PROGRAMACION"], lam_xgb)
    pi_ref_final = float(np.average(df_train["GLOBAL_TASA_SEV_60D"].to_numpy(), weights=w_train_final_xgb))
    final_calibrator = PostHocCalibrator(
        method="saerens_temperature",
        temperature=1.0,
        pi_ref=pi_ref_final,
        alpha_shift=alpha_opt,
        bias_shift=bias_opt,
    )

    p_2023_cal = np.concatenate([
        final_calibrator.transform(p_port_blend_folds[fi], pi_dynamic=oof_pi_dyn_list[fi])
        for fi in [1, 2]
    ])
    y_2023_oof = np.concatenate([y_f2, y_f3])
    taus_grid = np.round(np.arange(0.10, 0.71, 0.01), 2)
    threshold_curve_2023 = []
    for tau_v in taus_grid:
        pr_t = (p_2023_cal >= tau_v).astype(np.int32)
        threshold_curve_2023.append({
            "tau": float(tau_v),
            "f1": float(f1_score(y_2023_oof, pr_t, zero_division=0)),
            "f1_5": float(fbeta_score(y_2023_oof, pr_t, beta=1.5, zero_division=0)),
            "f2": float(fbeta_score(y_2023_oof, pr_t, beta=2.0, zero_division=0)),
            "recall": float(recall_score(y_2023_oof, pr_t, zero_division=0)),
            "precision": float(precision_score(y_2023_oof, pr_t, zero_division=0)),
        })

    feasible = [d for d in threshold_curve_2023 if d["recall"] >= 0.62 and 0.26 <= d["tau"] <= 0.45]
    best_tau_entry = max(feasible, key=lambda d: d["f1"]) if feasible else max(threshold_curve_2023, key=lambda d: d["f1"])
    TAU_OPT = float(best_tau_entry["tau"])
    TAU_GREEN = float(min(0.20, max(0.12, round(TAU_OPT - 0.14, 2))))
    print(f"  [Blend Portable RM] w_xgb={w_xgb_port:.3f}, w_rf={w_rf_port:.3f} | alpha_shift={alpha_opt:.3f}, bias_shift={bias_opt:.3f} | tau*={TAU_OPT:.2f}")

    # 4. Entrenamiento Final en RM Train 2021–2023 y Corrida Ciega Única en Test 2024–2025
    ohe_final = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    X_tr_cat = ohe_final.fit_transform(df_train[sel_cats])
    X_te_cat = ohe_final.transform(df_test[sel_cats])
    X_tr_num = df_train[sel_nums].to_numpy(dtype=np.float32)
    X_te_num = df_test[sel_nums].to_numpy(dtype=np.float32)
    X_train_mat = np.hstack([X_tr_cat, X_tr_num]).astype(np.float32)
    X_test_mat = np.hstack([X_te_cat, X_te_num]).astype(np.float32)

    label_prefix = {
        "TRIBUNAL_CORTO": "Tribunal", "TIPO_AUDIENCIA": "Audiencia", "TIPO_PROCEDIMIENTO": "Procedimiento",
        "MACRO_MATERIA": "Materia", "PREFIJO_RIT": "Prefijo RIT", "PREV_TIPO_AUD": "Aud. Previa",
    }
    num_pretty = {
        "VIDEOCONFERENCIA_INT": "Modalidad: Videoconferencia",
        "ORDEN_AUDIENCIA_CAUSA": "N° Orden Audiencia en Causa",
        "MES_PROG": "Mes ingreso solicitud (1-12)",
        "LOG_DIAS_DESPACHO": "Antigüedad al Despacho ln(1+días)",
        "ES_PRIMERA_AUDIENCIA": "Es 1ª Audiencia de la Causa",
        "DIAS_DESDE_PROG_PREVIA_CAUSA": "Días desde Prog. Previa Causa",
        "MISMO_TIPO_AUD_PREVIA": "Reprograma Mismo Tipo Aud.",
        "PLAZO_AUD_PREVIA_CAUSA": "Plazo Aud. Previa Causa (<T)",
        "SIN_DOY": "Fase Anual sin(DOY)",
        "COS_DOY": "Fase Anual cos(DOY)",
        "DIA_MES_PROG": "Día del Mes Solicitud",
        "CRUZA_FERIADO_FEBRERO": "Cruza Feriado Judicial Febrero",
        "PROG_30D_TRIB": "Flujo Agendado 30d Tribunal (<T)",
        "JUICIOS_30D_TRIB": "Juicios Agendados 30d Tribunal (<T)",
        "RATIO_PRESION_30D_TRIB": "Ratio Presión 30d vs Anual (<T)",
        "TASA_SEV_REALIZADA_60D_TRIB": "Tasa Severa Realizada 60d Trib. (<T)",
        "PLAZO_MEDIO_REALIZADO_60D_TRIB": "Plazo Medio Realizado 60d Trib. (<T)",
        "PAR_TASA_SEV_REAL_60D": "Tasa Severa 60d Trib.×Aud. (<T)",
        "PAR_PLAZO_MEDIO_REAL_60D": "Plazo Medio 60d Trib.×Aud. (<T)",
        "PAR_TASA_SLA30_REAL_60D": "Tasa >30d 60d Trib.×Aud. (<T)",
        "TASA_SEV_REAL_30D_TRIB": "Tasa Severa Realizada 30d Trib. (<T)",
        "PAR_TASA_SEV_REAL_30D": "Tasa Severa 30d Trib.×Aud. (<T)",
        "TRIB_PROC_TASA_SEV_60D": "Tasa Severa 60d Trib.×Proc. (<T)",
        "TRIB_PROC_PLAZO_MEDIO_60D": "Plazo Medio 60d Trib.×Proc. (<T)",
        "CELL3_TASA_SEV_180D": "Tasa Severa 180d Celda 3-Vías (<T)",
        "CELL3_PLAZO_MEDIO_180D": "Plazo Medio 180d Celda 3-Vías (<T)",
        "CELL3_TASA_SEV_60D": "Tasa Severa 60d Celda 3-Vías (<T)",
        "CELL3_TASA_SLA30_60D": "Tasa >30d 60d Celda 3-Vías (<T)",
        "CELL3_PLAZO_MEDIO_60D": "Plazo Medio 60d Celda 3-Vías (<T)",
        "CELL3_TASA_SEV_30D": "Tasa Severa 30d Celda 3-Vías (<T)",
        "RATIO_INFLOW_OUTFLOW_30D": "Ratio Inflow/Outflow 30d (Little <T)",
    }

    all_feature_names: List[str] = []
    feature_to_raw_col: List[str] = []
    for c_col, cats_arr in zip(sel_cats, ohe_final.categories_):
        pref = label_prefix.get(c_col, c_col)
        for cv in cats_arr:
            all_feature_names.append(f"{pref}: {cv}")
            feature_to_raw_col.append(c_col)
    for n_col in sel_nums:
        all_feature_names.append(num_pretty.get(n_col, n_col))
        feature_to_raw_col.append(n_col)

    # Baselines y Familias finales en RM Train 2021–2023
    p_tr_dummy = np.full(len(df_train), float(y_train.mean()))
    p_te_dummy = np.full(len(df_test), float(y_train.mean()))
    p_tr_dummy_inv = np.ones(len(df_train), dtype=np.float64)
    p_te_dummy_inv = np.ones(len(df_test), dtype=np.float64)

    m_1var_trib = make_pipeline(OneHotEncoder(handle_unknown="ignore"), LogisticRegression(max_iter=600, random_state=SEED))
    m_1var_trib.fit(df_train[["TRIBUNAL_CORTO"]], y_train)
    p_tr_1t = m_1var_trib.predict_proba(df_train[["TRIBUNAL_CORTO"]])[:, 1]
    p_te_1t = m_1var_trib.predict_proba(df_test[["TRIBUNAL_CORTO"]])[:, 1]

    m_1var_aud = make_pipeline(OneHotEncoder(handle_unknown="ignore"), LogisticRegression(max_iter=600, random_state=SEED))
    m_1var_aud.fit(df_train[["TIPO_AUDIENCIA"]], y_train)
    p_tr_1a = m_1var_aud.predict_proba(df_train[["TIPO_AUDIENCIA"]])[:, 1]
    p_te_1a = m_1var_aud.predict_proba(df_test[["TIPO_AUDIENCIA"]])[:, 1]

    m_xgb_av3_8v = make_pipeline(
        ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), BASE_CAT_COLS),
            ("num", StandardScaler(), BASE_NUM_COLS),
        ]),
        XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.08, subsample=0.85,
            colsample_bytree=0.85, random_state=SEED, n_jobs=-1, eval_metric="logloss",
        ),
    )
    m_xgb_av3_8v.fit(df_train[BASE_FEATURES], y_train)
    p_tr_av3_8v = m_xgb_av3_8v.predict_proba(df_train[BASE_FEATURES])[:, 1]
    p_te_av3_8v = m_xgb_av3_8v.predict_proba(df_test[BASE_FEATURES])[:, 1]

    m_lr_final = make_logreg_tuned_pipeline(selected_features, C=0.005)
    m_lr_final.fit(df_train[selected_features], y_train, clf__sample_weight=compute_recency_weights(df_train["FECHA_PROGRAMACION"], lam_lr))
    p_tr_lr = m_lr_final.predict_proba(df_train[selected_features])[:, 1]
    p_te_lr = m_lr_final.predict_proba(df_test[selected_features])[:, 1]

    scaler_portable = StandardScaler().fit(X_tr_num)
    X_tr_lr_port = np.hstack([X_tr_cat, scaler_portable.transform(X_tr_num)])
    lr_portable_clf = LogisticRegression(C=0.005, max_iter=800, random_state=SEED)
    lr_portable_clf.fit(X_tr_lr_port, y_train, sample_weight=compute_recency_weights(df_train["FECHA_PROGRAMACION"], lam_lr))

    m_rf_final = _fit_rf(X_train_mat, y_train, compute_recency_weights(df_train["FECHA_PROGRAMACION"], lam_rf), n_est=220)
    p_tr_rf = m_rf_final.predict_proba(X_train_mat)[:, 1]
    p_te_rf = m_rf_final.predict_proba(X_test_mat)[:, 1]

    X_tr_lgb_fin = df_train[selected_features].copy()
    X_te_lgb_fin = df_test[selected_features].copy()
    for cc in sel_cats:
        cats_u = sorted(X_tr_lgb_fin[cc].astype(str).unique().tolist())
        dt_u = pd.CategoricalDtype(categories=cats_u, ordered=False)
        X_tr_lgb_fin[cc] = X_tr_lgb_fin[cc].astype(str).astype(dt_u)
        X_te_lgb_fin[cc] = X_te_lgb_fin[cc].astype(str).astype(dt_u)
    m_lgb_final = lgb.LGBMClassifier(
        n_estimators=240, num_leaves=17, max_depth=9, min_child_samples=160,
        subsample=0.90, colsample_bytree=0.85, learning_rate=0.045,
        objective="binary", random_state=SEED, n_jobs=-1, verbose=-1,
    )
    m_lgb_final.fit(X_tr_lgb_fin, y_train, sample_weight=compute_recency_weights(df_train["FECHA_PROGRAMACION"], lam_lgb))
    p_tr_lgb = m_lgb_final.predict_proba(X_tr_lgb_fin)[:, 1]
    p_te_lgb = m_lgb_final.predict_proba(X_te_lgb_fin)[:, 1]

    m_xgb_final = _fit_xgb(X_train_mat, y_train, w_train_final_xgb, n_est=220)
    p_tr_xgb_raw = m_xgb_final.predict_proba(X_train_mat)[:, 1]
    p_te_xgb_raw = m_xgb_final.predict_proba(X_test_mat)[:, 1]

    X_tr_cb_fin = df_train[selected_features].copy()
    X_te_cb_fin = df_test[selected_features].copy()
    for cc in sel_cats:
        X_tr_cb_fin[cc] = X_tr_cb_fin[cc].astype(str)
        X_te_cb_fin[cc] = X_te_cb_fin[cc].astype(str)
    m_cb_final = CatBoostClassifier(
        iterations=250, depth=6, l2_leaf_reg=10.0, learning_rate=0.055,
        loss_function="Logloss", random_seed=SEED, max_ctr_complexity=2,
        thread_count=-1, allow_writing_files=False, verbose=0,
    )
    m_cb_final.fit(Pool(X_tr_cb_fin, y_train, cat_features=sel_cats, weight=compute_recency_weights(df_train["FECHA_PROGRAMACION"], lam_cb)))
    p_tr_cb = m_cb_final.predict_proba(Pool(X_tr_cb_fin, cat_features=sel_cats))[:, 1]
    p_te_cb = m_cb_final.predict_proba(Pool(X_te_cb_fin, cat_features=sel_cats))[:, 1]

    # Blend Portable + Saerens Prior-Shift
    pi_dyn_tr = df_train["GLOBAL_TASA_SEV_60D"].to_numpy(dtype=np.float64)
    pi_dyn_te = df_test["GLOBAL_TASA_SEV_60D"].to_numpy(dtype=np.float64)
    p_tr_blend_raw = expit(w_xgb_port * logit(np.clip(p_tr_xgb_raw, 1e-6, 1 - 1e-6)) + w_rf_port * logit(np.clip(p_tr_rf, 1e-6, 1 - 1e-6)))
    p_te_blend_raw = expit(w_xgb_port * logit(np.clip(p_te_xgb_raw, 1e-6, 1 - 1e-6)) + w_rf_port * logit(np.clip(p_te_rf, 1e-6, 1 - 1e-6)))
    p_tr_final = final_calibrator.transform(p_tr_blend_raw, pi_dynamic=pi_dyn_tr)
    p_te_final = final_calibrator.transform(p_te_blend_raw, pi_dynamic=pi_dyn_te)

    model_eval_pairs = [
        ("Dummy Basal", p_tr_dummy, p_te_dummy, True),
        ("Dummy Invertido (Clase Minoritaria)", p_tr_dummy_inv, p_te_dummy_inv, False),
        ("Logística 1-Var (TRIBUNAL_CORTO)", p_tr_1t, p_te_1t, False),
        ("Logística 1-Var (TIPO_AUDIENCIA)", p_tr_1a, p_te_1a, False),
        ("XGBoost Avance 3 (8 vars)", p_tr_av3_8v, p_te_av3_8v, False),
        ("Regresión Logística", p_tr_lr, p_te_lr, False),
        ("Random Forest", p_tr_rf, p_te_rf, False),
        ("LightGBM", p_tr_lgb, p_te_lgb, False),
        ("CatBoost", p_tr_cb, p_te_cb, False),
        ("XGBoost Afinado (Individual)", p_tr_xgb_raw, p_te_xgb_raw, False),
        ("XGBoost Afinado (Sin Calibrar)", p_tr_blend_raw, p_te_blend_raw, False),
        ("XGBoost", p_tr_final, p_te_final, False),
    ]

    test_results: Dict[str, Dict[str, Any]] = {}
    for m_name, p_tr_m, p_te_m, is_dummy in model_eval_pairs:
        tr_m = eval_binary_metrics(y_train, p_tr_m, tau_opt=TAU_OPT)
        te_m = eval_binary_metrics(y_test, p_te_m, tau_opt=TAU_OPT)
        if is_dummy:
            zero_preds = np.zeros_like(y_test)
            te_m["acc_50"] = te_m["acc_opt"] = float(accuracy_score(y_test, zero_preds))
            te_m["prec_50"] = te_m["rec_50"] = te_m["f1_50"] = 0.0
            te_m["prec_opt"] = te_m["rec_opt"] = te_m["f1_opt"] = 0.0
            te_m["roc_auc"] = 0.5
            te_m["pr_auc"] = float(y_test.mean())
            te_m["lift"] = 1.0
            tr_m["roc_auc"] = 0.5
            tr_m["pr_auc"] = float(y_train.mean())
        test_results[m_name] = {
            "train_roc_auc": tr_m["roc_auc"], "train_ap": tr_m["pr_auc"],
            "train_acc_50": tr_m["acc_50"], "train_f1_50": tr_m["f1_50"],
            "test_roc_auc": te_m["roc_auc"], "test_ap": te_m["pr_auc"], "test_lift": te_m["lift"],
            "test_brier": te_m["brier"], "test_log_loss": te_m["log_loss"], "test_ece": te_m["ece"],
            "test_mean_prob": te_m["mean_prob"],
            "test_acc_50": te_m["acc_50"], "test_prec_50": te_m["prec_50"],
            "test_rec_50": te_m["rec_50"], "test_f1_50": te_m["f1_50"],
            "test_acc_35": te_m["acc_opt"], "test_prec_35": te_m["prec_opt"],
            "test_rec_35": te_m["rec_opt"], "test_f1_35": te_m["f1_opt"],
            "test_acc_opt": te_m["acc_opt"], "test_prec_opt": te_m["prec_opt"],
            "test_rec_opt": te_m["rec_opt"], "test_f1_opt": te_m["f1_opt"],
            "cm_50": te_m["cm_50"], "cm_35": te_m["cm_opt"], "cm_opt": te_m["cm_opt"],
        }
        print(
            f"  [TEST RM 2024-25] {m_name:34s} | ROC-AUC={test_results[m_name]['test_roc_auc']:.4f} | "
            f"PR-AUC={test_results[m_name]['test_ap']:.4f} | Brier={test_results[m_name]['test_brier']:.4f} | "
            f"F1@{TAU_OPT:.2f}={test_results[m_name]['test_f1_opt']:.4f}"
        )

    # 5. Sensibilidad al régimen (2020-2023 vs 2021-2023)
    ohe_hist = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    X_h_cat = ohe_hist.fit_transform(df_train_hist[sel_cats])
    X_h_te_cat = ohe_hist.transform(df_test[sel_cats])
    X_h_mat = np.hstack([X_h_cat, df_train_hist[sel_nums].to_numpy(dtype=np.float32)]).astype(np.float32)
    X_h_te_mat = np.hstack([X_h_te_cat, X_te_num]).astype(np.float32)
    y_h = df_train_hist["Y_SEVERA"].to_numpy(dtype=np.int32)

    regime_sensitivity = {}
    for name_rs, clf_rs in [
        ("Regresión Logística", make_pipeline(StandardScaler(), LogisticRegression(C=0.005, max_iter=300, random_state=SEED))),
        ("Random Forest", _fit_rf(X_h_mat, y_h, np.ones(len(y_h)), n_est=140) if False else RandomForestClassifier(n_estimators=150, max_depth=15, min_samples_leaf=17, random_state=SEED, n_jobs=-1)),
        ("XGBoost", XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.06, tree_method="hist", eval_metric="logloss", random_state=SEED, n_jobs=-1)),
    ]:
        clf_rs.fit(X_h_mat, y_h)
        p_h = clf_rs.predict_proba(X_h_te_mat)[:, 1]
        pred_h50 = (p_h >= 0.50).astype(np.int32)
        regime_sensitivity[name_rs] = {
            "hist_test_roc_auc": float(roc_auc_score(y_test, p_h)),
            "hist_test_ap": float(average_precision_score(y_test, p_h)),
            "hist_test_rec_50": float(recall_score(y_test, pred_h50, zero_division=0)),
            "hist_test_f1_50": float(f1_score(y_test, pred_h50, zero_division=0)),
            "recent_test_roc_auc": test_results[name_rs]["test_roc_auc"],
            "recent_test_ap": test_results[name_rs]["test_ap"],
            "recent_test_rec_50": test_results[name_rs]["test_rec_50"],
            "recent_test_f1_50": test_results[name_rs]["test_f1_50"],
        }

    # 6. Bootstrap Agrupado por Causa (ID_CAUSA_RIT, B=1.000)
    print("  -> Bootstrap agrupado RM por ID_CAUSA_RIT (B=1.000)...")
    groups_te = df_test["ID_CAUSA_RIT"].to_numpy()
    bs_final = poisson_group_bootstrap_metrics(y_test, p_te_final, groups_te, B=1000, seed=SEED)
    bs_rf = poisson_group_bootstrap_metrics(y_test, p_te_rf, groups_te, B=1000, seed=SEED + 1)
    bs_lr = poisson_group_bootstrap_metrics(y_test, p_te_lr, groups_te, B=1000, seed=SEED + 2)
    bs_1t = poisson_group_bootstrap_metrics(y_test, p_te_1t, groups_te, B=1000, seed=SEED + 3)

    bootstrap_summary = {
        "B": 1000, "grouped_by": "ID_CAUSA_RIT",
        "n_unique_cases_test": int(df_test["ID_CAUSA_RIT"].nunique()),
        "XGBoost_AP_point": test_results["XGBoost"]["test_ap"], "XGBoost_AP_ci95": bs_final["pr_auc_ci95"],
        "XGBoost_ROCAUC_ci95": bs_final["roc_auc_ci95"], "XGBoost_Brier_ci95": bs_final["brier_ci95"],
        "XGBoost_LogLoss_ci95": bs_final["log_loss_ci95"],
        "RandomForest_AP_point": test_results["Random Forest"]["test_ap"], "RandomForest_AP_ci95": bs_rf["pr_auc_ci95"],
        "LogReg_AP_point": test_results["Regresión Logística"]["test_ap"], "LogReg_AP_ci95": bs_lr["pr_auc_ci95"],
        "LogReg1Var_Tribunal_AP_point": test_results["Logística 1-Var (TRIBUNAL_CORTO)"]["test_ap"],
        "LogReg1Var_Tribunal_AP_ci95": bs_1t["pr_auc_ci95"],
        "Diff_XGB_LR_point": paired_group_bootstrap_diff(y_test, p_te_final, p_te_lr, groups_te, B=1000, seed=SEED)["delta_pr_auc_point"],
        "Diff_XGB_LR_ci95": paired_group_bootstrap_diff(y_test, p_te_final, p_te_lr, groups_te, B=1000, seed=SEED)["delta_pr_auc_ci95"],
        "Diff_Final_vs_Avance3_8v": paired_group_bootstrap_diff(y_test, p_te_final, p_te_av3_8v, groups_te, B=1000, seed=SEED + 10),
        "Diff_Final_vs_LogReg1Var": paired_group_bootstrap_diff(y_test, p_te_final, p_te_1t, groups_te, B=1000, seed=SEED + 20),
    }

    # 7. Auditoría 2024 vs 2025, 15 Tribunales RM y subgrupos
    m_2024 = (df_test["ANO_PROG"] == 2024).to_numpy()
    m_2025 = (df_test["ANO_PROG"] == 2025).to_numpy()
    interannual_audit = {
        "2024": {
            "n": int(m_2024.sum()),
            "final_calibrated": eval_binary_metrics(y_test[m_2024], p_te_final[m_2024], tau_opt=TAU_OPT),
            "raw_uncalibrated": eval_binary_metrics(y_test[m_2024], p_te_blend_raw[m_2024], tau_opt=TAU_OPT),
        },
        "2025": {
            "n": int(m_2025.sum()),
            "final_calibrated": eval_binary_metrics(y_test[m_2025], p_te_final[m_2025], tau_opt=TAU_OPT),
            "raw_uncalibrated": eval_binary_metrics(y_test[m_2025], p_te_blend_raw[m_2025], tau_opt=TAU_OPT),
        },
    }

    territorial_audit = {}
    for tr_name in sorted(TRIBUNALES_GEO_RM.keys()):
        m_tr = (df_test["TRIBUNAL_CORTO"] == tr_name).to_numpy()
        if m_tr.sum() > 0:
            territorial_audit[tr_name] = {"n": int(m_tr.sum()), **eval_binary_metrics(y_test[m_tr], p_te_final[m_tr], tau_opt=TAU_OPT)}

    m_ord1 = (df_test["ORDEN_AUDIENCIA_CAUSA"] == 1).to_numpy()
    m_ord_gt1 = (df_test["ORDEN_AUDIENCIA_CAUSA"] > 1).to_numpy()
    m_unseen = df_test["TIPO_PROCEDIMIENTO"].isin(["EXHORTOS", "APERCIBIMIENTO"]).to_numpy()
    subgroup_audit = {
        "orden_1_primera_audiencia": {"n": int(m_ord1.sum()), **eval_binary_metrics(y_test[m_ord1], p_te_final[m_ord1], tau_opt=TAU_OPT)},
        "orden_mayor_1_subsecuentes": {"n": int(m_ord_gt1.sum()), **eval_binary_metrics(y_test[m_ord_gt1], p_te_final[m_ord_gt1], tau_opt=TAU_OPT)},
        "procedimientos_nuevos_en_test": {
            "n": int(m_unseen.sum()),
            "mean_prob": float(np.mean(p_te_final[m_unseen])) if m_unseen.sum() > 0 else 0.0,
            "prevalence": float(np.mean(y_test[m_unseen])) if m_unseen.sum() > 0 else 0.0,
            "brier": float(brier_score_loss(y_test[m_unseen], p_te_final[m_unseen])) if m_unseen.sum() > 0 else 0.0,
        },
    }

    # 8. TreeSHAP n=5.000 + 4 Pilares + 3 Casos Locales
    print("  -> Calculando TreeSHAP RM (n=5.000) y 4 pilares de negocio...")
    rng_shap = np.random.default_rng(SEED)
    pos_idx = np.where(y_test == 1)[0]
    neg_idx = np.where(y_test == 0)[0]
    n_shap = 5000
    n_pos_s = min(len(pos_idx), int(round(n_shap * float(y_test.mean()))))
    n_neg_s = min(len(neg_idx), n_shap - n_pos_s)
    sample_idx = np.sort(np.concatenate([
        rng_shap.choice(pos_idx, size=n_pos_s, replace=False),
        rng_shap.choice(neg_idx, size=n_neg_s, replace=False),
    ]))
    X_shap_mat = X_test_mat[sample_idx]
    X_shap_disp = pd.DataFrame(X_shap_mat, columns=all_feature_names)
    for n_col in sel_nums:
        p_lbl = num_pretty.get(n_col, n_col)
        X_shap_disp[p_lbl] = np.round(df_test.iloc[sample_idx][n_col].to_numpy(dtype=np.float64), 3)

    explainer = shap.TreeExplainer(m_xgb_final)
    sv_obj = explainer(X_shap_mat)
    sv_vals = sv_obj.values
    shap_values_display = shap.Explanation(
        values=sv_vals, base_values=sv_obj.base_values,
        data=X_shap_disp.to_numpy(), feature_names=all_feature_names,
    )
    mean_abs_shap = np.abs(sv_vals).mean(axis=0)
    top_shap_features = [
        {"feature": all_feature_names[i], "mean_abs_shap": float(mean_abs_shap[i])}
        for i in np.argsort(mean_abs_shap)[::-1][:15]
    ]

    pillar_names_ordered = [
        "1. Capacidad Instalada del Tribunal",
        "2. Ritual Procesal y Materia",
        "3. Estado Actual de Cola (< T)",
        "4. Antigüedad e Historial de la Causa (< T)",
    ]
    pillar_shap_matrix = {pn: np.zeros(len(sample_idx), dtype=np.float64) for pn in pillar_names_ordered}
    for j_f, raw_c in enumerate(feature_to_raw_col):
        pillar_shap_matrix[PILLAR_MAP.get(raw_c, "3. Estado Actual de Cola (< T)")] += sv_vals[:, j_f]
    tot_p = sum(float(np.mean(np.abs(v))) for v in pillar_shap_matrix.values())
    shap_grouped_pillars = [
        {
            "pillar": pn,
            "mean_abs_shap_logodds": float(np.mean(np.abs(pillar_shap_matrix[pn]))),
            "share_pct": float(100.0 * np.mean(np.abs(pillar_shap_matrix[pn])) / max(tot_p, 1e-9)),
        }
        for pn in pillar_names_ordered
    ]

    meta_s = df_test.iloc[sample_idx].copy().reset_index(drop=True)
    meta_s["ORIG_TEST_IDX"] = sample_idx
    meta_s["PROBA_XGB"] = p_te_final[sample_idx]
    meta_s["PROBA_RF"] = p_te_rf[sample_idx]
    meta_s["PROBA_LR"] = p_te_lr[sample_idx]

    cand_tp = np.where((meta_s["Y_SEVERA"].values == 1) & (meta_s["PLAZO_AGENDAMIENTO"].values >= 75))[0]
    if len(cand_tp) == 0:
        cand_tp = np.where(meta_s["Y_SEVERA"].values == 1)[0]
    pos_tp = int(cand_tp[np.argmax(meta_s["PROBA_XGB"].values[cand_tp])])

    cand_tn = np.where((meta_s["Y_SEVERA"].values == 0) & (meta_s["PLAZO_AGENDAMIENTO"].values <= 15))[0]
    if len(cand_tn) == 0:
        cand_tn = np.where(meta_s["Y_SEVERA"].values == 0)[0]
    pos_tn = int(cand_tn[np.argmin(meta_s["PROBA_XGB"].values[cand_tn])])

    cand_fn = np.where((meta_s["Y_SEVERA"].values == 1) & (meta_s["PLAZO_AGENDAMIENTO"].values >= 70) & (meta_s["PROBA_XGB"].values <= 0.25))[0]
    if len(cand_fn) == 0:
        cand_fn = np.where(meta_s["Y_SEVERA"].values == 1)[0]
    pos_fn = int(cand_fn[np.argmin(meta_s["PROBA_XGB"].values[cand_fn])])

    local_cases_info = {}
    for label, pos_i in [
        ("Caso_1_VP_Acierto_Severo", pos_tp),
        ("Caso_2_VN_Acierto_Rapido", pos_tn),
        ("Caso_3_FN_Error_Critico", pos_fn),
    ]:
        row_m = meta_s.iloc[pos_i]
        sv_i = shap_values_display[pos_i]
        top_c_idx = np.argsort(np.abs(sv_i.values))[::-1][:6]
        local_cases_info[label] = {
            "sample_pos": int(pos_i), "test_index": int(row_m["ORIG_TEST_IDX"]),
            "ID_CAUSA_RIT": str(row_m["ID_CAUSA_RIT"]), "TRIBUNAL": str(row_m["TRIBUNAL"]),
            "TRIBUNAL_CORTO": str(row_m["TRIBUNAL_CORTO"]), "TIPO_AUDIENCIA": str(row_m["TIPO_AUDIENCIA"]),
            "TIPO_PROCEDIMIENTO": str(row_m["TIPO_PROCEDIMIENTO"]), "MACRO_MATERIA": str(row_m["MACRO_MATERIA"]),
            "VIDEOCONFERENCIA": bool(row_m["VIDEOCONFERENCIA"]),
            "ORDEN_AUDIENCIA_CAUSA": int(row_m["ORDEN_AUDIENCIA_CAUSA"]),
            "FECHA_PROGRAMACION": str(pd.Timestamp(row_m["FECHA_PROGRAMACION"]).date()),
            "FECHA_AUDIENCIA": str(pd.Timestamp(row_m["FECHA_AUDIENCIA"]).date()),
            "PLAZO_REAL_DIAS": int(row_m["PLAZO_AGENDAMIENTO"]), "Y_REAL": int(row_m["Y_SEVERA"]),
            "PROBA_XGB": float(row_m["PROBA_XGB"]), "PROBA_RF": float(row_m["PROBA_RF"]), "PROBA_LR": float(row_m["PROBA_LR"]),
            "BASE_VALUE_LOGODDS": float(sv_i.base_values),
            "FX_LOGODDS": float(sv_i.base_values + np.sum(sv_i.values)),
            "TOP_CONTRIBUTIONS": [
                {"feature": all_feature_names[j], "value": float(sv_i.data[j]), "shap_logodds": float(sv_i.values[j])}
                for j in top_c_idx
            ],
        }

    # 9. Guardar JSON resumen de RM y Exportar Motor Portable Ligero (JSON + NPZ)
    summary_payload = {
        "region": "Región Metropolitana (C.A. de Santiago y C.A. de San Miguel)",
        "dataset_total_rows": int(len(df)),
        "dataset_total_cases": int(df["ID_CAUSA_RIT"].nunique()),
        "train_recent_rows": int(len(df_train)),
        "train_recent_prev": float(y_train.mean()),
        "test_rows": int(len(df_test)),
        "test_prev": float(y_test.mean()),
        "train_full_rows": int(len(df_train_hist)),
        "train_full_prev": float(df_train_hist["Y_SEVERA"].mean()),
        "validation_scheme": "Purged Expanding-Window CV (3 folds, purge >= 60 business days Mon-Sat)",
        "winner_model": "XGBoost Afinado + Calibración Saerens Prior-Shift",
        "operational_threshold": TAU_OPT,
        "threshold_opt": {
            "tau_star": TAU_OPT, "tau_green": TAU_GREEN,
            "zones": {
                "verde_bajo": f"< {TAU_GREEN:.2f}",
                "amarillo_moderado": f"[{TAU_GREEN:.2f}, {TAU_OPT:.2f})",
                "rojo_severo": f">= {TAU_OPT:.2f}",
            },
            "val_2023_metrics": best_tau_entry,
        },
        "calibrator": final_calibrator.to_dict(),
        "ece": {
            "test_overall": test_results["XGBoost"]["test_ece"],
            "test_raw_overall": test_results["XGBoost Afinado (Sin Calibrar)"]["test_ece"],
            "test_2024": interannual_audit["2024"]["final_calibrated"]["ece"],
            "test_2025": interannual_audit["2025"]["final_calibrated"]["ece"],
            "test_2025_raw": interannual_audit["2025"]["raw_uncalibrated"]["ece"],
        },
        "logreg_1var_tribunal": test_results["Logística 1-Var (TRIBUNAL_CORTO)"],
        "logreg_1var_audiencia": test_results["Logística 1-Var (TIPO_AUDIENCIA)"],
        "features": selected_features,
        "base_features_avance3": BASE_FEATURES,
        "cv_results": cv_results,
        "test_results": test_results,
        "interannual_2024_vs_2025": interannual_audit,
        "territorial_audit_15_courts": territorial_audit,
        "subgroup_audit": subgroup_audit,
        "regime_sensitivity": regime_sensitivity,
        "bootstrap_summary": bootstrap_summary,
        "top_shap_features": top_shap_features,
        "shap_grouped_pillars": shap_grouped_pillars,
        "local_cases": local_cases_info,
        "elapsed_seconds": round(time.time() - t_start, 2),
    }

    with open(RM_METRICS_JSON, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2, ensure_ascii=False)

    live_bundle = {
        "selected_features": selected_features,
        "cat_cols": sel_cats,
        "num_cols": sel_nums,
        "ohe_fitted": ohe_final,
        "scaler_portable": scaler_portable,
        "lr_portable_clf": lr_portable_clf,
        "lr_full_pipe": m_lr_final,
        "rf_clf": m_rf_final,
        "xgb_clf": m_xgb_final,
        "all_feature_names": all_feature_names,
        "feature_to_raw_col": feature_to_raw_col,
        "calibrator": final_calibrator.to_dict(),
        "tau_opt": TAU_OPT,
        "tau_green": TAU_GREEN,
        "portable_blend_weights": {"xgb": w_xgb_port, "rf": w_rf_port},
    }

    export_portable_bundle(
        b=live_bundle,
        df_in=df,
        is_dynamic=True,
        geo_dict=TRIBUNALES_GEO_RM,
        default_tribunal="1° J.F. Santiago",
        out_portable_json=RM_PORTABLE_JSON,
        out_xgb_json=RM_XGB_JSON,
        out_rf_npz=RM_RF_NPZ,
    )

    # Verificación rápida de paridad portable vs memoria en 500 filas de Test
    eng_rm = load_portable_engine(RM_PORTABLE_JSON, RM_XGB_JSON, RM_RF_NPZ)
    idx_chk = np.linspace(0, len(df_test) - 1, min(500, len(df_test)), dtype=int)
    p_mem_chk = p_te_final[idx_chk]
    p_port_chk = predict_portable_batch(df_test.iloc[idx_chk], eng_rm)
    max_diff = float(np.max(np.abs(p_mem_chk - p_port_chk)))
    print(f"  [Paridad Portable RM] max|p_mem - p_portable| (n=500) = {max_diff:.6f}")
    assert max_diff < 1e-4, f"Error de paridad portable RM: {max_diff}"

    print(f"\nPIPELINE RM COMPLETADO EN {time.time() - t_start:.1f}s -> {RM_METRICS_JSON.name}")
    return summary_payload


if __name__ == "__main__":
    df_rm_clean = build_rm_parquet(force=False)
    train_and_export_rm(df_rm_clean)
