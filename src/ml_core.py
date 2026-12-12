"""
Núcleo de Ingeniería de Atributos Causales (< T), Validación Temporal con Purga y Calibración Probabilística.
Cumple estrictamente el contrato de `08_Plan_Ejecucion_y_Pruebas_Afinamiento_ML.md`:
- Instante de decisión: T = FECHA_PROGRAMACION (100% libre de fuga de futuro).
- Invarianza bit-a-bit ante perturbaciones en eventos >= T_0 (`test_future_perturbation_invariance`).
- Purged Expanding-Window CV (3 folds con brecha >= 60 días hábiles L-S).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.base import BaseEstimator, TransformerMixin


class InteractionFeatureAdder(BaseEstimator, TransformerMixin):
    """Agrega la interacción explícita TRIBUNAL_CORTO x TIPO_AUDIENCIA para Regresión Logística."""
    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        if "TRIBUNAL_CORTO" in out.columns and "TIPO_AUDIENCIA" in out.columns:
            out["TRIB_X_AUD"] = out["TRIBUNAL_CORTO"].astype(str) + "__" + out["TIPO_AUDIENCIA"].astype(str)
        return out

SEED = 42

FORBIDDEN_COLUMNS: List[str] = [
    "FECHA_AUDIENCIA",
    "ANO_AUDIENCIA",
    "MES_AUDIENCIA",
    "TRIMESTRE_AUDIENCIA",
    "DIA_SEMANA_AUDIENCIA",
    "HORA_INICIO",
    "HORA_FIN",
    "BLOQUE_HORARIO",
    "DURACION_MINUTOS",
    "TRAMO_DURACION",
    "FLG_AUDIENCIA_FRUSTRADA",
    "TOTAL_AUDIENCIAS",
    "DIAS_TRAMITACION_PREVIA",
    "TOTAL_AUDIENCIAS_CAUSA",
    "PLAZO_AGENDAMIENTO",
    "TRAMO_AGENDAMIENTO",
]

TRIBUNALES_GEO: Dict[str, Tuple[str, str, str, float, float]] = {
    "J.F. Casablanca": ("Casablanca", "Familia", "Valparaíso", -33.3196, -71.4103),
    "J.F. La Ligua": ("La Ligua", "Familia", "Petorca", -32.4524, -71.2311),
    "J.F. Limache": ("Limache", "Familia", "Marga Marga", -32.9850, -71.2756),
    "J.F. Los Andes": ("Los Andes", "Familia", "Los Andes", -32.8337, -70.5983),
    "J.F. Quillota": ("Quillota", "Familia", "Quillota", -32.8834, -71.2488),
    "J.F. Quilpué": ("Quilpué", "Familia", "Marga Marga", -33.0475, -71.4425),
    "J.F. San Antonio": ("San Antonio", "Familia", "San Antonio", -33.5933, -71.6217),
    "J.F. San Felipe": ("San Felipe", "Familia", "San Felipe de Aconcagua", -32.7507, -70.7251),
    "J.F. Valparaíso": ("Valparaíso", "Familia", "Valparaíso", -33.0458, -71.6197),
    "J.F. Villa Alemana": ("Villa Alemana", "Familia", "Marga Marga", -33.0428, -71.3733),
    "J.F. Viña del Mar": ("Viña del Mar", "Familia", "Valparaíso", -33.0246, -71.5518),
    "J.L.G. Isla de Pascua": ("Isla de Pascua", "Letras y Garantía", "Isla de Pascua", -27.1500, -109.4333),
    "J.L.G. Petorca": ("Petorca", "Letras y Garantía", "Petorca", -32.2525, -70.9333),
    "J.L.G. Putaendo": ("Putaendo", "Letras y Garantía", "San Felipe de Aconcagua", -32.6278, -70.7167),
    "J.L.G. Quintero": ("Quintero", "Letras y Garantía", "Valparaíso", -32.7794, -71.5266),
}

TRIBUNALES_GEO_RM: Dict[str, Tuple[str, str, str, float, float]] = {
    "1° J.F. Santiago": ("1° J.F. Santiago", "Familia", "Santiago", -33.4375, -70.6540),
    "2° J.F. Santiago": ("2° J.F. Santiago", "Familia", "Santiago", -33.4335, -70.6510),
    "3° J.F. Santiago": ("3° J.F. Santiago", "Familia", "Santiago", -33.4295, -70.6560),
    "4° J.F. Santiago": ("4° J.F. Santiago", "Familia", "Santiago", -33.4355, -70.6470),
    "J.F. Colina": ("Colina", "Familia", "Chacabuco", -33.2022, -70.6714),
    "J.F. Pudahuel": ("Pudahuel", "Familia", "Santiago", -33.4442, -70.7469),
    "C.M.C. Santiago": ("C.M.C. Santiago", "Medidas Cautelares", "Santiago", -33.4410, -70.6580),
    "1° J.F. San Miguel": ("1° J.F. San Miguel", "Familia", "Santiago", -33.4925, -70.6535),
    "2° J.F. San Miguel": ("2° J.F. San Miguel", "Familia", "Santiago", -33.4985, -70.6485),
    "J.F. Buin": ("Buin", "Familia", "Maipo", -33.7322, -70.7425),
    "J.F. Melipilla": ("Melipilla", "Familia", "Melipilla", -33.6897, -71.2153),
    "J.F. Peñaflor": ("Peñaflor", "Familia", "Talagante", -33.6063, -70.8764),
    "J.F. Puente Alto": ("Puente Alto", "Familia", "Cordillera", -33.6117, -70.5758),
    "J.F. San Bernardo": ("San Bernardo", "Familia", "Maipo", -33.5922, -70.6994),
    "J.F. Talagante": ("Talagante", "Familia", "Talagante", -33.6639, -70.9272),
}

BASE_CAT_COLS = ["TRIBUNAL_CORTO", "TIPO_AUDIENCIA", "TIPO_PROCEDIMIENTO", "MACRO_MATERIA"]
BASE_NUM_COLS = ["VIDEOCONFERENCIA_INT", "ORDEN_AUDIENCIA_CAUSA", "MES_PROG", "DIA_SEM_PROG"]
BASE_FEATURES = BASE_CAT_COLS + BASE_NUM_COLS

FEATURE_BLOCKS: Dict[str, List[str]] = {
    "Base": BASE_FEATURES,
    "B1_PrefijoRIT": ["PREFIJO_RIT"],
    "B2_AntiguedadDespacho": ["LOG_DIAS_DESPACHO"],
    "B3_HistorialCausa": [
        "ES_PRIMERA_AUDIENCIA",
        "DIAS_DESDE_PROG_PREVIA_CAUSA",
        "PREV_TIPO_AUD",
        "MISMO_TIPO_AUD_PREVIA",
        "PLAZO_AUD_PREVIA_CAUSA",
    ],
    "B4_CalendarioFeriado": [
        "SIN_DOY",
        "COS_DOY",
        "DIA_MES_PROG",
        "CRUZA_FERIADO_FEBRERO",
    ],
    "B5_FlujoEntrada30d": [
        "PROG_30D_TRIB",
        "JUICIOS_30D_TRIB",
        "RATIO_PRESION_30D_TRIB",
    ],
    "B6_ColaRealizada60d": [
        "TASA_SEV_REALIZADA_60D_TRIB",
        "PLAZO_MEDIO_REALIZADO_60D_TRIB",
        "PAR_TASA_SEV_REAL_60D",
        "PAR_PLAZO_MEDIO_REAL_60D",
        "TASA_SLA30_REAL_60D_TRIB",
        "PAR_TASA_SLA30_REAL_60D",
        "TASA_SEV_REAL_30D_TRIB",
        "PAR_TASA_SEV_REAL_30D",
        "TRIB_PROC_TASA_SEV_60D",
        "TRIB_PROC_PLAZO_MEDIO_60D",
        "CELL3_TASA_SEV_180D",
        "CELL3_PLAZO_MEDIO_180D",
        "CELL3_TASA_SEV_60D",
        "CELL3_TASA_SLA30_60D",
        "CELL3_PLAZO_MEDIO_60D",
        "CELL3_TASA_SEV_30D",
    ],
    "B7_DinamicaColas": [
        "RATIO_INFLOW_OUTFLOW_30D",
        "DELTA_TASA_SEV_30_90D",
    ],
}

ALL_CANDIDATE_CAT_COLS = ["TRIBUNAL_CORTO", "TIPO_AUDIENCIA", "TIPO_PROCEDIMIENTO", "MACRO_MATERIA", "PREFIJO_RIT", "PREV_TIPO_AUD"]

PURGED_CV_SPECS = [
    ("Fold_1_2022H2", "2021-01-01", "2022-03-31", "2022-07-01", "2022-12-31"),
    ("Fold_2_2023H1", "2021-01-01", "2022-09-30", "2023-01-01", "2023-06-30"),
    ("Fold_3_2023H2", "2021-01-01", "2023-03-31", "2023-07-01", "2023-12-31"),
]

PILLAR_MAP: Dict[str, str] = {
    "TRIBUNAL_CORTO": "1. Capacidad Instalada del Tribunal",
    "TIPO_AUDIENCIA": "2. Ritual Procesal y Materia",
    "TIPO_PROCEDIMIENTO": "2. Ritual Procesal y Materia",
    "MACRO_MATERIA": "2. Ritual Procesal y Materia",
    "PREFIJO_RIT": "2. Ritual Procesal y Materia",
    "VIDEOCONFERENCIA_INT": "2. Ritual Procesal y Materia",
    "PROG_30D_TRIB": "3. Estado Actual de Cola (< T)",
    "JUICIOS_30D_TRIB": "3. Estado Actual de Cola (< T)",
    "RATIO_PRESION_30D_TRIB": "3. Estado Actual de Cola (< T)",
    "TASA_SEV_REALIZADA_60D_TRIB": "3. Estado Actual de Cola (< T)",
    "PLAZO_MEDIO_REALIZADO_60D_TRIB": "3. Estado Actual de Cola (< T)",
    "PAR_TASA_SEV_REAL_60D": "3. Estado Actual de Cola (< T)",
    "PAR_PLAZO_MEDIO_REAL_60D": "3. Estado Actual de Cola (< T)",
    "TASA_SLA30_REAL_60D_TRIB": "3. Estado Actual de Cola (< T)",
    "PAR_TASA_SLA30_REAL_60D": "3. Estado Actual de Cola (< T)",
    "TASA_SEV_REAL_30D_TRIB": "3. Estado Actual de Cola (< T)",
    "PAR_TASA_SEV_REAL_30D": "3. Estado Actual de Cola (< T)",
    "TRIB_PROC_TASA_SEV_60D": "3. Estado Actual de Cola (< T)",
    "TRIB_PROC_PLAZO_MEDIO_60D": "3. Estado Actual de Cola (< T)",
    "CELL3_TASA_SEV_180D": "3. Estado Actual de Cola (< T)",
    "CELL3_PLAZO_MEDIO_180D": "3. Estado Actual de Cola (< T)",
    "CELL3_TASA_SEV_60D": "3. Estado Actual de Cola (< T)",
    "CELL3_TASA_SLA30_60D": "3. Estado Actual de Cola (< T)",
    "CELL3_PLAZO_MEDIO_60D": "3. Estado Actual de Cola (< T)",
    "CELL3_TASA_SEV_30D": "3. Estado Actual de Cola (< T)",
    "RATIO_INFLOW_OUTFLOW_30D": "3. Estado Actual de Cola (< T)",
    "DELTA_TASA_SEV_30_90D": "3. Estado Actual de Cola (< T)",
    "SIN_DOY": "3. Estado Actual de Cola (< T)",
    "COS_DOY": "3. Estado Actual de Cola (< T)",
    "DIA_MES_PROG": "3. Estado Actual de Cola (< T)",
    "MES_PROG": "3. Estado Actual de Cola (< T)",
    "DIA_SEM_PROG": "3. Estado Actual de Cola (< T)",
    "CRUZA_FERIADO_FEBRERO": "3. Estado Actual de Cola (< T)",
    "LOG_DIAS_DESPACHO": "4. Antigüedad e Historial de la Causa (< T)",
    "ORDEN_AUDIENCIA_CAUSA": "4. Antigüedad e Historial de la Causa (< T)",
    "ES_PRIMERA_AUDIENCIA": "4. Antigüedad e Historial de la Causa (< T)",
    "DIAS_DESDE_PROG_PREVIA_CAUSA": "4. Antigüedad e Historial de la Causa (< T)",
    "PREV_TIPO_AUD": "4. Antigüedad e Historial de la Causa (< T)",
    "MISMO_TIPO_AUD_PREVIA": "4. Antigüedad e Historial de la Causa (< T)",
    "PLAZO_AUD_PREVIA_CAUSA": "4. Antigüedad e Historial de la Causa (< T)",
}


def normalizar_tribunal(serie: pd.Series) -> pd.Series:
    """Normalización canónica única de los 15 tribunales de Valparaíso y los 15 tribunales de RM."""
    s = (
        serie.astype(str)
        .str.strip()
        .str.title()
        .str.replace(r"^([1-4])\s*[º°]?\s+Juzgado\s+De\s+Familia\s+(?:De\s+)?", r"\1° J.F. ", regex=True)
        .str.replace(r"^Centro\s+De\s+Medidas\s+Cautelares.*$", "C.M.C. Santiago", regex=True)
        .str.replace("Juzgado De Familia De ", "J.F. ", regex=False)
        .str.replace("Juzgado De Familia ", "J.F. ", regex=False)
        .str.replace("Juzgado De Letras Y Garantía De ", "J.L.G. ", regex=False)
        .str.replace("Juzgado De Letras Y Garantia De ", "J.L.G. ", regex=False)
        .str.replace("Juzgado De Letras De ", "J.L. ", regex=False)
        .str.replace("Vina Del Mar", "Viña del Mar", regex=False)
        .str.replace("Valparaiso", "Valparaíso", regex=False)
        .str.replace("Quilpue", "Quilpué", regex=False)
        .str.replace("Penaflor", "Peñaflor", regex=False)
        .str.replace("Isla De Pascua", "Isla de Pascua", regex=False)
    )
    return s.str.replace(r"\s+", " ", regex=True).str.strip()


def business_days_mon_sat(start_dates: np.ndarray, end_dates: np.ndarray) -> np.ndarray:
    """Cuenta días hábiles judiciales Lunes a Sábado (weekmask='1111110')."""
    s = np.asarray(start_dates, dtype="datetime64[D]")
    e = np.asarray(end_dates, dtype="datetime64[D]")
    return np.busday_count(s, e, weekmask="1111110")


def _cruza_febrero_75d(fechas_prog: pd.Series) -> np.ndarray:
    """1 si el intervalo [T, T + 75 días calendario] intersecta el mes de febrero."""
    t0 = pd.to_datetime(fechas_prog)
    t1 = t0 + pd.Timedelta(days=75)
    # Intersecta febrero del año de t0 o del año de t1
    y0 = t0.dt.year
    feb_start_0 = pd.to_datetime(y0.astype(str) + "-02-01")
    feb_end_0 = pd.to_datetime(y0.astype(str) + "-02-28")
    hit0 = (t0 <= feb_end_0) & (t1 >= feb_start_0)

    y1 = t1.dt.year
    feb_start_1 = pd.to_datetime(y1.astype(str) + "-02-01")
    feb_end_1 = pd.to_datetime(y1.astype(str) + "-02-28")
    hit1 = (t0 <= feb_end_1) & (t1 >= feb_start_1)
    return (hit0 | hit1).astype(np.int32).to_numpy()


def build_dynamic_features(df_in: pd.DataFrame) -> pd.DataFrame:
    """
    Construye el universo completo de atributos causales estrictamente observables en T = FECHA_PROGRAMACION.
    Garantiza invarianza bit-a-bit para toda fila con FECHA_PROGRAMACION < T_0 ante cualquier perturbación
    en eventos con FECHA_PROGRAMACION >= T_0 o FECHA_AUDIENCIA >= T_0.
    """
    df = df_in.copy()
    orig_index = df.index

    fp = pd.to_datetime(df["FECHA_PROGRAMACION"]).dt.floor("D")
    fi = pd.to_datetime(df["FECHA_INGRESO"]).dt.floor("D")
    fa = pd.to_datetime(df["FECHA_AUDIENCIA"]).dt.floor("D")

    df["FECHA_PROGRAMACION"] = fp
    df["ANO_PROG"] = fp.dt.year.astype(np.int32)
    df["MES_PROG"] = fp.dt.month.astype(np.int32)
    df["DIA_SEM_PROG"] = fp.dt.dayofweek.astype(np.int32)
    df["VIDEOCONFERENCIA_INT"] = df["VIDEOCONFERENCIA"].astype(np.int32)
    df["TRIBUNAL_CORTO"] = normalizar_tribunal(df["TRIBUNAL"])

    y_from_plazo = (df["PLAZO_AGENDAMIENTO"] > 60).astype(np.int32)
    if "Y_SEVERA" not in df.columns:
        df["Y_SEVERA"] = y_from_plazo
    else:
        df["Y_SEVERA"] = pd.Series(df["Y_SEVERA"], index=df.index).fillna(pd.Series(y_from_plazo, index=df.index)).astype(np.int32)
    df["Y_SLA30"] = (df["PLAZO_AGENDAMIENTO"] > 30).astype(np.int32)

    # --- B1: Prefijo RIT ---
    rit_str = df["RIT"].astype(str).str.strip()
    df["PREFIJO_RIT"] = rit_str.str.extract(r"^([A-Za-z]+)", expand=False).fillna("OTRO").str.upper()

    # --- B2: Antigüedad al Despacho (< T) ---
    dias_desp = np.maximum(0.0, (fp - fi).dt.days.to_numpy(dtype=np.float64))
    df["LOG_DIAS_DESPACHO"] = np.log1p(dias_desp)

    # --- B4: Calendario y Feriado Judicial (< T) ---
    doy = fp.dt.dayofyear.to_numpy(dtype=np.float64)
    df["SIN_DOY"] = np.sin(2.0 * np.pi * doy / 365.25)
    df["COS_DOY"] = np.cos(2.0 * np.pi * doy / 365.25)
    df["DIA_MES_PROG"] = fp.dt.day.astype(np.int32)
    df["CRUZA_FERIADO_FEBRERO"] = _cruza_febrero_75d(fp)

    # --- B3: Historial Longitudinal de la Causa estrictamente < T ---
    # Ordenamos SOLO por atributos conocidos en T (nunca por FECHA_AUDIENCIA ni PLAZO_AGENDAMIENTO)
    n_rows = len(df)
    fp_days = fp.values.astype("datetime64[D]").astype(np.int64)
    fa_days = fa.values.astype("datetime64[D]").astype(np.int64)
    plazo_vals = df["PLAZO_AGENDAMIENTO"].to_numpy(dtype=np.float64)
    orden_vals = df["ORDEN_AUDIENCIA_CAUSA"].to_numpy(dtype=np.int64)
    aud_vals = df["TIPO_AUDIENCIA"].astype(str).to_numpy()
    rit_id_vals = df["ID_CAUSA_RIT"].astype(str).to_numpy()
    rit_raw_vals = rit_str.to_numpy()

    sort_keys = np.lexsort((rit_raw_vals, aud_vals, orden_vals, fp_days, rit_id_vals))

    es_primera = np.ones(n_rows, dtype=np.int32)
    dias_desde_prev = np.full(n_rows, -1.0, dtype=np.float64)
    prev_tipo_aud = np.full(n_rows, "NINGUNA", dtype=object)
    mismo_tipo_prev = np.zeros(n_rows, dtype=np.int32)
    plazo_aud_prev = np.full(n_rows, -1.0, dtype=np.float64)

    i = 0
    while i < n_rows:
        cid = rit_id_vals[sort_keys[i]]
        # Recorrer todas las audiencias de una misma causa agrupando por día exacto de programación T
        last_prev_fp = -1
        last_prev_aud = "NINGUNA"
        # Lista de eventos previos programados estrictamente antes de T: (fa_day, fp_day, plazo)
        prior_events: List[Tuple[int, int, float]] = []

        j = i
        while j < n_rows and rit_id_vals[sort_keys[j]] == cid:
            cur_fp = fp_days[sort_keys[j]]
            k = j
            while k < n_rows and rit_id_vals[sort_keys[k]] == cid and fp_days[sort_keys[k]] == cur_fp:
                idx_orig = sort_keys[k]
                if last_prev_fp != -1:
                    es_primera[idx_orig] = 1 if orden_vals[idx_orig] == 1 else 0
                    dias_desde_prev[idx_orig] = float(cur_fp - last_prev_fp)
                    prev_tipo_aud[idx_orig] = last_prev_aud
                    mismo_tipo_prev[idx_orig] = 1 if aud_vals[idx_orig] == last_prev_aud else 0
                    # Buscar la audiencia previa más reciente YA REALIZADA estrictamente antes de cur_fp (fa < cur_fp y fa >= fp_prev)
                    best_fa = -1
                    best_plazo = -1.0
                    for ev_fa, ev_fp, ev_pl in prior_events:
                        if ev_fa >= ev_fp and ev_fa < cur_fp:
                            if ev_fa >= best_fa:
                                best_fa = ev_fa
                                best_plazo = ev_pl
                    plazo_aud_prev[idx_orig] = best_plazo
                else:
                    # Si ORDEN_AUDIENCIA_CAUSA > 1 pero truncado a la izquierda (sin fila previa en dataset), marcamos ES_PRIMERA según historia observada y orden
                    es_primera[idx_orig] = 1 if orden_vals[idx_orig] <= 1 else 0
                k += 1

            # Ahora que terminó el día cur_fp, incorporamos las filas de cur_fp al historial para días > cur_fp
            for m_pos in range(j, k):
                idx_m = sort_keys[m_pos]
                last_prev_fp = cur_fp
                last_prev_aud = aud_vals[idx_m]
                prior_events.append((int(fa_days[idx_m]), int(cur_fp), float(plazo_vals[idx_m])))
            j = k
        i = j

    df["ES_PRIMERA_AUDIENCIA"] = es_primera
    df["DIAS_DESDE_PROG_PREVIA_CAUSA"] = dias_desde_prev
    df["PREV_TIPO_AUD"] = prev_tipo_aud
    df["MISMO_TIPO_AUD_PREVIA"] = mismo_tipo_prev
    df["PLAZO_AUD_PREVIA_CAUSA"] = plazo_aud_prev

    # --- Grilla diaria continua para ventanas móviles estrictamente < T ---
    min_date = fp.min() - pd.Timedelta(days=190)
    max_date = fp.max() + pd.Timedelta(days=2)
    all_days = pd.date_range(min_date, max_date, freq="D")
    n_days = len(all_days)
    day_to_pos = pd.Series(np.arange(n_days, dtype=np.int32), index=all_days)
    fp_pos = day_to_pos.reindex(fp).to_numpy()

    tribs_sorted = sorted(df["TRIBUNAL_CORTO"].unique().tolist())
    auds_sorted = sorted(df["TIPO_AUDIENCIA"].unique().tolist())
    trib_to_id = {t: idx for idx, t in enumerate(tribs_sorted)}
    aud_to_id = {a: idx for idx, a in enumerate(auds_sorted)}
    n_tribs = len(tribs_sorted)
    n_auds = len(auds_sorted)

    trib_ids = df["TRIBUNAL_CORTO"].map(trib_to_id).to_numpy(dtype=np.int32)
    aud_ids = df["TIPO_AUDIENCIA"].map(aud_to_id).to_numpy(dtype=np.int32)

    # --- B5: Flujo de Entrada Agendado en [T-30d, T-1d] por Tribunal ---
    is_juicio = df["TIPO_AUDIENCIA"].isin(["AUDIENCIA DE JUICIO", "CONTINUACION AUDIENCIA DE JUICIO"]).to_numpy(dtype=np.float64)
    inflow_all = np.zeros((n_tribs, n_days), dtype=np.float64)
    inflow_jui = np.zeros((n_tribs, n_days), dtype=np.float64)
    np.add.at(inflow_all, (trib_ids, fp_pos), 1.0)
    np.add.at(inflow_jui, (trib_ids, fp_pos), is_juicio)

    def _rolling_past_sum_2d(mat: np.ndarray, window: int) -> np.ndarray:
        """Suma estricta de [d - window, d - 1] para cada columna d."""
        cs = np.concatenate([np.zeros((mat.shape[0], 1), dtype=np.float64), np.cumsum(mat, axis=1)], axis=1)
        idx_hi = np.arange(n_days)  # cs[:, d] suma hasta d-1 inclusive!
        idx_lo = np.maximum(0, idx_hi - window)
        return cs[:, idx_hi] - cs[:, idx_lo]

    prog_30d_mat = _rolling_past_sum_2d(inflow_all, 30)
    juic_30d_mat = _rolling_past_sum_2d(inflow_jui, 30)
    prog_180d_mat = _rolling_past_sum_2d(inflow_all, 180)
    first_active = np.argmax(inflow_all > 0, axis=1)
    days_active = np.clip(np.arange(n_days)[None, :] - first_active[:, None], 1, 180).astype(np.float64)
    expected_30d_mat = np.maximum(prog_180d_mat * (30.0 / days_active), 1.0)
    ratio_pres_30d_mat = prog_30d_mat / expected_30d_mat

    df["PROG_30D_TRIB"] = prog_30d_mat[trib_ids, fp_pos]
    df["JUICIOS_30D_TRIB"] = juic_30d_mat[trib_ids, fp_pos]
    df["RATIO_PRESION_30D_TRIB"] = ratio_pres_30d_mat[trib_ids, fp_pos]

    # --- B6 & B7: Cola Realizada estrictamente antes de T (FECHA_AUDIENCIA in [T-W, T-1d]) ---
    valid_real = (fa >= fp) & (fa >= min_date) & (fa <= max_date)
    fa_pos_valid = day_to_pos.reindex(fa[valid_real]).to_numpy()
    trib_valid = trib_ids[valid_real]
    aud_valid = aud_ids[valid_real]
    y_sev_valid = df.loc[valid_real, "Y_SEVERA"].to_numpy(dtype=np.float64)
    plazo_valid = df.loc[valid_real, "PLAZO_AGENDAMIENTO"].to_numpy(dtype=np.float64)
    y_sla30_valid = (plazo_valid > 30.0).astype(np.float64)

    # Priors globales causales (< T)
    glob_cnt = np.zeros((1, n_days), dtype=np.float64)
    glob_sev = np.zeros((1, n_days), dtype=np.float64)
    glob_sla = np.zeros((1, n_days), dtype=np.float64)
    glob_plz = np.zeros((1, n_days), dtype=np.float64)
    np.add.at(glob_cnt[0], fa_pos_valid, 1.0)
    np.add.at(glob_sev[0], fa_pos_valid, y_sev_valid)
    np.add.at(glob_sla[0], fa_pos_valid, y_sla30_valid)
    np.add.at(glob_plz[0], fa_pos_valid, plazo_valid)

    cum_cnt_past = np.concatenate([[0.0], np.cumsum(glob_cnt[0])[:-1]])
    cum_sev_past = np.concatenate([[0.0], np.cumsum(glob_sev[0])[:-1]])
    cum_sla_past = np.concatenate([[0.0], np.cumsum(glob_sla[0])[:-1]])
    cum_plz_past = np.concatenate([[0.0], np.cumsum(glob_plz[0])[:-1]])

    mu0_sev_day = (cum_sev_past + 50.0 * 0.12) / (cum_cnt_past + 50.0)
    mu0_sla_day = (cum_sla_past + 50.0 * 0.40) / (cum_cnt_past + 50.0)
    mu0_plz_day = (cum_plz_past + 50.0 * 28.0) / (cum_cnt_past + 50.0)

    glob_cnt_60d = _rolling_past_sum_2d(glob_cnt, 60)[0]
    glob_sev_60d = _rolling_past_sum_2d(glob_sev, 60)[0]
    glob_pi_60d_day = (glob_sev_60d + 100.0 * mu0_sev_day) / (glob_cnt_60d + 100.0)
    df["GLOBAL_TASA_SEV_60D"] = glob_pi_60d_day[fp_pos]

    # También por TIPO_AUDIENCIA en 60d (< T)
    aud_cnt = np.zeros((n_auds, n_days), dtype=np.float64)
    aud_sev = np.zeros((n_auds, n_days), dtype=np.float64)
    aud_sla = np.zeros((n_auds, n_days), dtype=np.float64)
    aud_plz = np.zeros((n_auds, n_days), dtype=np.float64)
    np.add.at(aud_cnt, (aud_valid, fa_pos_valid), 1.0)
    np.add.at(aud_sev, (aud_valid, fa_pos_valid), y_sev_valid)
    np.add.at(aud_sla, (aud_valid, fa_pos_valid), y_sla30_valid)
    np.add.at(aud_plz, (aud_valid, fa_pos_valid), plazo_valid)

    aud_cnt_60d = _rolling_past_sum_2d(aud_cnt, 60)
    aud_sev_60d = _rolling_past_sum_2d(aud_sev, 60)
    aud_sla_60d = _rolling_past_sum_2d(aud_sla, 60)
    aud_plz_60d = _rolling_past_sum_2d(aud_plz, 60)
    aud_rate_60d = (aud_sev_60d + 15.0 * mu0_sev_day[None, :]) / (aud_cnt_60d + 15.0)
    aud_sla_rate_60d = (aud_sla_60d + 15.0 * mu0_sla_day[None, :]) / (aud_cnt_60d + 15.0)
    aud_mean_60d = (aud_plz_60d + 15.0 * mu0_plz_day[None, :]) / (aud_cnt_60d + 15.0)

    # Por TRIBUNAL en 30d, 60d y 90d (< T)
    tr_cnt = np.zeros((n_tribs, n_days), dtype=np.float64)
    tr_sev = np.zeros((n_tribs, n_days), dtype=np.float64)
    tr_sla = np.zeros((n_tribs, n_days), dtype=np.float64)
    tr_plz = np.zeros((n_tribs, n_days), dtype=np.float64)
    np.add.at(tr_cnt, (trib_valid, fa_pos_valid), 1.0)
    np.add.at(tr_sev, (trib_valid, fa_pos_valid), y_sev_valid)
    np.add.at(tr_sla, (trib_valid, fa_pos_valid), y_sla30_valid)
    np.add.at(tr_plz, (trib_valid, fa_pos_valid), plazo_valid)

    tr_cnt_30d = _rolling_past_sum_2d(tr_cnt, 30)
    tr_sev_30d = _rolling_past_sum_2d(tr_sev, 30)
    tr_cnt_60d = _rolling_past_sum_2d(tr_cnt, 60)
    tr_sev_60d = _rolling_past_sum_2d(tr_sev, 60)
    tr_sla_60d = _rolling_past_sum_2d(tr_sla, 60)
    tr_plz_60d = _rolling_past_sum_2d(tr_plz, 60)
    tr_cnt_90d = _rolling_past_sum_2d(tr_cnt, 90)
    tr_sev_90d = _rolling_past_sum_2d(tr_sev, 90)

    m_trib = 10.0
    tasa_sev_60d_trib = (tr_sev_60d + m_trib * mu0_sev_day[None, :]) / (tr_cnt_60d + m_trib)
    tasa_sla_60d_trib = (tr_sla_60d + m_trib * mu0_sla_day[None, :]) / (tr_cnt_60d + m_trib)
    plazo_med_60d_trib = (tr_plz_60d + m_trib * mu0_plz_day[None, :]) / (tr_cnt_60d + m_trib)
    tasa_sev_30d_trib = (tr_sev_30d + 8.0 * tasa_sev_60d_trib) / (tr_cnt_30d + 8.0)
    tasa_sev_90d_trib = (tr_sev_90d + 20.0 * mu0_sev_day[None, :]) / (tr_cnt_90d + 20.0)

    df["TASA_SEV_REALIZADA_60D_TRIB"] = tasa_sev_60d_trib[trib_ids, fp_pos]
    df["TASA_SLA30_REAL_60D_TRIB"] = tasa_sla_60d_trib[trib_ids, fp_pos]
    df["PLAZO_MEDIO_REALIZADO_60D_TRIB"] = plazo_med_60d_trib[trib_ids, fp_pos]
    df["TASA_SEV_REAL_30D_TRIB"] = tasa_sev_30d_trib[trib_ids, fp_pos]

    # Por PAR (TRIBUNAL x TIPO_AUDIENCIA) en 30d y 60d (< T)
    n_pairs = n_tribs * n_auds
    pair_ids_all = trib_ids * n_auds + aud_ids
    pair_ids_valid = trib_valid * n_auds + aud_valid

    par_cnt = np.zeros((n_pairs, n_days), dtype=np.float64)
    par_sev = np.zeros((n_pairs, n_days), dtype=np.float64)
    par_sla = np.zeros((n_pairs, n_days), dtype=np.float64)
    par_plz = np.zeros((n_pairs, n_days), dtype=np.float64)
    np.add.at(par_cnt, (pair_ids_valid, fa_pos_valid), 1.0)
    np.add.at(par_sev, (pair_ids_valid, fa_pos_valid), y_sev_valid)
    np.add.at(par_sla, (pair_ids_valid, fa_pos_valid), y_sla30_valid)
    np.add.at(par_plz, (pair_ids_valid, fa_pos_valid), plazo_valid)

    par_cnt_30d = _rolling_past_sum_2d(par_cnt, 30)
    par_sev_30d = _rolling_past_sum_2d(par_sev, 30)
    par_cnt_60d = _rolling_past_sum_2d(par_cnt, 60)
    par_sev_60d = _rolling_past_sum_2d(par_sev, 60)
    par_sla_60d = _rolling_past_sum_2d(par_sla, 60)
    par_plz_60d = _rolling_past_sum_2d(par_plz, 60)

    c_par = par_cnt_60d[pair_ids_all, fp_pos]
    s_par = par_sev_60d[pair_ids_all, fp_pos]
    sl_par = par_sla_60d[pair_ids_all, fp_pos]
    p_par = par_plz_60d[pair_ids_all, fp_pos]

    c_par30 = par_cnt_30d[pair_ids_all, fp_pos]
    s_par30 = par_sev_30d[pair_ids_all, fp_pos]

    m_pair = 8.0
    prior_par_sev = np.clip(
        0.5 * df["TASA_SEV_REALIZADA_60D_TRIB"].to_numpy() + 0.5 * aud_rate_60d[aud_ids, fp_pos],
        1e-4, 1.0 - 1e-4,
    )
    prior_par_sla = np.clip(
        0.5 * df["TASA_SLA30_REAL_60D_TRIB"].to_numpy() + 0.5 * aud_sla_rate_60d[aud_ids, fp_pos],
        1e-4, 1.0 - 1e-4,
    )
    prior_par_plz = 0.5 * df["PLAZO_MEDIO_REALIZADO_60D_TRIB"].to_numpy() + 0.5 * aud_mean_60d[aud_ids, fp_pos]

    df["PAR_TASA_SEV_REAL_60D"] = (s_par + m_pair * prior_par_sev) / (c_par + m_pair)
    df["PAR_TASA_SLA30_REAL_60D"] = (sl_par + m_pair * prior_par_sla) / (c_par + m_pair)
    df["PAR_PLAZO_MEDIO_REAL_60D"] = (p_par + m_pair * prior_par_plz) / (c_par + m_pair)
    df["PAR_TASA_SEV_REAL_30D"] = (s_par30 + 6.0 * df["PAR_TASA_SEV_REAL_60D"].to_numpy()) / (c_par30 + 6.0)

    # Por TRIBUNAL x TIPO_PROCEDIMIENTO en 60d (< T)
    procs_sorted = sorted(df["TIPO_PROCEDIMIENTO"].astype(str).unique().tolist())
    proc_to_id = {p: idx for idx, p in enumerate(procs_sorted)}
    n_procs = len(procs_sorted)
    proc_ids = df["TIPO_PROCEDIMIENTO"].astype(str).map(proc_to_id).to_numpy(dtype=np.int32)
    proc_valid = proc_ids[valid_real]

    n_tp = n_tribs * n_procs
    tp_ids_all = trib_ids * n_procs + proc_ids
    tp_ids_valid = trib_valid * n_procs + proc_valid

    tp_cnt = np.zeros((n_tp, n_days), dtype=np.float64)
    tp_sev = np.zeros((n_tp, n_days), dtype=np.float64)
    tp_plz = np.zeros((n_tp, n_days), dtype=np.float64)
    np.add.at(tp_cnt, (tp_ids_valid, fa_pos_valid), 1.0)
    np.add.at(tp_sev, (tp_ids_valid, fa_pos_valid), y_sev_valid)
    np.add.at(tp_plz, (tp_ids_valid, fa_pos_valid), plazo_valid)

    tp_c60 = _rolling_past_sum_2d(tp_cnt, 60)[tp_ids_all, fp_pos]
    tp_s60 = _rolling_past_sum_2d(tp_sev, 60)[tp_ids_all, fp_pos]
    tp_p60 = _rolling_past_sum_2d(tp_plz, 60)[tp_ids_all, fp_pos]
    df["TRIB_PROC_TASA_SEV_60D"] = (tp_s60 + 8.0 * df["TASA_SEV_REALIZADA_60D_TRIB"].to_numpy()) / (tp_c60 + 8.0)
    df["TRIB_PROC_PLAZO_MEDIO_60D"] = (tp_p60 + 8.0 * df["PLAZO_MEDIO_REALIZADO_60D_TRIB"].to_numpy()) / (tp_c60 + 8.0)

    # Por CELDA 3-VÍAS (TRIBUNAL x TIPO_AUDIENCIA x TIPO_PROCEDIMIENTO) en 30d, 60d y 180d (< T)
    cell3_str = (
        df["TRIBUNAL_CORTO"].astype(str) + "||"
        + df["TIPO_AUDIENCIA"].astype(str) + "||"
        + df["TIPO_PROCEDIMIENTO"].astype(str)
    )
    c3_cats = sorted(cell3_str.unique().tolist())
    c3_map = {k: idx for idx, k in enumerate(c3_cats)}
    n_c3 = len(c3_cats)
    c3_ids_all = cell3_str.map(c3_map).to_numpy(dtype=np.int32)
    c3_ids_valid = c3_ids_all[valid_real]

    c3_cnt = np.zeros((n_c3, n_days), dtype=np.float64)
    c3_sev = np.zeros((n_c3, n_days), dtype=np.float64)
    c3_sla = np.zeros((n_c3, n_days), dtype=np.float64)
    c3_plz = np.zeros((n_c3, n_days), dtype=np.float64)
    np.add.at(c3_cnt, (c3_ids_valid, fa_pos_valid), 1.0)
    np.add.at(c3_sev, (c3_ids_valid, fa_pos_valid), y_sev_valid)
    np.add.at(c3_sla, (c3_ids_valid, fa_pos_valid), y_sla30_valid)
    np.add.at(c3_plz, (c3_ids_valid, fa_pos_valid), plazo_valid)

    c3_c30 = _rolling_past_sum_2d(c3_cnt, 30)[c3_ids_all, fp_pos]
    c3_s30 = _rolling_past_sum_2d(c3_sev, 30)[c3_ids_all, fp_pos]
    c3_c60 = _rolling_past_sum_2d(c3_cnt, 60)[c3_ids_all, fp_pos]
    c3_s60 = _rolling_past_sum_2d(c3_sev, 60)[c3_ids_all, fp_pos]
    c3_sl60 = _rolling_past_sum_2d(c3_sla, 60)[c3_ids_all, fp_pos]
    c3_p60 = _rolling_past_sum_2d(c3_plz, 60)[c3_ids_all, fp_pos]
    c3_c180 = _rolling_past_sum_2d(c3_cnt, 180)[c3_ids_all, fp_pos]
    c3_s180 = _rolling_past_sum_2d(c3_sev, 180)[c3_ids_all, fp_pos]
    c3_p180 = _rolling_past_sum_2d(c3_plz, 180)[c3_ids_all, fp_pos]

    prior_c3_sev = 0.5 * df["PAR_TASA_SEV_REAL_60D"].to_numpy() + 0.5 * df["TRIB_PROC_TASA_SEV_60D"].to_numpy()
    prior_c3_sla = df["PAR_TASA_SLA30_REAL_60D"].to_numpy()
    prior_c3_plz = 0.5 * df["PAR_PLAZO_MEDIO_REAL_60D"].to_numpy() + 0.5 * df["TRIB_PROC_PLAZO_MEDIO_60D"].to_numpy()

    df["CELL3_TASA_SEV_180D"] = (c3_s180 + 10.0 * prior_c3_sev) / (c3_c180 + 10.0)
    df["CELL3_PLAZO_MEDIO_180D"] = (c3_p180 + 10.0 * prior_c3_plz) / (c3_c180 + 10.0)
    df["CELL3_TASA_SEV_60D"] = (c3_s60 + 6.0 * df["CELL3_TASA_SEV_180D"].to_numpy()) / (c3_c60 + 6.0)
    df["CELL3_TASA_SLA30_60D"] = (c3_sl60 + 6.0 * prior_c3_sla) / (c3_c60 + 6.0)
    df["CELL3_PLAZO_MEDIO_60D"] = (c3_p60 + 6.0 * df["CELL3_PLAZO_MEDIO_180D"].to_numpy()) / (c3_c60 + 6.0)
    df["CELL3_TASA_SEV_30D"] = (c3_s30 + 5.0 * df["CELL3_TASA_SEV_60D"].to_numpy()) / (c3_c30 + 5.0)

    # --- B7: Dinámica de Colas (Ley de Little e Impulso 30d vs 90d) ---
    outflow_30d = tr_cnt_30d[trib_ids, fp_pos]
    df["RATIO_INFLOW_OUTFLOW_30D"] = df["PROG_30D_TRIB"].to_numpy() / (outflow_30d + 1.0)
    df["DELTA_TASA_SEV_30_90D"] = tasa_sev_30d_trib[trib_ids, fp_pos] - tasa_sev_90d_trib[trib_ids, fp_pos]

    df.index = orig_index
    return df


def get_purged_expanding_splits(df_train: pd.DataFrame) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """
    Genera los 3 folds del esquema Purged Expanding-Window CV dentro de Train Vigente (2021-2023),
    garantizando una purga >= 60 días hábiles judiciales (L-S) entre max(train) y min(val).
    """
    fp = pd.to_datetime(df_train["FECHA_PROGRAMACION"]).dt.floor("D")
    splits = []
    for name, tr_s, tr_e, va_s, va_e in PURGED_CV_SPECS:
        tr_mask = (fp >= pd.Timestamp(tr_s)) & (fp <= pd.Timestamp(tr_e))
        va_mask = (fp >= pd.Timestamp(va_s)) & (fp <= pd.Timestamp(va_e))
        tr_idx = np.where(tr_mask.to_numpy())[0]
        va_idx = np.where(va_mask.to_numpy())[0]
        splits.append((name, tr_idx, va_idx))
    return splits


def compute_recency_weights(fechas_prog: pd.Series, lambda_decay: float) -> np.ndarray:
    """Pesos exponenciales por recencia w_i = exp(-lambda * (T_max - T_i).days / 365.25)."""
    if lambda_decay <= 1e-9:
        return np.ones(len(fechas_prog), dtype=np.float64)
    fp = pd.to_datetime(fechas_prog)
    t_max = fp.max()
    age_years = np.maximum(0.0, (t_max - fp).dt.days.to_numpy(dtype=np.float64)) / 365.25
    w = np.exp(-float(lambda_decay) * age_years)
    return w / np.mean(w)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error sobre bins cuantílicos (igual masa muestral)."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    ranks = pd.Series(y_p).rank(method="first").to_numpy()
    bins = pd.qcut(ranks, q=min(n_bins, len(y_p)), labels=False)
    ece = 0.0
    n_tot = len(y_t)
    for b in range(np.max(bins) + 1):
        m = bins == b
        if np.any(m):
            ece += (np.sum(m) / n_tot) * abs(float(np.mean(y_p[m])) - float(np.mean(y_t[m])))
    return float(ece)


@dataclass
class PostHocCalibrator:
    """Calibrador paramétrico monótono y portable (Temperature, Beta, o Temperature + Saerens Prior-Shift)."""
    method: str = "none"  # "none" | "temperature" | "beta" | "saerens_temperature"
    temperature: float = 1.0
    beta_a: float = 1.0
    beta_b: float = 1.0
    beta_c: float = 0.0
    pi_ref: float = 0.22
    alpha_shift: float = 0.0
    bias_shift: float = 0.0

    def transform(self, probs: np.ndarray, pi_dynamic: np.ndarray | float | None = None) -> np.ndarray:
        p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        z = logit(p)
        if self.method == "none":
            return p
        if self.method == "temperature":
            return expit((z + self.bias_shift) / max(self.temperature, 1e-4))
        if self.method == "beta":
            lp = np.log(p)
            lq = np.log(1.0 - p)
            return expit(self.beta_a * lp - self.beta_b * lq + self.beta_c)
        if self.method == "saerens_temperature":
            z_scaled = (z + self.bias_shift) / max(self.temperature, 1e-4)
            if pi_dynamic is not None and abs(self.alpha_shift) > 1e-8:
                pi_d = np.clip(np.asarray(pi_dynamic, dtype=np.float64), 1e-4, 1.0 - 1e-4)
                pi_r = min(max(float(self.pi_ref), 1e-4), 1.0 - 1e-4)
                delta_lo = logit(pi_d) - logit(pi_r)
                z_scaled = z_scaled + self.alpha_shift * delta_lo
            return expit(z_scaled)
        return p

    def to_dict(self) -> dict:
        return {
            "method": self.method,
            "temperature": float(self.temperature),
            "beta_a": float(self.beta_a),
            "beta_b": float(self.beta_b),
            "beta_c": float(self.beta_c),
            "pi_ref": float(self.pi_ref),
            "alpha_shift": float(self.alpha_shift),
            "bias_shift": float(self.bias_shift),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PostHocCalibrator":
        return cls(**d)


def fit_temperature_calibrator(y_val: np.ndarray, p_val: np.ndarray, tune_bias: bool = False) -> PostHocCalibrator:
    p = np.clip(np.asarray(p_val, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y = np.asarray(y_val, dtype=np.float64)
    z = logit(p)

    if not tune_bias:
        def loss_fn(params):
            T = params[0]
            pc = np.clip(expit(z / T), 1e-7, 1.0 - 1e-7)
            return -float(np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))

        res = minimize(loss_fn, x0=[1.0], bounds=[(0.25, 4.0)], method="L-BFGS-B")
        return PostHocCalibrator(method="temperature", temperature=float(res.x[0]), bias_shift=0.0)
    else:
        def loss_fn2(params):
            T, b0 = params[0], params[1]
            pc = np.clip(expit((z + b0) / T), 1e-7, 1.0 - 1e-7)
            return -float(np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))

        res = minimize(loss_fn2, x0=[1.0, 0.0], bounds=[(0.25, 4.0), (-1.5, 1.5)], method="L-BFGS-B")
        return PostHocCalibrator(method="temperature", temperature=float(res.x[0]), bias_shift=float(res.x[1]))


def fit_beta_calibrator(y_val: np.ndarray, p_val: np.ndarray) -> PostHocCalibrator:
    p = np.clip(np.asarray(p_val, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y = np.asarray(y_val, dtype=np.float64)
    lp = np.log(p)
    lq = np.log(1.0 - p)

    def loss_fn(params):
        a, b, c = params
        pc = np.clip(expit(a * lp - b * lq + c), 1e-7, 1.0 - 1e-7)
        return -float(np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc))) + 1e-4 * ((a - 1.0) ** 2 + (b - 1.0) ** 2 + c ** 2)

    res = minimize(loss_fn, x0=[1.0, 1.0, 0.0], bounds=[(0.05, 5.0), (0.05, 5.0), (-5.0, 5.0)], method="L-BFGS-B")
    return PostHocCalibrator(
        method="beta",
        beta_a=float(res.x[0]),
        beta_b=float(res.x[1]),
        beta_c=float(res.x[2]),
    )


def fit_saerens_prior_shift_calibrator(
    y_val: np.ndarray,
    p_val: np.ndarray,
    pi_dyn_val: np.ndarray,
    pi_ref: float,
) -> PostHocCalibrator:
    """
    Ajusta Temperature Scaling + factor de acoplamiento analítico de Prior-Shift (Saerens et al.)
    sobre los folds de validación temporal, usando exclusivamente la tasa realizada < T (pi_dyn_val).
    """
    p = np.clip(np.asarray(p_val, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y = np.asarray(y_val, dtype=np.float64)
    pi_d = np.clip(np.asarray(pi_dyn_val, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    pi_r = min(max(float(pi_ref), 1e-4), 1.0 - 1e-4)
    z = logit(p)
    delta_lo = logit(pi_d) - logit(pi_r)

    def loss_fn(params):
        T, alpha_s, b0 = params
        pc = np.clip(expit((z + b0) / T + alpha_s * delta_lo), 1e-7, 1.0 - 1e-7)
        # Regularización suave hacia Saerens teórico (alpha_s -> 0.5..1.0, T -> 1.0, b0 -> 0.0)
        nll = -float(np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))
        reg = 5e-4 * ((T - 1.0) ** 2 + b0 ** 2 + (alpha_s - 0.65) ** 2)
        return nll + reg

    res = minimize(
        loss_fn,
        x0=[1.0, 0.65, 0.0],
        bounds=[(0.4, 3.0), (0.15, 1.0), (-0.8, 0.8)],
        method="L-BFGS-B",
    )
    return PostHocCalibrator(
        method="saerens_temperature",
        temperature=float(res.x[0]),
        pi_ref=float(pi_r),
        alpha_shift=float(res.x[1]),
        bias_shift=float(res.x[2]),
    )
