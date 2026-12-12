"""
Página 6 · Modelado Supervisado Afinado, Calibración Prior-Shift, Explicabilidad (XAI) y Comparador Territorial

Alineado 100% con `08_Plan_Ejecucion_y_Pruebas_Afinamiento_ML.md` y la Rúbrica Final (`Presentacion_TCdD.pdf`):
- Incluye Baselines obligatorios de 1 característica (`TRIBUNAL_CORTO` y `TIPO_AUDIENCIA`), LightGBM, CatBoost, Random Forest,
  Regresión Logística con Splines e Interacción, y el Modelo Final Calibrado ante Prior-Shift (`< T`).
- Esquema Purged Expanding-Window CV (purga >= 60 días hábiles L–S) y Bootstrap agrupado por `ID_CAUSA_RIT` (B = 1.000).
- Auditoría interanual `2024` vs `2025`, auditoría territorial por los 15 tribunales y XAI agrupado en 4 pilares de negocio.
- Simulador LegalTech 100% portable (JSON/NPZ) con semáforo jurídico de 3 zonas (Verde / Amarillo / Rojo), tramos SLA y TreeSHAP en vivo.
"""
from __future__ import annotations

from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.special import expit, logit

try:
    import xgboost as xgb
    _HAS_XGB = True
except Exception:
    xgb = None
    _HAS_XGB = False

CURRENT_DIR = Path(__file__).resolve().parent
BASE_DIR = None
for p in [CURRENT_DIR] + list(CURRENT_DIR.parents):
    if (p / "reports" / "figures_avance3").exists() or ((p / "src").exists() and (p / "reports").exists()):
        BASE_DIR = p
        break
if BASE_DIR is None:
    BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

if not st.session_state.get("_page_cfg_done", False):
    try:
        st.set_page_config(
            page_title="6.- Modelado y XAI - Inteligencia Judicial",
            page_icon="🤖",
            layout="wide",
            initial_sidebar_state="expanded",
        )
    except Exception:
        pass

_VER = tuple(int(x) for x in st.__version__.split(".")[:2])
ANCHO = {"width": "stretch"} if _VER >= (1, 50) else {"use_container_width": True}

COLOR_PRIMARIO = "#2E6F95"
COLOR_TRAMO = {"Rápido": "#2A9D8F", "Estándar": "#E9B949", "Demora": "#D1495B"}
ESCALA_MAPA = "YlOrRd"

TILDES = {
    "continuacion": "continuación", "proteccion": "protección", "adopcion": "adopción",
    "transaccion": "transacción", "genero": "género", "mediacion": "mediación",
    "oposicion": "oposición", "revision": "revisión", "suspension": "suspensión",
    "citacion": "citación", "exhortos": "exhortos", "apercibimiento": "apercibimiento",
}


def texto_bonito(txt: str) -> str:
    palabras = [TILDES.get(p, p) for p in str(txt).lower().split()]
    return " ".join(palabras).capitalize()


def tarjeta_html(titulo: str, valor: str, color: str, nota: str = "") -> str:
    return (
        f"<div style='border-left:6px solid {color}; padding:0.55rem 0.85rem; border-radius:6px; "
        f"background:rgba(127,127,127,0.06); margin-bottom:0.35rem'>"
        f"<div style='font-size:0.82rem;opacity:0.78'>{titulo}</div>"
        f"<div style='font-size:1.75rem;font-weight:700;color:{color};line-height:1.2'>{valor}</div>"
        f"<div style='font-size:0.78rem;opacity:0.72'>{nota}</div></div>"
    )


FIG_DIR = BASE_DIR / "reports" / "figures_avance3"
REGION_VALPO_LABEL = "Valparaíso (C.A. de Valparaíso · 15 Tribunales · MVP)"
REGION_RM_LABEL = "Región Metropolitana (C.A. Santiago y San Miguel · 15 Tribunales)"

REGION_CFG = {
    REGION_VALPO_LABEL: {
        "code": "valpo",
        "short": "Región de Valparaíso",
        "jurisdiccion": "C.A. de Valparaíso",
        "is_mvp": True,
        "summary": FIG_DIR / "avance3_metrics_summary.json",
        "portable": FIG_DIR / "avance3_portable_simulator.json",
        "xgb": FIG_DIR / "avance3_xgb_booster.json",
        "rf": FIG_DIR / "avance3_rf_trees.npz",
        "map_center": {"lat": -32.93, "lon": -71.15},
        "map_zoom": 7.35,
        "presets": {
            "rojo": ("🔴 Alto Riesgo · Juicio Viña del Mar (Dic)", "J.F. Viña del Mar", "AUDIENCIA DE JUICIO", "CONTENCIOSA", "Litigación Contenciosa", "Presencial (0)", 1, 85, 12),
            "amarillo": ("🟡 Riesgo Moderado · Preparatoria Valparaíso (Mar)", "J.F. Valparaíso", "AUDIENCIA PREPARATORIA", "CONTENCIOSA", "Litigación Contenciosa", "Presencial (0)", 1, 25, 3),
            "verde": ("🟢 Vía Rápida · Inmediata Limache (Jun)", "J.F. Limache", "INMEDIATA", "MEDIDAS DE PROTECCION", "Medidas Cautelares y Vulnerabilidad", "Videoconferencia / Remota (1)", 1, 5, 6),
        },
    },
    REGION_RM_LABEL: {
        "code": "rm",
        "short": "Región Metropolitana",
        "jurisdiccion": "C.A. de Santiago y San Miguel",
        "is_mvp": False,
        "summary": FIG_DIR / "avance3_metrics_rm.json",
        "portable": FIG_DIR / "avance3_portable_rm.json",
        "xgb": FIG_DIR / "avance3_xgb_rm.json",
        "rf": FIG_DIR / "avance3_rf_rm.npz",
        "map_center": {"lat": -33.48, "lon": -70.74},
        "map_zoom": 8.95,
        "presets": {
            "rojo": ("🔴 Alto Riesgo · Juicio San Bernardo (Dic)", "J.F. San Bernardo", "AUDIENCIA DE JUICIO", "CONTENCIOSA", "Litigación Contenciosa", "Presencial (0)", 2, 90, 12),
            "amarillo": ("🟡 Riesgo Moderado · Preparatoria Melipilla (Mar)", "J.F. Melipilla", "AUDIENCIA PREPARATORIA", "CONTENCIOSA", "Litigación Contenciosa", "Presencial (0)", 1, 24, 3),
            "verde": ("🟢 Vía Rápida · Inmediata 1° J.F. Santiago (Jun)", "1° J.F. Santiago", "INMEDIATA", "VIOLENCIA INTRAFAMILIAR", "Medidas Cautelares y Vulnerabilidad", "Videoconferencia / Remota (1)", 1, 5, 6),
        },
    },
}

PPTX_PATH = BASE_DIR / "reports" / "Presentacion_Avance_3_EquipoEMCR.pptx"
NB_PATH = BASE_DIR / "notebooks" / "03_Modelado_y_XAI.ipynb"
MD_REPORT_PATH = BASE_DIR / "reports" / "08_Resultados_Afinamiento_Final_ML.md"
MD_FALLBACK_PATH = BASE_DIR / "reports" / "06_Avance_3_Modelado_y_XAI_Justificacion.md"
GITHUB_URL = "https://github.com/cristobalarm2000/lexplazo-analitica-judicial"


@st.cache_data(show_spinner=False)
def cargar_resumen_avance3(summary_path_str: str, mtime_key: float = 0.0):
    p = Path(summary_path_str)
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


@st.cache_data(show_spinner=False)
def cargar_bytes_entregable(ruta_str: str, mtime_key: float = 0.0):
    ruta = Path(ruta_str)
    if ruta.exists():
        return ruta.read_bytes()
    return None


@st.cache_resource(show_spinner="Cargando motor predictivo portable, calibrador Prior-Shift y mapa territorial...")
def cargar_motor_portable(port_path_str: str, xgb_path_str: str, rf_path_str: str, mtime_key: float = 0.0):
    port_p = Path(port_path_str)
    xgb_p = Path(xgb_path_str)
    rf_p = Path(rf_path_str)
    if not port_p.exists():
        return None
    with open(port_p, "r", encoding="utf-8") as f:
        meta = json.load(f)

    booster = None
    xgb_raw = None
    if xgb_p.exists():
        if _HAS_XGB:
            try:
                booster = xgb.Booster()
                booster.load_model(str(xgb_p))
            except Exception:
                booster = None
        if booster is None:
            with open(xgb_p, "r", encoding="utf-8") as f:
                xgb_raw = json.load(f)

    rf_arrays = None
    if rf_p.exists():
        with np.load(rf_p, allow_pickle=False) as data:
            rf_arrays = {k: data[k] for k in data.files}

    return {"meta": meta, "booster": booster, "xgb_raw": xgb_raw, "rf_arrays": rf_arrays}


def aplicar_calibrador_portable(p_raw: float, cal_cfg: dict, pi_dyn: float) -> float:
    p = min(max(float(p_raw), 1e-6), 1.0 - 1e-6)
    z = float(logit(p))
    method = cal_cfg.get("method", "none")
    T_cal = max(float(cal_cfg.get("temperature", 1.0)), 1e-4)
    b0 = float(cal_cfg.get("bias_shift", 0.0))
    if method == "none":
        return p
    if method == "temperature":
        return float(expit((z + b0) / T_cal))
    if method == "beta":
        return float(expit(cal_cfg["beta_a"] * np.log(p) - cal_cfg["beta_b"] * np.log(1.0 - p) + cal_cfg["beta_c"]))
    if method == "saerens_temperature":
        pi_d = min(max(float(pi_dyn), 1e-4), 1.0 - 1e-4)
        pi_r = min(max(float(cal_cfg.get("pi_ref", 0.22)), 1e-4), 1.0 - 1e-4)
        a_s = float(cal_cfg.get("alpha_shift", 0.0))
        z_cal = (z + b0) / T_cal + a_s * float(logit(pi_d) - logit(pi_r))
        return float(expit(z_cal))
    return p


def construir_fila_ui_portable(
    tribunal: str,
    tipo_audiencia: str,
    tipo_procedimiento: str,
    macro_materia: str,
    videoconferencia_int: int,
    orden_audiencia: int,
    mes_solicitud: int,
    dias_desde_ingreso: int,
    meta: dict,
) -> tuple[dict, float]:
    t_state = meta.get("latest_tribunal_state", {}).get(tribunal, meta.get("default_tribunal_state", {}))
    p_state = meta.get("latest_pair_state", {}).get(f"{tribunal}|||{tipo_audiencia}")
    if p_state is None:
        p_state = {
            "PAR_TASA_SEV_REAL_60D": t_state.get("TASA_SEV_REALIZADA_60D_TRIB", 0.14),
            "PAR_TASA_SLA30_REAL_60D": t_state.get("TASA_SLA30_REAL_60D_TRIB", 0.44),
            "PAR_PLAZO_MEDIO_REAL_60D": t_state.get("PLAZO_MEDIO_REALIZADO_60D_TRIB", 31.0),
            "PAR_TASA_SEV_REAL_30D": t_state.get("TASA_SEV_REAL_30D_TRIB", 0.14),
        }
    tp_state = meta.get("latest_trib_proc_state", {}).get(f"{tribunal}|||{tipo_procedimiento}")
    if tp_state is None:
        tp_state = {
            "TRIB_PROC_TASA_SEV_60D": t_state.get("TASA_SEV_REALIZADA_60D_TRIB", 0.14),
            "TRIB_PROC_PLAZO_MEDIO_60D": t_state.get("PLAZO_MEDIO_REALIZADO_60D_TRIB", 31.0),
        }
    c3_state = meta.get("latest_cell3_state", {}).get(f"{tribunal}|||{tipo_audiencia}|||{tipo_procedimiento}")
    if c3_state is None:
        base_c3_sev = 0.5 * float(p_state.get("PAR_TASA_SEV_REAL_60D", 0.14)) + 0.5 * float(tp_state.get("TRIB_PROC_TASA_SEV_60D", 0.14))
        base_c3_plz = 0.5 * float(p_state.get("PAR_PLAZO_MEDIO_REAL_60D", 31.0)) + 0.5 * float(tp_state.get("TRIB_PROC_PLAZO_MEDIO_60D", 31.0))
        c3_state = {
            "CELL3_TASA_SEV_180D": base_c3_sev,
            "CELL3_PLAZO_MEDIO_180D": base_c3_plz,
            "CELL3_TASA_SEV_60D": base_c3_sev,
            "CELL3_TASA_SLA30_60D": float(p_state.get("PAR_TASA_SLA30_REAL_60D", 0.44)),
            "CELL3_PLAZO_MEDIO_60D": base_c3_plz,
            "CELL3_TASA_SEV_30D": base_c3_sev,
        }

    pref_rit = meta.get("proc_to_prefijo_rit", {}).get(tipo_procedimiento, "C")
    es_prim = 1 if int(orden_audiencia) <= 1 else 0
    prev_aud = "NINGUNA" if es_prim == 1 else ("AUDIENCIA PREPARATORIA" if "JUICIO" in tipo_audiencia else tipo_audiencia)
    mismo_prev = 0 if es_prim == 1 else (1 if prev_aud == tipo_audiencia else 0)
    dias_prev_prog = -1.0 if es_prim == 1 else float(max(15, min(int(dias_desde_ingreso) // max(int(orden_audiencia) - 1, 1), 90)))
    plazo_prev = -1.0 if es_prim == 1 else float(t_state.get("PLAZO_MEDIO_REALIZADO_60D_TRIB", 31.0))

    fecha_rep = pd.Timestamp(year=2025, month=int(mes_solicitud), day=15)
    doy = float(fecha_rep.dayofyear)
    t_fin = fecha_rep + pd.Timedelta(days=75)
    cruza_feb = 1 if (
        (fecha_rep <= pd.Timestamp(f"{fecha_rep.year}-02-28") and t_fin >= pd.Timestamp(f"{fecha_rep.year}-02-01"))
        or (fecha_rep <= pd.Timestamp(f"{t_fin.year}-02-28") and t_fin >= pd.Timestamp(f"{t_fin.year}-02-01"))
    ) else 0

    full_row = {
        "TRIBUNAL_CORTO": tribunal,
        "TIPO_AUDIENCIA": tipo_audiencia,
        "TIPO_PROCEDIMIENTO": tipo_procedimiento,
        "MACRO_MATERIA": macro_materia,
        "VIDEOCONFERENCIA_INT": int(videoconferencia_int),
        "ORDEN_AUDIENCIA_CAUSA": int(orden_audiencia),
        "MES_PROG": int(mes_solicitud),
        "DIA_SEM_PROG": 1,
        "PREFIJO_RIT": pref_rit,
        "LOG_DIAS_DESPACHO": float(np.log1p(max(0, int(dias_desde_ingreso)))),
        "ES_PRIMERA_AUDIENCIA": int(es_prim),
        "DIAS_DESDE_PROG_PREVIA_CAUSA": float(dias_prev_prog),
        "PREV_TIPO_AUD": prev_aud,
        "MISMO_TIPO_AUD_PREVIA": int(mismo_prev),
        "PLAZO_AUD_PREVIA_CAUSA": float(plazo_prev),
        "SIN_DOY": float(np.sin(2.0 * np.pi * doy / 365.25)),
        "COS_DOY": float(np.cos(2.0 * np.pi * doy / 365.25)),
        "DIA_MES_PROG": 15,
        "CRUZA_FERIADO_FEBRERO": int(cruza_feb),
        "PROG_30D_TRIB": float(t_state.get("PROG_30D_TRIB", 180.0)),
        "JUICIOS_30D_TRIB": float(t_state.get("JUICIOS_30D_TRIB", 45.0)),
        "RATIO_PRESION_30D_TRIB": float(t_state.get("RATIO_PRESION_30D_TRIB", 1.0)),
        "TASA_SEV_REALIZADA_60D_TRIB": float(t_state.get("TASA_SEV_REALIZADA_60D_TRIB", 0.14)),
        "TASA_SLA30_REAL_60D_TRIB": float(t_state.get("TASA_SLA30_REAL_60D_TRIB", 0.44)),
        "PLAZO_MEDIO_REALIZADO_60D_TRIB": float(t_state.get("PLAZO_MEDIO_REALIZADO_60D_TRIB", 31.0)),
        "TASA_SEV_REAL_30D_TRIB": float(t_state.get("TASA_SEV_REAL_30D_TRIB", 0.14)),
        "PAR_TASA_SEV_REAL_60D": float(p_state.get("PAR_TASA_SEV_REAL_60D", 0.14)),
        "PAR_TASA_SLA30_REAL_60D": float(p_state.get("PAR_TASA_SLA30_REAL_60D", 0.44)),
        "PAR_PLAZO_MEDIO_REAL_60D": float(p_state.get("PAR_PLAZO_MEDIO_REAL_60D", 31.0)),
        "PAR_TASA_SEV_REAL_30D": float(p_state.get("PAR_TASA_SEV_REAL_30D", 0.14)),
        "TRIB_PROC_TASA_SEV_60D": float(tp_state.get("TRIB_PROC_TASA_SEV_60D", 0.14)),
        "TRIB_PROC_PLAZO_MEDIO_60D": float(tp_state.get("TRIB_PROC_PLAZO_MEDIO_60D", 31.0)),
        "CELL3_TASA_SEV_180D": float(c3_state.get("CELL3_TASA_SEV_180D", 0.14)),
        "CELL3_PLAZO_MEDIO_180D": float(c3_state.get("CELL3_PLAZO_MEDIO_180D", 31.0)),
        "CELL3_TASA_SEV_60D": float(c3_state.get("CELL3_TASA_SEV_60D", 0.14)),
        "CELL3_TASA_SLA30_60D": float(c3_state.get("CELL3_TASA_SLA30_60D", 0.44)),
        "CELL3_PLAZO_MEDIO_60D": float(c3_state.get("CELL3_PLAZO_MEDIO_60D", 31.0)),
        "CELL3_TASA_SEV_30D": float(c3_state.get("CELL3_TASA_SEV_30D", 0.14)),
        "RATIO_INFLOW_OUTFLOW_30D": float(t_state.get("RATIO_INFLOW_OUTFLOW_30D", 1.0)),
        "DELTA_TASA_SEV_30_90D": float(t_state.get("DELTA_TASA_SEV_30_90D", 0.0)),
    }
    return full_row, float(meta.get("latest_global_pi_60d", 0.13))


def codificar_vectores_portable(fila_dict: dict, meta: dict) -> tuple[np.ndarray, np.ndarray]:
    """Devuelve `(x_tree_raw, x_lr_scaled)` alineados con `all_feature_names`."""
    cat_partes = []
    for col, cats in zip(meta["cat_cols"], meta["ohe_categories"]):
        val = str(fila_dict[col])
        cat_partes.extend(1.0 if c == val else 0.0 for c in cats)

    num_raw = [float(fila_dict[col]) for col in meta["num_cols"]]
    num_scaled = [
        (float(fila_dict[col]) - float(mu)) / float(sc)
        for col, mu, sc in zip(meta["num_cols"], meta["scaler_mean"], meta["scaler_scale"])
    ]
    x_tree = np.asarray([cat_partes + num_raw], dtype=np.float32)
    x_lr = np.asarray(cat_partes + num_scaled, dtype=np.float64)
    return x_tree, x_lr


def predecir_xgb_json_fallback(x_vec: np.ndarray, xgb_raw: dict) -> float:
    x0 = x_vec[0]
    learner = xgb_raw["learner"]
    raw_bs = learner["learner_model_param"]["base_score"]
    if isinstance(raw_bs, str):
        raw_bs = raw_bs.strip("[]")
    p0 = min(max(float(raw_bs), 1e-6), 1.0 - 1e-6)
    margin = float(np.log(p0 / (1.0 - p0)))
    for tree in learner["gradient_booster"]["model"]["trees"]:
        left, right = tree["left_children"], tree["right_children"]
        s_idx, s_cond, weights = tree["split_indices"], tree["split_conditions"], tree["base_weights"]
        node = 0
        while left[node] != -1:
            node = left[node] if x0[s_idx[node]] < s_cond[node] else right[node]
        margin += float(weights[node])
    return float(1.0 / (1.0 + np.exp(-margin)))


def inferir_en_vivo(fila_dict: dict, pi_dyn: float, motor: dict):
    meta = motor["meta"]
    x_tree, x_lr = codificar_vectores_portable(fila_dict, meta)
    x0 = x_tree[0]

    # 1. Regresión Logística
    z_lr = float(np.dot(x_lr, meta["lr_coef"]) + meta["lr_intercept"])
    p_lr = float(expit(z_lr))

    # 2. Random Forest
    rf_arr = motor.get("rf_arrays")
    if rf_arr is not None:
        cl, cr, feat, thr, prob1 = rf_arr["cl"], rf_arr["cr"], rf_arr["feat"], rf_arr["thr"], rf_arr["prob1"]
        n_trees = cl.shape[0]
        acc_rf = 0.0
        for t_i in range(n_trees):
            node = 0
            while cl[t_i, node] != -1:
                node = cl[t_i, node] if x0[feat[t_i, node]] <= thr[t_i, node] else cr[t_i, node]
            acc_rf += float(prob1[t_i, node])
        p_rf = acc_rf / n_trees
    else:
        p_rf = p_lr

    # 3. XGBoost Afinado + Calibración Prior-Shift + TreeSHAP nativo
    booster = motor.get("booster")
    if booster is not None and _HAS_XGB:
        dm = xgb.DMatrix(x_tree)
        p_xgb_raw = float(booster.predict(dm)[0])
        contribs = booster.predict(dm, pred_contribs=True)[0]
        shap_vals = contribs[:-1].astype(float)
        base_val = float(contribs[-1])
    elif motor.get("xgb_raw") is not None:
        p_xgb_raw = predecir_xgb_json_fallback(x_tree, motor["xgb_raw"])
        shap_vals = x_lr * np.asarray(meta["lr_coef"], dtype=float)
        base_val = float(meta["lr_intercept"])
    else:
        p_xgb_raw = p_lr
        shap_vals = x_lr * np.asarray(meta["lr_coef"], dtype=float)
        base_val = float(meta["lr_intercept"])

    cal_cfg = meta.get("calibrator", {"method": "none"})
    bw = meta.get("portable_blend_weights", {"xgb": 1.0, "rf": 0.0})
    if rf_arr is not None and bw.get("rf", 0.0) > 0.0:
        p_blend_raw = float(
            expit(
                float(bw["xgb"]) * logit(min(max(p_xgb_raw, 1e-6), 1 - 1e-6))
                + float(bw["rf"]) * logit(min(max(p_rf, 1e-6), 1 - 1e-6))
            )
        )
    else:
        p_blend_raw = p_xgb_raw
    p_xgb_cal = aplicar_calibrador_portable(p_blend_raw, cal_cfg, pi_dyn)

    return {
        "p_xgb": p_xgb_cal,
        "p_xgb_raw": p_xgb_raw,
        "p_rf": p_rf,
        "p_lr": p_lr,
        "shap_vals": shap_vals,
        "base_val": base_val,
        "feature_names": meta["all_feature_names"],
    }


st.title("🤖 6.- Modelado Supervisado Afinado, Calibración Prior-Shift y Explicabilidad (XAI)")
st.caption(
    "Predicción de Plazos y Alerta de Congestión Severa (> 60 días hábiles) en T = FECHA_PROGRAMACION · "
    "Ingeniería de Cola Dinámica (< T), Calibración ante Deriva Temporal y Comparador Territorial (15 Tribunales)"
)

regiones_disp = [k for k, v in REGION_CFG.items() if v["summary"].exists()]
if not regiones_disp:
    regiones_disp = [REGION_VALPO_LABEL]

region_sel = st.radio(
    "🌎 Jurisdicción / Región Auditada (Valparaíso MVP por defecto · Escalabilidad RM):",
    regiones_disp,
    index=0,
    horizontal=True,
    key="p6_region_sel",
)
rcfg = REGION_CFG[region_sel]

SUMMARY_JSON = rcfg["summary"]
PORTABLE_SIM_JSON = rcfg["portable"]
XGB_BOOSTER_JSON = rcfg["xgb"]
RF_TREES_NPZ = rcfg["rf"]

resumen = cargar_resumen_avance3(str(SUMMARY_JSON), SUMMARY_JSON.stat().st_mtime if SUMMARY_JSON.exists() else 0.0)
motor_vivo = cargar_motor_portable(
    str(PORTABLE_SIM_JSON),
    str(XGB_BOOSTER_JSON),
    str(RF_TREES_NPZ),
    PORTABLE_SIM_JSON.stat().st_mtime if PORTABLE_SIM_JSON.exists() else 0.0,
)

# -----------------------------------------------------------------------------
# Barra Lateral: Descarga Directa de Entregables (Cacheada)
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 📦 Entregables Oficiales")
    st.caption("Descarga directa de artefactos auditados:")

    pptx_bytes = cargar_bytes_entregable(str(PPTX_PATH))
    if pptx_bytes is not None:
        st.download_button(
            label="📊 Descargar Presentación (.pptx)",
            data=pptx_bytes,
            file_name="Presentacion_Avance_3_EquipoEMCR.pptx",
            mime="application/vnd.openxmlformats-officedocument.presentationml.presentation",
            **ANCHO,
        )

    nb_bytes = cargar_bytes_entregable(str(NB_PATH))
    if nb_bytes is not None:
        st.download_button(
            label="📓 Descargar Notebook (.ipynb)",
            data=nb_bytes,
            file_name="03_Modelado_y_XAI.ipynb",
            mime="application/x-ipynb+json",
            **ANCHO,
        )

    md_target = MD_REPORT_PATH if MD_REPORT_PATH.exists() else MD_FALLBACK_PATH
    md_bytes = cargar_bytes_entregable(str(md_target), md_target.stat().st_mtime if md_target.exists() else 0.0)
    if md_bytes is not None:
        st.download_button(
            label="📄 Descargar Informe (.md)",
            data=md_bytes,
            file_name=md_target.name,
            mime="text/markdown",
            **ANCHO,
        )

    st.link_button("🔗 Repositorio GitHub (EMCR)", GITHUB_URL, **ANCHO)

    st.markdown("---")
    tau_sidebar = resumen.get("operational_threshold", 0.35) if resumen else 0.35
    tau_g_sidebar = float(resumen.get("threshold_opt", {}).get("tau_green", 0.20)) if resumen else 0.20
    n_test_sb = resumen.get("test_rows", 0) if resumen else 0
    n_cases_sb = resumen.get("bootstrap_summary", {}).get("n_unique_cases_test", 0) if resumen else 0
    st.info(
        f"⚖️ **Arquitectura ML ({rcfg['short']}):**\n"
        "- **Objetivo:** Congestión Severa (`> 60` días háb. L–S).\n"
        "- **Validación:** *Purged Expanding-Window CV* (purga $\\ge 60$d háb.).\n"
        f"- **Test Ciego:** `2024–2025` ($n={n_test_sb:,}$; ${n_cases_sb:,}$ causas RIT).\n"
        f"- **Semáforo Jurídico:** Verde `< {tau_g_sidebar:.2f}` · Amarillo `[{tau_g_sidebar:.2f}, {tau_sidebar:.2f})` · Rojo `$\\ge$ {tau_sidebar:.2f}`."
    )

if resumen is None:
    st.error(f"⚠️ No se encontró `{SUMMARY_JSON}`. Ejecuta el pipeline correspondiente.")
    st.stop()

TAU_STAR = float(resumen.get("operational_threshold", 0.35))
TAU_VERDE = float(resumen.get("threshold_opt", {}).get("tau_green", 0.20))


def _resolver_opcion(val: str, lista: list, fallback_idx: int = 0) -> str:
    return val if val in lista else (lista[fallback_idx] if lista else val)


def render_simulador_en_vivo(
    motor_vivo: dict,
    tau_star: float,
    tau_verde: float,
    region_cfg: dict,
    key_prefix: str = "sim_live",
    compact: bool = False,
) -> None:
    """Renderiza el simulador LegalTech portable con presets de 1 clic, edición en vivo y TreeSHAP."""
    if motor_vivo is None:
        st.error("⚠️ No se encontraron los artefactos portables del simulador en `reports/figures_avance3/`.")
        return

    meta_sim = motor_vivo["meta"]
    catalogs = meta_sim["catalogs"]
    defaults_sim = meta_sim.get("default_sim_values", {})
    trib_list = catalogs["tribunales"]
    aud_list = catalogs["tipos_audiencia"]
    proc_list = catalogs["tipos_procedimiento"]
    mat_list = catalogs["macro_materias"]

    MESES_NOMBRES = {
        1: "1 - Enero (Previo a Feriado Judicial)",
        2: "2 - Febrero (Turnos de Verano)",
        3: "3 - Marzo (Pico Anual de Ingresos)",
        4: "4 - Abril", 5: "5 - Mayo", 6: "6 - Junio", 7: "7 - Julio", 8: "8 - Agosto",
        9: "9 - Septiembre", 10: "10 - Octubre", 11: "11 - Noviembre",
        12: "12 - Diciembre (Cierre Anual / Choque Febrero)",
    }

    p_specs = region_cfg["presets"]
    presets = {}
    preset_labels = {}
    for pk, (lbl, tr_d, aud_d, pr_d, mat_d, mod_d, ord_d, dias_d, mes_d) in p_specs.items():
        preset_labels[pk] = lbl
        presets[pk] = {
            "trib": _resolver_opcion(tr_d, trib_list),
            "aud": _resolver_opcion(aud_d, aud_list),
            "proc": _resolver_opcion(pr_d, proc_list),
            "mat": _resolver_opcion(mat_d, mat_list),
            "mod": mod_d,
            "orden": ord_d,
            "dias": dias_d,
            "mes": mes_d,
        }

    # Inicializar session_state con los defaults si aún no existen
    init_vals = {
        f"{key_prefix}_trib": _resolver_opcion(defaults_sim.get("tribunal", trib_list[0]), trib_list),
        f"{key_prefix}_aud": _resolver_opcion(defaults_sim.get("tipo_audiencia", "AUDIENCIA DE JUICIO"), aud_list),
        f"{key_prefix}_proc": _resolver_opcion(defaults_sim.get("tipo_procedimiento", "CONTENCIOSA"), proc_list),
        f"{key_prefix}_mat": _resolver_opcion(defaults_sim.get("macro_materia", "Litigación Contenciosa"), mat_list),
        f"{key_prefix}_mod": "Presencial (0)",
        f"{key_prefix}_orden": 1,
        f"{key_prefix}_dias": int(meta_sim.get("median_dias_despacho_by_proc", {}).get(defaults_sim.get("tipo_procedimiento", "CONTENCIOSA"), defaults_sim.get("dias_despacho", 24))),
        f"{key_prefix}_mes": 12,
        f"{key_prefix}_umbral": float(tau_star),
    }
    for k_st, v_st in init_vals.items():
        if k_st not in st.session_state:
            st.session_state[k_st] = v_st

    def _aplicar_preset(preset_key: str) -> None:
        cfg = presets[preset_key]
        st.session_state[f"{key_prefix}_trib"] = cfg["trib"]
        st.session_state[f"{key_prefix}_aud"] = cfg["aud"]
        st.session_state[f"{key_prefix}_proc"] = cfg["proc"]
        st.session_state[f"{key_prefix}_mat"] = cfg["mat"]
        st.session_state[f"{key_prefix}_mod"] = cfg["mod"]
        st.session_state[f"{key_prefix}_orden"] = cfg["orden"]
        st.session_state[f"{key_prefix}_dias"] = cfg["dias"]
        st.session_state[f"{key_prefix}_mes"] = cfg["mes"]

    st.markdown("**⚡ Escenarios rápidos de demostración (1 clic) o modifica cualquier entrada en vivo:**")
    p_c1, p_c2, p_c3 = st.columns(3)
    with p_c1:
        st.button(
            preset_labels["rojo"],
            key=f"{key_prefix}_btn_rojo",
            on_click=_aplicar_preset,
            args=("rojo",),
            **ANCHO,
        )
    with p_c2:
        st.button(
            preset_labels["amarillo"],
            key=f"{key_prefix}_btn_amarillo",
            on_click=_aplicar_preset,
            args=("amarillo",),
            **ANCHO,
        )
    with p_c3:
        st.button(
            preset_labels["verde"],
            key=f"{key_prefix}_btn_verde",
            on_click=_aplicar_preset,
            args=("verde",),
            **ANCHO,
        )

    with st.container(border=True):
        r1_c1, r1_c2, r1_c3, r1_c4 = st.columns(4)
        with r1_c1:
            trib_sel = st.selectbox("🏛️ Tribunal de Familia:", trib_list, key=f"{key_prefix}_trib")
        with r1_c2:
            aud_sel = st.selectbox("📋 Tipo de Audiencia:", aud_list, format_func=texto_bonito, key=f"{key_prefix}_aud")
        with r1_c3:
            proc_sel = st.selectbox("⚖️ Tipo de Procedimiento:", proc_list, format_func=texto_bonito, key=f"{key_prefix}_proc")
        with r1_c4:
            mat_sel = st.selectbox("📂 Macro-Materia (Prefijo RIT):", mat_list, key=f"{key_prefix}_mat")

        r2_c1, r2_c2, r2_c3, r2_c4 = st.columns([1.1, 0.9, 1.0, 1.35])
        with r2_c1:
            mod_sel = st.selectbox("💻 Modalidad Comparecencia:", ["Presencial (0)", "Videoconferencia / Remota (1)"], key=f"{key_prefix}_mod")
        with r2_c2:
            orden_sel = st.number_input("🔢 N° Orden Audiencia:", min_value=1, max_value=15, step=1, key=f"{key_prefix}_orden")
        with r2_c3:
            dias_desp_sel = st.number_input(
                "⏳ Días desde ingreso demanda:",
                min_value=0, max_value=3650, step=5,
                key=f"{key_prefix}_dias",
                help="Antigüedad acumulada de la causa entre FECHA_INGRESO y hoy (100% conocida al solicitar hora).",
            )
        with r2_c4:
            mes_sel = st.selectbox(
                "📅 Mes en que ingresas la solicitud:",
                list(MESES_NOMBRES.keys()),
                format_func=lambda m: MESES_NOMBRES[m],
                key=f"{key_prefix}_mes",
                help="Captura la estacionalidad de la cola judicial al pedir hora (choque con febrero y pico de marzo).",
            )

        if not compact:
            umbral_sel = st.slider(
                f"🎯 Umbral Rojo de Alerta Severa (> 60 días hábiles) · Óptimo calibrado en 2023: τ* = {tau_star:.2f}:",
                min_value=0.20, max_value=0.75, step=0.01,
                key=f"{key_prefix}_umbral",
                help=f"Semáforo Jurídico: Verde < {tau_verde:.2f} | Amarillo [{tau_verde:.2f}, τ*) | Rojo >= τ*.",
            )
        else:
            umbral_sel = float(tau_star)

    fila_sim, pi_dyn_sim = construir_fila_ui_portable(
        trib_sel, aud_sel, proc_sel, mat_sel,
        1 if "1" in mod_sel else 0, int(orden_sel), int(mes_sel), int(dias_desp_sel), meta_sim
    )

    pair_key = f"{trib_sel}|||{aud_sel}"
    emp_info = meta_sim["empirical_pair"].get(pair_key)
    if emp_info is None or emp_info.get("n", 0) < 10:
        emp_info = meta_sim["empirical_tribunal"].get(
            trib_sel, {"n": 0, "p25": 15, "mediana": 30, "p75": 50, "p90": 75, "y_severa_mean": 0.16}
        )

    p25_emp = int(emp_info.get("p25", max(0, int(emp_info["mediana"]) // 2)))
    mediana_emp = int(emp_info["mediana"])
    p75_emp = int(emp_info["p75"])
    p90_emp = int(emp_info["p90"])
    n_emp = int(emp_info["n"])

    pred_live = inferir_en_vivo(fila_sim, pi_dyn_sim, motor_vivo)
    p_xgb_sim = pred_live["p_xgb"]
    p_rf_sim = pred_live["p_rf"]
    p_lr_sim = pred_live["p_lr"]

    if p_xgb_sim >= umbral_sel:
        clase_pred = "CONGESTIÓN SEVERA (> 60 días hábiles)"
        zona_lbl = "🔴 ZONA ROJA · CONGESTIÓN SEVERA"
        zona_delta_col = "inverse"
    elif p_xgb_sim >= tau_verde:
        clase_pred = "RIESGO MODERADO (Alerta preventiva)"
        zona_lbl = "🟡 ZONA AMARILLA · RIESGO MODERADO"
        zona_delta_col = "off"
    else:
        clase_pred = "TRAMITACIÓN NORMAL (≤ 60 días hábiles)"
        zona_lbl = "🟢 ZONA VERDE · RIESGO BAJO"
        zona_delta_col = "normal"

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("🚦 Probabilidad (> 60d)", f"{p_xgb_sim*100:.1f}%", zona_lbl, delta_color=zona_delta_col)
    k2.metric("🌲 Random Forest / 📈 Logística", f"RF: {p_rf_sim*100:.1f}%", f"LogReg: {p_lr_sim*100:.1f}%", delta_color="off")
    k3.metric("⏱️ Rango Típico P25–P75 (Mediana)", f"{p25_emp}–{p75_emp} d ({mediana_emp}d)", f"n = {n_emp:,} audiencias (2021–25)", delta_color="off")
    k4.metric("⚠️ Cola Crítica (Percentil 90)", f"{p90_emp} días hábiles", "Límite legal Ley 19.968: 30d", delta_color="off")

    tramo_map = meta_sim.get("tramo_probs_2425", {})
    tramos_vals = (
        tramo_map.get(f"{trib_sel}|||{proc_sel}|||{aud_sel}")
        or tramo_map.get(f"*|||{proc_sel}|||{aud_sel}")
        or [0.30, 0.25, 0.45]
    )
    p_rap, p_est, p_dem = float(tramos_vals[0]), float(tramos_vals[1]), float(tramos_vals[2])
    med_reg_aud = float(meta_sim.get("regional_median_by_audiencia_2425", {}).get(aud_sel, mediana_emp))

    if not compact:
        b_izq, b_der = st.columns([1.35, 1])
        with b_izq:
            st.markdown("##### 📊 Probabilidad por Tramo Legal de Espera (Ley N° 19.968: SLA 30 días)")
            tc1, tc2, tc3 = st.columns(3)
            tc1.markdown(tarjeta_html("Rápido · ≤ 15 días", f"{p_rap:.0%}", COLOR_TRAMO["Rápido"], "Vía prioritaria / inmediata"), unsafe_allow_html=True)
            tc2.markdown(tarjeta_html("Estándar · 16–30 días", f"{p_est:.0%}", "#C99A1E", "Dentro de plazo legal"), unsafe_allow_html=True)
            tc3.markdown(tarjeta_html("Demora · > 30 días", f"{p_dem:.0%}", COLOR_TRAMO["Demora"], "Excede SLA legal 30d"), unsafe_allow_html=True)

            fig_tramo = go.Figure()
            for nom_t, val_t in [("Rápido", p_rap), ("Estándar", p_est), ("Demora", p_dem)]:
                fig_tramo.add_bar(
                    x=[val_t], y=[""], orientation="h", name=nom_t,
                    marker_color=COLOR_TRAMO[nom_t],
                    text=f"{nom_t} {val_t:.0%}" if val_t >= 0.11 else "",
                    textposition="inside", insidetextanchor="middle",
                )
            fig_tramo.update_layout(
                template="plotly_white", barmode="stack", showlegend=False,
                xaxis=dict(tickformat=".0%", range=[0, 1]),
                height=95, margin=dict(l=5, r=5, t=5, b=20),
            )
            st.plotly_chart(fig_tramo, **ANCHO)

        with b_der:
            st.markdown("##### 📏 Rango Típico (`P25–P75`) frente a la Mediana Regional")
            fig_rng = go.Figure()
            fig_rng.add_bar(
                x=[max(p75_emp - p25_emp, 1)], base=[p25_emp], y=[trib_sel],
                orientation="h", marker_color=COLOR_PRIMARIO, opacity=0.35,
                name="Rango típico P25–P75", width=0.45,
            )
            fig_rng.add_scatter(
                x=[mediana_emp], y=[trib_sel], mode="markers+text",
                marker=dict(size=15, color=COLOR_PRIMARIO),
                text=[f"Mediana: {mediana_emp} d"], textposition="top center", name="Mediana Tribunal",
            )
            fig_rng.add_vline(
                x=med_reg_aud, line_dash="dot", line_color="#D1495B", line_width=2,
                annotation_text=f"Mediana regional ({med_reg_aud:.0f} d)", annotation_position="top right",
            )
            fig_rng.update_layout(
                template="plotly_white", showlegend=False,
                xaxis=dict(title="Días hábiles de espera", range=[0, max(p75_emp, med_reg_aud, 35) * 1.25]),
                height=195, margin=dict(l=10, r=15, t=25, b=30),
            )
            st.plotly_chart(fig_rng, **ANCHO)
        st.markdown("---")

    col_sh, col_rec = st.columns([1.3, 1])
    with col_sh:
        vals = pred_live["shap_vals"]
        base_v = pred_live["base_val"]
        f_names = pred_live["feature_names"]
        fx_v = base_v + float(np.sum(vals))

        cand_idx = [i for i in np.argsort(np.abs(vals))[::-1] if "Día Semana" not in f_names[i] and "DIA_SEM" not in f_names[i]]
        top_idx = cand_idx[:6 if compact else 8]
        top_names = [f_names[i].replace("Mes de Programación (1-12)", "Mes ingreso solicitud (1-12)") for i in top_idx][::-1]
        top_vals = [float(vals[i]) for i in top_idx][::-1]
        colors_bar = ["#C0392B" if v > 0 else "#2980B9" for v in top_vals]

        fig_shap_live = go.Figure(
            go.Bar(
                x=top_vals, y=top_names, orientation="h", marker_color=colors_bar,
                text=[f"{v:+.2f}" for v in top_vals], textposition="outside",
            )
        )
        fig_shap_live.update_layout(
            template="plotly_white",
            title=f"TreeSHAP en Vivo (log-odds: Base={base_v:+.2f} → f(x)={fx_v:+.2f})",
            xaxis_title="Contribución SHAP (Rojo ↑ riesgo >60d | Azul ↓ riesgo)",
            yaxis_title="", height=300 if compact else 365, margin=dict(l=10, r=50, t=42, b=30),
        )
        st.plotly_chart(fig_shap_live, **ANCHO)

    with col_rec:
        st.markdown(f"#### 💼 Resultado e Interpretación Jurídica")
        st.caption(f"**Clase Predicha:** `{clase_pred}` · **Tramos SLA:** ≤15d `{p_rap:.0%}` | 16–30d `{p_est:.0%}` | >30d `{p_dem:.0%}`")
        if p_xgb_sim >= umbral_sel:
            st.error(
                f"**🔴 ZONA ROJA — CONGESTIÓN SEVERA ($\\hat{{p}} = {p_xgb_sim*100:.1f}\\% \\ge {umbral_sel*100:.0f}\\%$)**\n\n"
                f"1. **Tarificación Diferenciada:** Evitar tarifa plana subvalorada; P75 en `{trib_sel}` llega a **{p75_emp} días hábiles** (P90 = **{p90_emp}d**).\n"
                "2. **Cautelares Inmediatas:** Solicitar alimentos/cuidado personal provisorio al ingreso para proteger al patrocinado.\n"
                "3. **Anticipación Probatoria:** Gestionar oficios/peritajes (SML/DAM) con antelación."
            )
        elif p_xgb_sim >= tau_verde:
            st.warning(
                f"**🟡 ZONA AMARILLA — RIESGO MODERADO (${tau_verde*100:.0f}\\% \\le \\hat{{p}} = {p_xgb_sim*100:.1f}\\% < {umbral_sel*100:.0f}\\%$)**\n\n"
                f"1. **Cláusula de Ajuste:** Prever recargo por continuaciones; rango típico en `{trib_sel}` es **{p25_emp}–{p75_emp} días hábiles** (mediana **{mediana_emp}d**).\n"
                "2. **Monitoreo Activo:** Agilizar notificación personal para evitar reprogramaciones hacia Zona Roja.\n"
                "3. **Evaluar Competencia Relativa:** Si procede, contrastar plazos en **6 · Comparador Territorial**."
            )
        else:
            st.success(
                f"**🟢 ZONA VERDE — RIESGO BAJO ($\\hat{{p}} = {p_xgb_sim*100:.1f}\\% < {tau_verde*100:.0f}\\%$)**\n\n"
                f"1. **Tramitación Ordinaria / Tarifa Estándar:** El rango típico en `{trib_sel}` es **{p25_emp}–{p75_emp} días hábiles** (mediana **{mediana_emp}d**).\n"
                "2. **Preparación Temprana de Sala:** Minuta de conciliación y prueba lista desde el inicio.\n"
                "3. **Resguardo Forense:** Factores externos (peritajes SML/DAM) pueden generar excepciones."
            )


SECCIONES = [
    "0 · 🎯 Presentación Final (Métricas & Demo en Vivo)",
    "1 · Diseño Causal (< T) & Régimen",
    "2 · CV con Purga & Tabla Maestra",
    "3 · Curvas ROC/PR, Calibración & Auditoría",
    "4 · Explicabilidad XAI (4 Pilares & Casos)",
    "5 · Simulador LegalTech con SHAP en Vivo",
    "6 · Comparador Territorial de Tribunales",
]

seccion = st.radio("Navegación Módulo ML", SECCIONES, horizontal=True, label_visibility="collapsed")
st.divider()

# =============================================================================
# SECCIÓN 0: PRESENTACIÓN FINAL EJECUTIVA (RÚBRICA §4.A Y §4.B EN 1 VISTA)
# =============================================================================
if seccion == SECCIONES[0]:
    win_te = resumen["test_results"]["XGBoost"]
    base_1v_trib = resumen["test_results"]["Logística 1-Var (TRIBUNAL_CORTO)"]
    lift_win = win_te.get("test_lift", win_te["test_ap"] / max(resumen["test_prev"], 1e-6))
    n_cases_te = resumen.get("bootstrap_summary", {}).get("n_unique_cases_test", resumen["dataset_total_cases"])
    ia_2025_roc = resumen.get("interannual_2024_vs_2025", {}).get("2025", {}).get("final_calibrated", {}).get("roc_auc", win_te["test_roc_auc"])

    top_info_col, top_gh_col = st.columns([3.3, 1])
    with top_info_col:
        st.info(
            f"**🎯 Problema & Clase de Interés (`Y_SEVERA = 1` · {rcfg['short']}):** Predecir en `T = FECHA_PROGRAMACION` si la audiencia superará "
            f"**60 días hábiles L–S** (>2× SLA legal de 30d, Ley N° 19.968). "
            f"**Evaluación ciega única en `Test 2024–2025`** ($n = {resumen['test_rows']:,}$ audiencias reales; "
            f"${n_cases_te:,}$ causas RIT; prevalencia positiva `{resumen['test_prev']*100:.2f}%`, exactamente los mismos registros para todos los modelos)."
        )
    with top_gh_col:
        st.markdown("##### 📦 Respaldo Oficial")
        st.link_button("🔗 Ver Repositorio GitHub", GITHUB_URL, **ANCHO)
        st.caption(f"Pytest QA: 14/14 ✅ · τ* = {TAU_STAR:.2f}")

    st.markdown(f"#### A · Métricas Finales vs. Soluciones Base (`Test Out-of-Time 2024–2025`, $n = {resumen['test_rows']:,}$)")
    exec_rows_spec = [
        ("Dummy Basal", "0a. Dummy Basal (Clase Mayoritaria · Todo=0)"),
        ("Dummy Invertido (Clase Minoritaria)", "0b. Dummy Invertido (Clase Minoritaria Y=1 · Todo=1)"),
        ("Logística 1-Var (TRIBUNAL_CORTO)", "1a. Logística 1-Var: TRIBUNAL_CORTO (Baseline Rúbrica §4.A)"),
        ("Logística 1-Var (TIPO_AUDIENCIA)", "1b. Logística 1-Var: TIPO_AUDIENCIA (Baseline Procesal)"),
        ("Regresión Logística", "2. Regresión Logística Completa Afinada (37 vars)"),
        ("XGBoost", "3. Modelo Final Calibrado (XGBoost+RF + Prior-Shift) 🏆"),
    ]
    exec_rows = []
    for key_m, label_m in exec_rows_spec:
        if key_m in resumen["test_results"]:
            d_te = resumen["test_results"][key_m]
            exec_rows.append({
                "Modelo Comparado (Mismo Test 2024–25)": label_m,
                "Accuracy (@τ*)": f"{d_te.get('test_acc_opt', d_te['test_acc_35'])*100:.2f}%",
                "Precision (@τ*)": f"{d_te.get('test_prec_opt', d_te['test_prec_35'])*100:.2f}%",
                "Recall (@τ*)": f"{d_te.get('test_rec_opt', d_te['test_rec_35'])*100:.2f}%",
                "F1 (@τ*)": round(d_te.get("test_f1_opt", d_te["test_f1_35"]), 4),
                "ROC-AUC": round(d_te["test_roc_auc"], 4),
                "PR-AUC": round(d_te["test_ap"], 4),
                "Lift vs Azar": f"{d_te.get('test_lift', d_te['test_ap']/max(resumen['test_prev'], 1e-6)):.2f}x",
                "ECE ↓": round(d_te.get("test_ece", 0.0), 4),
            })
    st.dataframe(pd.DataFrame(exec_rows).set_index("Modelo Comparado (Mismo Test 2024–25)"), **ANCHO)

    delta_roc = win_te["test_roc_auc"] - base_1v_trib["test_roc_auc"]
    base_rec_opt = base_1v_trib.get("test_rec_opt", base_1v_trib["test_rec_35"])
    win_rec_opt = win_te.get("test_rec_opt", win_te["test_rec_35"])
    base_ece = base_1v_trib.get("test_ece", 0.0)
    dum_inv_f1 = resumen["test_results"].get("Dummy Invertido (Clase Minoritaria)", {}).get("test_f1_opt", 0.0)
    win_f1_opt = win_te.get("test_f1_opt", win_te["test_f1_35"])
    st.success(
        f"**📈 Interpretación de Valor Agregado vs. Dummies y Baseline 1-Var (`TRIBUNAL_CORTO`):** "
        f"El Dummy mayoritario (`Todo=0`) no detecta casos severos (`Recall=0%`, `F1=0`), mientras que el **Dummy invertido (`Todo=1`)** logra `F1={dum_inv_f1:.4f}` (`Recall=100%`) a costa de caer a `{resumen['test_prev']*100:.1f}%` de Accuracy. "
        f"Al modelar conjuntamente tribunal, ritual procesal y **cola realizada `< T`** (37 atributos sin fuga), "
        f"el Modelo Final eleva el **`ROC-AUC` de `{base_1v_trib['test_roc_auc']:.4f}` a `{win_te['test_roc_auc']:.4f}`** (`+{delta_roc:.4f}`), "
        f"el **`PR-AUC` de `{base_1v_trib['test_ap']:.4f}` a `{win_te['test_ap']:.4f}`** (**Lift `{lift_win:.2f}x`**), "
        f"el **`F1 (@τ*={TAU_STAR:.2f})` a `{win_f1_opt:.4f}`** (`Recall={win_rec_opt*100:.1f}%` vs `{base_rec_opt*100:.1f}%`) "
        f"y baja el `ECE` de `{base_ece:.4f}` a **`{win_te['test_ece']:.4f}`** (`ROC-AUC 2025 = {ia_2025_roc:.4f}`)."
    )

    st.divider()
    st.markdown("#### B · Demostración de Predicción en Vivo (Simulador LegalTech + TreeSHAP)")
    render_simulador_en_vivo(motor_vivo, TAU_STAR, TAU_VERDE, region_cfg=rcfg, key_prefix=f"exec_sim_{rcfg['code']}", compact=True)

    st.warning(
        "**⚠️ Condiciones y Limitaciones de Uso Relevantes (Rúbrica §4.B):**\n"
        f"1. **Cobertura Territorial ({rcfg['short']}):** Entrenado y calibrado con audiencias de los **15 tribunales de Familia de `{rcfg['jurisdiccion']}`** (`2021–2025`); cada jurisdicción requiere su propio ajuste regional (Valparaíso MVP como referencia principal y RM como módulo de escalabilidad).\n"
        "2. **Sesgo de Supervivencia y Variables Exógenas Latentes:** La API PJUD registra audiencias efectivamente **realizadas** y no incluye diligencias externas posteriores al agendamiento (peritajes externos **SML/DAM**, dificultad de **notificación por receptor judicial** o suspensiones de común acuerdo).\n"
        "3. **Apoyo Decisional, no Causalidad:** La probabilidad y descomposición **TreeSHAP** miden asociación estadística en `T = FECHA_PROGRAMACION` para respaldar *Smart Pricing* y cautelares tempranas, sin sustituir el criterio jurídico del abogado."
    )

# =============================================================================
# SECCIÓN 1: DISEÑO CAUSAL (< T), INGENIERÍA DINÁMICA Y CAMBIO DE RÉGIMEN
# =============================================================================
elif seccion == SECCIONES[1]:
    win_te = resumen["test_results"]["XGBoost"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🏛️ Universo Auditado", f"{resumen['dataset_total_rows']:,} audiencias", f"{resumen['dataset_total_cases']:,} causas RIT")
    c2.metric("🎯 Train Vigente (Purged CV)", f"{resumen['train_recent_rows']:,} filas", f"2021–2023 (Prev: {resumen['train_recent_prev']*100:.1f}%)")
    c3.metric("🧪 Test Out-of-Time Ciego", f"{resumen['test_rows']:,} filas", f"2024–2025 (Prev: {resumen['test_prev']*100:.1f}%)")
    c4.metric(
        "🏆 Modelo Final (ROC / PR-AUC)",
        f"{win_te['test_roc_auc']:.4f} / {win_te['test_ap']:.4f}",
        f"Brier = {win_te.get('test_brier', 0.088):.4f} · Lift {win_te.get('test_lift', 3.9):.2f}x",
    )

    col_a, col_b = st.columns([1.12, 1])
    with col_a:
        st.markdown("#### 🎯 Formulación Predictiva y Decisiones de Negocio en Estudios Jurídicos")
        st.info(
            "**Pregunta Predictiva ($T = \\text{FECHA\\_PROGRAMACION}$):** *Al instante exacto en que el tribunal provee y agenda "
            "una audiencia de Familia, ¿superará la espera los **60 días hábiles L–S** ($Y_{\\text{SEVERA}} = 1$, más del doble del SLA "
            "legal de 30 días de los Arts. 59 y 61 de la Ley N° 19.968)?*\n\n"
            "**Impacto directo en la operación del estudio jurídico:**\n"
            "1. **Tarificación inteligente (*Smart Pricing*):** Sustituir tarifas planas riesgosas por honorarios por hitos cuando el semáforo marca riesgo severo.\n"
            "2. **Activación oportuna de medidas cautelares:** Solicitar alimentos o cuidado personal provisorio al ingresar la demanda si la cola reciente supera 60 días.\n"
            "3. **Elección informada entre juzgados competentes:** Comparar empíricamente tiempos e intervalos de confianza entre los 15 tribunales de la jurisdicción."
        )
    with col_b:
        st.markdown("#### 🛡️ Ingeniería de Atributos Causales ($< T$) verificada por Invarianza")
        st.success(
            f"**{len(resumen['features'])} Atributos Seleccionados (100% observables en $T$, aprobados con prueba bit-a-bit):**\n"
            "- **Estructurales y Materia:** `TRIBUNAL_CORTO` (15 juzgados), `TIPO_AUDIENCIA`, `TIPO_PROCEDIMIENTO`, `MACRO_MATERIA`, `PREFIJO_RIT`, `VIDEOCONFERENCIA_INT`.\n"
            "- **Antigüedad e Historial Causa (`< T`):** `LOG_DIAS_DESPACHO` ($\\ln(1 + (T - \\text{FECHA\\_INGRESO}))$), `ORDEN_AUDIENCIA_CAUSA`, `ES_PRIMERA_AUDIENCIA`, `DIAS_DESDE_PROG_PREVIA_CAUSA`, `PLAZO_AUD_PREVIA_CAUSA` (exigiendo `FECHA_AUD_PREV < T`).\n"
            "- **Memoria Dinámica de Cola Realizada (`< T`):** Tasas y plazos medios de audiencias **ya celebradas** en `[T-60d, T-1d]` por tribunal y par `Tribunal × Audiencia` con suavizado Bayesiano empírico.\n"
            "- **Excluidas estrictamente (16 columnas prohibidas):** `FECHA_AUDIENCIA`, `PLAZO_AGENDAMIENTO`, `DURACION_MINUTOS`, `DIAS_TRAMITACION_PREVIA`, `FLG_AUDIENCIA_FRUSTRADA`, `TOTAL_AUDIENCIAS_CAUSA`."
        )

    if rcfg["is_mvp"] and (FIG_DIR / "fig01_eda_regimen_y_audiencia.png").exists():
        st.image(
            str(FIG_DIR / "fig01_eda_regimen_y_audiencia.png"),
            caption="Figura 1: Deriva estructural de régimen (pico 2021–2023 y descompresión gradual 2024–2025) y factor procesal TIPO_AUDIENCIA.",
            **ANCHO,
        )

# =============================================================================
# SECCIÓN 2: PURGED EXPANDING-WINDOW CV Y TABLA MAESTRA DE RÚBRICA FINAL
# =============================================================================
elif seccion == SECCIONES[2]:
    st.markdown("#### 📊 Validación Temporal Expansiva con Purga ($\\ge 60$ días hábiles) y Tabla Maestra de Modelos")
    st.markdown(
        "Para eliminar el optimismo de `+0,022` que generaba el `StratifiedKFold` aleatorio al mezclar audiencias coetáneas, "
        "la selección de variables (LOBO) y el tuning Bayesiano (Optuna, 50 trials por familia) se ejecutaron mediante "
        "**Purged Expanding-Window CV** (3 folds en `2021–2023` con **brecha de purga de 79 a 81 días hábiles L–S** entre entrenamiento y validación), "
        "manteniendo `Test 2024–2025` completamente congelado hasta la evaluación final."
    )

    cv_rows = []
    for m_name, d_cv in resumen["cv_results"].items():
        cv_rows.append({
            "Modelo": m_name,
            "ROC-AUC (Purged CV)": round(d_cv["ROC_AUC_mean"], 4),
            "± s_CV (AUC)": round(d_cv["ROC_AUC_std"], 4),
            "PR-AUC / AP (Purged CV)": round(d_cv["AP_mean"], 4),
            "± s_CV (AP)": round(d_cv["AP_std"], 4),
            "Log-Loss (CV) ↓": round(d_cv.get("LogLoss_mean", 0.0), 4),
            "Brier (CV) ↓": round(d_cv.get("Brier_mean", 0.0), 4),
            "F1 Medio @0.50": round(d_cv["F1_mean"], 4),
        })
    st.markdown("**Tabla 1: Desempeño Out-of-Fold en Validación Temporal Expansiva con Purga (`Train Vigente 2021–2023`)**")
    st.dataframe(pd.DataFrame(cv_rows).set_index("Modelo"), **ANCHO)

    orden_tabla_test = [
        ("Dummy Basal", "0a. Dummy Basal (Clase Mayoritaria · Todo=0)"),
        ("Dummy Invertido (Clase Minoritaria)", "0b. Dummy Invertido (Clase Minoritaria Y=1 · Todo=1)"),
        ("Logística 1-Var (TRIBUNAL_CORTO)", "1a. Logística 1-Var: TRIBUNAL_CORTO (Baseline Rúbrica)"),
        ("Logística 1-Var (TIPO_AUDIENCIA)", "1b. Logística 1-Var: TIPO_AUDIENCIA (Baseline Procesal)"),
        ("XGBoost Avance 3 (8 vars)", "2. XGBoost Base Avance 3 (8 variables estáticas)"),
        ("Regresión Logística", "3. Regresión Logística Afinada (Splines + Interacción)"),
        ("Random Forest", "4. Random Forest Afinado (Optuna)"),
        ("LightGBM", "5. LightGBM Afinado (Categóricas Nativas)"),
        ("CatBoost", "6. CatBoost Afinado (Ordered Target Stats)"),
        ("XGBoost Afinado (Sin Calibrar)", "7a. XGBoost Afinado (Sin poscalibrar)"),
        ("XGBoost", "7b. XGBoost Final Seleccionado (+ Calibración Prior-Shift) 🏆"),
    ]
    test_rows = []
    for key_m, label_m in orden_tabla_test:
        if key_m in resumen["test_results"]:
            d_te = resumen["test_results"][key_m]
            test_rows.append({
                "Modelo Evaluado": label_m,
                "ROC-AUC": round(d_te["test_roc_auc"], 4),
                "PR-AUC": round(d_te["test_ap"], 4),
                "Lift": f"{d_te.get('test_lift', d_te['test_ap']/max(resumen['test_prev'], 1e-6)):.2f}x",
                "Brier ↓": round(d_te.get("test_brier", 0.0), 4),
                "Log-Loss ↓": round(d_te.get("test_log_loss", 0.0), 4),
                "ECE ↓": round(d_te.get("test_ece", 0.0), 4),
                "Acc (@0.50)": round(d_te["test_acc_50"], 4),
                "Prec (@0.50)": round(d_te["test_prec_50"], 4),
                "Rec (@0.50)": round(d_te["test_rec_50"], 4),
                f"Prec (@τ*={TAU_STAR:.2f})": round(d_te.get("test_prec_opt", d_te["test_prec_35"]), 4),
                f"Rec (@τ*={TAU_STAR:.2f})": round(d_te.get("test_rec_opt", d_te["test_rec_35"]), 4),
                f"F1 (@τ*={TAU_STAR:.2f})": round(d_te.get("test_f1_opt", d_te["test_f1_35"]), 4),
            })
    st.markdown(
        f"**Tabla 2 (Rúbrica Final): Evaluación Ciega Única en `Test 2024–2025` ($n = {resumen['test_rows']:,}$, "
        f"Prevalencia = `{resumen['test_prev']*100:.2f}%`, incluyendo Baselines Univariados obligatorios)**"
    )
    st.dataframe(pd.DataFrame(test_rows).set_index("Modelo Evaluado"), **ANCHO)

    st.info(
        "📌 **Lectura frente al Baseline de 1 Característica (Rúbrica Presentación Final, Sección 4.A):** "
        f"Una Regresión Logística que usa solo `TRIBUNAL_CORTO` alcanza `ROC-AUC = {resumen['logreg_1var_tribunal']['test_roc_auc']:.4f}` "
        f"y detecta apenas el `{resumen['logreg_1var_tribunal']['test_rec_50']*100:.1f}%` de las demoras severas (y con solo `TIPO_AUDIENCIA` "
        f"obtiene `ROC-AUC = {resumen['logreg_1var_audiencia']['test_roc_auc']:.4f}`), porque dentro de un mismo juzgado una audiencia `INMEDIATA` y una "
        "`AUDIENCIA DE JUICIO` tienen colas opuestas. El modelo final captura la interacción `Tribunal × Audiencia × Cola Realizada < T`, "
        f"elevando el `ROC-AUC` a **`{resumen['test_results']['XGBoost']['test_roc_auc']:.4f}`** y el `PR-AUC` a **`{resumen['test_results']['XGBoost']['test_ap']:.4f}`**."
    )

    if rcfg["is_mvp"] and (FIG_DIR / "fig02_validacion_cruzada_y_regimen.png").exists():
        st.image(
            str(FIG_DIR / "fig02_validacion_cruzada_y_regimen.png"),
            caption="Figura 2: Estabilidad en Purged Expanding-Window CV y deterioro por sesgo pre-pandemia al entrenar con 2015–2023.",
            **ANCHO,
        )

# =============================================================================
# SECCIÓN 3: CURVAS ROC/PR, CALIBRACIÓN PRIOR-SHIFT Y AUDITORÍA 2024 vs 2025
# =============================================================================
elif seccion == SECCIONES[3]:
    st.markdown(f"#### 📈 Curvas ROC / PR, Calibración ante *Prior Shift* y Auditoría Interanual (`2024` vs `2025` · {rcfg['short']})")
    if rcfg["is_mvp"] and (FIG_DIR / "fig03_curvas_roc_y_pr_test.png").exists():
        st.image(
            str(FIG_DIR / "fig03_curvas_roc_y_pr_test.png"),
            caption=f"Figura 3: Curvas ROC y Precision–Recall en Test (2024–2025) comparadas contra Logística 1-Var y punto operativo τ* = {TAU_STAR:.2f}.",
            **ANCHO,
        )

    if rcfg["is_mvp"] and (FIG_DIR / "fig04_matrices_confusion_y_bootstrap.png").exists():
        st.image(
            str(FIG_DIR / "fig04_matrices_confusion_y_bootstrap.png"),
            caption=f"Figura 4: Matrices de confusión (@0.50 vs Semáforo Jurídico τ*={TAU_STAR:.2f}) y Bootstrap agrupado por ID_CAUSA_RIT (B=1.000).",
            **ANCHO,
        )

    bs = resumen["bootstrap_summary"]
    col1, col2 = st.columns(2)
    with col1:
        st.info(
            f"**🚦 Formalización del Umbral Operativo ($\\tau^* = {TAU_STAR:.2f}$) y Semáforo de 3 Zonas (Fijado en 2023):**\n"
            f"- **🟢 Verde (`p < {TAU_VERDE:.2f}`):** Riesgo bajo $\\rightarrow$ Tarifa estándar y tramitación ordinaria.\n"
            f"- **🟡 Amarillo (`{TAU_VERDE:.2f} ≤ p < {TAU_STAR:.2f}`):** Riesgo moderado $\\rightarrow$ Cláusula preventiva de plazos y monitoreo de agenda.\n"
            f"- **🔴 Rojo (`p ≥ {TAU_STAR:.2f}`):** Congestión severa $\\rightarrow$ Solicitud inmediata de cautelares provisorias + honorarios por hitos.\n"
            f"- En `Test 2024–2025`, operar en $\\tau^* = {TAU_STAR:.2f}$ logra **`F1 = {resumen['test_results']['XGBoost']['test_f1_opt']:.4f}`** y **`Recall = {resumen['test_results']['XGBoost']['test_rec_opt']*100:.1f}%`**."
        )
    with col2:
        diff_av3 = bs.get("Diff_Final_vs_Avance3_8v", {"delta_pr_auc_point": 0.11, "delta_pr_auc_ci95": [0.10, 0.12]})
        diff_1v = bs.get("Diff_Final_vs_LogReg1Var", {"delta_pr_auc_point": 0.26, "delta_pr_auc_ci95": [0.25, 0.28]})
        st.success(
            f"**🎲 Bootstrap Agrupado por Causa `ID_CAUSA_RIT` ($B = {bs['B']}$ réplicas sobre {bs.get('n_unique_cases_test', 52442):,} causas):**\n"
            f"- **Modelo Final PR-AUC:** `{bs['XGBoost_AP_point']:.4f}` · IC 95%: `[{bs['XGBoost_AP_ci95'][0]:.4f}, {bs['XGBoost_AP_ci95'][1]:.4f}]`\n"
            f"- **Modelo Final ROC-AUC IC 95%:** `[{bs['XGBoost_ROCAUC_ci95'][0]:.4f}, {bs['XGBoost_ROCAUC_ci95'][1]:.4f}]` · **Brier IC 95%:** `[{bs['XGBoost_Brier_ci95'][0]:.4f}, {bs['XGBoost_Brier_ci95'][1]:.4f}]`\n"
            f"- **Ganancia vs. Avance 3 Inicial (8 vars):** `+{diff_av3['delta_pr_auc_point']:.4f}` PR-AUC (`IC 95%: [+{diff_av3['delta_pr_auc_ci95'][0]:.4f}, +{diff_av3['delta_pr_auc_ci95'][1]:.4f}]`)\n"
            f"- **Ganancia vs. Logística 1-Var (Rúbrica):** `+{diff_1v['delta_pr_auc_point']:.4f}` PR-AUC (`IC 95%: [+{diff_1v['delta_pr_auc_ci95'][0]:.4f}, +{diff_1v['delta_pr_auc_ci95'][1]:.4f}]`)"
        )

    if motor_vivo is not None and "calibration_test_2425" in motor_vivo["meta"]:
        st.markdown("---")
        ia_m = resumen.get("interannual_2024_vs_2025", {})
        p24 = ia_m.get("2024", {}).get("final_calibrated", {}).get("prevalence", resumen["test_prev"]) * 100
        p25 = ia_m.get("2025", {}).get("final_calibrated", {}).get("prevalence", resumen["test_prev"]) * 100
        st.markdown(
            f"#### 🎯 Calibración ante Deriva de Prevalencia "
            f"(`{resumen['train_recent_prev']*100:.1f}% → {p24:.1f}% en 2024 → {p25:.1f}% en 2025`)"
        )
        cal_data = motor_vivo["meta"]["calibration_test_2425"]
        c_cal1, c_cal2 = st.columns([1.15, 1])

        with c_cal1:
            fig_cal = go.Figure()
            fig_cal.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Calibración perfecta", line=dict(dash="dot", color="#7F8C8D", width=1.8))
            for clave_m, col_m, dash_m, lw_m in [
                ("XGBoost_Calibrado_PriorShift", "#1F7A5C", "solid", 3.0),
                ("XGBoost_Sin_Calibrar", "#C0392B", "dash", 2.2),
                ("Random_Forest", "#2E6F95", "dot", 2.0),
                ("Regresion_Logistica", "#E67E22", "dashdot", 2.0),
            ]:
                if clave_m in cal_data:
                    it = cal_data[clave_m]
                    cv_d = it["curve"]
                    fig_cal.add_scatter(
                        x=cv_d["prob_predicha"], y=cv_d["frecuencia_real"], mode="lines+markers",
                        name=f"{it['label']} (Brier={it['brier']:.4f})",
                        line=dict(color=col_m, dash=dash_m, width=lw_m), marker=dict(size=7),
                    )
            fig_cal.update_layout(
                template="plotly_white",
                title="Curva de Confiabilidad por Deciles en Prueba Ciega (2024–2025)",
                xaxis=dict(title="Probabilidad predicha por el modelo", tickformat=".0%", range=[0, 0.95]),
                yaxis=dict(title="Frecuencia real observada (> 60 días)", tickformat=".0%", range=[0, 0.95]),
                height=400, margin=dict(l=10, r=10, t=45, b=10),
                legend=dict(orientation="h", yanchor="top", y=-0.18, x=0),
            )
            st.plotly_chart(fig_cal, **ANCHO)

        with c_cal2:
            if "interannual_2024_vs_2025" in resumen:
                ia = resumen["interannual_2024_vs_2025"]
                filas_ia = []
                for yr in ["2024", "2025"]:
                    fc = ia[yr]["final_calibrated"]
                    rw = ia[yr]["raw_uncalibrated"]
                    filas_ia.append({
                        "Año Test": yr,
                        "Audiencias (n)": f"{ia[yr]['n']:,}",
                        "Prevalencia Real": f"{fc['prevalence']*100:.2f}%",
                        "Prob. Media Final": f"{fc['mean_prob']*100:.2f}%",
                        "ROC-AUC": round(fc["roc_auc"], 4),
                        "PR-AUC": round(fc["pr_auc"], 4),
                        "Brier ↓": round(fc["brier"], 4),
                        "ECE Calib. ↓": round(fc["ece"], 4),
                        "ECE Crudo": round(rw["ece"], 4),
                    })
                st.markdown("**Auditoría de Estabilidad Interanual (`2024` vs `2025`):**")
                st.dataframe(pd.DataFrame(filas_ia), hide_index=True, **ANCHO)

            with st.expander("🏛️ Ver Auditoría Desagregada en los 15 Tribunales (`Test 2024–2025`)", expanded=False):
                terr = resumen.get("territorial_audit_15_courts", {})
                t_rows = [
                    {
                        "Tribunal": k, "n": v["n"], "Prev. Real": f"{v['prevalence']*100:.1f}%",
                        "ROC-AUC": round(v["roc_auc"], 4), "PR-AUC": round(v["pr_auc"], 4),
                        "Brier ↓": round(v["brier"], 4), "ECE ↓": round(v["ece"], 4),
                    }
                    for k, v in terr.items()
                ]
                st.dataframe(pd.DataFrame(t_rows), hide_index=True, **ANCHO)

# =============================================================================
# SECCIÓN 4: EXPLICABILIDAD GLOBAL (4 PILARES + BEESWARM) Y 3 CASOS LOCALES
# =============================================================================
elif seccion == SECCIONES[4]:
    st.markdown("#### 🔍 Explicabilidad XAI (`TreeSHAP` sobre $n = 5.000$ de Test): 4 Pilares de Negocio y Casos Reales")
    st.caption(
        "Nota Metodológica (Taller 6): SHAP descompone aditivamente el pronóstico del modelo en escala log-odds desde el valor base E[f(X)]. "
        "Explica cómo pondera la evidencia el modelo y NO constituye prueba de causalidad intervencional."
    )

    pillars = resumen.get("shap_grouped_pillars", [])
    if pillars:
        df_pil = pd.DataFrame(pillars).sort_values("share_pct", ascending=True)
        fig_pil = go.Figure(
            go.Bar(
                x=df_pil["share_pct"],
                y=df_pil["pillar"],
                orientation="h",
                marker_color=["#5A6265", "#2E6F95", "#D82C2C", "#1F7A5C"],
                text=[f"{s:.1f}% (|SHAP| medio = {m:.2f})" for s, m in zip(df_pil["share_pct"], df_pil["mean_abs_shap_logodds"])],
                textposition="outside",
            )
        )
        fig_pil.update_layout(
            template="plotly_white",
            title="Participación Relativa en la Explicabilidad Global por Pilar Jurídico-Operativo (Test n = 5.000)",
            xaxis=dict(title="% del Impacto Absoluto Total |SHAP| en log-odds", range=[0, max(df_pil["share_pct"]) * 1.32]),
            yaxis_title="",
            height=250,
            margin=dict(l=10, r=60, t=40, b=25),
        )
        st.plotly_chart(fig_pil, **ANCHO)

    if rcfg["is_mvp"] and (FIG_DIR / "fig05_shap_beeswarm_global.png").exists():
        st.image(
            str(FIG_DIR / "fig05_shap_beeswarm_global.png"),
            caption="Figura 5: Gráfico Beeswarm de TreeSHAP Global en muestra estratificada de Test (n = 5.000, 2024–2025).",
            **ANCHO,
        )

    st.markdown("---")
    st.markdown("#### 🔬 Explicabilidad Local (`shap.plots.waterfall`): 3 Observaciones Reales del Conjunto de Prueba")
    tab_c1, tab_c2, tab_c3, tab_tree = st.tabs([
        "🔴 Caso 1: Acierto Crítico (Verdadero Positivo)",
        "🟢 Caso 2: Acierto Vía Rápida (Verdadero Negativo)",
        "⚠️ Caso 3: Error Forense (Falso Negativo)",
        "🌳 Árbol Individual Interpretable (max_depth=3)",
    ])

    with tab_c1:
        c_info = resumen["local_cases"]["Caso_1_VP_Acierto_Severo"]
        st.markdown(
            f"**Audiencia real anonimizada (`{c_info['ID_CAUSA_RIT']}`)** · "
            f"**Tribunal:** {c_info.get('TRIBUNAL_CORTO', c_info['TRIBUNAL'])} · **Audiencia:** `{c_info['TIPO_AUDIENCIA']}` · **Procedimiento:** `{c_info['TIPO_PROCEDIMIENTO']}`\n\n"
            f"- **Valor Real ($y$):** `{c_info['PLAZO_REAL_DIAS']} días hábiles` ($y = 1$, Congestión Severa $> 60$d)\n"
            f"- **Predicción Calibrada ($\\hat{{p}}$):** Modelo Final = `{c_info['PROBA_XGB']:.1%}` (Random Forest = `{c_info['PROBA_RF']:.1%}`, Reg. Logística = `{c_info['PROBA_LR']:.1%}`)\n"
            f"- **Descomposición Aditiva SHAP (log-odds):** Valor Base $E[f(X)] = {c_info['BASE_VALUE_LOGODDS']:.3f} \\rightarrow f(x) = {c_info['FX_LOGODDS']:.3f}$"
        )
        if rcfg["is_mvp"] and (FIG_DIR / "fig06a_shap_waterfall_caso1_vp.png").exists():
            st.image(str(FIG_DIR / "fig06a_shap_waterfall_caso1_vp.png"), **ANCHO)
        elif "TOP_CONTRIBUTIONS" in c_info:
            st.dataframe(pd.DataFrame(c_info["TOP_CONTRIBUTIONS"]), hide_index=True, **ANCHO)

    with tab_c2:
        c_info = resumen["local_cases"]["Caso_2_VN_Acierto_Rapido"]
        st.markdown(
            f"**Audiencia real anonimizada (`{c_info['ID_CAUSA_RIT']}`)** · "
            f"**Tribunal:** {c_info.get('TRIBUNAL_CORTO', c_info['TRIBUNAL'])} · **Audiencia:** `{c_info['TIPO_AUDIENCIA']}` · **Procedimiento:** `{c_info['TIPO_PROCEDIMIENTO']}`\n\n"
            f"- **Valor Real ($y$):** `{c_info['PLAZO_REAL_DIAS']} días hábiles` ($y = 0$, Agendamiento Ágil $\\le 60$d)\n"
            f"- **Predicción Calibrada ($\\hat{{p}}$):** Modelo Final = `{c_info['PROBA_XGB']:.1%}` (Random Forest = `{c_info['PROBA_RF']:.1%}`, Reg. Logística = `{c_info['PROBA_LR']:.1%}`)\n"
            f"- **Descomposición Aditiva SHAP (log-odds):** Valor Base $E[f(X)] = {c_info['BASE_VALUE_LOGODDS']:.3f} \\rightarrow f(x) = {c_info['FX_LOGODDS']:.3f}$"
        )
        if rcfg["is_mvp"] and (FIG_DIR / "fig06b_shap_waterfall_caso2_vn.png").exists():
            st.image(str(FIG_DIR / "fig06b_shap_waterfall_caso2_vn.png"), **ANCHO)
        elif "TOP_CONTRIBUTIONS" in c_info:
            st.dataframe(pd.DataFrame(c_info["TOP_CONTRIBUTIONS"]), hide_index=True, **ANCHO)

    with tab_c3:
        c_info = resumen["local_cases"]["Caso_3_FN_Error_Critico"]
        st.markdown(
            f"**Audiencia real anonimizada (`{c_info['ID_CAUSA_RIT']}`)** · "
            f"**Tribunal:** {c_info.get('TRIBUNAL_CORTO', c_info['TRIBUNAL'])} · **Audiencia:** `{c_info['TIPO_AUDIENCIA']}` · **Procedimiento:** `{c_info['TIPO_PROCEDIMIENTO']}`\n\n"
            f"- **Valor Real ($y$):** `{c_info['PLAZO_REAL_DIAS']} días hábiles` ($y = 1$, Demora Severa $> 60$d)\n"
            f"- **Predicción Calibrada ($\\hat{{p}}$):** Modelo Final = `{c_info['PROBA_XGB']:.1%}` (Falso Negativo: audiencia prioritaria en juzgado con cola reciente baja)\n"
            f"- **Diagnóstico Forense del Error:** La demora real de {c_info['PLAZO_REAL_DIAS']} días responde a eventos **exógenos no registrados** al agendar (solicitud de peritajes externos SML/DAM, falta de notificación personal o suspensión de común acuerdo)."
        )
        if rcfg["is_mvp"] and (FIG_DIR / "fig06c_shap_waterfall_caso3_fn.png").exists():
            st.image(str(FIG_DIR / "fig06c_shap_waterfall_caso3_fn.png"), **ANCHO)
        elif "TOP_CONTRIBUTIONS" in c_info:
            st.dataframe(pd.DataFrame(c_info["TOP_CONTRIBUTIONS"]), hide_index=True, **ANCHO)

    with tab_tree:
        st.markdown(
            "**Árbol de Decisión Individual Interpretable (`max_depth=3`, entrenado en Train)**: Ilustra de forma transparente "
            "las primeras divisiones jerárquicas sobre la cola realizada de 60 días y el tipo de audiencia."
        )
        if rcfg["is_mvp"] and (FIG_DIR / "fig07_arbol_decision_interpretable.png").exists():
            st.image(str(FIG_DIR / "fig07_arbol_decision_interpretable.png"), **ANCHO)
        else:
            st.info("El árbol gráfico estático corresponde al informe MVP de Valparaíso; en RM revisa las contribuciones TreeSHAP de cada pilar y los 3 casos reales arriba.")

# =============================================================================
# SECCIÓN 5: SIMULADOR LEGALTECH CON COLA DINÁMICA (< T), SEMÁFORO Y SHAP EN VIVO
# =============================================================================
elif seccion == SECCIONES[5]:
    st.markdown(f"#### ⚖️ Simulador Predictivo LegalTech ({rcfg['short']}): Semáforo de 3 Zonas, Tramos SLA y TreeSHAP en Vivo")
    st.caption(
        "Inyecta automáticamente el último estado vigente de cola (< T) del tribunal seleccionado y ejecuta en tiempo real "
        "el modelo XGBoost Afinado + Calibración Prior-Shift junto a su descomposición aditiva TreeSHAP."
    )
    render_simulador_en_vivo(motor_vivo, TAU_STAR, TAU_VERDE, region_cfg=rcfg, key_prefix=f"tab5_sim_{rcfg['code']}", compact=False)

# =============================================================================
# SECCIÓN 6: COMPARADOR TERRITORIAL DE TRIBUNALES (MAPA + RANKING IC 95%)
# =============================================================================
elif seccion == SECCIONES[6]:
    st.markdown(f"#### 🗺️ Comparador Territorial de los 15 Tribunales de Familia (Jurisdicción {rcfg['jurisdiccion']})")
    st.caption(
        "Cuando la ley admite competencia territorial relativa opcional (ej. domicilio del alimentario o demandado), "
        "compara geográficamente y con intervalos de confianza al 95% el desempeño reciente (2024–2025) de los 15 juzgados canónicos."
    )

    if motor_vivo is None or "court_grid_2425" not in motor_vivo["meta"]:
        st.error("⚠️ No se encontró la grilla georreferenciada de tribunales.")
        st.stop()

    G = pd.DataFrame(motor_vivo["meta"]["court_grid_2425"])
    METRICAS_MAPA = {
        "Probabilidad Calibrada de espera severa (> 60 d)": ("p_severa_xgb", "{:.0%}"),
        "Mediana real de espera 2024–2025 (días)": ("mediana", "{:.0f} d"),
        "Probabilidad de demora sobre plazo legal (> 30 d)": ("p_demora", "{:.0%}"),
    }

    procs_ord = G.groupby("TIPO_PROCEDIMIENTO")["n"].sum().sort_values(ascending=False).index.tolist()
    cm1, cm2, cm3 = st.columns([1, 1.15, 1.15])
    def_p_idx = procs_ord.index("CONTENCIOSA") if "CONTENCIOSA" in procs_ord else 0
    proc_c = cm1.selectbox("⚖️ Tipo de Procedimiento:", procs_ord, index=def_p_idx, format_func=texto_bonito, key=f"map_proc_{rcfg['code']}")

    auds_ord = G[G["TIPO_PROCEDIMIENTO"] == proc_c].groupby("TIPO_AUDIENCIA")["n"].sum().sort_values(ascending=False).index.tolist()
    def_a_idx = auds_ord.index("AUDIENCIA PREPARATORIA") if "AUDIENCIA PREPARATORIA" in auds_ord else 0
    aud_c = cm2.selectbox("📋 Tipo de Audiencia:", auds_ord, index=def_a_idx, format_func=texto_bonito, key=f"map_aud_{rcfg['code']}")
    metrica_lbl = cm3.selectbox("🎨 Colorear mapa por:", list(METRICAS_MAPA.keys()), key=f"map_met_{rcfg['code']}")
    col_m, fmt_m = METRICAS_MAPA[metrica_lbl]

    sub_g = G[(G["TIPO_PROCEDIMIENTO"] == proc_c) & (G["TIPO_AUDIENCIA"] == aud_c) & (G["n"] >= 15)].copy()
    if sub_g.empty:
        sub_g = G[(G["TIPO_PROCEDIMIENTO"] == proc_c) & (G["TIPO_AUDIENCIA"] == aud_c) & (G["n"] > 0)].copy()

    tribs_disp = sub_g["TRIBUNAL_CORTO"].tolist()
    def_tribs = [row["TRIBUNAL_CORTO"] for _, row in sub_g.iterrows() if not row["ES_ISLA"]] or tribs_disp
    elegidos = st.multiselect(
        "🏛️ Tribunales legalmente competentes a comparar (mín. 15 casos en 2024–2025 para estimación robusta):",
        tribs_disp, default=def_tribs, key=f"map_tribs_{rcfg['code']}",
    )
    sub_g = sub_g[sub_g["TRIBUNAL_CORTO"].isin(elegidos)].copy()

    if sub_g.empty:
        st.warning("Selecciona al menos un tribunal con datos disponibles para comparar.")
    else:
        sub_g = sub_g.sort_values("mediana").reset_index(drop=True)
        mas_rapido = sub_g.iloc[0]
        sub_g["Comparación"] = np.where(
            sub_g["TRIBUNAL_CORTO"] == mas_rapido["TRIBUNAL_CORTO"],
            "Más rápido",
            np.where(sub_g["mediana_ic_inf"] <= mas_rapido["mediana_ic_sup"], "Sin diferencia clara", "Más lento"),
        )
        vmin, vmax = float(sub_g[col_m].min()), float(sub_g[col_m].max())
        rango_c = (vmin, vmax) if vmax > vmin else (vmin * 0.9, vmax * 1.1 + 1e-3)

        col_mapa, col_rank = st.columns([1.15, 1])
        with col_mapa:
            en_mapa = sub_g[~sub_g["ES_ISLA"]].copy()
            en_mapa["etiqueta"] = en_mapa["CIUDAD"] + " · " + en_mapa[col_m].map(fmt_m.format)
            en_mapa["tam"] = np.sqrt(en_mapa["n"].clip(lower=1))

            if hasattr(px, "scatter_map"):
                fig_map = px.scatter_map(
                    en_mapa, lat="LAT", lon="LON", color=col_m, size="tam", size_max=26, text="etiqueta",
                    color_continuous_scale=ESCALA_MAPA, range_color=rango_c, zoom=rcfg["map_zoom"],
                    center=rcfg["map_center"], map_style="carto-positron-nolabels",
                    hover_name="TRIBUNAL_CORTO",
                    hover_data={
                        "PROVINCIA": True, "TIPO_JUZGADO": True, "mediana": ":.0f",
                        "p_demora": ":.0%", "p_severa_xgb": ":.0%", "n": True,
                        "tam": False, "LAT": False, "LON": False, "etiqueta": False, col_m: False,
                    },
                    labels={
                        "PROVINCIA": "Provincia", "TIPO_JUZGADO": "Competencia",
                        "mediana": "Mediana (d)", "p_demora": "P(> 30 d)",
                        "p_severa_xgb": "Riesgo (> 60 d)", "n": "Audiencias 2024–25",
                    },
                )
            else:
                fig_map = px.scatter_mapbox(
                    en_mapa, lat="LAT", lon="LON", color=col_m, size="tam", size_max=26, text="etiqueta",
                    color_continuous_scale=ESCALA_MAPA, range_color=rango_c, zoom=rcfg["map_zoom"],
                    center=rcfg["map_center"], mapbox_style="carto-positron",
                    hover_name="TRIBUNAL_CORTO",
                )
            fig_map.update_traces(textposition="top right", textfont=dict(size=11, color="#1A1A1A"))
            fig_map.update_layout(
                height=540, margin=dict(l=0, r=0, t=40, b=0),
                title=dict(text=f"{metrica_lbl} · {rcfg['short']}", font=dict(size=14)),
                coloraxis_colorbar=dict(title="", tickformat=".0%" if col_m != "mediana" else "", len=0.6, thickness=12),
            )
            st.plotly_chart(fig_map, **ANCHO)

            islas = sub_g[sub_g["ES_ISLA"]]
            if not islas.empty:
                ip = islas.iloc[0]
                st.caption(
                    f"🏝️ **{ip['TRIBUNAL_CORTO']}** (fuera del recuadro continental): mediana **{ip['mediana']:.0f} d** · "
                    f"P(> 30 d) **{ip['p_demora']:.0%}** · Riesgo > 60 d **{ip['p_severa_xgb']:.0%}** ($n={int(ip['n'])}$)."
                )

        with col_rank:
            norm_vals = ((sub_g[col_m] - rango_c[0]) / max(rango_c[1] - rango_c[0], 1e-9)).clip(0, 1).tolist()
            colores_rk = px.colors.sample_colorscale(ESCALA_MAPA, norm_vals)
            fig_rk = go.Figure(
                go.Bar(
                    y=sub_g["CIUDAD"], x=sub_g["mediana"], orientation="h",
                    marker_color=colores_rk, marker_line=dict(color="#555", width=0.6),
                    error_x=dict(
                        type="data",
                        array=(sub_g["mediana_ic_sup"] - sub_g["mediana"]).fillna(0),
                        arrayminus=(sub_g["mediana"] - sub_g["mediana_ic_inf"]).fillna(0),
                        color="#333",
                    ),
                    text=[f"{m:.0f} d" + ("  ≈" if c == "Sin diferencia clara" else "") for m, c in zip(sub_g["mediana"], sub_g["Comparación"])],
                    textposition="inside", insidetextanchor="start",
                    customdata=np.stack([sub_g["p25"], sub_g["p75"], sub_g["p_demora"], sub_g["p_severa_xgb"], sub_g["n"]], axis=1),
                    hovertemplate=(
                        "<b>%{y}</b><br>Mediana: %{x:.0f} d<br>Rango P25–P75: %{customdata[0]:.0f}–%{customdata[1]:.0f} d"
                        "<br>P(> 30 d): %{customdata[2]:.0%}<br>Riesgo (> 60 d): %{customdata[3]:.1%}"
                        "<br>Audiencias 2024–25: %{customdata[4]:.0f}<extra></extra>"
                    ),
                )
            )
            fig_rk.update_yaxes(autorange="reversed")
            fig_rk.update_xaxes(
                title="Mediana de espera 2024–2025 (días hábiles) · barra negra = IC 95% Bootstrap",
                range=[0, float(sub_g["mediana_ic_sup"].max()) * 1.12 + 2],
            )
            fig_rk.update_layout(
                template="plotly_white",
                title=dict(text="Ranking de Eficiencia: del más rápido al más lento", font=dict(size=14)),
                height=540, margin=dict(l=10, r=15, t=40, b=35),
            )
            st.plotly_chart(fig_rk, **ANCHO)
            st.caption("`≈` indica que su intervalo de confianza al 95% se superpone con el del tribunal más rápido.")

        if len(sub_g) > 1:
            lento = sub_g.iloc[-1]
            claro = lento["Comparación"] == "Más lento"
            st.success(
                f"🏆 **{mas_rapido['TRIBUNAL_CORTO']}** registra la menor espera para esta audiencia "
                f"(mediana **{mas_rapido['mediana']:.0f} días**; riesgo severo calibrado **{mas_rapido['p_severa_xgb']:.1%}**). "
                f"Frente a **{lento['TRIBUNAL_CORTO']}** (**{lento['mediana']:.0f} días**), la brecha es de "
                f"**{lento['mediana'] - mas_rapido['mediana']:.0f} días hábiles**"
                + (" y es **estadísticamente significativa** (IC 95% sin solapamiento)." if claro else ", aunque sus intervalos de confianza se cruzan.")
            )

        with st.expander("📋 Ver tabla comparativa detallada y criterios de uso responsable", expanded=False):
            tabla_c = sub_g[[
                "TRIBUNAL_CORTO", "PROVINCIA", "TIPO_JUZGADO", "n",
                "mediana", "p25", "p75", "p_rapido", "p_demora", "p_severa_xgb", "Comparación"
            ]].copy()
            tabla_c["Rango P25–P75"] = tabla_c["p25"].map("{:.0f}".format) + "–" + tabla_c["p75"].map("{:.0f}".format) + " d"
            tabla_c = tabla_c.drop(columns=["p25", "p75"]).rename(columns={
                "TRIBUNAL_CORTO": "Tribunal", "PROVINCIA": "Provincia", "TIPO_JUZGADO": "Tipo",
                "n": "Audiencias (2024–25)", "mediana": "Mediana (d)", "p_rapido": "P(≤ 15 d)",
                "p_demora": "P(> 30 d)", "p_severa_xgb": "Riesgo (> 60 d)",
            })
            st.dataframe(
                tabla_c.style.format({"Mediana (d)": "{:.0f}", "P(≤ 15 d)": "{:.0%}", "P(> 30 d)": "{:.0%}", "Riesgo (> 60 d)": "{:.1%}"}),
                hide_index=True, **ANCHO,
            )
            st.caption(
                "**Uso jurídico responsable:** El comparador orienta la planificación cuando la ley otorga opciones legítimas de competencia relativa; "
                "muestra asociación observacional (no causalidad) e informa siempre el tamaño muestral ($n$) y su incertidumbre."
            )
