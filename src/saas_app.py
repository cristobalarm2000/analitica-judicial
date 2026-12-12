"""
Aplicación Web SaaS LegalTech (Demo para Abogados): /home y /prediccion
====================================================================
Servidor FastAPI alimentado en tiempo real por los artefactos portables
ya entrenados y calibrados (Valparaíso MVP + Región Metropolitana).

Ejecución local:
    python -m uvicorn src.saas_app:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, RedirectResponse
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
import xgboost as xgb

from src.export_portable_avance3 import (
    build_simulator_row_from_ui,
    encode_portable_matrix,
    load_portable_engine,
    predict_portable_batch,
)
from src.ml_core import normalizar_tribunal

BASE_DIR = Path(__file__).resolve().parents[1]
FIG_DIR = BASE_DIR / "reports" / "figures_avance3"
WEB_DIR = Path(__file__).resolve().parent / "saas_web"
PARQUET_VALPO = BASE_DIR / "data" / "processed" / "audiencias_preparadas_modelo.parquet"
PARQUET_RM = BASE_DIR / "data" / "processed" / "audiencias_rm_modelo.parquet"

REGION_SPECS: Dict[str, Dict[str, Any]] = {
    "valpo": {
        "code": "valpo",
        "name": "Región de Valparaíso",
        "jurisdiction": "C.A. de Valparaíso (15 Juzgados de Familia)",
        "portable": FIG_DIR / "avance3_portable_simulator.json",
        "xgb": FIG_DIR / "avance3_xgb_booster.json",
        "rf": FIG_DIR / "avance3_rf_trees.npz",
        "presets": {
            "alta": {
                "label": "Juicio Contencioso · Viña del Mar (Dic)",
                "tribunal": "J.F. Viña del Mar",
                "tipo_audiencia": "AUDIENCIA DE JUICIO",
                "tipo_procedimiento": "CONTENCIOSA",
                "macro_materia": "Litigación Contenciosa",
                "videoconferencia": 0,
                "orden_audiencia": 1,
                "dias_desde_ingreso": 85,
                "mes_solicitud": 12,
            },
            "media": {
                "label": "Preparatoria · Valparaíso (Mar)",
                "tribunal": "J.F. Valparaíso",
                "tipo_audiencia": "AUDIENCIA PREPARATORIA",
                "tipo_procedimiento": "CONTENCIOSA",
                "macro_materia": "Litigación Contenciosa",
                "videoconferencia": 0,
                "orden_audiencia": 1,
                "dias_desde_ingreso": 25,
                "mes_solicitud": 3,
            },
            "baja": {
                "label": "Inmediata Protección · Limache (Jun)",
                "tribunal": "J.F. Limache",
                "tipo_audiencia": "INMEDIATA",
                "tipo_procedimiento": "MEDIDAS DE PROTECCION",
                "macro_materia": "Medidas Cautelares y Vulnerabilidad",
                "videoconferencia": 1,
                "orden_audiencia": 1,
                "dias_desde_ingreso": 5,
                "mes_solicitud": 6,
            },
        },
    },
    "rm": {
        "code": "rm",
        "name": "Región Metropolitana",
        "jurisdiction": "C.A. de Santiago y San Miguel (15 Juzgados de Familia)",
        "portable": FIG_DIR / "avance3_portable_rm.json",
        "xgb": FIG_DIR / "avance3_xgb_rm.json",
        "rf": FIG_DIR / "avance3_rf_rm.npz",
        "presets": {
            "alta": {
                "label": "Juicio Contencioso · San Bernardo (Dic)",
                "tribunal": "J.F. San Bernardo",
                "tipo_audiencia": "AUDIENCIA DE JUICIO",
                "tipo_procedimiento": "CONTENCIOSA",
                "macro_materia": "Litigación Contenciosa",
                "videoconferencia": 0,
                "orden_audiencia": 2,
                "dias_desde_ingreso": 90,
                "mes_solicitud": 12,
            },
            "media": {
                "label": "Preparatoria · Melipilla (Mar)",
                "tribunal": "J.F. Melipilla",
                "tipo_audiencia": "AUDIENCIA PREPARATORIA",
                "tipo_procedimiento": "CONTENCIOSA",
                "macro_materia": "Litigación Contenciosa",
                "videoconferencia": 0,
                "orden_audiencia": 1,
                "dias_desde_ingreso": 24,
                "mes_solicitud": 3,
            },
            "baja": {
                "label": "Inmediata VIF · 1° J.F. Santiago (Jun)",
                "tribunal": "1° J.F. Santiago",
                "tipo_audiencia": "INMEDIATA",
                "tipo_procedimiento": "VIOLENCIA INTRAFAMILIAR",
                "macro_materia": "Medidas Cautelares y Vulnerabilidad",
                "videoconferencia": 1,
                "orden_audiencia": 1,
                "dias_desde_ingreso": 5,
                "mes_solicitud": 6,
            },
        },
    },
}

_ENGINES: Dict[str, Dict[str, Any]] = {}


def get_engine(region: str) -> Dict[str, Any]:
    if region not in REGION_SPECS:
        raise HTTPException(status_code=400, detail=f"Región no soportada: {region}")
    if region not in _ENGINES:
        spec = REGION_SPECS[region]
        if not spec["portable"].exists():
            raise HTTPException(status_code=404, detail=f"Artefactos no encontrados para región {region}")
        _ENGINES[region] = load_portable_engine(spec["portable"], spec["xgb"], spec["rf"])
    return _ENGINES[region]


def _format_es_title(text: str) -> str:
    accents = {
        "PROTECCION": "Protección",
        "ADOPCION": "Adopción",
        "TRANSACCION": "Transacción",
        "GENERO": "Género",
        "MEDIACION": "Mediación",
        "CONTINUACION": "Continuación",
        "OPOSICION": "Oposición",
        "REVISION": "Revisión",
        "CITACION": "Citación",
        "SUSPENSION": "Suspensión",
    }
    lower_words = {"de", "del", "y", "a", "en", "con"}
    out = []
    for i, w in enumerate(text.split()):
        up = w.upper()
        if up in accents:
            out.append(accents[up])
        elif i > 0 and up.lower() in lower_words:
            out.append(up.lower())
        else:
            out.append(up.capitalize())
    return " ".join(out)


def _humanize_shap_driver(feat_name: str, raw_col: str, req: "PredictRequest", meta: dict) -> str:
    """Traduce nombres internos del modelo a lenguaje comprensible para un abogado."""
    aud_bon = _format_es_title(req.tipo_audiencia)
    proc_bon = _format_es_title(req.tipo_procedimiento)
    mapping = {
        "CELL3_TASA_SEV_60D": f"Carga reciente (últimos 60 días) de {req.tribunal} en {aud_bon} ({proc_bon})",
        "CELL3_PLAZO_MEDIO_60D": f"Tiempo promedio real de espera en los últimos 60 días para {aud_bon} en {req.tribunal}",
        "CELL3_TASA_SEV_180D": "Tendencia semestral de congestión del juzgado en esta materia",
        "CELL3_PLAZO_MEDIO_180D": "Plazo medio semestral observado en esta sala y procedimiento",
        "CELL3_TASA_SLA30_60D": "Frecuencia reciente con que el juzgado supera el plazo legal de 30 días (Ley N° 19.968)",
        "CELL3_TASA_SEV_30D": f"Congestión inmediata del último mes en {req.tribunal}",
        "PAR_TASA_SEV_REAL_60D": f"Nivel de saturación reciente en {req.tribunal} para {aud_bon}",
        "PAR_PLAZO_MEDIO_REAL_60D": f"Demora media reciente en {aud_bon} dentro del tribunal",
        "PAR_TASA_SLA30_REAL_60D": "Proporción de audiencias sobre 30 días en este juzgado",
        "PAR_TASA_SEV_REAL_30D": f"Presión del último mes para {aud_bon}",
        "TRIB_PROC_TASA_SEV_60D": f"Carga reciente de causas {proc_bon} en {req.tribunal}",
        "TRIB_PROC_PLAZO_MEDIO_60D": f"Plazo medio reciente para causas {proc_bon} en este juzgado",
        "TASA_SEV_REALIZADA_60D_TRIB": "Nivel general de saturación del juzgado en los últimos 60 días",
        "PLAZO_MEDIO_REALIZADO_60D_TRIB": f"Tiempo promedio general de respuesta de {req.tribunal}",
        "TASA_SEV_REAL_30D_TRIB": "Presión general del tribunal durante los últimos 30 días",
        "PROG_30D_TRIB": f"Volumen total de audiencias agendadas en el último mes en {req.tribunal}",
        "JUICIOS_30D_TRIB": f"Cantidad de juicios agendados que compiten por bloque de sala en {req.tribunal}",
        "RATIO_PRESION_30D_TRIB": "Ritmo actual de ingreso de solicitudes frente al promedio anual del tribunal",
        "RATIO_INFLOW_OUTFLOW_30D": "Balance entre nuevas audiencias programadas y audiencias realizadas en sala",
        "LOG_DIAS_DESPACHO": f"Antigüedad acumulada de la causa desde el ingreso ({req.dias_desde_ingreso} días)",
        "ORDEN_AUDIENCIA_CAUSA": f"Instancia procesal de la solicitud (audiencia N° {req.orden_audiencia} de la causa)",
        "ES_PRIMERA_AUDIENCIA": "Tratarse de primera comparecencia o audiencia posterior dentro del expediente",
        "DIAS_DESDE_PROG_PREVIA_CAUSA": "Tiempo transcurrido desde la audiencia anterior de esta misma causa",
        "PLAZO_AUD_PREVIA_CAUSA": "Espera registrada en la audiencia previa de la causa",
        "MISMO_TIPO_AUD_PREVIA": "Reprogramación o continuación del mismo tipo de audiencia",
        "VIDEOCONFERENCIA_INT": "Modalidad de comparecencia elegida (" + ("Videoconferencia" if req.videoconferencia == 1 else "Presencial") + ")",
        "MES_PROG": f"Estacionalidad del mes de ingreso de la solicitud (Mes {req.mes_solicitud})",
        "SIN_DOY": f"Ciclo estacional anual de la agenda judicial (Mes {req.mes_solicitud})",
        "COS_DOY": f"Ciclo estacional anual de carga de tribunales (Mes {req.mes_solicitud})",
        "CRUZA_FERIADO_FEBRERO": "Proximidad o cruce de la ventana de espera con turnos de verano en febrero",
        "DIA_MES_PROG": "Ubicación del ingreso dentro del calendario mensual",
        "TRIBUNAL_CORTO": f"Capacidad instalada y dotación estructural de {req.tribunal}",
        "TIPO_AUDIENCIA": f"Tipo de audiencia solicitada ({aud_bon})",
        "TIPO_PROCEDIMIENTO": f"Naturaleza del procedimiento ({proc_bon})",
        "MACRO_MATERIA": f"Grupo de materia jurídica ({req.macro_materia})",
        "PREFIJO_RIT": "Clasificación administrativa de la causa (RIT)",
        "PREV_TIPO_AUD": "Historial procesal previo de la causa",
    }
    return mapping.get(raw_col, feat_name)


class PredictRequest(BaseModel):
    region: str = Field(default="valpo")
    tribunal: str
    tipo_audiencia: str
    tipo_procedimiento: str
    macro_materia: str
    videoconferencia: int = Field(default=0, ge=0, le=1)
    orden_audiencia: int = Field(default=1, ge=1, le=20)
    dias_desde_ingreso: int = Field(default=24, ge=0, le=3650)
    mes_solicitud: int = Field(default=12, ge=1, le=12)


app = FastAPI(title="LexPlazo · Predictor Judicial de Familia", version="1.0.0")


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/home")


@app.get("/home", include_in_schema=False)
def home_page():
    return FileResponse(WEB_DIR / "home.html")


@app.get("/prediccion", include_in_schema=False)
def prediction_page():
    return FileResponse(WEB_DIR / "prediccion.html")


@app.get("/api/catalogs")
def get_catalogs(region: str = Query(default="valpo")) -> Dict[str, Any]:
    eng = get_engine(region)
    meta = eng["meta"]
    spec = REGION_SPECS[region]
    available_regions = [
        {"code": k, "name": v["name"], "jurisdiction": v["jurisdiction"]}
        for k, v in REGION_SPECS.items()
        if v["portable"].exists()
    ]
    return {
        "region": region,
        "region_name": spec["name"],
        "jurisdiction": spec["jurisdiction"],
        "available_regions": available_regions,
        "catalogs": meta["catalogs"],
        "defaults": meta.get("default_sim_values", {}),
        "presets": spec["presets"],
        "thresholds": {
            "tau_green": float(meta.get("tau_green", 0.20)),
            "tau_opt": float(meta.get("tau_opt", 0.35)),
        },
        "proc_to_macro": {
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
        },
    }


@app.post("/api/predict")
def predict_wait_time(req: PredictRequest) -> Dict[str, Any]:
    eng = get_engine(req.region)
    meta = eng["meta"]

    X_df, pi_dyn = build_simulator_row_from_ui(
        tribunal=req.tribunal,
        tipo_audiencia=req.tipo_audiencia,
        tipo_procedimiento=req.tipo_procedimiento,
        macro_materia=req.macro_materia,
        videoconferencia_int=int(req.videoconferencia),
        orden_audiencia=int(req.orden_audiencia),
        mes_solicitud=int(req.mes_solicitud),
        dias_desde_ingreso=int(req.dias_desde_ingreso),
        meta=meta,
    )

    p_final = float(predict_portable_batch(X_df, eng, pi_dynamic=pi_dyn)[0])
    tau_green = float(meta.get("tau_green", 0.20))
    tau_opt = float(meta.get("tau_opt", 0.35))

    # Umbrales idénticos al Semáforo de Streamlit
    if p_final >= tau_opt:
        etiqueta = "Demora Alta"
        tier = "alta"
        resumen_corto = "Alta probabilidad de superar los 60 días hábiles de espera (>2× el SLA legal)."
        explicacion_base = (
            f"El caso supera el umbral crítico de la jurisdicción ({tau_opt*100:.0f}%), obteniendo un "
            f"{p_final*100:.1f}% de probabilidad calibrada de superar los 60 días hábiles L–S. "
            f"Esto duplica el plazo legal ordinario de 30 días establecido en la Ley N° 19.968."
        )
        acciones = [
            "Solicitar alimentos provisorios o medidas cautelares desde el primer escrito para evitar perjuicio durante la espera.",
            "Evitar tarifa plana rígida: estructurar honorarios por hitos procesales o etapa de comparecencia.",
            "Si existe competencia territorial alternativa legítima (domicilio del alimentario/demandado), evaluar otro juzgado con menor carga.",
        ]
    elif p_final >= tau_green:
        etiqueta = "Demora Media"
        tier = "media"
        resumen_corto = "Riesgo moderado de retraso sobre el plazo legal estándar de 30 días hábiles."
        explicacion_base = (
            f"La probabilidad estimada de espera severa (>60 días) se ubica en {p_final*100:.1f}%, dentro de la franja "
            f"intermedia ({tau_green*100:.0f}% a {tau_opt*100:.0f}%). Aunque no alcanza el nivel crítico, la causa presenta "
            "riesgo relevante de exceder el plazo ordinario de 30 días hábiles de la Ley N° 19.968."
        )
        acciones = [
            "Incorporar cláusulas de ajuste o rango temporal en la propuesta de honorarios al cliente.",
            "Monitorear la resolución que fija audiencia y anticipar oficios o medios de prueba tempranos.",
            "Evaluar comparecencia remota si agiliza la coordinación con el cliente y peritos.",
        ]
    else:
        etiqueta = "Demora Baja"
        tier = "baja"
        resumen_corto = "Flujo ágil esperado: baja probabilidad de congestión severa (>60 días)."
        explicacion_base = (
            f"La probabilidad de congestión severa (>60 días hábiles) es solo de {p_final*100:.1f}%, por debajo del umbral "
            f"preventivo de {tau_green*100:.0f}%. La combinación de tribunal, tipo de audiencia y momento de ingreso "
            "sugiere un agendamiento ágil y predecible."
        )
        acciones = [
            "Tramitación ordinaria compatible con tarifa estándar y cronograma regular.",
            "Preparar minuta de conciliación y prueba con anticipación, dada la cercanía probable de la sala.",
            "Considerar únicamente contingencias externas posteriores al agendamiento (ej. notificaciones pendientes).",
        ]

    # Estadísticas empíricas históricas de apoyo (priorizando celda exacta 3-vías 2024–25 si tiene n>=15)
    emp_info = None
    for row_g in meta.get("court_grid_2425", []):
        if (
            row_g.get("TRIBUNAL_CORTO") == req.tribunal
            and row_g.get("TIPO_PROCEDIMIENTO") == req.tipo_procedimiento
            and row_g.get("TIPO_AUDIENCIA") == req.tipo_audiencia
            and (row_g.get("n") or 0) >= 15
            and row_g.get("mediana") is not None
        ):
            emp_info = {
                "n": int(row_g["n"]),
                "p25": row_g["p25"],
                "mediana": row_g["mediana"],
                "p75": row_g["p75"],
                "p90": max(int(round(row_g["p75"] * 1.25)), int(round(row_g["mediana"]))),
            }
            break
    if emp_info is None:
        pair_key = f"{req.tribunal}|||{req.tipo_audiencia}"
        emp_info = meta.get("empirical_pair", {}).get(pair_key)
    if emp_info is None or emp_info.get("n", 0) < 10:
        emp_info = meta.get("empirical_tribunal", {}).get(
            req.tribunal, {"n": 0, "p25": 15, "mediana": 30, "p75": 50, "p90": 75}
        )

    tramo_map = meta.get("tramo_probs_2425", {})
    tramos_vals = (
        tramo_map.get(f"{req.tribunal}|||{req.tipo_procedimiento}|||{req.tipo_audiencia}")
        or tramo_map.get(f"*|||{req.tipo_procedimiento}|||{req.tipo_audiencia}")
        or [0.30, 0.25, 0.45]
    )

    # Atribuciones locales reales (TreeSHAP nativo de XGBoost Booster)
    factores_clave: List[Dict[str, Any]] = []
    if eng.get("booster") is not None:
        X_mat = encode_portable_matrix(X_df, meta)
        contribs = eng["booster"].predict(xgb.DMatrix(X_mat), pred_contribs=True)[0][:-1]
        raw_cols = meta["feature_to_raw_col"]
        feat_names = meta["all_feature_names"]

        # Agrupar por raw_col tomando el driver más influyente (misma lógica limpia para no repetir OHE)
        grouped: Dict[str, Dict[str, Any]] = {}
        for j, val_shap in enumerate(contribs):
            rc = raw_cols[j]
            v_f = float(val_shap)
            if abs(v_f) < 1e-6:
                continue
            if rc not in grouped:
                grouped[rc] = {"sum_shap": 0.0, "best_name": feat_names[j], "best_abs": -1.0}
            grouped[rc]["sum_shap"] += v_f
            if abs(v_f) > grouped[rc]["best_abs"]:
                grouped[rc]["best_abs"] = abs(v_f)
                grouped[rc]["best_name"] = feat_names[j]

        ranked = sorted(grouped.items(), key=lambda kv: abs(kv[1]["sum_shap"]), reverse=True)[:5]
        for rc, info in ranked:
            s_val = info["sum_shap"]
            factores_clave.append({
                "factor": _humanize_shap_driver(info["best_name"], rc, req, meta),
                "direccion": "aumenta" if s_val >= 0 else "reduce",
                "impacto_abs": round(abs(s_val), 3),
                "texto_impacto": "Aumenta el tiempo de espera" if s_val >= 0 else "Favorece un agendamiento más rápido",
            })

    return {
        "etiqueta": etiqueta,
        "tier": tier,
        "probabilidad_severa": round(p_final, 4),
        "probabilidad_pct": round(p_final * 100.0, 1),
        "thresholds": {"tau_green": tau_green, "tau_opt": tau_opt},
        "rango_dias": {
            "p25": int(emp_info.get("p25", 15)),
            "mediana": int(emp_info.get("mediana", 30)),
            "p75": int(emp_info.get("p75", 50)),
            "p90": int(emp_info.get("p90", 75)),
            "n_observaciones": int(emp_info.get("n", 0)),
        },
        "tramos_sla": {
            "rapido_15d": round(float(tramos_vals[0]) * 100.0, 1),
            "estandar_30d": round(float(tramos_vals[1]) * 100.0, 1),
            "sobre_30d": round(float(tramos_vals[2]) * 100.0, 1),
        },
        "resumen_corto": resumen_corto,
        "explicacion_etiqueta": explicacion_base,
        "factores_clave": factores_clave,
        "acciones_recomendadas": acciones,
    }


# =============================================================================
# CACHÉ ANALÍTICA PARA BI OPERATIVA, BALANCED SCORECARD (EPM) Y AUDITORÍA ML
# =============================================================================
_BI_DF_CACHE: Dict[str, pd.DataFrame] = {}
_METRICS_CACHE: Dict[str, Dict[str, Any]] = {}


def bi_regions_disponibles() -> List[str]:
    """Regiones BI cuyo parquet existe en disco (el de RM no se versiona en el repositorio)."""
    regiones = [k for k, p in (("valpo", PARQUET_VALPO), ("rm", PARQUET_RM)) if p.exists()]
    return regiones + ["ambas"] if len(regiones) == 2 else regiones


def _load_bi_base(key: str) -> pd.DataFrame:
    if key in _BI_DF_CACHE:
        return _BI_DF_CACHE[key]
    cols = [
        "COD_CORTE", "CORTE", "TRIBUNAL", "ID_CAUSA_RIT", "ANO_AUDIENCIA",
        "PLAZO_AGENDAMIENTO", "TRAMO_AGENDAMIENTO", "TIPO_PROCEDIMIENTO",
        "TIPO_AUDIENCIA", "MACRO_MATERIA", "VIDEOCONFERENCIA",
        "DURACION_MINUTOS", "DIA_SEMANA_AUDIENCIA", "BLOQUE_HORARIO",
        "ES_CONTINUACION", "TOTAL_AUDIENCIAS_CAUSA",
    ]
    if key == "valpo":
        if not PARQUET_VALPO.exists():
            raise HTTPException(status_code=404, detail="Parquet Valparaíso no disponible")
        df = pd.read_parquet(PARQUET_VALPO, columns=cols)
    elif key == "rm":
        if not PARQUET_RM.exists():
            raise HTTPException(status_code=404, detail="Parquet RM no disponible")
        df = pd.read_parquet(PARQUET_RM, columns=cols)
    elif key == "ambas":
        dv = _load_bi_base("valpo")
        dr = _load_bi_base("rm")
        df = pd.concat([dv[dv["ANO_AUDIENCIA"] >= 2020], dr], ignore_index=True)
        _BI_DF_CACHE["ambas"] = df
        return df
    else:
        raise HTTPException(status_code=400, detail=f"Región BI no soportada: {key}")

    df = df.copy()
    df["TRIBUNAL_CORTO"] = normalizar_tribunal(df["TRIBUNAL"])
    _BI_DF_CACHE[key] = df
    return df


def _load_metrics_summary(region: str) -> Dict[str, Any]:
    if region in _METRICS_CACHE:
        return _METRICS_CACHE[region]
    path = FIG_DIR / ("avance3_metrics_rm.json" if region == "rm" else "avance3_metrics_summary.json")
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Resumen ML no encontrado: {path.name}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    _METRICS_CACHE[region] = data
    return data


@app.get("/bi", include_in_schema=False)
def bi_page():
    return FileResponse(WEB_DIR / "bi.html")


@app.get("/bsc", include_in_schema=False)
def bsc_page():
    return FileResponse(WEB_DIR / "bsc.html")


@app.get("/modelo-etica", include_in_schema=False)
def modelo_etica_page():
    return FileResponse(WEB_DIR / "modelo_etica.html")


@app.get("/api/bi/regions")
def get_bi_regions() -> Dict[str, List[str]]:
    return {"regions": bi_regions_disponibles()}


@app.get("/api/bi/overview")
def get_bi_overview(
    region: str = Query(default="valpo"),
    anio_min: Optional[int] = Query(default=None),
    anio_max: Optional[int] = Query(default=None),
    macro: str = Query(default="TODAS"),
    tribunal: str = Query(default="TODOS"),
) -> Dict[str, Any]:
    """Agrega métricas reales para el Dashboard BI operativo (homólogo a Power BI + Streamlit BI)."""
    df_base = _load_bi_base(region)
    all_years = sorted(int(y) for y in df_base["ANO_AUDIENCIA"].dropna().unique())
    all_macros = sorted(str(m) for m in df_base["MACRO_MATERIA"].dropna().unique())
    all_tribs = sorted(str(t) for t in df_base["TRIBUNAL_CORTO"].dropna().unique())

    y_min = int(anio_min) if anio_min is not None else all_years[0]
    y_max = int(anio_max) if anio_max is not None else all_years[-1]
    if y_min > y_max:
        y_min, y_max = y_max, y_min

    mask = (df_base["ANO_AUDIENCIA"] >= y_min) & (df_base["ANO_AUDIENCIA"] <= y_max)
    if macro != "TODAS":
        mask &= (df_base["MACRO_MATERIA"] == macro)
    if tribunal != "TODOS":
        mask &= (df_base["TRIBUNAL_CORTO"] == tribunal)

    df = df_base[mask]
    if df.empty:
        return {
            "region": region,
            "filters": {"years": all_years, "macros": all_macros, "tribunals": all_tribs, "anio_min": y_min, "anio_max": y_max},
            "empty": True,
        }

    n_aud = int(len(df))
    n_causas = int(df["ID_CAUSA_RIT"].nunique())
    plazo = df["PLAZO_AGENDAMIENTO"].to_numpy(dtype=np.float64)
    dur_pos = df.loc[df["DURACION_MINUTOS"] > 0, "DURACION_MINUTOS"].to_numpy(dtype=np.float64)
    vc = df["VIDEOCONFERENCIA"].to_numpy(dtype=bool)

    kpis = {
        "total_audiencias": n_aud,
        "universo_total": int(len(df_base)),
        "causas_unicas": n_causas,
        "aud_por_causa": round(n_aud / max(n_causas, 1), 2),
        "mediana_espera": round(float(np.median(plazo)), 1),
        "p90_espera": round(float(np.percentile(plazo, 90)), 1),
        "pct_hasta_30d": round(float((plazo <= 30).mean() * 100.0), 1),
        "pct_mas_60d": round(float((plazo > 60).mean() * 100.0), 1),
        "mediana_duracion": round(float(np.median(dur_pos)) if len(dur_pos) else 0.0, 1),
        "pct_videoconferencia": round(float(vc.mean() * 100.0), 1),
    }

    # Evolución anual (% >30d, % >60d, mediana, % videoconf)
    ann_grp = df.groupby("ANO_AUDIENCIA", sort=True)
    evolucion_anual = []
    for yr, g in ann_grp:
        pl_g = g["PLAZO_AGENDAMIENTO"].to_numpy(dtype=np.float64)
        evolucion_anual.append({
            "anio": int(yr),
            "n": int(len(g)),
            "mediana": round(float(np.median(pl_g)), 1),
            "p25": round(float(np.percentile(pl_g, 25)), 1),
            "p75": round(float(np.percentile(pl_g, 75)), 1),
            "pct_mas_30d": round(float((pl_g > 30).mean() * 100.0), 1),
            "pct_mas_60d": round(float((pl_g > 60).mean() * 100.0), 1),
            "pct_vc": round(float(g["VIDEOCONFERENCIA"].mean() * 100.0), 1),
        })

    # Ranking de tribunales
    ranking_tribunales = []
    for tr_n, g in df.groupby("TRIBUNAL_CORTO"):
        pl_g = g["PLAZO_AGENDAMIENTO"].to_numpy(dtype=np.float64)
        ranking_tribunales.append({
            "tribunal": str(tr_n),
            "n": int(len(g)),
            "mediana": round(float(np.median(pl_g)), 1),
            "p90": round(float(np.percentile(pl_g, 90)), 1),
            "pct_mas_60d": round(float((pl_g > 60).mean() * 100.0), 1),
            "pct_vc": round(float(g["VIDEOCONFERENCIA"].mean() * 100.0), 1),
        })
    ranking_tribunales.sort(key=lambda r: r["mediana"], reverse=True)

    # Tramos SLA
    vc_tramos = df["TRAMO_AGENDAMIENTO"].value_counts()
    tramos_sla = [
        {"tramo": str(k), "n": int(v), "pct": round(float(v) / n_aud * 100.0, 1)}
        for k, v in sorted(vc_tramos.items(), key=lambda kv: str(kv[0]))
    ]

    # Top tipos de audiencia por volumen y mediana
    tipos_aud = []
    for aud_n, g in df.groupby("TIPO_AUDIENCIA"):
        if len(g) < 30:
            continue
        pl_g = g["PLAZO_AGENDAMIENTO"].to_numpy(dtype=np.float64)
        du_g = g["DURACION_MINUTOS"].to_numpy(dtype=np.float64)
        tipos_aud.append({
            "tipo": _format_es_title(str(aud_n)),
            "n": int(len(g)),
            "mediana_espera": round(float(np.median(pl_g)), 1),
            "pct_mas_60d": round(float((pl_g > 60).mean() * 100.0), 1),
            "mediana_duracion": round(float(np.median(du_g)), 1),
        })
    tipos_aud.sort(key=lambda r: r["mediana_espera"], reverse=True)

    # Matriz de saturación Día x Bloque Horario
    dias_ord = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado"]
    bloques_ord = [
        "Mañana Temprano (08:00-09:59)",
        "Mañana Central (10:00-11:59)",
        "Mediodía (12:00-13:59)",
        "Tarde (14:00-16:59)",
        "Vespertino / Turno (>= 17:00)",
    ]
    ct = pd.crosstab(df["DIA_SEMANA_AUDIENCIA"], df["BLOQUE_HORARIO"]).reindex(
        index=dias_ord, columns=bloques_ord, fill_value=0
    )
    pct_manana_central = round(float(ct["Mañana Central (10:00-11:59)"].sum()) / max(n_aud, 1) * 100.0, 1)
    saturacion = {
        "dias": dias_ord,
        "bloques": ["08–10h", "10–12h", "12–14h", "14–17h", "≥17h"],
        "matrix": ct.to_numpy(dtype=int).tolist(),
        "max_cell": int(ct.to_numpy().max()) if ct.size else 1,
        "pct_manana_central": pct_manana_central,
    }

    return {
        "region": region,
        "empty": False,
        "filters": {
            "years": all_years,
            "macros": all_macros,
            "tribunals": all_tribs,
            "anio_min": y_min,
            "anio_max": y_max,
        },
        "kpis": kpis,
        "evolucion_anual": evolucion_anual,
        "ranking_tribunales": ranking_tribunales,
        "tramos_sla": tramos_sla,
        "tipos_audiencia": tipos_aud[:10],
        "saturacion": saturacion,
    }


@app.get("/api/bsc")
def get_bsc_epm(region: str = Query(default="valpo")) -> Dict[str, Any]:
    """Balanced Scorecard (4 perspectivas), KPIs SMART (Leading vs Lagging), Mapa Estratégico y OKRs."""
    df_all = _load_bi_base(region)
    df_rec = df_all[df_all["ANO_AUDIENCIA"] >= 2024]  # Régimen vigente 2024–2025 para medir situación actual real

    pl = df_rec["PLAZO_AGENDAMIENTO"].to_numpy(dtype=np.float64)
    mediana_rec = float(np.median(pl))
    pct_sla30 = float((pl <= 30).mean() * 100.0)
    pct_sev60 = float((pl > 60).mean() * 100.0)
    pct_vc = float(df_rec["VIDEOCONFERENCIA"].mean() * 100.0)
    pct_mc = float((df_rec["BLOQUE_HORARIO"] == "Mañana Central (10:00-11:59)").mean() * 100.0)
    df_j = df_rec[df_rec["TIPO_AUDIENCIA"].str.contains("JUICIO", na=False)]
    pct_cont = float(df_j["ES_CONTINUACION"].mean() * 100.0) if len(df_j) else 0.0

    if region == "ambas":
        m_v = _load_metrics_summary("valpo")
        m_r = _load_metrics_summary("rm")
        roc_val = 0.5 * m_v["test_results"]["XGBoost"]["test_roc_auc"] + 0.5 * m_r["test_results"]["XGBoost"]["test_roc_auc"]
        rec_val = 0.5 * m_v["test_results"]["XGBoost"]["test_rec_opt"] + 0.5 * m_r["test_results"]["XGBoost"]["test_rec_opt"]
        ece_val = 0.5 * m_v["test_results"]["XGBoost"]["test_ece"] + 0.5 * m_r["test_results"]["XGBoost"]["test_ece"]
        cov_tribs = 30
        region_lbl = "Consolidado Multi-Región (Valparaíso + RM · 2024–2025)"
    else:
        m = _load_metrics_summary(region)
        win = m["test_results"]["XGBoost"]
        roc_val = float(win["test_roc_auc"])
        rec_val = float(win["test_rec_opt"])
        ece_val = float(win["test_ece"])
        cov_tribs = 15
        region_lbl = "Región de Valparaíso (C.A. Valparaíso · 2024–2025)" if region == "valpo" else "Región Metropolitana (Santiago y San Miguel · 2024–2025)"

    def _sem(val: float, meta_good: float, meta_warn: float, higher_is_better: bool = True) -> str:
        if higher_is_better:
            return "verde" if val >= meta_good else ("amarillo" if val >= meta_warn else "rojo")
        return "verde" if val <= meta_good else ("amarillo" if val <= meta_warn else "rojo")

    # 8 KPIs SMART equilibrados (2 por perspectiva, mezcla Leading/Lagging)
    perspectivas = [
        {
            "id": "financiera",
            "nombre": "1. Perspectiva Financiera",
            "pregunta": "¿Cómo protegemos la rentabilidad y tarifas del estudio?",
            "kpis": [
                {
                    "nombre": "Cobertura Preventiva de Tarifa por Hitos (Smart Pricing)",
                    "tipo": "Leading",
                    "formula": "Recall @τ* sobre causas que excederán 60 días hábiles",
                    "smart": "Detectar ≥ 65% de las demoras críticas al ingresar solicitud (Test 2024–25)",
                    "actual": round(rec_val * 100.0, 1),
                    "actual_txt": f"{rec_val*100:.1f}%",
                    "meta_txt": "≥ 65,0%",
                    "semaforo": _sem(rec_val * 100.0, 65.0, 55.0, True),
                },
                {
                    "nombre": "Productividad Telemática (Ahorro de Traslados)",
                    "tipo": "Lagging",
                    "formula": "% audiencias realizadas por videoconferencia (Ley 21.394)",
                    "smart": "Sostener ≥ 30% de comparecencia remota en el período vigente 2024–25",
                    "actual": round(pct_vc, 1),
                    "actual_txt": f"{pct_vc:.1f}%",
                    "meta_txt": "≥ 30,0%",
                    "semaforo": _sem(pct_vc, 30.0, 20.0, True),
                },
            ],
        },
        {
            "id": "clientes",
            "nombre": "2. Perspectiva del Cliente",
            "pregunta": "¿Cómo cumplimos plazos realistas y cautelares oportunas?",
            "kpis": [
                {
                    "nombre": "Cumplimiento del SLA Legal (≤ 30 días, Ley N° 19.968)",
                    "tipo": "Lagging",
                    "formula": "% audiencias agendadas dentro de 30 días hábiles L–S",
                    "smart": "Alcanzar ≥ 55% de audiencias dentro del plazo ordinario legal en 2024–25",
                    "actual": round(pct_sla30, 1),
                    "actual_txt": f"{pct_sla30:.1f}%",
                    "meta_txt": "≥ 55,0%",
                    "semaforo": _sem(pct_sla30, 55.0, 40.0, True),
                },
                {
                    "nombre": "Confiabilidad Probabilística de Pronóstico al Cliente",
                    "tipo": "Leading",
                    "formula": "Error medio de calibración ECE en escala de probabilidad",
                    "smart": "Mantener sesgo de probabilidad ECE ≤ 2,5% tras deriva temporal Prior-Shift",
                    "actual": round(ece_val * 100.0, 2),
                    "actual_txt": f"{ece_val*100:.2f}%",
                    "meta_txt": "≤ 2,50%",
                    "semaforo": _sem(ece_val * 100.0, 2.5, 4.0, False),
                },
            ],
        },
        {
            "id": "procesos",
            "nombre": "3. Perspectiva de Procesos Internos",
            "pregunta": "¿En qué cuellos de botella de sala debemos actuar?",
            "kpis": [
                {
                    "nombre": "Mediana de Espera Judicial",
                    "tipo": "Lagging",
                    "formula": "Mediana días hábiles entre FECHA_PROGRAMACION y FECHA_AUDIENCIA",
                    "smart": "Mantener mediana jurisdiccional ≤ 30 días hábiles (límite Ley 19.968)",
                    "actual": round(mediana_rec, 1),
                    "actual_txt": f"{mediana_rec:.0f} d",
                    "meta_txt": "≤ 30 d",
                    "semaforo": _sem(mediana_rec, 30.0, 45.0, False),
                },
                {
                    "nombre": "Incidencia de Congestión Severa (> 60 días)",
                    "tipo": "Leading",
                    "formula": "% audiencias con espera superior a 60 días hábiles (>2× SLA)",
                    "smart": "Alertar focos sobre umbral operativo ≤ 20% en período reciente",
                    "actual": round(pct_sev60, 1),
                    "actual_txt": f"{pct_sev60:.1f}%",
                    "meta_txt": "≤ 20,0%",
                    "semaforo": _sem(pct_sev60, 20.0, 35.0, False),
                },
                {
                    "nombre": "Saturación Bloque Horario Punta (10:00–11:59) y Continuaciones",
                    "tipo": "Lagging",
                    "formula": f"% en franja 10–12h (tasa continuación juicios: {pct_cont:.1f}%)",
                    "smart": "Evitar sobreconcentración > 42% en bloque central para reducir colisiones",
                    "actual": round(pct_mc, 1),
                    "actual_txt": f"{pct_mc:.1f}%",
                    "meta_txt": "≤ 42,0%",
                    "semaforo": _sem(pct_mc, 42.0, 48.0, False),
                },
            ],
        },
        {
            "id": "aprendizaje",
            "nombre": "4. Aprendizaje, Datos y Crecimiento",
            "pregunta": "¿Cómo sostenemos la calidad analítica y escalabilidad?",
            "kpis": [
                {
                    "nombre": "Capacidad Predictiva Sin Fuga (ROC-AUC Out-of-Time)",
                    "tipo": "Leading",
                    "formula": "ROC-AUC en test ciego futuro 2024–2025 (atributos < T)",
                    "smart": "Superar ROC-AUC ≥ 0,80 con cero degradación interanual",
                    "actual": round(roc_val, 4),
                    "actual_txt": f"{roc_val:.4f}",
                    "meta_txt": "≥ 0,8000",
                    "semaforo": _sem(roc_val, 0.80, 0.75, True),
                },
                {
                    "nombre": "Integridad, Gobernanza y Cobertura Territorial",
                    "tipo": "Leading",
                    "formula": "Completitud post-rescate 2023 + tribunales activos en el motor",
                    "smart": "100% completitud (0 nulos) y ≥ 15 tribunales calibrados por región",
                    "actual": cov_tribs,
                    "actual_txt": f"100% · {cov_tribs} juzgados",
                    "meta_txt": "100% · ≥15 juzgados",
                    "semaforo": "verde",
                },
            ],
        },
    ]

    okrs = [
        {
            "objetivo": "Sustituir la estimación intuitiva de plazos por gestión anticipada basada en EPM y ML explicable",
            "ciclo": "Trimestre Q4 2026",
            "key_results": [
                {
                    "kr": "KR1 · Alcanzar cobertura preventiva ≥ 65% sobre demoras severas > 60d (Recall @τ*)",
                    "actual": f"{rec_val*100:.1f}%",
                    "meta": "65,0%",
                    "progreso_pct": min(100, round(rec_val * 100.0 / 65.0 * 100.0, 1)),
                },
                {
                    "kr": "KR2 · Escalar cobertura territorial desde 15 juzgados MVP a 30 juzgados (Valparaíso + RM)",
                    "actual": "30 juzgados",
                    "meta": "30 juzgados",
                    "progreso_pct": 100.0,
                },
                {
                    "kr": "KR3 · Mantener error de calibración probabilística ECE ≤ 2,5% ante cambios de régimen",
                    "actual": f"{ece_val*100:.2f}%",
                    "meta": "≤ 2,50%",
                    "progreso_pct": min(100, round(min(2.5 / max(ece_val * 100.0, 0.1), 1.0) * 100.0, 1)),
                },
            ],
        }
    ]

    return {
        "region": region,
        "region_label": region_lbl,
        "universo_reciente_n": int(len(df_rec)),
        "perspectivas": perspectivas,
        "okrs": okrs,
        "epm_cycle": [
            {"paso": "1. Planificar", "desc": "Fijar metas SMART por perspectiva (SLA ≤30d, Recall ≥65%, ECE ≤2,5%)"},
            {"paso": "2. Ejecutar", "desc": "Evaluar cada nueva solicitud de audiencia en /prediccion antes de cotizar"},
            {"paso": "3. Medir", "desc": "Monitorear colas realizadas en BI (/bi) y semáforos Leading/Lagging en /bsc"},
            {"paso": "4. Analizar y Mejorar", "desc": "Recalibrar Prior-Shift y reasignar tarifas/cautelares según variación real"},
        ],
    }


@app.get("/api/model-audit")
def get_model_audit(region: str = Query(default="valpo")) -> Dict[str, Any]:
    """Entrega auditoría completa de modelos, Dummy 0a/0b, 1-Var, Bootstraps, 2024 vs 2025 y SHAP."""
    if region not in ("valpo", "rm"):
        region = "valpo"
    s = _load_metrics_summary(region)

    orden_modelos = [
        ("Dummy Basal", "0a. Dummy Basal (Clase Mayoritaria · Todo=0)"),
        ("Dummy Invertido (Clase Minoritaria)", "0b. Dummy Invertido (Clase Minoritaria Y=1 · Todo=1)"),
        ("Logística 1-Var (TRIBUNAL_CORTO)", "1a. Logística 1-Var: TRIBUNAL_CORTO (Baseline)"),
        ("Logística 1-Var (TIPO_AUDIENCIA)", "1b. Logística 1-Var: TIPO_AUDIENCIA (Baseline)"),
        ("XGBoost Avance 3 (8 vars)", "2. XGBoost Base (8 variables estáticas)"),
        ("Regresión Logística", "3. Regresión Logística (Splines + Interacción)"),
        ("Random Forest", "4. Random Forest Afinado"),
        ("LightGBM", "5. LightGBM Afinado"),
        ("CatBoost", "6. CatBoost Afinado"),
        ("XGBoost", "7. Modelo Final Calibrado (XGBoost+RF + Prior-Shift)"),
    ]
    tabla_modelos = []
    tr = s["test_results"]
    for k, lbl in orden_modelos:
        if k not in tr:
            continue
        m = tr[k]
        tabla_modelos.append({
            "clave": k,
            "modelo": lbl,
            "roc_auc": round(float(m["test_roc_auc"]), 4),
            "pr_auc": round(float(m["test_ap"]), 4),
            "lift": round(float(m.get("test_lift", m["test_ap"] / max(s["test_prev"], 1e-6))), 2),
            "brier": round(float(m.get("test_brier", 0.0)), 4),
            "ece": round(float(m.get("test_ece", 0.0)), 4),
            "acc_opt": round(float(m.get("test_acc_opt", m["test_acc_35"])) * 100.0, 2),
            "prec_opt": round(float(m.get("test_prec_opt", m["test_prec_35"])) * 100.0, 2),
            "rec_opt": round(float(m.get("test_rec_opt", m["test_rec_35"])) * 100.0, 2),
            "f1_opt": round(float(m.get("test_f1_opt", m["test_f1_35"])), 4),
            "cm_opt": m.get("cm_opt", m.get("cm_35")),
        })

    ia = s.get("interannual_2024_vs_2025", {})
    interanual = []
    for yr in ["2024", "2025"]:
        if yr in ia:
            fc = ia[yr]["final_calibrated"]
            rw = ia[yr]["raw_uncalibrated"]
            interanual.append({
                "anio": yr,
                "n": int(ia[yr]["n"]),
                "prev_pct": round(float(fc["prevalence"]) * 100.0, 2),
                "mean_prob_pct": round(float(fc["mean_prob"]) * 100.0, 2),
                "roc_auc": round(float(fc["roc_auc"]), 4),
                "pr_auc": round(float(fc["pr_auc"]), 4),
                "ece_cal": round(float(fc["ece"]), 4),
                "ece_raw": round(float(rw["ece"]), 4),
            })

    bs = s.get("bootstrap_summary", {})
    return {
        "region": region,
        "region_label": "Región de Valparaíso (C.A. Valparaíso · MVP)" if region == "valpo" else "Región Metropolitana (C.A. Santiago y San Miguel)",
        "dataset_total_rows": int(s["dataset_total_rows"]),
        "train_recent_rows": int(s["train_recent_rows"]),
        "train_recent_prev_pct": round(float(s["train_recent_prev"]) * 100.0, 2),
        "test_rows": int(s["test_rows"]),
        "test_prev_pct": round(float(s["test_prev"]) * 100.0, 2),
        "n_unique_cases_test": int(bs.get("n_unique_cases_test", s["dataset_total_cases"])),
        "tau_opt": float(s.get("operational_threshold", 0.35)),
        "tau_green": float(s.get("threshold_opt", {}).get("tau_green", 0.20)),
        "roc_ci95": [round(float(x), 4) for x in bs.get("XGBoost_ROCAUC_ci95", [0, 0])],
        "pr_ci95": [round(float(x), 4) for x in bs.get("XGBoost_AP_ci95", [0, 0])],
        "tabla_modelos": tabla_modelos,
        "interanual": interanual,
        "shap_pillars": s.get("shap_grouped_pillars", []),
        "top_shap_features": s.get("top_shap_features", [])[:8],
    }
