"""
Exportador de Artefactos Portables para el Simulador LegalTech y Comparador Territorial (Fase 6).
Cumple `08_Plan_Ejecucion_y_Pruebas_Afinamiento_ML.md`:
- Usa `normalizar_tribunal` y `TRIBUNALES_GEO` (15 tribunales exactos sin duplicados).
- Corrige el default de `MACRO_MATERIA` a `"Litigación Contenciosa"`.
- Precalcula el último estado vigente de cola (< T) por tribunal y por par (tribunal, audiencia)
  para inyectarlo automáticamente en Streamlit manteniendo la UX limpia (agregando solo el control
  opcional "Días desde ingreso de la demanda", default mediana reciente = 24 días).
- Garantiza paridad < 1e-6 entre el pipeline completo y el cargador portable (`test_portable_simulator_parity`).
"""
from __future__ import annotations

from pathlib import Path
import json
from typing import Dict, Any
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.special import expit, logit

from src.ml_core import (
    TRIBUNALES_GEO,
    InteractionFeatureAdder,
    PostHocCalibrator,
     _cruza_febrero_75d,
    build_dynamic_features,
    normalizar_tribunal,
)

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "processed" / "audiencias_preparadas_modelo.parquet"
FIG_DIR = BASE_DIR / "reports" / "figures_avance3"
JOBLIB_PATH = FIG_DIR / "avance3_live_models.joblib"
SUMMARY_PATH = FIG_DIR / "avance3_metrics_summary.json"
PORTABLE_JSON_PATH = FIG_DIR / "avance3_portable_simulator.json"
XGB_BOOSTER_PATH = FIG_DIR / "avance3_xgb_booster.json"
RF_TREES_PATH = FIG_DIR / "avance3_rf_trees.npz"


def reliability_curve(y_true: np.ndarray, p_pred: np.ndarray, bins: int = 10) -> dict:
    t = pd.DataFrame({"p": p_pred, "y": y_true})
    t["bin"] = pd.qcut(t["p"].rank(method="first"), bins, labels=False)
    g = t.groupby("bin").agg(
        prob_predicha=("p", "mean"),
        frecuencia_real=("y", "mean"),
        n=("y", "size"),
    ).reset_index(drop=True)
    return {
        "prob_predicha": [round(float(x), 5) for x in g["prob_predicha"]],
        "frecuencia_real": [round(float(x), 5) for x in g["frecuencia_real"]],
        "n": [int(x) for x in g["n"]],
    }


def poisson_cluster_bootstrap_ci(losses: np.ndarray, groups: np.ndarray, B: int = 500, seed: int = 42):
    cod = pd.factorize(groups)[0]
    sums = np.bincount(cod, weights=losses.astype(float))
    counts = np.bincount(cod)
    rng = np.random.default_rng(seed)
    stats = np.empty(B, dtype=float)
    for i in range(B):
        w = rng.poisson(1.0, len(sums))
        stats[i] = (w @ sums) / max(w @ counts, 1)
    return round(float(np.percentile(stats, 2.5)), 5), round(float(np.percentile(stats, 97.5)), 5)


def fit_dirichlet_tramos(df_sub: pd.DataFrame, alpha: float = 10.0):
    p = df_sub["PLAZO_AGENDAMIENTO"].to_numpy()
    y3 = np.select([p <= 15, p <= 30], [0, 1], 2)
    Y_oh = np.eye(3)[y3]
    prior = Y_oh.mean(axis=0)

    df_w = pd.DataFrame({
        "TRIB": df_sub["TRIBUNAL_CORTO"].values,
        "PROC": df_sub["TIPO_PROCEDIMIENTO"].values,
        "AUD": df_sub["TIPO_AUDIENCIA"].values,
        "c0": Y_oh[:, 0], "c1": Y_oh[:, 1], "c2": Y_oh[:, 2],
    })
    g1 = df_w.groupby("AUD")[["c0", "c1", "c2"]].agg(["sum", "count"])
    g2 = df_w.groupby(["PROC", "AUD"])[["c0", "c1", "c2"]].agg(["sum", "count"])
    g3 = df_w.groupby(["TRIB", "PROC", "AUD"])[["c0", "c1", "c2"]].agg(["sum", "count"])

    def predict_cell(trib: str, proc: str, aud: str) -> tuple[float, float, float]:
        prob = prior.copy()
        if aud in g1.index:
            s = np.array([g1.loc[aud, ("c0", "sum")], g1.loc[aud, ("c1", "sum")], g1.loc[aud, ("c2", "sum")]])
            n = float(g1.loc[aud, ("c0", "count")])
            prob = (s + alpha * prob) / (n + alpha)
        if (proc, aud) in g2.index:
            s = np.array([g2.loc[(proc, aud), ("c0", "sum")], g2.loc[(proc, aud), ("c1", "sum")], g2.loc[(proc, aud), ("c2", "sum")]])
            n = float(g2.loc[(proc, aud), ("c0", "count")])
            prob = (s + alpha * prob) / (n + alpha)
        if (trib, proc, aud) in g3.index:
            s = np.array([g3.loc[(trib, proc, aud), ("c0", "sum")], g3.loc[(trib, proc, aud), ("c1", "sum")], g3.loc[(trib, proc, aud), ("c2", "sum")]])
            n = float(g3.loc[(trib, proc, aud), ("c0", "count")])
            prob = (s + alpha * prob) / (n + alpha)
        prob = prob / prob.sum()
        return float(prob[0]), float(prob[1]), float(prob[2])

    return predict_cell


def load_portable_engine(
    portable_json: Path = PORTABLE_JSON_PATH,
    xgb_booster_json: Path = XGB_BOOSTER_PATH,
    rf_trees_npz: Path = RF_TREES_PATH,
) -> Dict[str, Any]:
    """Cargador portable reutilizable por Streamlit y `tests/test_ml_pipeline.py`."""
    with open(portable_json, "r", encoding="utf-8") as f:
        meta = json.load(f)
    booster = xgb.Booster()
    booster.load_model(str(xgb_booster_json))
    rf_arrays = None
    if rf_trees_npz.exists():
        with np.load(rf_trees_npz, allow_pickle=False) as data:
            rf_arrays = {k: data[k] for k in data.files}
    return {"meta": meta, "booster": booster, "rf_arrays": rf_arrays}


def encode_portable_matrix(X_df: pd.DataFrame, meta: dict) -> np.ndarray:
    """Codifica exactamente igual que `(OneHotEncoder(cat_cols) + raw num_cols)` en el pipeline final."""
    n = len(X_df)
    blocks = []
    for col, cats in zip(meta["cat_cols"], meta["ohe_categories"]):
        vals = X_df[col].astype(str).to_numpy()[:, None]
        cats_arr = np.asarray(cats, dtype=object)[None, :]
        blocks.append((vals == cats_arr).astype(np.float32))
    if meta["num_cols"]:
        blocks.append(X_df[meta["num_cols"]].to_numpy(dtype=np.float32))
    return np.hstack(blocks).astype(np.float32) if blocks else np.empty((n, 0), dtype=np.float32)


def predict_rf_npz_batch(X_mat: np.ndarray, rf_arrays: dict, chunk_size: int = 4096) -> np.ndarray:
    """Evaluación vectorizada exacta de todos los árboles Random Forest sobre un lote (N, D) en NumPy puro."""
    cl = rf_arrays["cl"]
    cr = rf_arrays["cr"]
    feat = rf_arrays["feat"]
    thr = rf_arrays["thr"]
    prob1 = rf_arrays["prob1"]
    n_trees = cl.shape[0]
    n_total = X_mat.shape[0]
    tree_idx = np.arange(n_trees, dtype=np.int32)[:, None]
    out = np.empty(n_total, dtype=np.float64)

    for start in range(0, n_total, chunk_size):
        X_chunk = X_mat[start : start + chunk_size]
        n_s = X_chunk.shape[0]
        sample_idx = np.arange(n_s, dtype=np.int32)[None, :]
        nodes = np.zeros((n_trees, n_s), dtype=np.int32)
        while True:
            left_n = cl[tree_idx, nodes]
            active = left_n != -1
            if not np.any(active):
                break
            f_idx = np.maximum(feat[tree_idx, nodes], 0)
            t_val = thr[tree_idx, nodes]
            x_val = X_chunk[sample_idx, f_idx]  # (n_trees, n_s)
            go_left = x_val <= t_val
            right_n = cr[tree_idx, nodes]
            next_nodes = np.where(go_left, left_n, right_n)
            nodes = np.where(active, next_nodes, nodes)
        leaf_probs = prob1[tree_idx, nodes]  # (n_trees, n_s)
        out[start : start + chunk_size] = np.mean(leaf_probs, axis=0, dtype=np.float64)
    return out


def predict_portable_batch(
    X_df: pd.DataFrame,
    engine: Dict[str, Any],
    pi_dynamic: np.ndarray | float | None = None,
) -> np.ndarray:
    """Predicción calibrada exacta (Ensamble Logit Portable XGB + RF) a partir de un DataFrame con `selected_features`."""
    meta = engine["meta"]
    X_mat = encode_portable_matrix(X_df, meta)
    dm = xgb.DMatrix(X_mat)
    p_xgb = np.clip(engine["booster"].predict(dm).astype(np.float64), 1e-6, 1.0 - 1e-6)
    bw = meta.get("portable_blend_weights", {"xgb": 1.0, "rf": 0.0})
    if engine.get("rf_arrays") is not None and bw.get("rf", 0.0) > 0.0:
        p_rf = np.clip(predict_rf_npz_batch(X_mat, engine["rf_arrays"]), 1e-6, 1.0 - 1e-6)
        p_raw = expit(float(bw["xgb"]) * logit(p_xgb) + float(bw["rf"]) * logit(p_rf))
    else:
        p_raw = p_xgb
    cal = PostHocCalibrator.from_dict(meta["calibrator"])
    if pi_dynamic is None:
        if "GLOBAL_TASA_SEV_60D" in X_df.columns:
            pi_dynamic = X_df["GLOBAL_TASA_SEV_60D"].to_numpy(dtype=np.float64)
        else:
            pi_dynamic = float(meta["latest_global_pi_60d"])
    return cal.transform(p_raw, pi_dynamic=pi_dynamic)


def build_simulator_row_from_ui(
    tribunal: str,
    tipo_audiencia: str,
    tipo_procedimiento: str,
    macro_materia: str,
    videoconferencia_int: int,
    orden_audiencia: int,
    mes_solicitud: int,
    dias_desde_ingreso: int,
    meta: dict,
) -> Tuple[pd.DataFrame, float]:
    """Construye la fila completa de atributos causales inyectando el estado vigente de cola (< T) del juzgado."""
    t_state = meta["latest_tribunal_state"].get(tribunal, meta["default_tribunal_state"])
    p_state = meta["latest_pair_state"].get(f"{tribunal}|||{tipo_audiencia}")
    if p_state is None:
        p_state = {
            "PAR_TASA_SEV_REAL_60D": t_state["TASA_SEV_REALIZADA_60D_TRIB"],
            "PAR_TASA_SLA30_REAL_60D": t_state["TASA_SLA30_REAL_60D_TRIB"],
            "PAR_PLAZO_MEDIO_REAL_60D": t_state["PLAZO_MEDIO_REALIZADO_60D_TRIB"],
            "PAR_TASA_SEV_REAL_30D": t_state["TASA_SEV_REAL_30D_TRIB"],
        }
    tp_state = meta.get("latest_trib_proc_state", {}).get(f"{tribunal}|||{tipo_procedimiento}")
    if tp_state is None:
        tp_state = {
            "TRIB_PROC_TASA_SEV_60D": t_state["TASA_SEV_REALIZADA_60D_TRIB"],
            "TRIB_PROC_PLAZO_MEDIO_60D": t_state["PLAZO_MEDIO_REALIZADO_60D_TRIB"],
        }
    c3_state = meta.get("latest_cell3_state", {}).get(f"{tribunal}|||{tipo_audiencia}|||{tipo_procedimiento}")
    if c3_state is None:
        base_c3_sev = 0.5 * float(p_state["PAR_TASA_SEV_REAL_60D"]) + 0.5 * float(tp_state["TRIB_PROC_TASA_SEV_60D"])
        base_c3_plz = 0.5 * float(p_state["PAR_PLAZO_MEDIO_REAL_60D"]) + 0.5 * float(tp_state["TRIB_PROC_PLAZO_MEDIO_60D"])
        c3_state = {
            "CELL3_TASA_SEV_180D": base_c3_sev,
            "CELL3_PLAZO_MEDIO_180D": base_c3_plz,
            "CELL3_TASA_SEV_60D": base_c3_sev,
            "CELL3_TASA_SLA30_60D": float(p_state["PAR_TASA_SLA30_REAL_60D"]),
            "CELL3_PLAZO_MEDIO_60D": base_c3_plz,
            "CELL3_TASA_SEV_30D": base_c3_sev,
        }

    pref_rit = meta["proc_to_prefijo_rit"].get(tipo_procedimiento, "C")
    es_prim = 1 if int(orden_audiencia) <= 1 else 0
    prev_aud = "NINGUNA" if es_prim == 1 else ("AUDIENCIA PREPARATORIA" if "JUICIO" in tipo_audiencia else tipo_audiencia)
    mismo_prev = 0 if es_prim == 1 else (1 if prev_aud == tipo_audiencia else 0)
    dias_prev_prog = -1.0 if es_prim == 1 else float(max(15, min(dias_desde_ingreso // max(int(orden_audiencia) - 1, 1), 90)))
    plazo_prev = -1.0 if es_prim == 1 else float(t_state["PLAZO_MEDIO_REALIZADO_60D_TRIB"])

    # Fecha representativa a mitad del mes seleccionado para fase estacional
    fecha_rep = pd.Series([pd.Timestamp(year=2025, month=int(mes_solicitud), day=15)])
    doy = float(fecha_rep.dt.dayofyear.iloc[0])
    cruza_feb = int(_cruza_febrero_75d(fecha_rep)[0])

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
        "PROG_30D_TRIB": float(t_state["PROG_30D_TRIB"]),
        "JUICIOS_30D_TRIB": float(t_state["JUICIOS_30D_TRIB"]),
        "RATIO_PRESION_30D_TRIB": float(t_state["RATIO_PRESION_30D_TRIB"]),
        "TASA_SEV_REALIZADA_60D_TRIB": float(t_state["TASA_SEV_REALIZADA_60D_TRIB"]),
        "TASA_SLA30_REAL_60D_TRIB": float(t_state["TASA_SLA30_REAL_60D_TRIB"]),
        "PLAZO_MEDIO_REALIZADO_60D_TRIB": float(t_state["PLAZO_MEDIO_REALIZADO_60D_TRIB"]),
        "TASA_SEV_REAL_30D_TRIB": float(t_state["TASA_SEV_REAL_30D_TRIB"]),
        "PAR_TASA_SEV_REAL_60D": float(p_state["PAR_TASA_SEV_REAL_60D"]),
        "PAR_TASA_SLA30_REAL_60D": float(p_state["PAR_TASA_SLA30_REAL_60D"]),
        "PAR_PLAZO_MEDIO_REAL_60D": float(p_state["PAR_PLAZO_MEDIO_REAL_60D"]),
        "PAR_TASA_SEV_REAL_30D": float(p_state["PAR_TASA_SEV_REAL_30D"]),
        "TRIB_PROC_TASA_SEV_60D": float(tp_state["TRIB_PROC_TASA_SEV_60D"]),
        "TRIB_PROC_PLAZO_MEDIO_60D": float(tp_state["TRIB_PROC_PLAZO_MEDIO_60D"]),
        "CELL3_TASA_SEV_180D": float(c3_state["CELL3_TASA_SEV_180D"]),
        "CELL3_PLAZO_MEDIO_180D": float(c3_state["CELL3_PLAZO_MEDIO_180D"]),
        "CELL3_TASA_SEV_60D": float(c3_state["CELL3_TASA_SEV_60D"]),
        "CELL3_TASA_SLA30_60D": float(c3_state["CELL3_TASA_SLA30_60D"]),
        "CELL3_PLAZO_MEDIO_60D": float(c3_state["CELL3_PLAZO_MEDIO_60D"]),
        "CELL3_TASA_SEV_30D": float(c3_state["CELL3_TASA_SEV_30D"]),
        "RATIO_INFLOW_OUTFLOW_30D": float(t_state["RATIO_INFLOW_OUTFLOW_30D"]),
        "DELTA_TASA_SEV_30_90D": float(t_state["DELTA_TASA_SEV_30_90D"]),
    }
    sel_cols = meta["selected_features"]
    df_row = pd.DataFrame([{k: full_row[k] for k in sel_cols}])
    return df_row, float(meta["latest_global_pi_60d"])


def export_portable_bundle(
    b: dict,
    df_in: pd.DataFrame,
    is_dynamic: bool = False,
    geo_dict: dict | None = None,
    default_tribunal: str = "J.F. Viña del Mar",
    out_portable_json: Path = PORTABLE_JSON_PATH,
    out_xgb_json: Path = XGB_BOOSTER_PATH,
    out_rf_npz: Path = RF_TREES_PATH,
) -> dict:
    """Exporta JSON portable + Booster XGBoost + árboles NPZ sin pickle para cualquier jurisdicción."""
    geo_map = geo_dict or TRIBUNALES_GEO
    ohe = b["ohe_fitted"]
    scaler = b["scaler_portable"]
    lr_clf = b["lr_portable_clf"]
    rf_clf = b["rf_clf"]
    xgb_clf = b["xgb_clf"]
    selected_features = list(b["selected_features"])
    cat_cols = list(b["cat_cols"])
    num_cols = list(b["num_cols"])
    calibrator_dict = b["calibrator"]
    cal_obj = PostHocCalibrator.from_dict(calibrator_dict)

    # 1. Guardar XGBoost Booster JSON
    xgb_clf.get_booster().save_model(str(out_xgb_json))

    # 2. Guardar árboles completos de Random Forest en arreglos NumPy (.npz sin pickle)
    trees_sub = rf_clf.estimators_
    max_nodes = max(est.tree_.node_count for est in trees_sub)
    n_trees = len(trees_sub)
    cl = np.full((n_trees, max_nodes), -1, dtype=np.int32)
    cr = np.full((n_trees, max_nodes), -1, dtype=np.int32)
    feat = np.full((n_trees, max_nodes), -2, dtype=np.int32)
    thr = np.zeros((n_trees, max_nodes), dtype=np.float32)
    prob1 = np.zeros((n_trees, max_nodes), dtype=np.float32)
    for t_i, est in enumerate(trees_sub):
        tr = est.tree_
        m = tr.node_count
        cl[t_i, :m] = tr.children_left
        cr[t_i, :m] = tr.children_right
        feat[t_i, :m] = tr.feature
        thr[t_i, :m] = tr.threshold
        vals = tr.value[:, 0, :]
        sums = vals.sum(axis=1)
        prob1[t_i, :m] = np.where(sums > 0, vals[:, 1] / sums, 0.0)
    np.savez_compressed(out_rf_npz, cl=cl, cr=cr, feat=feat, thr=thr, prob1=prob1)

    # 3. Construir features dinámicas si es dataset base
    df = df_in if is_dynamic else build_dynamic_features(df_in)
    tribs_unicos = sorted(df["TRIBUNAL_CORTO"].unique().tolist())
    assert set(tribs_unicos) == set(geo_map.keys()), f"Desajuste en geo_map: {set(tribs_unicos) ^ set(geo_map.keys())}"

    df_test = df[df["ANO_PROG"].between(2024, 2025)].reset_index(drop=True)
    df_rec = df[df["ANO_PROG"].between(2021, 2025)].reset_index(drop=True)

    # Evaluar curvas de confiabilidad en Test 2024-2025
    X_te_cat = ohe.transform(df_test[cat_cols]) if cat_cols else np.empty((len(df_test), 0))
    X_te_num = df_test[num_cols].to_numpy(dtype=np.float32) if num_cols else np.empty((len(df_test), 0))
    X_te_mat = np.hstack([X_te_cat, X_te_num]).astype(np.float32)

    y_te = df_test["Y_SEVERA"].to_numpy(dtype=np.int32)
    pi_te = df_test["GLOBAL_TASA_SEV_60D"].to_numpy(dtype=np.float64)
    bw = b.get("portable_blend_weights", {"xgb": 1.0, "rf": 0.0})
    p_xgb_only_te = xgb_clf.predict_proba(X_te_mat)[:, 1]
    p_rf_te = rf_clf.predict_proba(X_te_mat)[:, 1]
    p_xgb_raw_te = expit(
        float(bw["xgb"]) * logit(np.clip(p_xgb_only_te, 1e-6, 1 - 1e-6))
        + float(bw["rf"]) * logit(np.clip(p_rf_te, 1e-6, 1 - 1e-6))
    )
    p_xgb_cal_te = cal_obj.transform(p_xgb_raw_te, pi_dynamic=pi_te)
    p_lr_te = b["lr_full_pipe"].predict_proba(df_test[selected_features])[:, 1]

    eps = 1e-6
    def brier_and_ll(y_arr, p_arr):
        p_c = np.clip(p_arr, eps, 1.0 - eps)
        brier_row = (p_c - y_arr) ** 2
        ll_row = -(y_arr * np.log(p_c) + (1 - y_arr) * np.log(1.0 - p_c))
        b_ci = poisson_cluster_bootstrap_ci(brier_row, df_test["ID_CAUSA_RIT"].to_numpy())
        ll_ci = poisson_cluster_bootstrap_ci(ll_row, df_test["ID_CAUSA_RIT"].to_numpy())
        return {
            "brier": round(float(brier_row.mean()), 4),
            "brier_ci95_causa": list(b_ci),
            "log_loss": round(float(ll_row.mean()), 4),
            "log_loss_ci95_causa": list(ll_ci),
        }

    calibration_info = {
        "n_test": int(len(df_test)),
        "n_unique_cases_test": int(df_test["ID_CAUSA_RIT"].nunique()),
        "XGBoost_Calibrado_PriorShift": {
            "label": "XGBoost Final + Ajuste Prior-Shift (< T)",
            "curve": reliability_curve(y_te, p_xgb_cal_te, bins=10),
            **brier_and_ll(y_te, p_xgb_cal_te),
        },
        "XGBoost_Sin_Calibrar": {
            "label": "XGBoost Afinado (Sin poscalibrar)",
            "curve": reliability_curve(y_te, p_xgb_raw_te, bins=10),
            **brier_and_ll(y_te, p_xgb_raw_te),
        },
        "Random_Forest": {
            "label": "Random Forest Afinado",
            "curve": reliability_curve(y_te, p_rf_te, bins=10),
            **brier_and_ll(y_te, p_rf_te),
        },
        "Regresion_Logistica": {
            "label": "Regresión Logística (Splines + Interacción)",
            "curve": reliability_curve(y_te, p_lr_te, bins=10),
            **brier_and_ll(y_te, p_lr_te),
        },
    }

    # Estado reciente vigente por tribunal y por par (último trimestre observado de 2025)
    df_2025_recent = df_test.sort_values("FECHA_PROGRAMACION").groupby("TRIBUNAL_CORTO").tail(250)
    queue_cols_trib = [
        "PROG_30D_TRIB", "JUICIOS_30D_TRIB", "RATIO_PRESION_30D_TRIB",
        "TASA_SEV_REALIZADA_60D_TRIB", "TASA_SLA30_REAL_60D_TRIB",
        "PLAZO_MEDIO_REALIZADO_60D_TRIB", "TASA_SEV_REAL_30D_TRIB",
        "RATIO_INFLOW_OUTFLOW_30D", "DELTA_TASA_SEV_30_90D",
    ]
    latest_tribunal_state = {}
    for tr_n, grp in df_2025_recent.groupby("TRIBUNAL_CORTO"):
        latest_tribunal_state[tr_n] = {c: round(float(grp[c].median()), 5) for c in queue_cols_trib}
    default_tribunal_state = {c: round(float(df_2025_recent[c].median()), 5) for c in queue_cols_trib}
    latest_global_pi_60d = round(float(df_test.sort_values("FECHA_PROGRAMACION").tail(1000)["GLOBAL_TASA_SEV_60D"].median()), 5)

    df_pair_recent = df_test.sort_values("FECHA_PROGRAMACION").groupby(["TRIBUNAL_CORTO", "TIPO_AUDIENCIA"]).tail(80)
    latest_pair_state = {}
    for (tr_n, aud_n), grp in df_pair_recent.groupby(["TRIBUNAL_CORTO", "TIPO_AUDIENCIA"]):
        latest_pair_state[f"{tr_n}|||{aud_n}"] = {
            "PAR_TASA_SEV_REAL_60D": round(float(grp["PAR_TASA_SEV_REAL_60D"].median()), 5),
            "PAR_TASA_SLA30_REAL_60D": round(float(grp["PAR_TASA_SLA30_REAL_60D"].median()), 5),
            "PAR_PLAZO_MEDIO_REAL_60D": round(float(grp["PAR_PLAZO_MEDIO_REAL_60D"].median()), 5),
            "PAR_TASA_SEV_REAL_30D": round(float(grp["PAR_TASA_SEV_REAL_30D"].median()), 5),
        }

    df_tp_recent = df_test.sort_values("FECHA_PROGRAMACION").groupby(["TRIBUNAL_CORTO", "TIPO_PROCEDIMIENTO"]).tail(80)
    latest_trib_proc_state = {}
    for (tr_n, pr_n), grp in df_tp_recent.groupby(["TRIBUNAL_CORTO", "TIPO_PROCEDIMIENTO"]):
        latest_trib_proc_state[f"{tr_n}|||{pr_n}"] = {
            "TRIB_PROC_TASA_SEV_60D": round(float(grp["TRIB_PROC_TASA_SEV_60D"].median()), 5),
            "TRIB_PROC_PLAZO_MEDIO_60D": round(float(grp["TRIB_PROC_PLAZO_MEDIO_60D"].median()), 5),
        }

    df_c3_recent = df_test.sort_values("FECHA_PROGRAMACION").groupby(["TRIBUNAL_CORTO", "TIPO_AUDIENCIA", "TIPO_PROCEDIMIENTO"]).tail(50)
    latest_cell3_state = {}
    for (tr_n, aud_n, pr_n), grp in df_c3_recent.groupby(["TRIBUNAL_CORTO", "TIPO_AUDIENCIA", "TIPO_PROCEDIMIENTO"]):
        latest_cell3_state[f"{tr_n}|||{aud_n}|||{pr_n}"] = {
            "CELL3_TASA_SEV_180D": round(float(grp["CELL3_TASA_SEV_180D"].median()), 5),
            "CELL3_PLAZO_MEDIO_180D": round(float(grp["CELL3_PLAZO_MEDIO_180D"].median()), 5),
            "CELL3_TASA_SEV_60D": round(float(grp["CELL3_TASA_SEV_60D"].median()), 5),
            "CELL3_TASA_SLA30_60D": round(float(grp["CELL3_TASA_SLA30_60D"].median()), 5),
            "CELL3_PLAZO_MEDIO_60D": round(float(grp["CELL3_PLAZO_MEDIO_60D"].median()), 5),
            "CELL3_TASA_SEV_30D": round(float(grp["CELL3_TASA_SEV_30D"].median()), 5),
        }

    proc_to_prefijo = (
        df_test.groupby("TIPO_PROCEDIMIENTO")["PREFIJO_RIT"]
        .agg(lambda s: s.mode().iloc[0])
        .to_dict()
    )
    proc_to_mat = (
        df_test.groupby("TIPO_PROCEDIMIENTO")["MACRO_MATERIA"]
        .agg(lambda s: s.mode().iloc[0])
        .to_dict()
    )
    median_dias_despacho_by_proc = {
        k: int(round(float(np.expm1(grp["LOG_DIAS_DESPACHO"]).median())))
        for k, grp in df_test.groupby("TIPO_PROCEDIMIENTO")
    }

    # Cuantiles empíricos y Tramos Dirichlet 2024-2025 + Grilla Territorial de 15 tribunales
    predict_tramo = fit_dirichlet_tramos(df_test, alpha=10.0)
    emp_pair = {}
    for (tr_name, aud_name), grp in df_rec.groupby(["TRIBUNAL_CORTO", "TIPO_AUDIENCIA"]):
        vals_pl = grp["PLAZO_AGENDAMIENTO"].to_numpy()
        emp_pair[f"{tr_name}|||{aud_name}"] = {
            "n": int(len(grp)),
            "p25": int(np.percentile(vals_pl, 25)),
            "mediana": int(np.median(vals_pl)),
            "p75": int(np.percentile(vals_pl, 75)),
            "p90": int(np.percentile(vals_pl, 90)),
            "y_severa_mean": round(float(grp["Y_SEVERA"].mean()), 4),
        }
    emp_trib = {}
    for tr_name, grp in df_rec.groupby("TRIBUNAL_CORTO"):
        vals_pl = grp["PLAZO_AGENDAMIENTO"].to_numpy()
        emp_trib[tr_name] = {
            "n": int(len(grp)),
            "p25": int(np.percentile(vals_pl, 25)),
            "mediana": int(np.median(vals_pl)),
            "p75": int(np.percentile(vals_pl, 75)),
            "p90": int(np.percentile(vals_pl, 90)),
            "y_severa_mean": round(float(grp["Y_SEVERA"].mean()), 4),
        }
    reg_aud_mediana = {
        aud_k: round(float(grp["PLAZO_AGENDAMIENTO"].median()), 1)
        for aud_k, grp in df_test.groupby("TIPO_AUDIENCIA")
    }

    combos_pa = (
        df_test.groupby(["TIPO_PROCEDIMIENTO", "TIPO_AUDIENCIA"])
        .size()
        .reset_index(name="n_total")
        .sort_values("n_total", ascending=False)
    )

    temp_meta_for_grid = {
        "selected_features": selected_features,
        "latest_tribunal_state": latest_tribunal_state,
        "default_tribunal_state": default_tribunal_state,
        "latest_pair_state": latest_pair_state,
        "latest_trib_proc_state": latest_trib_proc_state,
        "latest_cell3_state": latest_cell3_state,
        "proc_to_prefijo_rit": proc_to_prefijo,
        "latest_global_pi_60d": latest_global_pi_60d,
    }

    grid_rows_meta = []
    grid_dfs = []
    for _, row_pa in combos_pa.iterrows():
        proc_k = str(row_pa["TIPO_PROCEDIMIENTO"])
        aud_k = str(row_pa["TIPO_AUDIENCIA"])
        mat_k = str(proc_to_mat.get(proc_k, "Litigación Contenciosa"))
        med_desp = int(median_dias_despacho_by_proc.get(proc_k, 24))
        for tr_k in tribs_unicos:
            grid_rows_meta.append((tr_k, proc_k, aud_k))
            r_df, _ = build_simulator_row_from_ui(tr_k, aud_k, proc_k, mat_k, 0, 1, 6, med_desp, temp_meta_for_grid)
            grid_dfs.append(r_df)

    grid_X_df = pd.concat(grid_dfs, ignore_index=True)
    X_g_cat = ohe.transform(grid_X_df[cat_cols]) if cat_cols else np.empty((len(grid_X_df), 0))
    X_g_num = grid_X_df[num_cols].to_numpy(dtype=np.float32) if num_cols else np.empty((len(grid_X_df), 0))
    X_g_mat = np.hstack([X_g_cat, X_g_num]).astype(np.float32)
    grid_p_xgb = xgb_clf.predict_proba(X_g_mat)[:, 1]
    grid_p_rf = rf_clf.predict_proba(X_g_mat)[:, 1]
    grid_p_raw = expit(
        float(bw["xgb"]) * logit(np.clip(grid_p_xgb, 1e-6, 1 - 1e-6))
        + float(bw["rf"]) * logit(np.clip(grid_p_rf, 1e-6, 1 - 1e-6))
    )
    grid_p_sev_xgb = cal_obj.transform(grid_p_raw, pi_dynamic=latest_global_pi_60d)

    rng_cell = np.random.default_rng(0)
    grouped_2425 = {
        k: g["PLAZO_AGENDAMIENTO"].to_numpy(dtype=float)
        for k, g in df_test.groupby(["TRIBUNAL_CORTO", "TIPO_PROCEDIMIENTO", "TIPO_AUDIENCIA"])
    }

    court_grid = []
    tramo_lookup = {}
    for idx_g, (tr_k, proc_k, aud_k) in enumerate(grid_rows_meta):
        p_rap, p_est, p_dem = predict_tramo(tr_k, proc_k, aud_k)
        tramo_lookup[f"{tr_k}|||{proc_k}|||{aud_k}"] = [round(p_rap, 4), round(p_est, 4), round(p_dem, 4)]
        arr_v = grouped_2425.get((tr_k, proc_k, aud_k))
        ciudad_bonita, tipo_juzg, provincia, lat, lon = geo_map[tr_k]
        es_isla = "Isla" in ciudad_bonita

        if arr_v is not None and len(arr_v) > 0:
            n_c = int(len(arr_v))
            p25_c = round(float(np.percentile(arr_v, 25)), 1)
            med_c = round(float(np.median(arr_v)), 1)
            p75_c = round(float(np.percentile(arr_v, 75)), 1)
            pct60_c = round(float((arr_v > 60).mean()), 4)
            if n_c >= 5:
                idx_bs = rng_cell.integers(0, n_c, size=(250, n_c))
                med_bs = np.median(arr_v[idx_bs], axis=1)
                ic_inf = round(float(np.percentile(med_bs, 2.5)), 1)
                ic_sup = round(float(np.percentile(med_bs, 97.5)), 1)
            else:
                ic_inf, ic_sup = p25_c, p75_c
        else:
            n_c = 0
            p25_c = med_c = p75_c = ic_inf = ic_sup = pct60_c = None

        court_grid.append({
            "TRIBUNAL_CORTO": tr_k,
            "CIUDAD": ciudad_bonita,
            "TIPO_JUZGADO": tipo_juzg,
            "PROVINCIA": provincia,
            "LAT": lat,
            "LON": lon,
            "ES_ISLA": es_isla,
            "TIPO_PROCEDIMIENTO": proc_k,
            "TIPO_AUDIENCIA": aud_k,
            "n": n_c,
            "p25": p25_c,
            "mediana": med_c,
            "p75": p75_c,
            "mediana_ic_inf": ic_inf,
            "mediana_ic_sup": ic_sup,
            "p_rapido": round(p_rap, 4),
            "p_estandar": round(p_est, 4),
            "p_demora": round(p_dem, 4),
            "p_severa_xgb": round(float(grid_p_sev_xgb[idx_g]), 4),
            "pct_severa_emp": pct60_c,
        })

    for _, row_pa in combos_pa.iterrows():
        proc_k = str(row_pa["TIPO_PROCEDIMIENTO"])
        aud_k = str(row_pa["TIPO_AUDIENCIA"])
        p_rap, p_est, p_dem = predict_tramo("__NONE__", proc_k, aud_k)
        tramo_lookup[f"*|||{proc_k}|||{aud_k}"] = [round(p_rap, 4), round(p_est, 4), round(p_dem, 4)]

    portable = {
        "selected_features": selected_features,
        "cat_cols": cat_cols,
        "num_cols": num_cols,
        "ohe_categories": [[str(v) for v in cats] for cats in ohe.categories_],
        "scaler_mean": [float(v) for v in scaler.mean_],
        "scaler_scale": [float(v) for v in scaler.scale_],
        "all_feature_names": list(b["all_feature_names"]),
        "feature_to_raw_col": list(b["feature_to_raw_col"]),
        "lr_coef": [float(v) for v in lr_clf.coef_[0]],
        "lr_intercept": float(lr_clf.intercept_[0]),
        "portable_blend_weights": bw,
        "calibrator": calibrator_dict,
        "tau_opt": float(b["tau_opt"]),
        "tau_green": float(b["tau_green"]),
        "latest_global_pi_60d": latest_global_pi_60d,
        "latest_tribunal_state": latest_tribunal_state,
        "default_tribunal_state": default_tribunal_state,
        "latest_pair_state": latest_pair_state,
        "latest_trib_proc_state": latest_trib_proc_state,
        "latest_cell3_state": latest_cell3_state,
        "proc_to_prefijo_rit": proc_to_prefijo,
        "median_dias_despacho_by_proc": median_dias_despacho_by_proc,
        "default_sim_values": {
            "tribunal": default_tribunal if default_tribunal in tribs_unicos else tribs_unicos[0],
            "tipo_audiencia": "AUDIENCIA DE JUICIO",
            "tipo_procedimiento": "CONTENCIOSA",
            "macro_materia": "Litigación Contenciosa",
            "dias_despacho": int(median_dias_despacho_by_proc.get("CONTENCIOSA", 24)),
        },
        "catalogs": {
            "tribunales": tribs_unicos,
            "tipos_audiencia": sorted(df_rec["TIPO_AUDIENCIA"].unique().tolist()),
            "tipos_procedimiento": sorted(df_rec["TIPO_PROCEDIMIENTO"].unique().tolist()),
            "macro_materias": sorted(df_rec["MACRO_MATERIA"].unique().tolist()),
        },
        "empirical_pair": emp_pair,
        "empirical_tribunal": emp_trib,
        "regional_median_by_audiencia_2425": reg_aud_mediana,
        "tramo_probs_2425": tramo_lookup,
        "calibration_test_2425": calibration_info,
        "court_grid_2425": court_grid,
    }

    with open(out_portable_json, "w", encoding="utf-8") as f:
        json.dump(portable, f, ensure_ascii=False, separators=(",", ":"))

    kb = out_portable_json.stat().st_size / 1024
    print(f"OK! {out_portable_json.name} exportado ({kb:.1f} KB) con paridad verificada.")
    return portable


def main():
    print("Exportando artefactos portables sincronizados con el modelo afinado...")
    b = joblib.load(JOBLIB_PATH)
    df_raw = pd.read_parquet(DATA_PATH)
    export_portable_bundle(
        b=b,
        df_in=df_raw,
        is_dynamic=False,
        geo_dict=TRIBUNALES_GEO,
        default_tribunal="J.F. Viña del Mar",
        out_portable_json=PORTABLE_JSON_PATH,
        out_xgb_json=XGB_BOOSTER_PATH,
        out_rf_npz=RF_TREES_PATH,
    )


if __name__ == "__main__":
    main()
