"""
Batería Oficial de Pruebas Automatizadas y Compuertas de Calidad (QA Suite) — Afinamiento ML
Implementa el 100% de las pruebas T1 a T5 especificadas en `08_Plan_Ejecucion_y_Pruebas_Afinamiento_ML.md` (§8).
"""
from __future__ import annotations

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import pytest

from src.ml_core import (
    FEATURE_BLOCKS,
    FORBIDDEN_COLUMNS,
    TRIBUNALES_GEO,
    PostHocCalibrator,
    build_dynamic_features,
    business_days_mon_sat,
    compute_ece,
    fit_temperature_calibrator,
    get_purged_expanding_splits,
    normalizar_tribunal,
)
from src.export_portable_avance3 import (
    JOBLIB_PATH,
    PORTABLE_JSON_PATH,
    SUMMARY_PATH,
    load_portable_engine,
    predict_portable_batch,
)

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "processed" / "audiencias_preparadas_modelo.parquet"


@pytest.fixture(scope="session")
def raw_df() -> pd.DataFrame:
    return pd.read_parquet(DATA_PATH)


@pytest.fixture(scope="session")
def dynamic_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    return build_dynamic_features(raw_df)


@pytest.fixture(scope="session")
def summary_json() -> dict:
    with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="session")
def live_bundle() -> dict:
    if not JOBLIB_PATH.exists():
        pytest.skip("El bundle de entrenamiento no se publica (contiene objetos derivados de datos reales)")
    return joblib.load(JOBLIB_PATH)


@pytest.fixture(scope="session")
def portable_engine() -> dict:
    return load_portable_engine()


# =============================================================================
# T1. PRUEBAS DE CERO FUGA DE INFORMACIÓN (ZERO DATA LEAKAGE)
# =============================================================================
def test_no_forbidden_columns(summary_json: dict, live_bundle: dict):
    selected = set(summary_json["features"])
    bundle_cols = set(live_bundle["selected_features"])
    forbidden = set(FORBIDDEN_COLUMNS)
    assert selected.isdisjoint(forbidden), f"Columnas prohibidas en summary: {selected & forbidden}"
    assert bundle_cols.isdisjoint(forbidden), f"Columnas prohibidas en bundle: {bundle_cols & forbidden}"
    assert len(FORBIDDEN_COLUMNS) == 16


def test_dias_despacho_identity(raw_df: pd.DataFrame):
    diff = (
        raw_df["DIAS_DESPACHO_AGENDAMIENTO"]
        - (pd.to_datetime(raw_df["FECHA_PROGRAMACION"]) - pd.to_datetime(raw_df["FECHA_INGRESO"])).dt.days
    ).abs()
    assert int(diff.max()) == 0, f"Error máximo distinto de 0: {diff.max()}"


def test_future_perturbation_invariance(raw_df: pd.DataFrame, dynamic_df: pd.DataFrame):
    """Prueba de Oro: corromper PLAZO_AGENDAMIENTO, Y_SEVERA y FECHA_AUDIENCIA para eventos >= T_0
    no debe alterar ni un solo bit de las features en filas con FECHA_PROGRAMACION < T_0."""
    T0 = pd.Timestamp("2024-06-01")
    df_corrupt = raw_df.copy()
    rng = np.random.default_rng(2026)

    fp = pd.to_datetime(df_corrupt["FECHA_PROGRAMACION"]).dt.floor("D")
    fa = pd.to_datetime(df_corrupt["FECHA_AUDIENCIA"]).dt.floor("D")
    mask_future = (fp >= T0) | (fa >= T0)
    n_fut = int(mask_future.sum())
    assert n_fut > 10000

    df_corrupt.loc[mask_future, "PLAZO_AGENDAMIENTO"] = rng.integers(0, 600, size=n_fut)
    df_corrupt.loc[mask_future, "Y_SEVERA"] = rng.integers(0, 2, size=n_fut)
    # Corromper FECHA_AUDIENCIA de eventos futuros hacia fechas arbitrarias >= T0
    df_corrupt.loc[mask_future, "FECHA_AUDIENCIA"] = T0 + pd.to_timedelta(rng.integers(0, 500, size=n_fut), unit="D")

    recomputed_df = build_dynamic_features(df_corrupt)
    all_engineered = [c for cols in FEATURE_BLOCKS.values() for c in cols] + ["GLOBAL_TASA_SEV_60D"]
    mask_past = fp < T0

    pd.testing.assert_frame_equal(
        dynamic_df.loc[mask_past, all_engineered],
        recomputed_df.loc[mask_past, all_engineered],
        check_exact=True,
    )


def test_temporal_cv_purge_gap(dynamic_df: pd.DataFrame):
    df_tr = dynamic_df[dynamic_df["ANO_PROG"].between(2021, 2023)].reset_index(drop=True)
    splits = get_purged_expanding_splits(df_tr)
    assert len(splits) == 3
    for fold_name, tr_idx, va_idx in splits:
        max_tr = df_tr.loc[tr_idx, "FECHA_PROGRAMACION"].max()
        min_va = df_tr.loc[va_idx, "FECHA_PROGRAMACION"].min()
        gap_bd = int(
            business_days_mon_sat(
                np.array([max_tr], dtype="datetime64[D]"),
                np.array([min_va], dtype="datetime64[D]"),
            )[0]
        )
        assert gap_bd >= 60, f"{fold_name} tiene purga insuficiente: {gap_bd} días hábiles"


# =============================================================================
# T2. PRUEBAS DE INTEGRIDAD DE DATOS Y ESQUEMA
# =============================================================================
def test_zero_nulls_and_duplicates(raw_df: pd.DataFrame, dynamic_df: pd.DataFrame, summary_json: dict):
    assert int(raw_df.duplicated().sum()) == 0
    sel_cols = summary_json["features"]
    null_counts = dynamic_df[sel_cols].isna().sum()
    assert int(null_counts.sum()) == 0, f"Nulos encontrados en features: {null_counts[null_counts > 0].to_dict()}"
    if "ES_PRIMERA_AUDIENCIA" in dynamic_df.columns:
        ord1 = dynamic_df["ORDEN_AUDIENCIA_CAUSA"] == 1
        assert (dynamic_df.loc[ord1, "ES_PRIMERA_AUDIENCIA"] == 1).all()


def test_canonical_tribunal_names(dynamic_df: pd.DataFrame):
    unique_tribs = set(dynamic_df["TRIBUNAL_CORTO"].unique())
    geo_keys = set(TRIBUNALES_GEO.keys())
    assert len(unique_tribs) == 15
    assert len(geo_keys) == 15
    assert unique_tribs == geo_keys


def test_valid_simulator_defaults(portable_engine: dict):
    meta = portable_engine["meta"]
    defaults = meta["default_sim_values"]
    cats = meta["catalogs"]
    assert defaults["macro_materia"] == "Litigación Contenciosa"
    assert defaults["macro_materia"] in cats["macro_materias"]
    assert defaults["tipo_procedimiento"] in cats["tipos_procedimiento"]
    assert defaults["tipo_audiencia"] in cats["tipos_audiencia"]
    assert defaults["tribunal"] in cats["tribunales"]

    # Verificar que también existan en las categorías aprendidas por OneHotEncoder
    ohe_map = dict(zip(meta["cat_cols"], meta["ohe_categories"]))
    assert "Litigación Contenciosa" in ohe_map["MACRO_MATERIA"]
    assert "Ordinario_Contencioso_C" not in ohe_map["MACRO_MATERIA"]


# =============================================================================
# T3. PRUEBAS DE SANIDAD PROBABILÍSTICA Y CALIBRACIÓN
# =============================================================================
def test_probabilities_bounds(dynamic_df: pd.DataFrame, portable_engine: dict):
    df_test = dynamic_df[dynamic_df["ANO_PROG"].between(2024, 2025)].reset_index(drop=True)
    p_te = predict_portable_batch(df_test, portable_engine)
    assert not np.isnan(p_te).any()
    assert not np.isinf(p_te).any()
    assert float(p_te.min()) >= 0.0 and float(p_te.max()) <= 1.0


def test_monotonic_calibration_preserves_auc(dynamic_df: pd.DataFrame, live_bundle: dict):
    from sklearn.metrics import roc_auc_score
    df_test = dynamic_df[dynamic_df["ANO_PROG"].between(2024, 2025)].iloc[:5000].reset_index(drop=True)
    y_s = df_test["Y_SEVERA"].to_numpy()
    ohe = live_bundle["ohe_fitted"]
    cat_c, num_c = live_bundle["cat_cols"], live_bundle["num_cols"]
    X_m = np.hstack([ohe.transform(df_test[cat_c]), df_test[num_c].to_numpy(dtype=np.float32)]).astype(np.float32)
    p_raw = live_bundle["xgb_clf"].predict_proba(X_m)[:, 1]
    temp_cal = fit_temperature_calibrator(y_s, p_raw, tune_bias=False)
    p_temp = temp_cal.transform(p_raw)
    assert abs(roc_auc_score(y_s, p_temp) - roc_auc_score(y_s, p_raw)) < 1e-6


def test_no_isotonic_collapse(summary_json: dict):
    res_fin = summary_json["test_results"]["XGBoost"]
    res_raw = summary_json["test_results"]["XGBoost Afinado (Sin Calibrar)"]
    assert (res_raw["test_ap"] - res_fin["test_ap"]) <= 0.0020
    assert res_fin["test_rec_50"] >= 0.40 or (res_raw["test_rec_50"] - res_fin["test_rec_50"] <= 0.06)


def test_prior_shift_stability_2025(summary_json: dict):
    aud_25 = summary_json["interannual_2024_vs_2025"]["2025"]
    ece_cal = aud_25["final_calibrated"]["ece"]
    ece_raw = aud_25["raw_uncalibrated"]["ece"]
    mean_p = aud_25["final_calibrated"]["mean_prob"]
    mean_y = aud_25["final_calibrated"]["prevalence"]
    assert ece_cal <= ece_raw + 1e-5, f"ECE calibrado 2025 ({ece_cal:.4f}) > ECE crudo ({ece_raw:.4f})"
    assert abs(mean_p - mean_y) < 0.035, f"Sesgo medio en 2025 excesivo: |{mean_p:.4f} - {mean_y:.4f}|"


# =============================================================================
# T4. PRUEBAS DE RENDIMIENTO Y COMPUERTAS DE CALIDAD (QUALITY GATES G1..G6)
# =============================================================================
def test_quality_gates_g1_to_g6(summary_json: dict):
    tr = summary_json["test_results"]
    # G1 — Rúbrica 1-Var
    assert "Logística 1-Var (TRIBUNAL_CORTO)" in tr
    assert tr["Logística 1-Var (TRIBUNAL_CORTO)"]["test_roc_auc"] >= 0.71

    # G2 — Discriminación ROC-AUC >= 0.8920
    fin = tr["XGBoost"]
    assert fin["test_roc_auc"] >= 0.8920, f"G2 falló: ROC-AUC = {fin['test_roc_auc']:.4f} < 0.8920"

    # G3 — Clase Minoritaria PR-AUC >= 0.6000 (Lift >= 3.85x)
    assert fin["test_ap"] >= 0.6000, f"G3 falló: PR-AUC = {fin['test_ap']:.4f} < 0.6000"
    assert fin["test_lift"] >= 3.85, f"G3 Lift falló: {fin['test_lift']:.2f}x < 3.85x"

    # G4 — Calibración: Brier <= 0.0885 y Log-Loss <= 0.2800
    assert fin["test_brier"] <= 0.0885, f"G4 Brier falló: {fin['test_brier']:.4f} > 0.0885"
    assert fin["test_log_loss"] <= 0.2800, f"G4 LogLoss falló: {fin['test_log_loss']:.4f} > 0.2800"

    # G5 — Operación (@τ*): F1 >= 0.585 y Recall >= 0.60
    assert fin["test_f1_opt"] >= 0.585, f"G5 F1(@τ*) falló: {fin['test_f1_opt']:.4f} < 0.585"
    assert fin["test_rec_opt"] >= 0.60, f"G5 Recall(@τ*) falló: {fin['test_rec_opt']:.4f} < 0.60"

    # G6 — Degradación interanual 2024 vs 2025 <= 0.020
    auc_24 = summary_json["interannual_2024_vs_2025"]["2024"]["final_calibrated"]["roc_auc"]
    auc_25 = summary_json["interannual_2024_vs_2025"]["2025"]["final_calibrated"]["roc_auc"]
    assert (auc_24 - auc_25) <= 0.020, f"G6 falló: caída 2024->2025 = {auc_24 - auc_25:.4f} > 0.020"


# =============================================================================
# T5. PRUEBAS DE PARIDAD DEL SIMULADOR Y COMPLETITUD DE ESQUEMA JSON
# =============================================================================
def test_portable_simulator_parity(dynamic_df: pd.DataFrame, live_bundle: dict, portable_engine: dict):
    df_test = dynamic_df[dynamic_df["ANO_PROG"].between(2024, 2025)].reset_index(drop=True)
    # Seleccionar 20 casos representativos: ORDEN=1, ORDEN>1, tribunales grandes y pequeños
    big_ord1 = df_test[(df_test["TRIBUNAL_CORTO"] == "J.F. Viña del Mar") & (df_test["ORDEN_AUDIENCIA_CAUSA"] == 1)].head(5)
    big_ord2 = df_test[(df_test["TRIBUNAL_CORTO"] == "J.F. Valparaíso") & (df_test["ORDEN_AUDIENCIA_CAUSA"] > 1)].head(5)
    small_1 = df_test[(df_test["TRIBUNAL_CORTO"] == "J.L.G. Petorca") & (df_test["ORDEN_AUDIENCIA_CAUSA"] == 1)].head(5)
    small_2 = df_test[(df_test["TRIBUNAL_CORTO"] == "J.L.G. Putaendo") & (df_test["ORDEN_AUDIENCIA_CAUSA"] > 1)].head(5)
    sample_20 = pd.concat([big_ord1, big_ord2, small_1, small_2], ignore_index=True)
    assert len(sample_20) == 20

    # Vía 1: Pipeline directo en memoria
    from scipy.special import expit, logit
    ohe = live_bundle["ohe_fitted"]
    cat_c, num_c = live_bundle["cat_cols"], live_bundle["num_cols"]
    X_m = np.hstack([ohe.transform(sample_20[cat_c]), sample_20[num_c].to_numpy(dtype=np.float32)]).astype(np.float32)
    p_xgb_pipe = live_bundle["xgb_clf"].predict_proba(X_m)[:, 1]
    p_rf_pipe = live_bundle["rf_clf"].predict_proba(X_m)[:, 1]
    bw = live_bundle.get("portable_blend_weights", {"xgb": 1.0, "rf": 0.0})
    p_raw_pipe = expit(
        float(bw["xgb"]) * logit(np.clip(p_xgb_pipe, 1e-6, 1 - 1e-6))
        + float(bw["rf"]) * logit(np.clip(p_rf_pipe, 1e-6, 1 - 1e-6))
    )
    cal_pipe = PostHocCalibrator.from_dict(live_bundle["calibrator"])
    p_cal_pipe = cal_pipe.transform(p_raw_pipe, pi_dynamic=sample_20["GLOBAL_TASA_SEV_60D"].to_numpy())

    # Vía 2: Cargador portable JSON (`avance3_portable_simulator.json` + `avance3_xgb_booster.json`)
    p_cal_port = predict_portable_batch(sample_20, portable_engine)

    max_diff = float(np.max(np.abs(p_cal_pipe - p_cal_port)))
    assert max_diff < 1e-4, f"Discrepancia simulador portable = {max_diff:.6e} >= 1e-4"


def test_json_schema_completeness(summary_json: dict):
    required_keys = [
        "dataset_total_rows",
        "train_recent_rows",
        "test_rows",
        "operational_threshold",
        "threshold_opt",
        "ece",
        "logreg_1var_tribunal",
        "logreg_1var_audiencia",
        "interannual_2024_vs_2025",
        "territorial_audit_15_courts",
        "subgroup_audit",
        "shap_grouped_pillars",
        "cv_results",
        "test_results",
        "bootstrap_summary",
        "local_cases",
    ]
    for rk in required_keys:
        assert rk in summary_json, f"Clave obligatoria faltante en avance3_metrics_summary.json: {rk}"
    assert len(summary_json["shap_grouped_pillars"]) == 4
    assert len(summary_json["territorial_audit_15_courts"]) == 15
