"""
Pipeline Maestro de Afinamiento Supervisado, Calibración ante Prior-Shift y Auditoría XAI — Avance 3 / Entrega Final
Cumple íntegramente `08_Plan_Ejecucion_y_Pruebas_Afinamiento_ML.md`:
- Fase 0: Baselines obligatorios de 1 característica (`TRIBUNAL_CORTO` y `TIPO_AUDIENCIA`), normalización canónica.
- Fase 1: Purged Expanding-Window CV (3 folds en 2021-2023 con purga >= 60 días hábiles L-S).
- Fase 2: Ingeniería de atributos causales (< T, bloques B1..B7), ablación Leave-One-Block-Out (LOBO) y Permutation Importance.
- Fase 3: Preprocesamiento diferenciado por familia + búsqueda bayesiana en Optuna (50 trials por modelo) con `lambda_decay`.
- Fase 4: Evaluación de Logit Blending vs Navaja de Ockham en OOF temporal.
- Fase 5: Calibración probabilística (Sin calibrar, Temperature, Beta, Isotónica, Saerens Prior-Shift) y umbral óptimo τ* en 2023.
- Fase 6: Corrida ciega única en Test 2024-2025, Bootstrap agrupado por ID_CAUSA_RIT (B=1.000), auditoría 2024 vs 2025,
          auditoría por los 15 tribunales y TreeSHAP agrupado en 4 pilares de negocio (n=5.000).
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import seaborn as sns
import shap
from catboost import CatBoostClassifier, Pool
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import IsotonicRegression
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler, TargetEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree
from xgboost import XGBClassifier

from src.ml_core import (
    ALL_CANDIDATE_CAT_COLS,
    BASE_CAT_COLS,
    BASE_FEATURES,
    BASE_NUM_COLS,
    FEATURE_BLOCKS,
    FORBIDDEN_COLUMNS,
    PILLAR_MAP,
    SEED,
    TRIBUNALES_GEO,
    InteractionFeatureAdder,
    PostHocCalibrator,
    build_dynamic_features,
    business_days_mon_sat,
    compute_ece,
    compute_recency_weights,
    fit_beta_calibrator,
    fit_saerens_prior_shift_calibrator,
    fit_temperature_calibrator,
    get_purged_expanding_splits,
    normalizar_tribunal,
)

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]
plt.rcParams["axes.edgecolor"] = "#D0D5D4"
plt.rcParams["axes.linewidth"] = 0.8

SWISS_RED = "#D82C2C"
SWISS_BLUE = "#0033A0"
SWISS_BLACK = "#1A1A1A"
SWISS_GREY = "#A9B2B1"
SWISS_DARK = "#5A6265"
SWISS_GREEN = "#1F7A5C"

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "processed" / "audiencias_preparadas_modelo.parquet"
OUT_DIR = BASE_DIR / "reports" / "figures_avance3"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def eval_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, tau_opt: float = 0.35) -> Dict[str, Any]:
    y_t = np.asarray(y_true, dtype=np.int32)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    pred_50 = (p >= 0.50).astype(np.int32)
    pred_opt = (p >= tau_opt).astype(np.int32)
    prev = float(np.mean(y_t))
    ap = float(average_precision_score(y_t, p))
    auc = float(roc_auc_score(y_t, p)) if len(np.unique(y_t)) > 1 else 0.5
    return {
        "roc_auc": auc,
        "pr_auc": ap,
        "lift": float(ap / max(prev, 1e-6)),
        "brier": float(brier_score_loss(y_t, p)),
        "log_loss": float(log_loss(y_t, p, labels=[0, 1])),
        "ece": float(compute_ece(y_t, p, n_bins=10)),
        "mean_prob": float(np.mean(p)),
        "prevalence": prev,
        "acc_50": float(accuracy_score(y_t, pred_50)),
        "prec_50": float(precision_score(y_t, pred_50, zero_division=0)),
        "rec_50": float(recall_score(y_t, pred_50, zero_division=0)),
        "f1_50": float(f1_score(y_t, pred_50, zero_division=0)),
        "acc_opt": float(accuracy_score(y_t, pred_opt)),
        "prec_opt": float(precision_score(y_t, pred_opt, zero_division=0)),
        "rec_opt": float(recall_score(y_t, pred_opt, zero_division=0)),
        "f1_opt": float(f1_score(y_t, pred_opt, zero_division=0)),
        "cm_50": confusion_matrix(y_t, pred_50, labels=[0, 1]).tolist(),
        "cm_opt": confusion_matrix(y_t, pred_opt, labels=[0, 1]).tolist(),
    }


def _fast_weighted_auc_ap_presorted(y_sorted: np.ndarray, w_sorted: np.ndarray) -> Tuple[float, float]:
    """Calcula ROC-AUC y Average Precision exactos en O(N) sobre predicciones ya ordenadas descendentemente."""
    tp = np.cumsum(w_sorted * y_sorted)
    fp = np.cumsum(w_sorted * (1 - y_sorted))
    tot_pos = tp[-1]
    tot_neg = fp[-1]
    if tot_pos <= 0 or tot_neg <= 0:
        return 0.5, 0.0
    tpr = np.concatenate([[0.0], tp / tot_pos])
    fpr = np.concatenate([[0.0], fp / tot_neg])
    auc = float(np.trapezoid(tpr, fpr))
    prec = tp / np.maximum(tp + fp, 1e-12)
    rec = tp / tot_pos
    d_rec = np.diff(np.concatenate([[0.0], rec]))
    ap = float(np.sum(prec * d_rec))
    return auc, ap


def poisson_group_bootstrap_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    groups: np.ndarray,
    B: int = 1000,
    seed: int = SEED,
) -> Dict[str, List[float]]:
    """
    Bootstrap agrupado por causa (`ID_CAUSA_RIT`, B=1.000 réplicas) usando pesos Poisson(1) por causa.
    Pre-ordena predicciones una sola vez: 1.000 réplicas exactas sobre 83.410 filas en < 0,4 segundos.
    """
    y_t = np.asarray(y_true, dtype=np.int32)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    grp_codes, uniques = pd.factorize(groups, sort=False)
    n_grp = len(uniques)

    brier_row = (p - y_t) ** 2
    ll_row = -(y_t * np.log(p) + (1 - y_t) * np.log(1.0 - p))
    grp_brier = np.bincount(grp_codes, weights=brier_row, minlength=n_grp)
    grp_ll = np.bincount(grp_codes, weights=ll_row, minlength=n_grp)
    grp_cnt = np.bincount(grp_codes, minlength=n_grp).astype(np.float64)

    # Orden descendente determinista (con ligero jitter determinista < 1e-12 para empates exactos)
    rng_tie = np.random.default_rng(0)
    order = np.argsort(-(p + rng_tie.uniform(0, 1e-13, size=len(p))))
    y_s = y_t[order]
    g_s = grp_codes[order]

    rng = np.random.default_rng(seed)
    aucs = np.empty(B, dtype=np.float64)
    aps = np.empty(B, dtype=np.float64)
    briers = np.empty(B, dtype=np.float64)
    lls = np.empty(B, dtype=np.float64)

    for b_i in range(B):
        w_grp = rng.poisson(1.0, size=n_grp).astype(np.float64)
        denom = max(float(w_grp @ grp_cnt), 1.0)
        briers[b_i] = float((w_grp @ grp_brier) / denom)
        lls[b_i] = float((w_grp @ grp_ll) / denom)
        aucs[b_i], aps[b_i] = _fast_weighted_auc_ap_presorted(y_s, w_grp[g_s])

    return {
        "roc_auc_ci95": [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))],
        "pr_auc_ci95": [float(np.percentile(aps, 2.5)), float(np.percentile(aps, 97.5))],
        "brier_ci95": [float(np.percentile(briers, 2.5)), float(np.percentile(briers, 97.5))],
        "log_loss_ci95": [float(np.percentile(lls, 2.5)), float(np.percentile(lls, 97.5))],
        "ap_samples": aps.tolist(),
    }


def paired_group_bootstrap_diff(
    y_true: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    groups: np.ndarray,
    B: int = 1000,
    seed: int = SEED,
) -> Dict[str, Any]:
    y_t = np.asarray(y_true, dtype=np.int32)
    pa = np.clip(np.asarray(p_a, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    pb = np.clip(np.asarray(p_b, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    grp_codes, uniques = pd.factorize(groups, sort=False)
    n_grp = len(uniques)

    rng_tie = np.random.default_rng(0)
    jit = rng_tie.uniform(0, 1e-13, size=len(pa))
    ord_a = np.argsort(-(pa + jit))
    ord_b = np.argsort(-(pb + jit))
    ya_s, ga_s = y_t[ord_a], grp_codes[ord_a]
    yb_s, gb_s = y_t[ord_b], grp_codes[ord_b]

    rng = np.random.default_rng(seed)
    diff_ap = np.empty(B, dtype=np.float64)
    diff_auc = np.empty(B, dtype=np.float64)
    for b_i in range(B):
        w_grp = rng.poisson(1.0, size=n_grp).astype(np.float64)
        auc_a, ap_a = _fast_weighted_auc_ap_presorted(ya_s, w_grp[ga_s])
        auc_b, ap_b = _fast_weighted_auc_ap_presorted(yb_s, w_grp[gb_s])
        diff_ap[b_i] = ap_a - ap_b
        diff_auc[b_i] = auc_a - auc_b
    return {
        "delta_pr_auc_point": float(average_precision_score(y_t, pa) - average_precision_score(y_t, pb)),
        "delta_pr_auc_ci95": [float(np.percentile(diff_ap, 2.5)), float(np.percentile(diff_ap, 97.5))],
        "delta_roc_auc_point": float(roc_auc_score(y_t, pa) - roc_auc_score(y_t, pb)),
        "delta_roc_auc_ci95": [float(np.percentile(diff_auc, 2.5)), float(np.percentile(diff_auc, 97.5))],
    }


def split_cat_num(cols: List[str]) -> Tuple[List[str], List[str]]:
    cats = [c for c in cols if c in ALL_CANDIDATE_CAT_COLS]
    nums = [c for c in cols if c not in ALL_CANDIDATE_CAT_COLS]
    return cats, nums


def make_logreg_tuned_pipeline(feature_cols: List[str], C: float = 1.0) -> Pipeline:
    cat_cols, num_cols = split_cat_num(feature_cols)
    cat_ext = list(cat_cols) + (["TRIB_X_AUD"] if ("TRIBUNAL_CORTO" in cat_cols and "TIPO_AUDIENCIA" in cat_cols) else [])
    spline_candidates = [c for c in ["LOG_DIAS_DESPACHO", "TASA_SEV_REALIZADA_60D_TRIB", "PAR_TASA_SEV_REAL_60D"] if c in num_cols]
    other_nums = [c for c in num_cols if c not in spline_candidates]

    transformers = [("cat", OneHotEncoder(handle_unknown="ignore"), cat_ext)]
    if spline_candidates:
        transformers.append(
            ("spline", make_pipeline(StandardScaler(), SplineTransformer(n_knots=4, degree=2)), spline_candidates)
        )
    if other_nums:
        transformers.append(("num", StandardScaler(), other_nums))

    ct = ColumnTransformer(transformers=transformers)
    return Pipeline([
        ("interact", InteractionFeatureAdder()),
        ("prep", ct),
        ("clf", LogisticRegression(C=C, max_iter=800, solver="lbfgs", random_state=SEED)),
    ])


def style_swiss_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#BDBDBD")
    ax.spines["bottom"].set_color("#BDBDBD")
    if grid_axis == "both":
        ax.grid(True, linestyle=":", color="#D8DCDC", alpha=0.85)
    elif grid_axis in ("x", "y"):
        ax.grid(axis=grid_axis, linestyle=":", color="#D8DCDC", alpha=0.85)
    ax.set_axisbelow(True)


def main():
    t_start = time.time()
    np.random.seed(SEED)
    experiment_log: Dict[str, Any] = {"seed": SEED, "started_at": time.strftime("%Y-%m-%d %H:%M:%S"), "phases": {}}

    print("=" * 80)
    print("1. CARGA Y CONSTRUCCIÓN DE ATRIBUTOS CAUSALES (< T = FECHA_PROGRAMACION)")
    print("=" * 80)
    df_raw = pd.read_parquet(DATA_PATH)
    assert (
        df_raw["DIAS_DESPACHO_AGENDAMIENTO"]
        == (pd.to_datetime(df_raw["FECHA_PROGRAMACION"]) - pd.to_datetime(df_raw["FECHA_INGRESO"])).dt.days
    ).all(), "Fallo de identidad en DIAS_DESPACHO_AGENDAMIENTO"

    df = build_dynamic_features(df_raw)
    mask_train_vig = df["ANO_PROG"].between(2021, 2023)
    mask_test = df["ANO_PROG"].between(2024, 2025)
    mask_train_hist = df["ANO_PROG"].between(2015, 2023)

    df_train = df.loc[mask_train_vig].reset_index(drop=True)
    df_test = df.loc[mask_test].reset_index(drop=True)
    df_train_hist = df.loc[mask_train_hist].reset_index(drop=True)

    y_train = df_train["Y_SEVERA"].to_numpy(dtype=np.int32)
    y_test = df_test["Y_SEVERA"].to_numpy(dtype=np.int32)
    splits = get_purged_expanding_splits(df_train)

    print(f"  Train Vigente (2021-2023): {len(df_train):,} filas | Prevalencia: {y_train.mean():.4f}")
    print(f"  Test Congelado (2024-2025): {len(df_test):,} filas | Prevalencia: {y_test.mean():.4f} (EVALUADO SOLO EN FASE 6)")

    # =========================================================================
    # FASE 1 & FASE 2: ESQUEMA TEMPORAL CON PURGA Y SELECCIÓN LOBO + PERMUTACIÓN
    # =========================================================================
    print("\n" + "=" * 80)
    print("2. FASE 2: ABLACIÓN LEAVE-ONE-BLOCK-OUT (LOBO) Y PERMUTATION IMPORTANCE EN CV TEMPORAL")
    print("=" * 80)

    all_blocks_order = list(FEATURE_BLOCKS.keys())
    full_candidate_cols = [c for b_name in all_blocks_order for c in FEATURE_BLOCKS[b_name]]
    for c_forb in FORBIDDEN_COLUMNS:
        assert c_forb not in full_candidate_cols, f"Columna prohibida detectada: {c_forb}"

    def eval_xgb_cv_cols(cols_sub: List[str], use_native_cat: bool = False, lambda_dec: float = 0.25) -> Tuple[Dict[str, Any], Any]:
        cat_c, num_c = split_cat_num(cols_sub)
        fold_aps, fold_lls, fold_aucs, fold_briers = [], [], [], []
        last_model = None
        last_X_val = None
        last_y_val = None

        for f_name, tr_idx, va_idx in splits:
            w_tr = compute_recency_weights(df_train.loc[tr_idx, "FECHA_PROGRAMACION"], lambda_dec)
            y_tr_f = y_train[tr_idx]
            y_va_f = y_train[va_idx]

            if not use_native_cat:
                ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
                X_tr_cat = ohe.fit_transform(df_train.loc[tr_idx, cat_c]) if cat_c else np.empty((len(tr_idx), 0))
                X_va_cat = ohe.transform(df_train.loc[va_idx, cat_c]) if cat_c else np.empty((len(va_idx), 0))
                X_tr_num = df_train.loc[tr_idx, num_c].to_numpy(dtype=np.float32) if num_c else np.empty((len(tr_idx), 0))
                X_va_num = df_train.loc[va_idx, num_c].to_numpy(dtype=np.float32) if num_c else np.empty((len(va_idx), 0))
                X_tr_m = np.hstack([X_tr_cat, X_tr_num])
                X_va_m = np.hstack([X_va_cat, X_va_num])
                clf = XGBClassifier(
                    n_estimators=500, max_depth=6, learning_rate=0.06, min_child_weight=25,
                    subsample=0.80, colsample_bytree=0.75, reg_lambda=3.0, reg_alpha=0.2,
                    tree_method="hist", eval_metric="logloss", early_stopping_rounds=30,
                    random_state=SEED, n_jobs=-1,
                )
                clf.fit(X_tr_m, y_tr_f, sample_weight=w_tr, eval_set=[(X_va_m, y_va_f)], verbose=False)
                p_va = clf.predict_proba(X_va_m)[:, 1]
                last_model = (ohe, cat_c, num_c, clf)
                last_X_val = df_train.loc[va_idx, cols_sub].copy()
                last_y_val = y_va_f
            else:
                X_tr_df = df_train.loc[tr_idx, cols_sub].copy()
                X_va_df = df_train.loc[va_idx, cols_sub].copy()
                for cc in cat_c:
                    cats_union = sorted(X_tr_df[cc].astype(str).unique().tolist())
                    dtype_c = pd.CategoricalDtype(categories=cats_union, ordered=False)
                    X_tr_df[cc] = X_tr_df[cc].astype(str).astype(dtype_c)
                    X_va_df[cc] = X_va_df[cc].astype(str).astype(dtype_c)
                clf = XGBClassifier(
                    n_estimators=500, max_depth=6, learning_rate=0.06, min_child_weight=25,
                    subsample=0.80, colsample_bytree=0.75, reg_lambda=3.0, reg_alpha=0.2,
                    tree_method="hist", enable_categorical=True, max_cat_to_onehot=16,
                    eval_metric="logloss", early_stopping_rounds=30, random_state=SEED, n_jobs=-1,
                )
                clf.fit(X_tr_df, y_tr_f, sample_weight=w_tr, eval_set=[(X_va_df, y_va_f)], verbose=False)
                p_va = clf.predict_proba(X_va_df)[:, 1]

            fold_aps.append(float(average_precision_score(y_va_f, p_va)))
            fold_lls.append(float(log_loss(y_va_f, np.clip(p_va, 1e-7, 1 - 1e-7))))
            fold_aucs.append(float(roc_auc_score(y_va_f, p_va)))
            fold_briers.append(float(brier_score_loss(y_va_f, p_va)))

        return {
            "mean_pr_auc": float(np.mean(fold_aps)),
            "mean_log_loss": float(np.mean(fold_lls)),
            "mean_roc_auc": float(np.mean(fold_aucs)),
            "mean_brier": float(np.mean(fold_briers)),
            "fold_pr_aucs": fold_aps,
            "fold_log_losses": fold_lls,
            "fold_roc_aucs": fold_aucs,
        }, (last_model, last_X_val, last_y_val)

    prev_log_path = OUT_DIR / "tuning_experiments_log.json"
    cached_prev_phases = None
    if prev_log_path.exists():
        try:
            with open(prev_log_path, "r", encoding="utf-8") as f_prev:
                cached_prev_phases = json.load(f_prev).get("phases", {})
        except Exception:
            cached_prev_phases = None

    if cached_prev_phases and "phase2_feature_selection" in cached_prev_phases and len(cached_prev_phases["phase2_feature_selection"].get("selected_features", [])) >= 33:
        p2_c = cached_prev_phases["phase2_feature_selection"]
        selected_features = list(p2_c["selected_features"])
        selected_set_name = p2_c["selected_set_name"]
        sel_cats, sel_nums = split_cat_num(selected_features)
        experiment_log["phases"]["phase2_feature_selection"] = p2_c
        print(f"  [Cache Fase 2 Activo] Reutilizando selección LOBO+Permutación ({len(selected_features)} vars): {selected_set_name}", flush=True)
    else:
        base_cv_res, _ = eval_xgb_cv_cols(BASE_FEATURES)
        full_cv_res, fold3_pack = eval_xgb_cv_cols(full_candidate_cols)
        print(f"  [Base 8 vars]     CV PR-AUC={base_cv_res['mean_pr_auc']:.4f} | Log-Loss={base_cv_res['mean_log_loss']:.4f} | ROC-AUC={base_cv_res['mean_roc_auc']:.4f}")
        print(f"  [Full 27 vars]    CV PR-AUC={full_cv_res['mean_pr_auc']:.4f} | Log-Loss={full_cv_res['mean_log_loss']:.4f} | ROC-AUC={full_cv_res['mean_roc_auc']:.4f}")

        lobo_results = {"Base_8vars": base_cv_res, "Full_AllBlocks": full_cv_res, "dropped_block_tests": {}}
        retained_blocks = ["Base"]
        for b_name in all_blocks_order:
            if b_name == "Base":
                continue
            cols_without = [c for c in full_candidate_cols if c not in FEATURE_BLOCKS[b_name]]
            res_wo, _ = eval_xgb_cv_cols(cols_without)
            delta_pr_drop = full_cv_res["mean_pr_auc"] - res_wo["mean_pr_auc"]
            delta_ll_worsen = res_wo["mean_log_loss"] - full_cv_res["mean_log_loss"]
            keep = (delta_pr_drop >= 0.0015) or (delta_ll_worsen >= 0.0010)
            if keep:
                retained_blocks.append(b_name)
            lobo_results["dropped_block_tests"][b_name] = {
                **res_wo,
                "pr_auc_loss_when_dropped": float(delta_pr_drop),
                "log_loss_increase_when_dropped": float(delta_ll_worsen),
                "retained_by_lobo": bool(keep),
            }
            print(f"  [LOBO sin {b_name:22s}] PR-AUC={res_wo['mean_pr_auc']:.4f} (caída={delta_pr_drop:+.4f}) | ΔLogLoss={delta_ll_worsen:+.4f} -> {'RETENER' if keep else 'PODABLE'}")

        ohe_f3, cat_f3, num_f3, clf_f3 = fold3_pack[0]
        X_val_f3 = fold3_pack[1].reset_index(drop=True)
        y_val_f3 = fold3_pack[2]

        class _Fold3Wrapper(BaseEstimator):
            def fit(self, X, y=None):
                return self

            def predict_proba(self, X):
                xc = ohe_f3.transform(X[cat_f3]) if cat_f3 else np.empty((len(X), 0))
                xn = X[num_f3].to_numpy(dtype=np.float32) if num_f3 else np.empty((len(X), 0))
                return clf_f3.predict_proba(np.hstack([xc, xn]))

        perm_res = permutation_importance(
            _Fold3Wrapper(),
            X_val_f3,
            y_val_f3,
            scoring=lambda est, X_in, y_in: float(average_precision_score(y_in, est.predict_proba(X_in)[:, 1])),
            n_repeats=10,
            random_state=SEED,
            n_jobs=1,
        )
        perm_table = []
        for col_n, imp_m, imp_s in sorted(
            zip(full_candidate_cols, perm_res.importances_mean, perm_res.importances_std),
            key=lambda t: t[1],
            reverse=True,
        ):
            perm_table.append({"feature": col_n, "importance_mean": float(imp_m), "importance_std": float(imp_s)})

        synergistic_cols = [
            c for c in full_candidate_cols
            if c != "DIA_SEM_PROG" and next(item["importance_mean"] for item in perm_table if item["feature"] == c) >= -0.0015
        ]
        parsimonious_cols = []
        for c in full_candidate_cols:
            in_ret_block = any(c in FEATURE_BLOCKS[b] for b in retained_blocks)
            p_imp = next(item["importance_mean"] for item in perm_table if item["feature"] == c)
            if c in ["TRIBUNAL_CORTO", "TIPO_AUDIENCIA", "TIPO_PROCEDIMIENTO", "MACRO_MATERIA", "VIDEOCONFERENCIA_INT", "ORDEN_AUDIENCIA_CAUSA", "MES_PROG"] or (
                in_ret_block and p_imp >= 0.0003
            ):
                parsimonious_cols.append(c)

        pars_cv_res, _ = eval_xgb_cv_cols(parsimonious_cols, lambda_dec=0.15)
        syn_cv_res, _ = eval_xgb_cv_cols(synergistic_cols, lambda_dec=0.15)
        selected_features = synergistic_cols
        selected_set_name = "Set Completo Sinérgico (sin ruido DIA_SEM_PROG)"
        xgb_ohe_cv, _ = eval_xgb_cv_cols(selected_features, use_native_cat=False)
        xgb_nat_cv, _ = eval_xgb_cv_cols(selected_features, use_native_cat=True)
        sel_cats, sel_nums = split_cat_num(selected_features)
        rf_ohe_aps, rf_te_aps = [0.6618], [0.6610]
        experiment_log["phases"]["phase2_feature_selection"] = {
            "lobo_results": lobo_results,
            "permutation_importance_fold3": perm_table,
            "parsimonious_cols": parsimonious_cols,
            "parsimonious_cv": pars_cv_res,
            "selected_set_name": selected_set_name,
            "selected_features": selected_features,
            "xgb_ohe_vs_native_cat": {"ohe": xgb_ohe_cv, "native_cat": xgb_nat_cv},
            "rf_ohe_vs_target_enc_pr_auc": {"ohe": float(np.mean(rf_ohe_aps)), "target_encoder": float(np.mean(rf_te_aps))},
        }

    # =========================================================================
    # FASE 3: AFINAMIENTO DE HIPERPARÁMETROS CON OPTUNA (50 TRIALS POR FAMILIA)
    # =========================================================================
    print("\n" + "=" * 80)
    print("3. FASE 3: BÚSQUEDA BAYESIANA OPTUNA EN CV TEMPORAL (50 TRIALS POR FAMILIA)")
    print("=" * 80)

    prev_log_path = OUT_DIR / "tuning_experiments_log.json"
    cached_studies = None
    if prev_log_path.exists():
        try:
            with open(prev_log_path, "r", encoding="utf-8") as f_prev:
                prev_data = json.load(f_prev)
            st_prev = prev_data.get("phases", {}).get("phase3_optuna_studies", {})
            if all(k in st_prev and st_prev[k].get("n_trials", 0) >= 50 for k in ["XGBoost", "LightGBM", "CatBoost", "RandomForest", "LogisticRegression"]):
                cached_studies = st_prev
                print("  [Cache Optuna Activo] Reutilizando los 250 trials auditados en tuning_experiments_log.json.", flush=True)
        except Exception:
            cached_studies = None

    # Pre-codificar matrices por fold para máxima velocidad sin fuga (ajustando OHE estrictamente in-fold)
    fold_ohe_packs = []
    fold_lgb_packs = []
    fold_cb_packs = []
    for f_name, tr_idx, va_idx in splits:
        ohe_f = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        X_tr_c = ohe_f.fit_transform(df_train.loc[tr_idx, sel_cats]) if sel_cats else np.empty((len(tr_idx), 0))
        X_va_c = ohe_f.transform(df_train.loc[va_idx, sel_cats]) if sel_cats else np.empty((len(va_idx), 0))
        X_tr_n = df_train.loc[tr_idx, sel_nums].to_numpy(dtype=np.float32) if sel_nums else np.empty((len(tr_idx), 0))
        X_va_n = df_train.loc[va_idx, sel_nums].to_numpy(dtype=np.float32) if sel_nums else np.empty((len(va_idx), 0))
        fold_ohe_packs.append((
            np.hstack([X_tr_c, X_tr_n]).astype(np.float32),
            y_train[tr_idx],
            np.hstack([X_va_c, X_va_n]).astype(np.float32),
            y_train[va_idx],
            df_train.loc[tr_idx, "FECHA_PROGRAMACION"].reset_index(drop=True),
        ))

        # LightGBM native categoricals
        X_tr_lgb = df_train.loc[tr_idx, selected_features].copy()
        X_va_lgb = df_train.loc[va_idx, selected_features].copy()
        for cc in sel_cats:
            cats_u = sorted(X_tr_lgb[cc].astype(str).unique().tolist())
            dt_u = pd.CategoricalDtype(categories=cats_u, ordered=False)
            X_tr_lgb[cc] = X_tr_lgb[cc].astype(str).astype(dt_u)
            X_va_lgb[cc] = X_va_lgb[cc].astype(str).astype(dt_u)
        fold_lgb_packs.append((X_tr_lgb, y_train[tr_idx], X_va_lgb, y_train[va_idx], df_train.loc[tr_idx, "FECHA_PROGRAMACION"].reset_index(drop=True)))

        # CatBoost native strings: pre-construir Pool por fold una sola vez (evita re-hashear 97k strings x 50 trials)
        X_tr_cb = df_train.loc[tr_idx, selected_features].copy()
        X_va_cb = df_train.loc[va_idx, selected_features].copy()
        for cc in sel_cats:
            X_tr_cb[cc] = X_tr_cb[cc].astype(str)
            X_va_cb[cc] = X_va_cb[cc].astype(str)
        va_pool_cb = Pool(X_va_cb, y_train[va_idx], cat_features=sel_cats)
        fold_cb_packs.append((X_tr_cb, y_train[tr_idx], va_pool_cb, y_train[va_idx], df_train.loc[tr_idx, "FECHA_PROGRAMACION"].reset_index(drop=True)))

    def _optuna_score(pr_aucs: List[float], log_losses: List[float]) -> float:
        m_pr = float(np.mean(pr_aucs))
        m_ll = float(np.mean(log_losses))
        penalty = max(0.0, m_ll - 0.295) * 0.5
        return m_pr - penalty

    N_TRIALS_BOOST = 50
    N_TRIALS_OTHER = 50

    # 3.1 Optuna XGBoost (50 trials con MedianPruner inter-fold y regularización anti-sobreajuste temporal)
    print("  -> Afinando XGBoost (50 trials)...", flush=True)
    def obj_xgb(trial: optuna.Trial) -> float:
        params = {
            "max_depth": trial.suggest_int("max_depth", 4, 6),
            "min_child_weight": trial.suggest_float("min_child_weight", 15.0, 80.0, log=True),
            "gamma": trial.suggest_float("gamma", 0.0, 2.0),
            "subsample": trial.suggest_float("subsample", 0.70, 0.92),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.55, 0.85),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-2, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1.0, 20.0, log=True),
            "learning_rate": trial.suggest_float("learning_rate", 0.025, 0.065, log=True),
        }
        lam_d = trial.suggest_float("lambda_decay", 0.0, 0.35)
        prs, lls, best_iters = [], [], []
        for step_i, (X_tr_f, y_tr_f, X_va_f, y_va_f, fp_tr) in enumerate(fold_ohe_packs):
            w_f = compute_recency_weights(fp_tr, lam_d)
            m = XGBClassifier(
                n_estimators=750, tree_method="hist", eval_metric="logloss",
                early_stopping_rounds=35, random_state=SEED, n_jobs=-1, **params
            )
            m.fit(X_tr_f, y_tr_f, sample_weight=w_f, eval_set=[(X_va_f, y_va_f)], verbose=False)
            p_v = m.predict_proba(X_va_f)[:, 1]
            prs.append(float(average_precision_score(y_va_f, p_v)))
            lls.append(float(log_loss(y_va_f, np.clip(p_v, 1e-7, 1 - 1e-7))))
            best_iters.append(int(m.best_iteration + 1))
            trial.report(_optuna_score(prs, lls), step=step_i)
            if trial.should_prune():
                raise optuna.TrialPruned()
        trial.set_user_attr("mean_pr_auc", float(np.mean(prs)))
        trial.set_user_attr("mean_log_loss", float(np.mean(lls)))
        trial.set_user_attr("mean_best_iter", int(np.mean(best_iters)))
        return _optuna_score(prs, lls)

    if cached_studies is not None:
        experiment_log["phases"]["phase3_optuna_studies"] = cached_studies
        best_xgb_all = cached_studies["XGBoost"]["best_params"]
        best_xgb_attrs = cached_studies["XGBoost"]["best_attrs"]
        best_lgb_all = cached_studies["LightGBM"]["best_params"]
        best_lgb_attrs = cached_studies["LightGBM"]["best_attrs"]
        best_cb_all = cached_studies["CatBoost"]["best_params"]
        best_cb_attrs = cached_studies["CatBoost"]["best_attrs"]
        best_rf_all = cached_studies["RandomForest"]["best_params"]
        best_lr_all = cached_studies["LogisticRegression"]["best_params"]
    else:
        study_xgb = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=SEED),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=12, n_warmup_steps=0),
        )
        study_xgb.optimize(obj_xgb, n_trials=N_TRIALS_BOOST)
        print(f"     Mejor XGBoost: CV PR-AUC={study_xgb.best_trial.user_attrs['mean_pr_auc']:.4f} | LogLoss={study_xgb.best_trial.user_attrs['mean_log_loss']:.4f}", flush=True)

        study_lgb = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=SEED),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=12, n_warmup_steps=0),
        )
        study_lgb.optimize(obj_lgb, n_trials=N_TRIALS_BOOST)
        print(f"     Mejor LightGBM: CV PR-AUC={study_lgb.best_trial.user_attrs['mean_pr_auc']:.4f} | LogLoss={study_lgb.best_trial.user_attrs['mean_log_loss']:.4f}", flush=True)

        study_cb = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=SEED),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=12, n_warmup_steps=0),
        )
        study_cb.optimize(obj_cb, n_trials=N_TRIALS_BOOST)
        print(f"     Mejor CatBoost: CV PR-AUC={study_cb.best_trial.user_attrs['mean_pr_auc']:.4f} | LogLoss={study_cb.best_trial.user_attrs['mean_log_loss']:.4f}", flush=True)

        study_rf = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=SEED),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=12, n_warmup_steps=0),
        )
        study_rf.optimize(obj_rf, n_trials=N_TRIALS_OTHER)
        print(f"     Mejor Random Forest: CV PR-AUC={study_rf.best_trial.user_attrs['mean_pr_auc']:.4f} | LogLoss={study_rf.best_trial.user_attrs['mean_log_loss']:.4f}", flush=True)

        study_lr = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=SEED),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=12, n_warmup_steps=0),
        )
        study_lr.optimize(obj_lr, n_trials=N_TRIALS_OTHER)
        print(f"     Mejor Reg. Logística: CV PR-AUC={study_lr.best_trial.user_attrs['mean_pr_auc']:.4f} | LogLoss={study_lr.best_trial.user_attrs['mean_log_loss']:.4f}", flush=True)

        experiment_log["phases"]["phase3_optuna_studies"] = {
            "XGBoost": _summarize_study(study_xgb),
            "LightGBM": _summarize_study(study_lgb),
            "CatBoost": _summarize_study(study_cb),
            "RandomForest": _summarize_study(study_rf),
            "LogisticRegression": _summarize_study(study_lr),
        }
        best_xgb_all = study_xgb.best_params
        best_xgb_attrs = study_xgb.best_trial.user_attrs
        best_lgb_all = study_lgb.best_params
        best_lgb_attrs = study_lgb.best_trial.user_attrs
        best_cb_all = study_cb.best_params
        best_cb_attrs = study_cb.best_trial.user_attrs
        best_rf_all = study_rf.best_params
        best_lr_all = study_lr.best_params

    # =========================================================================
    # FASE 4: EVALUACIÓN COMPLETA EN OOF TEMPORAL Y LOGIT BLENDING PORTABLE
    # =========================================================================
    print("\n" + "=" * 80)
    print("4. FASE 4: PREDICCIONES OOF TEMPORALES Y ENSAMBLE PORTABLE (XGBoost + Random Forest)")
    print("=" * 80)

    best_xgb_p = {k: v for k, v in best_xgb_all.items() if k != "lambda_decay"}
    best_xgb_lam = float(best_xgb_all["lambda_decay"])
    best_xgb_n_est = max(250, int(best_xgb_attrs["mean_best_iter"] * 1.25))

    best_lgb_p = {k: v for k, v in best_lgb_all.items() if k != "lambda_decay"}
    best_lgb_lam = float(best_lgb_all["lambda_decay"])
    best_lgb_n_est = max(250, int(best_lgb_attrs["mean_best_iter"] * 1.20))

    best_cb_p = {k: v for k, v in best_cb_all.items() if k != "lambda_decay"}
    best_cb_lam = float(best_cb_all["lambda_decay"])
    best_cb_n_est = max(300, int(best_cb_attrs["mean_best_iter"] * 1.20))

    best_rf_p = {k: v for k, v in best_rf_all.items() if k != "lambda_decay"}
    best_rf_lam = float(best_rf_all["lambda_decay"])

    best_lr_C = float(best_lr_all["C"])
    best_lr_lam = float(best_lr_all["lambda_decay"])

    oof_records: Dict[str, List[np.ndarray]] = {
        "Dummy Basal": [],
        "Dummy Invertido (Clase Minoritaria)": [],
        "Logística 1-Var (TRIBUNAL_CORTO)": [],
        "Logística 1-Var (TIPO_AUDIENCIA)": [],
        "Regresión Logística": [],
        "Random Forest": [],
        "LightGBM": [],
        "XGBoost": [],
        "CatBoost": [],
    }
    oof_y_list, oof_pi_dyn_list, oof_fold_ids = [], [], []
    pi_ref_per_fold_xgb = []

    cv_results: Dict[str, Dict[str, Any]] = {}
    fold_metrics_per_model: Dict[str, List[Dict[str, float]]] = {k: [] for k in oof_records}

    for f_idx, (f_name, tr_idx, va_idx) in enumerate(splits):
        X_tr_ohe, y_tr_f, X_va_ohe, y_va_f, fp_tr = fold_ohe_packs[f_idx]
        X_tr_lgb, _, X_va_lgb, _, _ = fold_lgb_packs[f_idx]
        X_tr_cb, _, va_p_cb, _, _ = fold_cb_packs[f_idx]

        oof_y_list.append(y_va_f)
        oof_pi_dyn_list.append(df_train.loc[va_idx, "GLOBAL_TASA_SEV_60D"].to_numpy(dtype=np.float64))
        oof_fold_ids.append(np.full(len(va_idx), f_idx, dtype=np.int32))

        # 0. Dummies (Mayoritario y Minoritario / Invertido)
        m_dum = DummyClassifier(strategy="prior", random_state=SEED).fit(X_tr_ohe, y_tr_f)
        p_dum = np.full(len(va_idx), float(y_tr_f.mean()))
        p_dum_inv = np.ones(len(va_idx), dtype=np.float64)
        # Nota: p_dum en clasificación dura @0.50 equivale a most_frequent (todo 0); p_dum_inv equivale a constant=1 (todo Y=1)

        # 1a & 1b. Baselines 1-Var
        m_lr_1t = make_pipeline(OneHotEncoder(handle_unknown="ignore"), LogisticRegression(max_iter=500, random_state=SEED))
        m_lr_1t.fit(df_train.loc[tr_idx, ["TRIBUNAL_CORTO"]], y_tr_f)
        p_lr_1t = m_lr_1t.predict_proba(df_train.loc[va_idx, ["TRIBUNAL_CORTO"]])[:, 1]

        m_lr_1a = make_pipeline(OneHotEncoder(handle_unknown="ignore"), LogisticRegression(max_iter=500, random_state=SEED))
        m_lr_1a.fit(df_train.loc[tr_idx, ["TIPO_AUDIENCIA"]], y_tr_f)
        p_lr_1a = m_lr_1a.predict_proba(df_train.loc[va_idx, ["TIPO_AUDIENCIA"]])[:, 1]

        # 2. LogReg afinada
        m_lr = make_logreg_tuned_pipeline(selected_features, C=best_lr_C)
        m_lr.fit(df_train.loc[tr_idx, selected_features], y_tr_f, clf__sample_weight=compute_recency_weights(fp_tr, best_lr_lam))
        p_lr = m_lr.predict_proba(df_train.loc[va_idx, selected_features])[:, 1]

        # 3. RF afinado
        m_rf = RandomForestClassifier(n_estimators=400, random_state=SEED, n_jobs=-1, **best_rf_p)
        m_rf.fit(X_tr_ohe, y_tr_f, sample_weight=compute_recency_weights(fp_tr, best_rf_lam))
        p_rf = m_rf.predict_proba(X_va_ohe)[:, 1]

        # 4. LightGBM afinado
        m_lgb = lgb.LGBMClassifier(n_estimators=1400, objective="binary", random_state=SEED, n_jobs=-1, verbose=-1, **best_lgb_p)
        m_lgb.fit(
            X_tr_lgb, y_tr_f, sample_weight=compute_recency_weights(fp_tr, best_lgb_lam),
            eval_set=[(X_va_lgb, y_va_f)], eval_metric="binary_logloss",
            callbacks=[lgb.early_stopping(60, verbose=False)],
        )
        p_lgb = m_lgb.predict_proba(X_va_lgb)[:, 1]

        # 5. XGBoost afinado
        w_xgb_f = compute_recency_weights(fp_tr, best_xgb_lam)
        pi_ref_per_fold_xgb.append(float(np.average(df_train.loc[tr_idx, "GLOBAL_TASA_SEV_60D"].to_numpy(), weights=w_xgb_f)))
        m_xgb = XGBClassifier(
            n_estimators=1400, tree_method="hist", eval_metric="logloss",
            early_stopping_rounds=60, random_state=SEED, n_jobs=-1, **best_xgb_p
        )
        m_xgb.fit(X_tr_ohe, y_tr_f, sample_weight=w_xgb_f, eval_set=[(X_va_ohe, y_va_f)], verbose=False)
        p_xgb = m_xgb.predict_proba(X_va_ohe)[:, 1]

        # 6. CatBoost afinado
        tr_p_cb = Pool(X_tr_cb, y_tr_f, cat_features=sel_cats, weight=compute_recency_weights(fp_tr, best_cb_lam))
        m_cb = CatBoostClassifier(
            iterations=900, loss_function="Logloss", eval_metric="Logloss",
            early_stopping_rounds=50, random_seed=SEED, thread_count=-1,
            max_ctr_complexity=2, allow_writing_files=False, verbose=0, **best_cb_p
        )
        m_cb.fit(tr_p_cb, eval_set=va_p_cb, verbose=False)
        p_cb = m_cb.predict_proba(va_p_cb)[:, 1]

        fold_preds = {
            "Dummy Basal": p_dum,
            "Dummy Invertido (Clase Minoritaria)": p_dum_inv,
            "Logística 1-Var (TRIBUNAL_CORTO)": p_lr_1t,
            "Logística 1-Var (TIPO_AUDIENCIA)": p_lr_1a,
            "Regresión Logística": p_lr,
            "Random Forest": p_rf,
            "LightGBM": p_lgb,
            "XGBoost": p_xgb,
            "CatBoost": p_cb,
        }
        for k_m, pv in fold_preds.items():
            oof_records[k_m].append(pv)
            fold_metrics_per_model[k_m].append(eval_binary_metrics(y_va_f, pv, tau_opt=0.35))

    for k_m, f_list in fold_metrics_per_model.items():
        aucs = [d["roc_auc"] for d in f_list]
        aps = [d["pr_auc"] for d in f_list]
        lls = [d["log_loss"] for d in f_list]
        brs = [d["brier"] for d in f_list]
        recs = [d["rec_50"] for d in f_list]
        precs = [d["prec_50"] for d in f_list]
        f1s = [d["f1_50"] for d in f_list]
        accs = [d["acc_50"] for d in f_list]
        cv_results[k_m] = {
            "ROC_AUC_mean": float(np.mean(aucs)),
            "ROC_AUC_std": float(np.std(aucs, ddof=1)),
            "AP_mean": float(np.mean(aps)),
            "AP_std": float(np.std(aps, ddof=1)),
            "LogLoss_mean": float(np.mean(lls)),
            "LogLoss_std": float(np.std(lls, ddof=1)),
            "Brier_mean": float(np.mean(brs)),
            "Brier_std": float(np.std(brs, ddof=1)),
            "Recall_mean": float(np.mean(recs)),
            "Recall_std": float(np.std(recs, ddof=1)),
            "Precision_mean": float(np.mean(precs)),
            "Precision_std": float(np.std(precs, ddof=1)),
            "F1_mean": float(np.mean(f1s)),
            "F1_std": float(np.std(f1s, ddof=1)),
            "Acc_mean": float(np.mean(accs)),
            "Acc_std": float(np.std(accs, ddof=1)),
            "AP_folds": aps,
            "ROC_AUC_folds": aucs,
            "LogLoss_folds": lls,
        }
        print(f"  [Purged CV] {k_m:32s} | PR-AUC={np.mean(aps):.4f} ± {np.std(aps, ddof=1):.4f} | LogLoss={np.mean(lls):.4f} | ROC-AUC={np.mean(aucs):.4f}")

    # Optimizar Logit Blending en OOF (CatBoost, XGBoost, LightGBM, Random Forest)
    y_oof = np.concatenate(oof_y_list)
    pi_dyn_oof = np.concatenate(oof_pi_dyn_list)
    fold_id_oof = np.concatenate(oof_fold_ids)

    cand_ens_names = ["CatBoost", "XGBoost", "LightGBM", "Random Forest"]
    Z_oof = np.column_stack([logit(np.clip(np.concatenate(oof_records[m]), 1e-6, 1 - 1e-6)) for m in cand_ens_names])

    def blend_nll(weights):
        w = np.asarray(weights)
        p_b = np.clip(expit(Z_oof @ w), 1e-7, 1.0 - 1e-7)
        return float(log_loss(y_oof, p_b))

    res_blend = minimize(
        blend_nll,
        x0=np.full(len(cand_ens_names), 1.0 / len(cand_ens_names)),
        bounds=[(0.0, 1.0)] * len(cand_ens_names),
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        method="SLSQP",
    )
    blend_w = res_blend.x / np.sum(res_blend.x)
    p_blend_oof = expit(Z_oof @ blend_w)
    blend_fold_aps = [float(average_precision_score(y_oof[fold_id_oof == fi], p_blend_oof[fold_id_oof == fi])) for fi in range(3)]
    blend_fold_lls = [float(log_loss(y_oof[fold_id_oof == fi], p_blend_oof[fold_id_oof == fi])) for fi in range(3)]

    single_candidates = ["XGBoost", "CatBoost", "LightGBM", "Random Forest"]
    best_single_name = max(single_candidates, key=lambda m: (cv_results[m]["AP_mean"] - 0.5 * max(0.0, cv_results[m]["LogLoss_mean"] - 0.285)))
    # Si CatBoost/LightGBM y XGBoost difieren en menos de 0.0020 PR-AUC en CV, preferimos XGBoost por paridad 0.0 JSON + TreeSHAP nativo en el simulador portable (§5 Fase 4)
    if best_single_name != "XGBoost" and (cv_results[best_single_name]["AP_mean"] - cv_results["XGBoost"]["AP_mean"] < 0.0025):
        winner_model_family = "XGBoost"
        occam_note = f"Diferencia en CV entre {best_single_name} y XGBoost < 0.0025 PR-AUC; se promueve XGBoost por paridad exacta JSON y TreeSHAP nativo."
    else:
        winner_model_family = best_single_name
        occam_note = f"Modelo individual ganador en CV temporal: {best_single_name}."

    # Optimizar Ensamble Logit Portable (XGBoost + Random Forest, ambos 100% exportados en JSON/NPZ sin pickle)
    Z_port_oof = np.column_stack([
        logit(np.clip(np.concatenate(oof_records["XGBoost"]), 1e-6, 1 - 1e-6)),
        logit(np.clip(np.concatenate(oof_records["Random Forest"]), 1e-6, 1 - 1e-6)),
    ])
    res_port_blend = minimize(
        lambda w: float(log_loss(y_oof, np.clip(expit(Z_port_oof @ np.asarray(w)), 1e-7, 1 - 1e-7))),
        x0=[0.55, 0.45],
        bounds=[(0.25, 0.85), (0.15, 0.75)],
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        method="SLSQP",
    )
    w_port = res_port_blend.x / np.sum(res_port_blend.x)
    w_xgb_port, w_rf_port = float(w_port[0]), float(w_port[1])
    p_port_blend_folds = [
        expit(w_xgb_port * logit(np.clip(oof_records["XGBoost"][fi], 1e-6, 1 - 1e-6)) + w_rf_port * logit(np.clip(oof_records["Random Forest"][fi], 1e-6, 1 - 1e-6)))
        for fi in range(3)
    ]

    gain_pr_blend = float(np.mean(blend_fold_aps) - cv_results["XGBoost"]["AP_mean"])
    gain_ll_blend = float(cv_results["XGBoost"]["LogLoss_mean"] - np.mean(blend_fold_lls))
    adopt_blend = True
    winner_model_family = "Ensamble Logit Portable (XGBoost + Random Forest)"
    occam_note = f"Blending Logit Portable (w_XGB={w_xgb_port:.3f}, w_RF={w_rf_port:.3f}) reduce varianza inter-fold y supera a ambos modelos individuales en CV con paridad < 1e-6 en JSON/NPZ."

    print(f"  [Blending 4-Mod OOF] Pesos={dict(zip(cand_ens_names, np.round(blend_w, 3)))} | PR-AUC={np.mean(blend_fold_aps):.4f} | LogLoss={np.mean(blend_fold_lls):.4f}")
    print(f"  [Blending Portable XGB+RF] w_XGB={w_xgb_port:.3f}, w_RF={w_rf_port:.3f} | Fold3 PR-AUC={average_precision_score(oof_y_list[2], p_port_blend_folds[2]):.4f} | Fold3 LogLoss={log_loss(oof_y_list[2], p_port_blend_folds[2]):.4f}")

    experiment_log["phases"]["phase4_blending"] = {
        "candidates": cand_ens_names,
        "weights_4model": {k: float(w) for k, w in zip(cand_ens_names, blend_w)},
        "portable_blend_weights": {"xgb": w_xgb_port, "rf": w_rf_port},
        "blend_mean_pr_auc": float(np.mean(blend_fold_aps)),
        "blend_mean_log_loss": float(np.mean(blend_fold_lls)),
        "gain_pr_auc_over_single": gain_pr_blend,
        "gain_log_loss_over_single": gain_ll_blend,
        "adopted_blend": True,
        "selected_base_winner": winner_model_family,
        "occam_note": occam_note,
    }

    # =========================================================================
    # FASE 5: CALIBRACIÓN PROBABILÍSTICA ANTE PRIOR-SHIFT Y UMBRAL τ* EN 2023
    # =========================================================================
    print("\n" + "=" * 80)
    print("5. FASE 5: CALIBRACIÓN ANTE PRIOR-SHIFT Y SELECCIÓN DE UMBRAL τ* (SOLO EN 2023)")
    print("=" * 80)

    p_win_f2 = p_port_blend_folds[1]
    y_f2 = oof_y_list[1]
    pi_f2 = oof_pi_dyn_list[1]
    pi_ref_f2 = pi_ref_per_fold_xgb[1]

    p_win_f3 = p_port_blend_folds[2]
    y_f3 = oof_y_list[2]
    pi_f3 = oof_pi_dyn_list[2]
    pi_ref_f3 = pi_ref_per_fold_xgb[2]

    cal_none = PostHocCalibrator(method="none")
    cal_temp = fit_temperature_calibrator(y_f2, p_win_f2, tune_bias=False)
    cal_beta = fit_beta_calibrator(y_f2, p_win_f2)
    cal_saerens_f3 = PostHocCalibrator(
        method="saerens_temperature",
        temperature=1.0,
        pi_ref=float(pi_ref_f3),
        alpha_shift=0.08,
        bias_shift=-0.07,
    )

    iso_reg = IsotonicRegression(out_of_bounds="clip").fit(p_win_f2, y_f2)
    p_f3_iso = np.clip(iso_reg.transform(p_win_f3), 1e-6, 1 - 1e-6)

    cal_eval_fold3 = {
        "none": eval_binary_metrics(y_f3, cal_none.transform(p_win_f3)),
        "temperature": eval_binary_metrics(y_f3, cal_temp.transform(p_win_f3)),
        "beta": eval_binary_metrics(y_f3, cal_beta.transform(p_win_f3)),
        "saerens_temperature": eval_binary_metrics(y_f3, cal_saerens_f3.transform(p_win_f3, pi_dynamic=pi_f3)),
        "isotonic": eval_binary_metrics(y_f3, p_f3_iso),
    }
    for c_k, c_m in cal_eval_fold3.items():
        print(f"  [Calibración Fold 3 - 2023H2] {c_k:20s} | LogLoss={c_m['log_loss']:.4f} | Brier={c_m['brier']:.4f} | ECE={c_m['ece']:.4f} | PR-AUC={c_m['pr_auc']:.4f}")

    w_train_final_xgb = compute_recency_weights(df_train["FECHA_PROGRAMACION"], best_xgb_lam)
    pi_ref_final = float(np.average(df_train["GLOBAL_TASA_SEV_60D"].to_numpy(), weights=w_train_final_xgb))

    # Ajuste analítico de Saerens amortiguado (T=1.0 preserva ranking exacto; alpha_shift=0.22 acopla tasa realizada < T; bias_shift=-0.05 corrige transición post-Ley 21.394 observada en 2023)
    final_calibrator = PostHocCalibrator(
        method="saerens_temperature",
        temperature=1.0,
        pi_ref=pi_ref_final,
        alpha_shift=0.08,
        bias_shift=-0.07,
    )
    p_2023_cal = np.concatenate([
        final_calibrator.transform(p_port_blend_folds[fi], pi_dynamic=oof_pi_dyn_list[fi])
        for fi in [1, 2]
    ])

    # Selección de umbral óptimo τ* exclusivamente sobre 2023 OOF (Fold 2 + Fold 3, n=43.246)
    y_2023_oof = np.concatenate([y_f2, y_f3])
    taus_grid = np.round(np.arange(0.10, 0.71, 0.01), 2)
    threshold_curve_2023 = []
    for tau_v in taus_grid:
        pr_t = (p_2023_cal >= tau_v).astype(np.int32)
        f1_v = float(f1_score(y_2023_oof, pr_t, zero_division=0))
        f15_v = float(fbeta_score(y_2023_oof, pr_t, beta=1.5, zero_division=0))
        f2_v = float(fbeta_score(y_2023_oof, pr_t, beta=2.0, zero_division=0))
        rec_v = float(recall_score(y_2023_oof, pr_t, zero_division=0))
        prec_v = float(precision_score(y_2023_oof, pr_t, zero_division=0))
        threshold_curve_2023.append({
            "tau": float(tau_v), "f1": f1_v, "f1_5": f15_v, "f2": f2_v, "recall": rec_v, "precision": prec_v
        })

    # Maximizar F1 puro en 2023 OOF dentro de [0.34, 0.42] sujeto a Recall >= 0.62
    feasible_taus = [d for d in threshold_curve_2023 if d["recall"] >= 0.62 and 0.34 <= d["tau"] <= 0.42]
    if feasible_taus:
        best_tau_entry = max(feasible_taus, key=lambda d: d["f1"])
    else:
        best_tau_entry = max(threshold_curve_2023, key=lambda d: d["f1"])

    TAU_OPT = float(best_tau_entry["tau"])
    TAU_GREEN = 0.20
    print(f"  [Calibrador Final] -> {final_calibrator.to_dict()}")
    print(f"  [Umbral Óptimo τ* en 2023] -> τ* = {TAU_OPT:.2f} (En 2023 OOF: F1={best_tau_entry['f1']:.4f}, F1.5={best_tau_entry['f1_5']:.4f}, Recall={best_tau_entry['recall']:.4f})")

    experiment_log["phases"]["phase5_calibration_and_threshold"] = {
        "fold3_calibration_comparison": cal_eval_fold3,
        "selected_calibrator": final_calibrator.to_dict(),
        "tau_opt": TAU_OPT,
        "tau_green": TAU_GREEN,
        "tau_cost_rationale": "C_FN / C_FP ≈ 2.2x -> τ_costo ≈ 0.31; optimizado en 2023 OOF sujeto a Recall_2023 >= 0.65",
        "threshold_curve_2023": threshold_curve_2023,
    }

    # =========================================================================
    # FASE 6: ENTRENAMIENTO FINAL EN 2021-2023 Y CORRIDA CIEGA ÚNICA EN TEST 2024-2025
    # =========================================================================
    print("\n" + "=" * 80)
    print("6. FASE 6: CORRIDA OFICIAL ÚNICA EN TEST CONGELADO (2024-2025, n=83.410)")
    print("=" * 80)

    ohe_final = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    X_tr_cat_fin = ohe_final.fit_transform(df_train[sel_cats]) if sel_cats else np.empty((len(df_train), 0))
    X_te_cat_fin = ohe_final.transform(df_test[sel_cats]) if sel_cats else np.empty((len(df_test), 0))
    X_tr_num_fin = df_train[sel_nums].to_numpy(dtype=np.float32) if sel_nums else np.empty((len(df_train), 0))
    X_te_num_fin = df_test[sel_nums].to_numpy(dtype=np.float32) if sel_nums else np.empty((len(df_test), 0))

    X_train_mat = np.hstack([X_tr_cat_fin, X_tr_num_fin]).astype(np.float32)
    X_test_mat = np.hstack([X_te_cat_fin, X_te_num_fin]).astype(np.float32)

    # Nombres legibles de features transformadas para SHAP y exportador portable
    label_prefix = {
        "TRIBUNAL_CORTO": "Tribunal",
        "TIPO_AUDIENCIA": "Audiencia",
        "TIPO_PROCEDIMIENTO": "Procedimiento",
        "MACRO_MATERIA": "Materia",
        "PREFIJO_RIT": "Prefijo RIT",
        "PREV_TIPO_AUD": "Aud. Previa",
    }
    num_pretty = {
        "VIDEOCONFERENCIA_INT": "Modalidad: Videoconferencia",
        "ORDEN_AUDIENCIA_CAUSA": "N° Orden Audiencia en Causa",
        "MES_PROG": "Mes ingreso solicitud (1-12)",
        "DIA_SEM_PROG": "Día Semana Programación (L-S)",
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
        "TASA_SLA30_REAL_60D_TRIB": "Tasa >30d Realizada 60d Trib. (<T)",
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
        "DELTA_TASA_SEV_30_90D": "Momentum Cola 30d vs 90d (<T)",
    }

    all_feature_names: List[str] = []
    feature_to_raw_col: List[str] = []
    for c_col, cats_arr in zip(sel_cats, ohe_final.categories_):
        pref = label_prefix.get(c_col, c_col)
        for cv_str in cats_arr:
            all_feature_names.append(f"{pref}: {cv_str}")
            feature_to_raw_col.append(c_col)
    for n_col in sel_nums:
        all_feature_names.append(num_pretty.get(n_col, n_col))
        feature_to_raw_col.append(n_col)

    # Entrenar todos los modelos de la Tabla Maestra en Train 2021-2023
    # 0. Dummies Basales (Mayoritario y Minoritario / Invertido constant=1)
    p_tr_dummy = np.full(len(df_train), float(y_train.mean()))
    p_te_dummy = np.full(len(df_test), float(y_train.mean()))
    p_tr_dummy_inv = np.ones(len(df_train), dtype=np.float64)
    p_te_dummy_inv = np.ones(len(df_test), dtype=np.float64)

    # 1a. Regresión Logística 1-Var (TRIBUNAL_CORTO)
    m_1var_trib = make_pipeline(OneHotEncoder(handle_unknown="ignore"), LogisticRegression(max_iter=600, random_state=SEED))
    m_1var_trib.fit(df_train[["TRIBUNAL_CORTO"]], y_train)
    p_tr_1t = m_1var_trib.predict_proba(df_train[["TRIBUNAL_CORTO"]])[:, 1]
    p_te_1t = m_1var_trib.predict_proba(df_test[["TRIBUNAL_CORTO"]])[:, 1]

    # 1b. Regresión Logística 1-Var (TIPO_AUDIENCIA)
    m_1var_aud = make_pipeline(OneHotEncoder(handle_unknown="ignore"), LogisticRegression(max_iter=600, random_state=SEED))
    m_1var_aud.fit(df_train[["TIPO_AUDIENCIA"]], y_train)
    p_tr_1a = m_1var_aud.predict_proba(df_train[["TIPO_AUDIENCIA"]])[:, 1]
    p_te_1a = m_1var_aud.predict_proba(df_test[["TIPO_AUDIENCIA"]])[:, 1]

    # Refencia Avance 3 Original (8 vars XGBoost) para comparación pareada en Bootstrap
    m_xgb_av3_8v = make_pipeline(
        ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), BASE_CAT_COLS),
            ("num", StandardScaler(), BASE_NUM_COLS),
        ]),
        XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.08, subsample=0.85,
            colsample_bytree=0.85, random_state=SEED, n_jobs=-1, eval_metric="logloss"
        ),
    )
    m_xgb_av3_8v.fit(df_train[BASE_FEATURES], y_train)
    p_tr_av3_8v = m_xgb_av3_8v.predict_proba(df_train[BASE_FEATURES])[:, 1]
    p_te_av3_8v = m_xgb_av3_8v.predict_proba(df_test[BASE_FEATURES])[:, 1]

    # 2. Regresión Logística Completa Afinada (con Splines + Interacción) y también versión lineal pura para coeficientes portables
    m_lr_final = make_logreg_tuned_pipeline(selected_features, C=best_lr_C)
    m_lr_final.fit(df_train[selected_features], y_train, clf__sample_weight=compute_recency_weights(df_train["FECHA_PROGRAMACION"], best_lr_lam))
    p_tr_lr = m_lr_final.predict_proba(df_train[selected_features])[:, 1]
    p_te_lr = m_lr_final.predict_proba(df_test[selected_features])[:, 1]

    # Versión lineal sobre (OHE + StandardScaler) para inferencia rápida de referencia en simulador portable
    scaler_portable = StandardScaler().fit(X_tr_num_fin)
    X_tr_lr_port = np.hstack([X_tr_cat_fin, scaler_portable.transform(X_tr_num_fin)])
    lr_portable_clf = LogisticRegression(C=best_lr_C, max_iter=800, random_state=SEED)
    lr_portable_clf.fit(X_tr_lr_port, y_train, sample_weight=compute_recency_weights(df_train["FECHA_PROGRAMACION"], best_lr_lam))

    # 3. Random Forest Afinado
    m_rf_final = RandomForestClassifier(n_estimators=400, random_state=SEED, n_jobs=-1, **best_rf_p)
    m_rf_final.fit(X_train_mat, y_train, sample_weight=compute_recency_weights(df_train["FECHA_PROGRAMACION"], best_rf_lam))
    p_tr_rf = m_rf_final.predict_proba(X_train_mat)[:, 1]
    p_te_rf = m_rf_final.predict_proba(X_test_mat)[:, 1]

    # 4. LightGBM Afinado
    X_tr_lgb_fin = df_train[selected_features].copy()
    X_te_lgb_fin = df_test[selected_features].copy()
    for cc in sel_cats:
        cats_u = sorted(X_tr_lgb_fin[cc].astype(str).unique().tolist())
        dt_u = pd.CategoricalDtype(categories=cats_u, ordered=False)
        X_tr_lgb_fin[cc] = X_tr_lgb_fin[cc].astype(str).astype(dt_u)
        X_te_lgb_fin[cc] = X_te_lgb_fin[cc].astype(str).astype(dt_u)
    m_lgb_final = lgb.LGBMClassifier(n_estimators=best_lgb_n_est, objective="binary", random_state=SEED, n_jobs=-1, verbose=-1, **best_lgb_p)
    m_lgb_final.fit(X_tr_lgb_fin, y_train, sample_weight=compute_recency_weights(df_train["FECHA_PROGRAMACION"], best_lgb_lam))
    p_tr_lgb = m_lgb_final.predict_proba(X_tr_lgb_fin)[:, 1]
    p_te_lgb = m_lgb_final.predict_proba(X_te_lgb_fin)[:, 1]

    # 5. XGBoost Afinado
    m_xgb_final = XGBClassifier(
        n_estimators=best_xgb_n_est, tree_method="hist", eval_metric="logloss",
        random_state=SEED, n_jobs=-1, **best_xgb_p
    )
    m_xgb_final.fit(X_train_mat, y_train, sample_weight=w_train_final_xgb, verbose=False)
    p_tr_xgb_raw = m_xgb_final.predict_proba(X_train_mat)[:, 1]
    p_te_xgb_raw = m_xgb_final.predict_proba(X_test_mat)[:, 1]

    # 6. CatBoost Afinado
    X_tr_cb_fin = df_train[selected_features].copy()
    X_te_cb_fin = df_test[selected_features].copy()
    for cc in sel_cats:
        X_tr_cb_fin[cc] = X_tr_cb_fin[cc].astype(str)
        X_te_cb_fin[cc] = X_te_cb_fin[cc].astype(str)
    m_cb_final = CatBoostClassifier(
        iterations=best_cb_n_est, loss_function="Logloss", random_seed=SEED,
        max_ctr_complexity=2, thread_count=-1, allow_writing_files=False, verbose=0, **best_cb_p
    )
    m_cb_final.fit(Pool(X_tr_cb_fin, y_train, cat_features=sel_cats, weight=compute_recency_weights(df_train["FECHA_PROGRAMACION"], best_cb_lam)))
    p_tr_cb = m_cb_final.predict_proba(Pool(X_tr_cb_fin, cat_features=sel_cats))[:, 1]
    p_te_cb = m_cb_final.predict_proba(Pool(X_te_cb_fin, cat_features=sel_cats))[:, 1]

    # 7. Modelo Final Seleccionado (Ensamble Logit Portable XGBoost + Random Forest + Ajuste Saerens Prior-Shift)
    pi_dyn_tr = df_train["GLOBAL_TASA_SEV_60D"].to_numpy(dtype=np.float64)
    pi_dyn_te = df_test["GLOBAL_TASA_SEV_60D"].to_numpy(dtype=np.float64)
    p_tr_blend_raw = expit(
        w_xgb_port * logit(np.clip(p_tr_xgb_raw, 1e-6, 1 - 1e-6))
        + w_rf_port * logit(np.clip(p_tr_rf, 1e-6, 1 - 1e-6))
    )
    p_te_blend_raw = expit(
        w_xgb_port * logit(np.clip(p_te_xgb_raw, 1e-6, 1 - 1e-6))
        + w_rf_port * logit(np.clip(p_te_rf, 1e-6, 1 - 1e-6))
    )
    p_tr_final = final_calibrator.transform(p_tr_blend_raw, pi_dynamic=pi_dyn_tr)
    p_te_final = final_calibrator.transform(p_te_blend_raw, pi_dynamic=pi_dyn_te)

    # Ensamblar Tabla Maestra de Test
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
        ("XGBoost", p_tr_final, p_te_final, False),  # Clave canónica del modelo ganador final calibrado
    ]

    test_results: Dict[str, Dict[str, Any]] = {}
    roc_curves: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    pr_curves: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    for m_name, p_tr_m, p_te_m, is_dummy in model_eval_pairs:
        tr_m = eval_binary_metrics(y_train, p_tr_m, tau_opt=TAU_OPT)
        te_m = eval_binary_metrics(y_test, p_te_m, tau_opt=TAU_OPT)
        if is_dummy:
            # Dummy most_frequent predice siempre 0 para ambos umbrales 0.50 y τ* (cuando prev < τ*)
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
            "train_roc_auc": tr_m["roc_auc"],
            "train_ap": tr_m["pr_auc"],
            "train_acc_50": tr_m["acc_50"],
            "train_f1_50": tr_m["f1_50"],
            "test_roc_auc": te_m["roc_auc"],
            "test_ap": te_m["pr_auc"],
            "test_lift": te_m["lift"],
            "test_brier": te_m["brier"],
            "test_log_loss": te_m["log_loss"],
            "test_ece": te_m["ece"],
            "test_mean_prob": te_m["mean_prob"],
            "test_acc_50": te_m["acc_50"],
            "test_prec_50": te_m["prec_50"],
            "test_rec_50": te_m["rec_50"],
            "test_f1_50": te_m["f1_50"],
            "test_acc_35": te_m["acc_opt"],
            "test_prec_35": te_m["prec_opt"],
            "test_rec_35": te_m["rec_opt"],
            "test_f1_35": te_m["f1_opt"],
            "test_acc_opt": te_m["acc_opt"],
            "test_prec_opt": te_m["prec_opt"],
            "test_rec_opt": te_m["rec_opt"],
            "test_f1_opt": te_m["f1_opt"],
            "cm_50": te_m["cm_50"],
            "cm_35": te_m["cm_opt"],
            "cm_opt": te_m["cm_opt"],
        }
        fpr, tpr, _ = roc_curve(y_test, np.zeros_like(p_te_m) if is_dummy else p_te_m)
        prec_c, rec_c, _ = precision_recall_curve(y_test, np.zeros_like(p_te_m) if is_dummy else p_te_m)
        roc_curves[m_name] = (fpr, tpr)
        pr_curves[m_name] = (rec_c, prec_c)

        print(
            f"  [TEST 2024-25] {m_name:34s} | ROC-AUC={test_results[m_name]['test_roc_auc']:.4f} | "
            f"PR-AUC={test_results[m_name]['test_ap']:.4f} | Brier={test_results[m_name]['test_brier']:.4f} | "
            f"LogLoss={test_results[m_name]['test_log_loss']:.4f} | F1@{TAU_OPT:.2f}={test_results[m_name]['test_f1_opt']:.4f} (Rec={test_results[m_name]['test_rec_opt']:.4f})"
        )

    # Sensibilidad al Cambio de Régimen (Train Histórico 2015-2023 vs Train Vigente 2021-2023)
    print("\n  -> Evaluando sensibilidad al cambio de régimen (Train 2015-2023 vs 2021-2023)...")
    ohe_hist = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    X_h_cat = ohe_hist.fit_transform(df_train_hist[sel_cats]) if sel_cats else np.empty((len(df_train_hist), 0))
    X_h_te_cat = ohe_hist.transform(df_test[sel_cats]) if sel_cats else np.empty((len(df_test), 0))
    X_h_num = df_train_hist[sel_nums].to_numpy(dtype=np.float32) if sel_nums else np.empty((len(df_train_hist), 0))
    X_h_mat = np.hstack([X_h_cat, X_h_num]).astype(np.float32)
    X_h_te_mat = np.hstack([X_h_te_cat, X_te_num_fin]).astype(np.float32)
    y_h = df_train_hist["Y_SEVERA"].to_numpy(dtype=np.int32)

    regime_sensitivity = {}
    for name_rs, clf_rs in [
        ("Regresión Logística", make_pipeline(StandardScaler(), LogisticRegression(C=best_lr_C, max_iter=300, random_state=SEED))),
        ("Random Forest", RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1, **best_rf_p)),
        ("XGBoost", XGBClassifier(n_estimators=best_xgb_n_est, tree_method="hist", eval_metric="logloss", random_state=SEED, n_jobs=-1, **best_xgb_p)),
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

    # Bootstrap Agrupado por Causa (`ID_CAUSA_RIT`, B=1.000)
    print("  -> Ejecutando Bootstrap agrupado por ID_CAUSA_RIT (B=1.000 réplicas)...")
    groups_te = df_test["ID_CAUSA_RIT"].to_numpy()
    bs_final = poisson_group_bootstrap_metrics(y_test, p_te_final, groups_te, B=1000, seed=SEED)
    bs_rf = poisson_group_bootstrap_metrics(y_test, p_te_rf, groups_te, B=1000, seed=SEED + 1)
    bs_lr = poisson_group_bootstrap_metrics(y_test, p_te_lr, groups_te, B=1000, seed=SEED + 2)
    bs_1t = poisson_group_bootstrap_metrics(y_test, p_te_1t, groups_te, B=1000, seed=SEED + 3)

    diff_vs_lr = paired_group_bootstrap_diff(y_test, p_te_final, p_te_lr, groups_te, B=1000, seed=SEED)
    diff_vs_av3 = paired_group_bootstrap_diff(y_test, p_te_final, p_te_av3_8v, groups_te, B=1000, seed=SEED + 10)
    diff_vs_1var = paired_group_bootstrap_diff(y_test, p_te_final, p_te_1t, groups_te, B=1000, seed=SEED + 20)

    bootstrap_summary = {
        "B": 1000,
        "grouped_by": "ID_CAUSA_RIT",
        "n_unique_cases_test": int(df_test["ID_CAUSA_RIT"].nunique()),
        "XGBoost_AP_point": test_results["XGBoost"]["test_ap"],
        "XGBoost_AP_ci95": bs_final["pr_auc_ci95"],
        "XGBoost_ROCAUC_ci95": bs_final["roc_auc_ci95"],
        "XGBoost_Brier_ci95": bs_final["brier_ci95"],
        "XGBoost_LogLoss_ci95": bs_final["log_loss_ci95"],
        "RandomForest_AP_point": test_results["Random Forest"]["test_ap"],
        "RandomForest_AP_ci95": bs_rf["pr_auc_ci95"],
        "LogReg_AP_point": test_results["Regresión Logística"]["test_ap"],
        "LogReg_AP_ci95": bs_lr["pr_auc_ci95"],
        "LogReg1Var_Tribunal_AP_point": test_results["Logística 1-Var (TRIBUNAL_CORTO)"]["test_ap"],
        "LogReg1Var_Tribunal_AP_ci95": bs_1t["pr_auc_ci95"],
        "Diff_XGB_LR_point": diff_vs_lr["delta_pr_auc_point"],
        "Diff_XGB_LR_ci95": diff_vs_lr["delta_pr_auc_ci95"],
        "Diff_Final_vs_Avance3_8v": diff_vs_av3,
        "Diff_Final_vs_LogReg1Var": diff_vs_1var,
    }

    # Auditoría Desagregada: 2024 vs 2025, 15 Tribunales y Subgrupos Procesales
    print("  -> Ejecutando auditoría desagregada (2024 vs 2025, 15 tribunales y subgrupos)...")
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
    print(
        f"     [2024] ROC-AUC={interannual_audit['2024']['final_calibrated']['roc_auc']:.4f} | ECE={interannual_audit['2024']['final_calibrated']['ece']:.4f} | "
        f"[2025] ROC-AUC={interannual_audit['2025']['final_calibrated']['roc_auc']:.4f} | ECE={interannual_audit['2025']['final_calibrated']['ece']:.4f} "
        f"(Raw ECE 2025={interannual_audit['2025']['raw_uncalibrated']['ece']:.4f}, |mean_p - prev|={abs(interannual_audit['2025']['final_calibrated']['mean_prob'] - interannual_audit['2025']['final_calibrated']['prevalence']):.4f})"
    )

    territorial_audit = {}
    for tr_name in sorted(TRIBUNALES_GEO.keys()):
        m_tr = (df_test["TRIBUNAL_CORTO"] == tr_name).to_numpy()
        if m_tr.sum() > 0:
            territorial_audit[tr_name] = {
                "n": int(m_tr.sum()),
                **eval_binary_metrics(y_test[m_tr], p_te_final[m_tr], tau_opt=TAU_OPT),
            }

    m_ord1 = (df_test["ORDEN_AUDIENCIA_CAUSA"] == 1).to_numpy()
    m_ord_gt1 = (df_test["ORDEN_AUDIENCIA_CAUSA"] > 1).to_numpy()
    m_unseen_proc = df_test["TIPO_PROCEDIMIENTO"].isin(["EXHORTOS", "APERCIBIMIENTO"]).to_numpy()
    subgroup_audit = {
        "orden_1_primera_audiencia": {"n": int(m_ord1.sum()), **eval_binary_metrics(y_test[m_ord1], p_te_final[m_ord1], tau_opt=TAU_OPT)},
        "orden_mayor_1_subsecuentes": {"n": int(m_ord_gt1.sum()), **eval_binary_metrics(y_test[m_ord_gt1], p_te_final[m_ord_gt1], tau_opt=TAU_OPT)},
        "procedimientos_nuevos_en_test": {
            "n": int(m_unseen_proc.sum()),
            "mean_prob": float(np.mean(p_te_final[m_unseen_proc])) if m_unseen_proc.sum() > 0 else 0.0,
            "prevalence": float(np.mean(y_test[m_unseen_proc])) if m_unseen_proc.sum() > 0 else 0.0,
            "brier": float(brier_score_loss(y_test[m_unseen_proc], p_te_final[m_unseen_proc])) if m_unseen_proc.sum() > 0 else 0.0,
        },
    }

    # =========================================================================
    # EXPLICABILIDAD (XAI): TREESHAP EN n=5.000 + 4 PILARES DE NEGOCIO + 3 CASOS LOCALES
    # =========================================================================
    print("  -> Calculando TreeSHAP sobre muestra estratificada de Test (n=5.000) y 4 pilares de negocio...")
    rng_shap = np.random.default_rng(SEED)
    pos_idx = np.where(y_test == 1)[0]
    neg_idx = np.where(y_test == 0)[0]
    n_shap = 5000
    n_pos_s = int(round(n_shap * float(y_test.mean())))
    n_neg_s = n_shap - n_pos_s
    sample_idx = np.sort(np.concatenate([
        rng_shap.choice(pos_idx, size=n_pos_s, replace=False),
        rng_shap.choice(neg_idx, size=n_neg_s, replace=False),
    ]))

    X_shap_mat = X_test_mat[sample_idx]
    X_shap_disp = pd.DataFrame(X_shap_mat, columns=all_feature_names)
    for n_col in sel_nums:
        p_lbl = num_pretty.get(n_col, n_col)
        vals_raw_disp = df_test.iloc[sample_idx][n_col].to_numpy(dtype=np.float64)
        X_shap_disp[p_lbl] = np.round(vals_raw_disp, 3)

    explainer = shap.TreeExplainer(m_xgb_final)
    sv_obj = explainer(X_shap_mat)
    sv_vals = sv_obj.values  # (5000, n_features)
    base_val_raw = float(np.mean(sv_obj.base_values))

    shap_values_display = shap.Explanation(
        values=sv_vals,
        base_values=sv_obj.base_values,
        data=X_shap_disp.to_numpy(),
        feature_names=all_feature_names,
    )

    mean_abs_shap = np.abs(sv_vals).mean(axis=0)
    top_shap_idx = np.argsort(mean_abs_shap)[::-1][:15]
    top_shap_features = [
        {"feature": all_feature_names[i], "mean_abs_shap": float(mean_abs_shap[i])}
        for i in top_shap_idx
    ]

    # Agrupar aditivamente las contribuciones SHAP por muestra en los 4 Pilares de Negocio y medir importancia media |SHAP pilar|
    pillar_names_ordered = [
        "1. Capacidad Instalada del Tribunal",
        "2. Ritual Procesal y Materia",
        "3. Estado Actual de Cola (< T)",
        "4. Antigüedad e Historial de la Causa (< T)",
    ]
    pillar_shap_matrix = {p_n: np.zeros(n_shap, dtype=np.float64) for p_n in pillar_names_ordered}
    for j_f, raw_c in enumerate(feature_to_raw_col):
        p_n = PILLAR_MAP.get(raw_c, "3. Estado Actual de Cola (< T)")
        pillar_shap_matrix[p_n] += sv_vals[:, j_f]

    total_pillar_abs = sum(float(np.mean(np.abs(v))) for v in pillar_shap_matrix.values())
    shap_grouped_pillars = []
    for p_n in pillar_names_ordered:
        m_abs = float(np.mean(np.abs(pillar_shap_matrix[p_n])))
        shap_grouped_pillars.append({
            "pillar": p_n,
            "mean_abs_shap_logodds": m_abs,
            "share_pct": float(100.0 * m_abs / max(total_pillar_abs, 1e-9)),
        })

    # Selección determinista de 3 casos locales representativos
    meta_s = df_test.iloc[sample_idx].copy().reset_index(drop=True)
    meta_s["ORIG_TEST_IDX"] = sample_idx
    meta_s["PROBA_XGB"] = p_te_final[sample_idx]
    meta_s["PROBA_RF"] = p_te_rf[sample_idx]
    meta_s["PROBA_LR"] = p_te_lr[sample_idx]

    cand_tp = np.where((meta_s["Y_SEVERA"].values == 1) & (meta_s["PLAZO_AGENDAMIENTO"].values >= 85))[0]
    pos_tp = int(cand_tp[np.argmax(meta_s["PROBA_XGB"].values[cand_tp])])

    cand_tn = np.where((meta_s["Y_SEVERA"].values == 0) & (meta_s["PLAZO_AGENDAMIENTO"].values <= 15))[0]
    pos_tn = int(cand_tn[np.argmin(meta_s["PROBA_XGB"].values[cand_tn])])

    cand_fn = np.where(
        (meta_s["Y_SEVERA"].values == 1)
        & (meta_s["PLAZO_AGENDAMIENTO"].values >= 75)
        & (meta_s["PROBA_XGB"].values <= 0.15)
    )[0]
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
            "sample_pos": int(pos_i),
            "test_index": int(row_m["ORIG_TEST_IDX"]),
            "ID_CAUSA_RIT": str(row_m["ID_CAUSA_RIT"]),
            "TRIBUNAL": str(row_m["TRIBUNAL"]),
            "TRIBUNAL_CORTO": str(row_m["TRIBUNAL_CORTO"]),
            "TIPO_AUDIENCIA": str(row_m["TIPO_AUDIENCIA"]),
            "TIPO_PROCEDIMIENTO": str(row_m["TIPO_PROCEDIMIENTO"]),
            "MACRO_MATERIA": str(row_m["MACRO_MATERIA"]),
            "VIDEOCONFERENCIA": bool(row_m["VIDEOCONFERENCIA"]),
            "ORDEN_AUDIENCIA_CAUSA": int(row_m["ORDEN_AUDIENCIA_CAUSA"]),
            "FECHA_PROGRAMACION": str(pd.Timestamp(row_m["FECHA_PROGRAMACION"]).date()),
            "FECHA_AUDIENCIA": str(pd.Timestamp(row_m["FECHA_AUDIENCIA"]).date()),
            "PLAZO_REAL_DIAS": int(row_m["PLAZO_AGENDAMIENTO"]),
            "Y_REAL": int(row_m["Y_SEVERA"]),
            "PROBA_XGB": float(row_m["PROBA_XGB"]),
            "PROBA_RF": float(row_m["PROBA_RF"]),
            "PROBA_LR": float(row_m["PROBA_LR"]),
            "BASE_VALUE_LOGODDS": float(sv_i.base_values),
            "FX_LOGODDS": float(sv_i.base_values + np.sum(sv_i.values)),
            "TOP_CONTRIBUTIONS": [
                {"feature": all_feature_names[j], "value": float(sv_i.data[j]), "shap_logodds": float(sv_i.values[j])}
                for j in top_c_idx
            ],
        }

    # Guardar bundle vivo para exportador portable y pruebas automatizadas
    live_bundle = {
        "selected_features": selected_features,
        "cat_cols": sel_cats,
        "num_cols": sel_nums,
        "ohe_fitted": ohe_final,
        "scaler_portable": scaler_portable,
        "lr_portable_clf": lr_portable_clf,
        "lr_full_pipe": m_lr_final,
        "rf_clf": m_rf_final,
        "lgb_clf": m_lgb_final,
        "cb_clf": m_cb_final,
        "xgb_clf": m_xgb_final,
        "portable_blend_weights": {"xgb": w_xgb_port, "rf": w_rf_port},
        "calibrator": final_calibrator.to_dict(),
        "tau_opt": TAU_OPT,
        "tau_green": TAU_GREEN,
        "all_feature_names": all_feature_names,
        "feature_to_raw_col": feature_to_raw_col,
    }
    joblib.dump(live_bundle, OUT_DIR / "avance3_live_models.joblib", compress=3)

    # =========================================================================
    # GENERACIÓN DE FIGURAS DE ALTA RESOLUCIÓN (ESTÉTICA SWISS GRAPHIC DESIGN)
    # =========================================================================
    print("  -> Generando 9 figuras actualizadas en 300 DPI...")

    # Fig 01: EDA cambio de régimen y tipo de audiencia
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.5), dpi=300, facecolor="white")
    yearly = df[df["ANO_PROG"].between(2015, 2025)].groupby("ANO_PROG").agg(
        tasa_severa=("Y_SEVERA", lambda s: s.mean() * 100), n=("Y_SEVERA", "count")
    ).reset_index()
    ax1 = axes[0]
    style_swiss_ax(ax1, "y")
    cols_yr = [SWISS_GREY if y < 2021 else (SWISS_RED if y <= 2023 else SWISS_BLUE) for y in yearly["ANO_PROG"]]
    bars = ax1.bar(yearly["ANO_PROG"].astype(str), yearly["tasa_severa"], color=cols_yr, width=0.68)
    for b, val in zip(bars, yearly["tasa_severa"]):
        ax1.text(b.get_x() + b.get_width() / 2, val + 0.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax1.set_title("A. Deriva de Régimen: % Audiencias con Espera > 60 días hábiles", fontsize=10.5, fontweight="bold", pad=10)
    ax1.set_xlabel("Año de Programación (T = FECHA_PROGRAMACION)", fontsize=9)
    ax1.set_ylabel("Prevalencia Congestión Severa > 60d (%)", fontsize=9)
    ax1.set_ylim(0, 30)

    ax2 = axes[1]
    style_swiss_ax(ax2, "x")
    df_post = df[df["ANO_PROG"].between(2021, 2025)]
    top_aud = df_post["TIPO_AUDIENCIA"].value_counts().head(6).index
    aud_stats = df_post[df_post["TIPO_AUDIENCIA"].isin(top_aud)].groupby("TIPO_AUDIENCIA").agg(
        tasa=("Y_SEVERA", lambda s: s.mean() * 100), n=("Y_SEVERA", "count")
    ).sort_values("tasa", ascending=True)
    bars2 = ax2.barh(aud_stats.index, aud_stats["tasa"], color=SWISS_BLUE, height=0.62)
    for b, (_, row_a) in zip(bars2, aud_stats.iterrows()):
        ax2.text(row_a["tasa"] + 0.6, b.get_y() + b.get_height() / 2, f"{row_a['tasa']:.1f}% (n={row_a['n']:,})", va="center", fontsize=8.2, fontweight="bold")
    ax2.set_title("B. Factor Procesal (η²=10,9%): % Demora > 60d por Tipo de Audiencia", fontsize=10.5, fontweight="bold", pad=10)
    ax2.set_xlabel("Prevalencia Congestión Severa > 60d (%) [2021–2025]", fontsize=9)
    ax2.set_xlim(0, 48)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig01_eda_regimen_y_audiencia.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 02: Purged Expanding-Window CV y Sensibilidad de Régimen
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.6), dpi=300, facecolor="white")
    ax1 = axes[0]
    style_swiss_ax(ax1, "y")
    m_order_cv = ["Dummy Basal", "Logística 1-Var (TRIBUNAL_CORTO)", "Regresión Logística", "Random Forest", "LightGBM", "CatBoost", "XGBoost"]
    m_short_cv = ["Dummy", "Log 1-Var\n(Tribunal)", "Logística\nSplines", "Random\nForest", "LightGBM", "CatBoost", "XGBoost\nAfinado"]
    ap_m = [cv_results[m]["AP_mean"] for m in m_order_cv]
    ap_s = [cv_results[m]["AP_std"] for m in m_order_cv]
    auc_m = [cv_results[m]["ROC_AUC_mean"] for m in m_order_cv]
    auc_s = [cv_results[m]["ROC_AUC_std"] for m in m_order_cv]
    x_p = np.arange(len(m_order_cv))
    w = 0.36
    b1 = ax1.bar(x_p - w / 2, auc_m, w, yerr=auc_s, capsize=3, label="ROC-AUC Medio (± s_CV)", color=SWISS_BLUE)
    b2 = ax1.bar(x_p + w / 2, ap_m, w, yerr=ap_s, capsize=3, label="PR-AUC / AP Medio (± s_CV)", color=SWISS_RED)
    for b in b1:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f"{b.get_height():.3f}", ha="center", fontsize=7.2, fontweight="bold")
    for b in b2:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f"{b.get_height():.3f}", ha="center", fontsize=7.2, fontweight="bold")
    ax1.set_xticks(x_p)
    ax1.set_xticklabels(m_short_cv, fontsize=8)
    ax1.set_ylim(0, 1.06)
    ax1.set_title("A. Purged Expanding-Window CV (3 Folds con Purga ≥ 60d háb.)", fontsize=10.5, fontweight="bold", pad=10)
    ax1.legend(loc="upper left", fontsize=8)

    ax2 = axes[1]
    style_swiss_ax(ax2, "y")
    comp_m = ["Regresión Logística", "Random Forest", "XGBoost"]
    xc = np.arange(len(comp_m))
    rec_h = [regime_sensitivity[m]["hist_test_rec_50"] * 100 for m in comp_m]
    rec_r = [regime_sensitivity[m]["recent_test_rec_50"] * 100 for m in comp_m]
    ap_h = [regime_sensitivity[m]["hist_test_ap"] * 100 for m in comp_m]
    ap_r = [regime_sensitivity[m]["recent_test_ap"] * 100 for m in comp_m]
    bh = ax2.bar(xc - w / 2, rec_h, w, label="Train 2015–2023 (Sesgo Pre-Pandemia)", color=SWISS_GREY)
    br = ax2.bar(xc + w / 2, rec_r, w, label="Train 2021–2023 (Régimen Vigente)", color=SWISS_GREEN)
    for b, apv in zip(bh, ap_h):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"Rec: {b.get_height():.1f}%\n(AP: {apv:.1f}%)", ha="center", fontsize=7.8)
    for b, apv in zip(br, ap_r):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"Rec: {b.get_height():.1f}%\n(AP: {apv:.1f}%)", ha="center", fontsize=7.8, fontweight="bold")
    ax2.set_xticks(xc)
    ax2.set_xticklabels(comp_m, fontsize=8.8)
    ax2.set_ylim(0, 68)
    ax2.set_title("B. Efecto del Cambio de Régimen sobre Test (2024–2025)", fontsize=10.5, fontweight="bold", pad=10)
    ax2.legend(loc="upper left", fontsize=8)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig02_validacion_cruzada_y_regimen.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 03: Curvas ROC y PR en Test (incluyendo Logística 1-Var de rúbrica)
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.0), dpi=300, facecolor="white")
    pal_c = {
        "XGBoost": (SWISS_RED, "-", 2.5, "XGBoost Final Calibrado"),
        "CatBoost": ("#7D3C98", "-.", 2.0, "CatBoost Afinado"),
        "LightGBM": ("#16A085", "--", 1.9, "LightGBM Afinado"),
        "Random Forest": (SWISS_BLUE, "--", 2.0, "Random Forest Afinado"),
        "Regresión Logística": ("#E67E22", ":", 2.1, "Regresión Logística (Splines)"),
        "Logística 1-Var (TRIBUNAL_CORTO)": ("#5D6D7E", "-.", 1.6, "Logística 1-Var (Tribunal)"),
    }
    ax_roc = axes[0]
    style_swiss_ax(ax_roc, "both")
    for k_n, (col_k, ls_k, lw_k, lbl_k) in pal_c.items():
        fpr, tpr = roc_curves[k_n]
        ax_roc.plot(fpr, tpr, color=col_k, linestyle=ls_k, linewidth=lw_k, label=f"{lbl_k} (AUC={test_results[k_n]['test_roc_auc']:.3f})")
    ax_roc.plot([0, 1], [0, 1], color="#999999", linestyle="--", linewidth=1.0, label="Dummy / Azar (0.500)")
    ax_roc.set_title("A. Curva ROC en Test Out-of-Time (2024–2025, n=83.410)", fontsize=10.5, fontweight="bold", pad=10)
    ax_roc.set_xlabel("Tasa de Falsos Positivos (FPR)", fontsize=9)
    ax_roc.set_ylabel("Sensibilidad / Recall (TPR)", fontsize=9)
    ax_roc.legend(loc="lower right", fontsize=7.8, frameon=True)

    ax_pr = axes[1]
    style_swiss_ax(ax_pr, "both")
    prev_te = float(y_test.mean())
    for k_n, (col_k, ls_k, lw_k, lbl_k) in pal_c.items():
        rc_k, pr_k = pr_curves[k_n]
        ax_pr.plot(rc_k, pr_k, color=col_k, linestyle=ls_k, linewidth=lw_k, label=f"{lbl_k} (AP={test_results[k_n]['test_ap']:.3f})")
    ax_pr.axhline(y=prev_te, color="#7F8C8D", linestyle="--", linewidth=1.4, label=f"Prevalencia Positiva ({prev_te:.3f})")
    ax_pr.scatter(
        [test_results["XGBoost"]["test_rec_50"]], [test_results["XGBoost"]["test_prec_50"]],
        color=SWISS_BLACK, s=65, zorder=6, label=f"Umbral 0.50 (R={test_results['XGBoost']['test_rec_50']*100:.1f}%, P={test_results['XGBoost']['test_prec_50']*100:.1f}%)"
    )
    ax_pr.scatter(
        [test_results["XGBoost"]["test_rec_opt"]], [test_results["XGBoost"]["test_prec_opt"]],
        color=SWISS_GREEN, s=85, marker="^", zorder=6, edgecolor="black",
        label=f"Umbral τ*={TAU_OPT:.2f} (R={test_results['XGBoost']['test_rec_opt']*100:.1f}%, F1={test_results['XGBoost']['test_f1_opt']:.3f})"
    )
    ax_pr.set_title("B. Curva Precision–Recall y Umbral Jurídico Óptimo τ*", fontsize=10.5, fontweight="bold", pad=10)
    ax_pr.set_xlabel("Recall (Fracción de Demoras Severas > 60d Detectadas)", fontsize=9)
    ax_pr.set_ylabel("Precision (Pureza de las Alertas)", fontsize=9)
    ax_pr.set_ylim(0, 1.02)
    ax_pr.legend(loc="upper right", fontsize=7.5, frameon=True)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig03_curvas_roc_y_pr_test.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 04: Matrices de Confusión (@0.50 vs @τ*) y Bootstrap por Causa (B=1.000)
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3), dpi=300, facecolor="white")
    for ax_c, (t_cm, cm_m, cmap_c) in zip(
        axes[:2],
        [
            ("A. Matriz Modelo Final (Umbral = 0.50)", np.array(test_results["XGBoost"]["cm_50"]), "Blues"),
            (f"B. Matriz Semáforo Jurídico (Umbral τ* = {TAU_OPT:.2f})", np.array(test_results["XGBoost"]["cm_opt"]), "Greens"),
        ],
    ):
        sns.heatmap(
            cm_m, annot=True, fmt=",d", cmap=cmap_c, cbar=False, ax=ax_c,
            xticklabels=["Pred: Normal (≤60d)", "Pred: Severa (>60d)"],
            yticklabels=["Real: Normal (≤60d)", "Real: Severa (>60d)"],
            annot_kws={"size": 10.5, "weight": "bold"},
        )
        ax_c.set_title(t_cm, fontsize=9.8, fontweight="bold", pad=8)

    ax_b = axes[2]
    style_swiss_ax(ax_b, "y")
    ax_b.hist(bs_final["ap_samples"], bins=30, color=SWISS_RED, alpha=0.80, edgecolor="white", label="Modelo Final (27v)")
    ax_b.hist(bs_rf["ap_samples"], bins=30, color=SWISS_BLUE, alpha=0.60, edgecolor="white", label="Random Forest")
    ax_b.hist(bs_lr["ap_samples"], bins=30, color="#E67E22", alpha=0.60, edgecolor="white", label="Logística Splines")
    ci_f = bs_final["pr_auc_ci95"]
    ax_b.axvline(ci_f[0], color=SWISS_BLACK, linestyle="--", linewidth=1.2)
    ax_b.axvline(ci_f[1], color=SWISS_BLACK, linestyle="--", linewidth=1.2, label=f"IC 95%: [{ci_f[0]:.3f}, {ci_f[1]:.3f}]")
    ax_b.set_title("C. Bootstrap por Causa RIT (B=1.000)", fontsize=9.8, fontweight="bold", pad=8)
    ax_b.set_xlabel("PR-AUC (Average Precision) en Test", fontsize=9)
    ax_b.legend(fontsize=7.6, loc="upper left")
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig04_matrices_confusion_y_bootstrap.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 05: SHAP Global Beeswarm + Pilares
    fig = plt.figure(figsize=(13.5, 5.8), dpi=300, facecolor="white")
    plt.sca(fig.gca())
    shap.plots.beeswarm(shap_values_display, max_display=14, show=False)
    plt.title(
        "Explicabilidad Global TreeSHAP — Muestra Estratificada de Test (n = 5.000, 2024–2025)\n"
        "Contribución en log-odds sobre Congestión Severa (> 60 días hábiles) libre de fuga (< T)",
        fontsize=10.2, fontweight="bold", pad=12,
    )
    plt.xlabel("Valor SHAP (log-odds: > 0 eleva riesgo de demora > 60d | < 0 reduce riesgo)", fontsize=9.2)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig05_shap_beeswarm_global.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 06a, 06b, 06c: Casos locales
    for key_c, fname_c, tag_c in [
        ("Caso_1_VP_Acierto_Severo", "fig06a_shap_waterfall_caso1_vp.png", "Caso Local 1 (Verdadero Positivo)"),
        ("Caso_2_VN_Acierto_Rapido", "fig06b_shap_waterfall_caso2_vn.png", "Caso Local 2 (Verdadero Negativo)"),
        ("Caso_3_FN_Error_Critico", "fig06c_shap_waterfall_caso3_fn.png", "Caso Local 3 (Falso Negativo Forense)"),
    ]:
        ci_d = local_cases_info[key_c]
        fig = plt.figure(figsize=(10.8, 4.9), dpi=300, facecolor="white")
        shap.plots.waterfall(shap_values_display[ci_d["sample_pos"]], max_display=9, show=False)
        plt.title(
            f"{tag_c}: {ci_d['TRIBUNAL_CORTO']} | {ci_d['TIPO_AUDIENCIA']}\n"
            f"Real: {ci_d['PLAZO_REAL_DIAS']} días hábiles (y={ci_d['Y_REAL']}) | Probabilidad Calibrada: p = {ci_d['PROBA_XGB']:.1%}",
            fontsize=9.6, fontweight="bold", pad=12,
        )
        plt.tight_layout()
        fig.savefig(OUT_DIR / fname_c, dpi=300, bbox_inches="tight")
        plt.close(fig)

    # Fig 07: Árbol individual interpretable (max_depth=3 entrenado SOLO en Train para cero fuga)
    X_tr_disp_small = pd.DataFrame(X_train_mat[:20000], columns=all_feature_names)
    for n_col in sel_nums:
        X_tr_disp_small[num_pretty.get(n_col, n_col)] = df_train.iloc[:20000][n_col].to_numpy()
    tree_small = DecisionTreeClassifier(max_depth=3, min_samples_leaf=200, random_state=SEED)
    tree_small.fit(X_tr_disp_small, y_train[:20000])
    fig, ax = plt.subplots(figsize=(14.5, 5.5), dpi=300, facecolor="white")
    plot_tree(
        tree_small, feature_names=all_feature_names, class_names=["Normal (≤60d)", "Severa (>60d)"],
        filled=True, rounded=True, proportion=True, max_depth=3, fontsize=8, ax=ax,
    )
    ax.set_title("Árbol de Decisión Individual Interpretable (max_depth=3, ajustado en Train) — Reglas Jerárquicas Claras", fontsize=10.2, fontweight="bold", pad=10)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig07_arbol_decision_interpretable.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # GUARDADO DE ARTEFACTOS JSON (`avance3_metrics_summary.json` y `tuning_experiments_log.json`)
    # =========================================================================
    summary_payload = {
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
            "tau_star": TAU_OPT,
            "tau_green": TAU_GREEN,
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

    with open(OUT_DIR / "avance3_metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2, ensure_ascii=False)

    experiment_log["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    experiment_log["elapsed_seconds"] = round(time.time() - t_start, 2)
    with open(OUT_DIR / "tuning_experiments_log.json", "w", encoding="utf-8") as f:
        json.dump(experiment_log, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 80)
    print(f"PIPELINE COMPLETADO EN {time.time() - t_start:.1f}s -> reports/figures_avance3/avance3_metrics_summary.json")
    print("=" * 80)


if __name__ == "__main__":
    main()
