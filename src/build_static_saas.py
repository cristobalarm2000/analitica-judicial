"""
Compilador de Empaquetado Estático para Netlify / Cloudflare Pages (`dist/`)
=============================================================================
Empaqueta el SaaS completo LexPlazo (`/home`, `/bi`, `/bsc`, `/prediccion`, `/modelo-etica`)
en archivos 100% estáticos (HTML + CSS + JS + JSON + BIN), eliminando la necesidad de
servidor Python en producción sin perder exactitud en BI, BSC ni en el modelo ML + TreeSHAP.

Uso:
    python -m src.build_static_saas
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import struct
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.saas_app import (
    bi_regions_disponibles,
    FIG_DIR,
    REGION_SPECS,
    WEB_DIR,
    _load_bi_base,
    get_bsc_epm,
    get_catalogs,
    get_model_audit,
)

BASE_DIR = Path(__file__).resolve().parents[1]
DIST_DIR = BASE_DIR / "dist"
DIST_DATA = DIST_DIR / "data"
DIST_ASSETS = DIST_DIR / "assets"

# Bins de días de espera (0..180 exactos día a día, más cola 181..240 y >240)
PLAZO_EDGES = list(range(0, 182)) + [210, 240, 300, 1000]
DUR_EDGES = list(range(0, 62)) + [75, 90, 120, 600]


def _sparse_hist(vals: np.ndarray, edges: List[int]) -> List[List[int]]:
    counts, _ = np.histogram(vals, bins=edges)
    return [[int(i), int(c)] for i, c in enumerate(counts) if c > 0]


def _export_rf_binary(npz_path: Path, out_bin_path: Path) -> Dict[str, Any]:
    """Serializa matrices de Random Forest a binario compacto (< 17 MB, < 25 MB límite Cloudflare)."""
    with np.load(npz_path, allow_pickle=False) as z:
        cl = z["cl"].astype(np.int16)
        cr = z["cr"].astype(np.int16)
        feat = z["feat"].astype(np.int16)
        thr = z["thr"].astype(np.float32)
        prob1_u16 = np.clip(np.round(z["prob1"].astype(np.float64) * 65535.0), 0, 65535).astype(np.uint16)

    n_trees, max_nodes = cl.shape
    with open(out_bin_path, "wb") as f:
        # Cabecera: 2 uint32 (n_trees, max_nodes)
        f.write(struct.pack("<II", n_trees, max_nodes))
        f.write(cl.tobytes(order="C"))
        f.write(cr.tobytes(order="C"))
        f.write(feat.tobytes(order="C"))
        f.write(thr.tobytes(order="C"))
        f.write(prob1_u16.tobytes(order="C"))

    size_mb = out_bin_path.stat().st_size / (1024 * 1024)
    return {"n_trees": int(n_trees), "max_nodes": int(max_nodes), "size_mb": round(size_mb, 2)}


def _build_bi_cube() -> Dict[str, Any]:
    """Construye cubo OLAP compacto por (region, año, macro_materia, tribunal_corto)."""
    dias_ord = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado"]
    bloques_ord = [
        "Mañana Temprano (08:00-09:59)",
        "Mañana Central (10:00-11:59)",
        "Mediodía (12:00-13:59)",
        "Tarde (14:00-16:59)",
        "Vespertino / Turno (>= 17:00)",
    ]
    tramos_ord = [
        "1. Inmediato (0 días)",
        "2. Rápido (1-15 días)",
        "3. Estándar Legal (16-30 días)",
        "4. Demora Moderada (31-60 días)",
        "5. Congestión Severa (61-120 días)",
        "6. Cuello de Botella Crítico (> 120 días)",
    ]
    dia_idx = {d: i for i, d in enumerate(dias_ord)}
    blq_idx = {b: i for i, b in enumerate(bloques_ord)}
    tramo_idx = {t: i for i, t in enumerate(tramos_ord)}

    regions_out: Dict[str, Any] = {}
    for reg in [r for r in bi_regions_disponibles() if r != "ambas"]:
        df = _load_bi_base(reg)
        years = sorted(int(y) for y in df["ANO_AUDIENCIA"].dropna().unique())
        macros = sorted(str(m) for m in df["MACRO_MATERIA"].dropna().unique())
        tribs = sorted(str(t) for t in df["TRIBUNAL_CORTO"].dropna().unique())
        tipos = sorted(str(ta) for ta in df["TIPO_AUDIENCIA"].dropna().unique())

        # Conteo exacto de causas únicas por región y año para mantener precisión
        causas_exactas = {
            "total": int(df["ID_CAUSA_RIT"].nunique()),
            "desde_2020": int(df.loc[df["ANO_AUDIENCIA"] >= 2020, "ID_CAUSA_RIT"].nunique()),
        }

        cells: List[Dict[str, Any]] = []
        for (yr, mac, tr), g in df.groupby(["ANO_AUDIENCIA", "MACRO_MATERIA", "TRIBUNAL_CORTO"], sort=True):
            pl = g["PLAZO_AGENDAMIENTO"].to_numpy(dtype=np.float64)
            du = g.loc[g["DURACION_MINUTOS"] > 0, "DURACION_MINUTOS"].to_numpy(dtype=np.float64)
            n_g = int(len(g))
            causas_g = int(g["ID_CAUSA_RIT"].nunique())
            n_vc = int(g["VIDEOCONFERENCIA"].sum())
            n_le30 = int((pl <= 30).sum())
            n_gt30 = int((pl > 30).sum())
            n_gt60 = int((pl > 60).sum())

            tr_counts = [0] * len(tramos_ord)
            for t_name, cnt in g["TRAMO_AGENDAMIENTO"].value_counts().items():
                if t_name in tramo_idx:
                    tr_counts[tramo_idx[t_name]] = int(cnt)

            # Matriz 6x5 aplanada (30 enteros)
            sat_flat = [0] * 30
            d_arr = g["DIA_SEMANA_AUDIENCIA"].map(dia_idx).fillna(-1).to_numpy(dtype=int)
            b_arr = g["BLOQUE_HORARIO"].map(blq_idx).fillna(-1).to_numpy(dtype=int)
            for dv, bv in zip(d_arr, b_arr):
                if dv >= 0 and bv >= 0:
                    sat_flat[dv * 5 + bv] += 1

            cells.append({
                "y": int(yr),
                "m": macros.index(str(mac)),
                "t": tribs.index(str(tr)),
                "n": n_g,
                "c": causas_g,
                "vc": n_vc,
                "le30": n_le30,
                "gt30": n_gt30,
                "gt60": n_gt60,
                "tr": tr_counts,
                "sat": sat_flat,
                "hp": _sparse_hist(pl, PLAZO_EDGES),
                "hd": _sparse_hist(du, DUR_EDGES) if len(du) else [],
            })

        cells_tipo: List[Dict[str, Any]] = []
        for (yr, mac, tr, ta), g in df.groupby(
            ["ANO_AUDIENCIA", "MACRO_MATERIA", "TRIBUNAL_CORTO", "TIPO_AUDIENCIA"], sort=True
        ):
            pl = g["PLAZO_AGENDAMIENTO"].to_numpy(dtype=np.float64)
            du = g.loc[g["DURACION_MINUTOS"] > 0, "DURACION_MINUTOS"].to_numpy(dtype=np.float64)
            cells_tipo.append({
                "y": int(yr),
                "m": macros.index(str(mac)),
                "t": tribs.index(str(tr)),
                "ta": tipos.index(str(ta)),
                "n": int(len(g)),
                "gt60": int((pl > 60).sum()),
                "hp": _sparse_hist(pl, PLAZO_EDGES),
                "hd": _sparse_hist(du, DUR_EDGES) if len(du) else [],
            })

        regions_out[reg] = {
            "total_rows": int(len(df)),
            "causas_exactas": causas_exactas,
            "years": years,
            "macros": macros,
            "tribunals": tribs,
            "tipos": tipos,
            "cells": cells,
            "cells_tipo": cells_tipo,
        }

    return {
        "plazo_edges": PLAZO_EDGES,
        "dur_edges": DUR_EDGES,
        "tramos_labels": tramos_ord,
        "dias": dias_ord,
        "bloques": ["08–10h", "10–12h", "12–14h", "14–17h", "≥17h"],
        "regions": regions_out,
    }


def _rewrite_html_for_static(src_html: Path, dst_html: Path) -> None:
    """Inyecta el adaptador estático `lexplazo_static.js` antes de cualquier fetch en los HTML."""
    txt = src_html.read_text(encoding="utf-8")
    hook = '<script src="/assets/lexplazo_static.js"></script>\n  <script>'
    if '<script src="/assets/lexplazo_static.js"></script>' not in txt:
        if "  <script>" in txt:
            txt = txt.replace("  <script>", f"  {hook}", 1)
        elif "</head>" in txt:
            txt = txt.replace("</head>", '  <script src="/assets/lexplazo_static.js"></script>\n</head>', 1)
    dst_html.write_text(txt, encoding="utf-8")


def build_static_bundle() -> None:
    print("=" * 72)
    print("COMPILANDO BUNDLE ESTÁTICO LEXPLAZO (NETLIFY / CLOUDFLARE PAGES)")
    print("=" * 72)

    if DIST_DIR.exists():
        shutil.rmtree(DIST_DIR)
    DIST_DATA.mkdir(parents=True, exist_ok=True)
    DIST_ASSETS.mkdir(parents=True, exist_ok=True)

    # 1. Cubo BI OLAP
    bi_cube = _build_bi_cube()
    (DIST_DATA / "bi_cube.json").write_text(json.dumps(bi_cube, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"  + bi_cube.json: {(DIST_DATA / 'bi_cube.json').stat().st_size / 1024:.1f} KB")

    # 2. Balanced Scorecard (EPM) para las regiones con datos disponibles
    regiones_bi = bi_regions_disponibles()
    if "rm" not in regiones_bi:
        print("  ! audiencias_rm_modelo.parquet no disponible: BI y BSC se compilan solo con Valparaíso.")
    bsc_all = {reg: get_bsc_epm(reg) for reg in regiones_bi}
    (DIST_DATA / "bsc.json").write_text(json.dumps(bsc_all, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"  + bsc.json: {(DIST_DATA / 'bsc.json').stat().st_size / 1024:.1f} KB")

    # 3. Auditoría de Modelos y Ética
    audit_all = {reg: get_model_audit(reg) for reg in ["valpo", "rm"]}
    (DIST_DATA / "model_audit.json").write_text(json.dumps(audit_all, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"  + model_audit.json: {(DIST_DATA / 'model_audit.json').stat().st_size / 1024:.1f} KB")

    # 4. Motores predictivos portables + XGBoost JSON + RF Binario
    for reg in ["valpo", "rm"]:
        spec = REGION_SPECS[reg]
        cats = get_catalogs(reg)
        with open(spec["portable"], "r", encoding="utf-8") as f:
            meta_raw = json.load(f)
        payload = {"catalogs_payload": cats, "meta": meta_raw}
        p_ml = DIST_DATA / f"ml_{reg}.json"
        p_ml.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

        shutil.copy2(spec["xgb"], DIST_DATA / f"xgb_{reg}.json")
        rf_info = _export_rf_binary(spec["rf"], DIST_DATA / f"rf_{reg}.bin")
        print(
            f"  + {reg}: ml_{reg}.json={p_ml.stat().st_size/1024:.1f} KB | "
            f"xgb_{reg}.json={(DIST_DATA / f'xgb_{reg}.json').stat().st_size/1024:.1f} KB | "
            f"rf_{reg}.bin={rf_info['size_mb']:.2f} MB"
        )

    # 5. Copiar páginas HTML adaptadas y assets
    page_map = {
        "home.html": "home.html",
        "bi.html": "bi.html",
        "bsc.html": "bsc.html",
        "prediccion.html": "prediccion.html",
        "modelo_etica.html": "modelo-etica.html",
    }
    for src_name, dst_name in page_map.items():
        _rewrite_html_for_static(WEB_DIR / src_name, DIST_DIR / dst_name)

    # index.html como home directo (para apertura instantánea en cualquier host o drop)
    _rewrite_html_for_static(WEB_DIR / "home.html", DIST_DIR / "index.html")

    static_js = WEB_DIR / "assets" / "lexplazo_static.js"
    if static_js.exists():
        shutil.copy2(static_js, DIST_ASSETS / "lexplazo_static.js")

    # 6. Reglas estándar de caché y limpieza de rutas (Netlify & Cloudflare Pages usan Clean URLs nativas)
    headers = (
        "/data/*.json\n"
        "  Cache-Control: public, max-age=3600\n"
        "/data/*.bin\n"
        "  Cache-Control: public, max-age=86400\n"
        "/assets/*.js\n"
        "  Cache-Control: public, max-age=3600\n"
    )
    (DIST_DIR / "_headers").write_text(headers, encoding="utf-8")

    print("\nBundle listo en:", DIST_DIR)


if __name__ == "__main__":
    build_static_bundle()
