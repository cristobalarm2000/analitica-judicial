"""Genera los datasets simulados del repositorio.

Ninguna fila proviene de una causa real. Cada audiencia se sortea a partir de distribuciones
agregadas (`data/parametros/*.json`), calculadas solo sobre grupos de al menos 10 casos
(50 para los plazos). Los roles usan correlativos desde 900000 para que se note que son ficticios.

Uso:  python -m src.generar_datos_simulados
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
PARAM_DIR = BASE_DIR / "data" / "parametros"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RAW_DIR = BASE_DIR / "data" / "raw"

SEED = 2026
DIAS = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]
MESES = ["Enero", "Febrero", "Marzo", "Abril", "Mayo", "Junio", "Julio", "Agosto",
         "Septiembre", "Octubre", "Noviembre", "Diciembre"]
MACRO = {
    "CONTENCIOSA": "Litigación Contenciosa",
    "VIOLENCIA INTRAFAMILIAR": "Medidas Cautelares y Vulnerabilidad",
    "MEDIDAS DE PROTECCION": "Medidas Cautelares y Vulnerabilidad",
    "CUMPLIMIENTO": "Ejecución y Alimentos (Cumplimiento)",
    "ADOPCION": "Actos No Contenciosos y Voluntarios",
    "TRANSACCION": "Actos No Contenciosos y Voluntarios",
    "VOLUNTARIA": "Actos No Contenciosos y Voluntarios",
    "IDENTIDAD DE GENERO": "Actos No Contenciosos y Voluntarios",
}
COLUMNAS = [
    "COD_CORTE", "CORTE", "COD_TRIBUNAL", "TRIBUNAL", "RIT", "TIPO_PROCEDIMIENTO", "TIPO_AUDIENCIA",
    "FECHA_INGRESO", "FECHA_PROGRAMACION", "FECHA_AUDIENCIA", "PLAZO_AGENDAMIENTO", "HORA_INICIO",
    "HORA_FIN", "ANO_AUDIENCIA", "COMPETENCIA", "TOTAL_AUDIENCIAS", "VIDEOCONFERENCIA", "ANO_PROCESO",
    "FLG_CRUCE_2023", "ID_CAUSA_RIT", "DIA_SEMANA_AUDIENCIA", "MES_AUDIENCIA", "TRIMESTRE_AUDIENCIA",
    "DURACION_MINUTOS", "BLOQUE_HORARIO", "TRAMO_DURACION", "FLG_AUDIENCIA_FRUSTRADA",
    "DIAS_TRAMITACION_PREVIA", "DIAS_DESPACHO_AGENDAMIENTO", "TRAMO_AGENDAMIENTO",
    "ORDEN_AUDIENCIA_CAUSA", "TOTAL_AUDIENCIAS_CAUSA", "ES_AUDIENCIA_INICIAL", "ES_CONTINUACION",
    "MACRO_MATERIA", "EPOCA_NORMATIVA",
]


def periodo(anio: int) -> str:
    """Tramos con comportamiento de espera parecido."""
    return next(p for hasta, p in ((2017, "2015-2017"), (2019, "2018-2019"), (2021, "2020-2021"),
                                   (2023, "2022-2023"), (9999, "2024-2025")) if anio <= hasta)


def _sortear(rng, dist: dict, n: int) -> np.ndarray:
    claves = np.array(list(dist))
    p = np.array(list(dist.values()), dtype=float)
    return claves[rng.choice(len(claves), size=n, p=p / p.sum())]


def _cuantiles(rng, q: list, n: int) -> np.ndarray:
    return np.interp(rng.random(n), np.linspace(0, 1, len(q)), q)


def _por_grupo(claves: pd.Series, fn) -> np.ndarray:
    """Aplica fn(clave, n) a cada grupo y devuelve el resultado alineado con las filas."""
    out = None
    for clave, idx in claves.groupby(claves).indices.items():
        v = fn(clave, len(idx))
        if out is None:
            out = np.empty(len(claves), dtype=object)
        out[idx] = v
    return out


def simular_audiencias(par: dict, n_objetivo: int, rng) -> pd.DataFrame:
    tribs = pd.DataFrame(par["tribunales"])
    k_media = sum(int(k) * v for k, v in par["audiencias_por_causa"].items())
    n_causas = int(n_objetivo / k_media * 1.06)

    # 1. Causas
    i = rng.choice(len(tribs), size=n_causas, p=tribs["peso"] / tribs["peso"].sum())
    c = tribs.loc[i, ["cod_corte", "corte", "cod", "nombre"]].reset_index(drop=True)
    c.columns = ["COD_CORTE", "CORTE", "COD_TRIBUNAL", "TRIBUNAL"]
    c["TIPO_PROCEDIMIENTO"] = _por_grupo(
        c["COD_TRIBUNAL"], lambda t, n: _sortear(rng, par["procedimiento"][str(t)], n))
    anio = _sortear(rng, par["anio"], n_causas).astype(int)
    mes = _sortear(rng, par["mes"], n_causas).astype(int)
    c["FECHA_INGRESO"] = pd.to_datetime({"year": anio, "month": mes, "day": rng.integers(1, 29, n_causas)})
    c["RIT"] = (c["TIPO_PROCEDIMIENTO"].map(par["prefijo"]).fillna("C") + "-"
                + pd.Series(900000 + np.arange(n_causas)).astype(str) + "-" + pd.Series(anio).astype(str))
    c["K"] = _sortear(rng, par["audiencias_por_causa"], n_causas).astype(int)
    c["DESPACHO"] = np.minimum(rng.exponential(
        c["TIPO_PROCEDIMIENTO"].map(par["despacho_mediana"]).fillna(20).to_numpy(float) / np.log(2)), 900).astype(int)

    # 2. Audiencias sucesivas: cada una se agenda después de celebrada la anterior
    rondas, previa = [], c["FECHA_INGRESO"] + pd.to_timedelta(c["DESPACHO"], unit="D")
    for k in range(1, int(c["K"].max()) + 1):
        act = c[c["K"] >= k].copy()
        prog = previa.loc[act.index]
        if k > 1:
            prog = prog + pd.to_timedelta(rng.exponential(18, len(act)).astype(int), unit="D")
        prog = prog.where(prog.dt.day_of_week < 5, prog + pd.to_timedelta(7 - prog.dt.day_of_week, unit="D"))
        act["FECHA_PROGRAMACION"] = prog
        act["TIPO_AUDIENCIA"] = _por_grupo(
            act["TIPO_PROCEDIMIENTO"], lambda p, n: _sortear(rng, par["tipo_audiencia"][p], n))
        per = prog.dt.year.map(periodo)
        clave = act["COD_TRIBUNAL"].astype(str) + "|" + per + "|" + act["TIPO_AUDIENCIA"]

        def espera(cl, n):
            t, p, _ = cl.split("|")
            q = par["espera"].get(cl) or par["espera"].get(f"{t}|{p}") or par["espera"][p]
            return _cuantiles(rng, q, n)

        dias = np.rint(_por_grupo(clave, espera).astype(float)).astype(int)
        dias[act["TIPO_AUDIENCIA"].to_numpy() == "INMEDIATA"] = 0
        aud = pd.Series(np.busday_offset(prog.to_numpy("datetime64[D]"), dias, roll="forward", weekmask="1111110"),
                        index=act.index).astype("datetime64[ns]")
        aud = aud.where(aud.dt.day_of_week != 5, aud + pd.Timedelta(days=2))  # sin audiencias en sábado
        act["FECHA_AUDIENCIA"] = aud
        previa.loc[act.index] = aud
        rondas.append(act)

    d = pd.concat(rondas, ignore_index=True)
    d = d[d["FECHA_AUDIENCIA"] <= "2025-12-31"].copy()
    d["PLAZO_AGENDAMIENTO"] = np.busday_count(
        d["FECHA_PROGRAMACION"].to_numpy("datetime64[D]"), d["FECHA_AUDIENCIA"].to_numpy("datetime64[D]"),
        weekmask="1111110")

    # 3. Sala
    n = len(d)
    ini = _sortear(rng, par["media_hora"], n).astype(int) + rng.integers(0, 30, n)
    dur = np.rint(_por_grupo(d["TIPO_AUDIENCIA"], lambda t, m: _cuantiles(
        rng, par["duracion"].get(t) or par["duracion"]["*"], m)).astype(float)).astype(int)
    hhmm = lambda m: (pd.Series(m // 60).astype(str).str.zfill(2) + ":" + pd.Series(m % 60).astype(str).str.zfill(2) + ":00").to_numpy()
    d["HORA_INICIO"], d["HORA_FIN"], d["DURACION_MINUTOS"] = hhmm(ini), hhmm(ini + dur), dur.astype(float)
    d["VIDEOCONFERENCIA"] = rng.random(n) < d["FECHA_AUDIENCIA"].dt.year.astype(str).map(par["videoconferencia"]).fillna(0)
    return _derivar(d)


def _derivar(d: pd.DataFrame) -> pd.DataFrame:
    """Mismas 16 variables derivadas que el ETL original."""
    d["ID_CAUSA_RIT"] = d["COD_TRIBUNAL"].astype(str) + "-" + d["RIT"]
    d = d.sort_values(["ID_CAUSA_RIT", "FECHA_AUDIENCIA", "HORA_INICIO"]).reset_index(drop=True)
    g = d.groupby("ID_CAUSA_RIT")
    d["ORDEN_AUDIENCIA_CAUSA"] = (g.cumcount() + 1).astype("int16")
    d["TOTAL_AUDIENCIAS_CAUSA"] = g["RIT"].transform("count").astype("int16")
    d["ES_AUDIENCIA_INICIAL"] = d["ORDEN_AUDIENCIA_CAUSA"] == 1
    d["ES_CONTINUACION"] = d["TIPO_AUDIENCIA"].str.contains("CONTINUACION")
    f = d["FECHA_AUDIENCIA"]
    d["ANO_AUDIENCIA"] = f.dt.year
    d["ANO_PROCESO"] = f.dt.year.astype("int64")
    d["FLG_CRUCE_2023"] = d["ANO_PROCESO"] == 2023
    d["COMPETENCIA"], d["TOTAL_AUDIENCIAS"] = "FAMILIA", 1
    d["DIA_SEMANA_AUDIENCIA"] = f.dt.day_of_week.map(dict(enumerate(DIAS)))
    d["MES_AUDIENCIA"] = f.dt.month.map(dict(enumerate(MESES, 1)))
    d["TRIMESTRE_AUDIENCIA"] = "Q" + f.dt.quarter.astype(str)
    d["DIAS_TRAMITACION_PREVIA"] = (f - d["FECHA_INGRESO"]).dt.days.astype("int64")
    d["DIAS_DESPACHO_AGENDAMIENTO"] = (d["FECHA_PROGRAMACION"] - d["FECHA_INGRESO"]).dt.days.astype("int64")
    h, m, p = d["HORA_INICIO"].str[:2].astype(int), d["DURACION_MINUTOS"], d["PLAZO_AGENDAMIENTO"]
    d["BLOQUE_HORARIO"] = np.select([h < 10, h < 12, h < 14, h < 17], [
        "Mañana Temprano (08:00-09:59)", "Mañana Central (10:00-11:59)", "Mediodía (12:00-13:59)",
        "Tarde (14:00-16:59)"], "Vespertino / Turno (>= 17:00)")
    d["TRAMO_DURACION"] = np.select([m <= 0, m <= 15, m <= 30, m <= 60], [
        "0. Frustrada / En el acto (0 min)", "1. Breve (1-15 min)", "2. Estándar (16-30 min)",
        "3. Extendida (31-60 min)"], "4. Compleja (> 60 min)")
    d["FLG_AUDIENCIA_FRUSTRADA"] = m <= 0
    d["TRAMO_AGENDAMIENTO"] = np.select([p == 0, p <= 15, p <= 30, p <= 60, p <= 120], [
        "1. Inmediato (0 días)", "2. Rápido (1-15 días)", "3. Estándar Legal (16-30 días)",
        "4. Demora Moderada (31-60 días)", "5. Congestión Severa (61-120 días)"],
        "6. Cuello de Botella Crítico (> 120 días)")
    d["MACRO_MATERIA"] = d["TIPO_PROCEDIMIENTO"].map(MACRO).fillna("Otros Procedimientos")
    d["EPOCA_NORMATIVA"] = np.select([f < "2020-03-18", f <= "2022-09-30"], [
        "Pre-Pandemia (Presencial)", "Emergencia Sanitaria (Ley 21.226)"], "Régimen Permanente Híbrido (Ley 21.394)")
    for col in ("COD_CORTE", "COD_TRIBUNAL", "PLAZO_AGENDAMIENTO", "ANO_AUDIENCIA", "TOTAL_AUDIENCIAS"):
        d[col] = d[col].astype("Int64")
    for col in ("FECHA_INGRESO", "FECHA_PROGRAMACION", "FECHA_AUDIENCIA"):
        d[col] = d[col].astype("datetime64[ns]")
    for col in d.columns[d.dtypes == object]:
        d[col] = d[col].astype("str")
    return d[COLUMNAS]


def simular_crudo(d: pd.DataFrame, prefijo: dict, rng) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reintroduce los defectos que traía la API (para que el ETL de la página 2 tenga qué limpiar)."""
    n, es23 = len(d), (d["ANO_PROCESO"] == 2023).to_numpy()
    reciente = (d["ANO_PROCESO"] >= 2021).to_numpy()
    ruc = "SIM-" + d["ID_CAUSA_RIT"].str.extract(r"-(9\d+)-")[0]
    r = d[["COD_CORTE", "COD_TRIBUNAL", "FECHA_INGRESO", "FECHA_PROGRAMACION", "FECHA_AUDIENCIA",
           "PLAZO_AGENDAMIENTO", "HORA_INICIO", "HORA_FIN", "ANO_AUDIENCIA", "TOTAL_AUDIENCIAS", "ANO_PROCESO"]].copy()
    r["CORTE"] = np.where(reciente, "C.A. de Valparaíso", "C.A. DE VALPARAÍSO")
    r["TRIBUNAL"] = np.where(reciente, d["TRIBUNAL"].str.title(), d["TRIBUNAL"])
    r["COMPETENCIA"] = np.where(reciente, "Familia", "FAMILIA")
    r["RIT"] = np.where(rng.random(n) < 0.09, d["RIT"].str.replace("-", "--", n=1), d["RIT"])
    r["TIPO_PROCEDIMIENTO"] = np.where(reciente, d["TIPO_PROCEDIMIENTO"].str.capitalize(), d["TIPO_PROCEDIMIENTO"])
    r["TIPO_AUDIENCIA"] = np.where(reciente, d["TIPO_AUDIENCIA"].str.capitalize(), d["TIPO_AUDIENCIA"])
    r["ID_AUDIENCIA"] = pd.Series(np.arange(n) + 1, index=d.index).where(reciente).astype("Int64")
    r["ID_CAUSA"] = ruc.str[4:].astype(int).where(reciente & ~es23).astype("Int64")
    r["RUC"] = ruc.where((d["ANO_PROCESO"] >= 2024)).astype("str")
    r["VIDEOCONFERENCIA"] = pd.Series(np.where(d["VIDEOCONFERENCIA"], "SI", "NO"), index=d.index).where(reciente).astype("str")
    r["FECHA_FIRMA"] = d["FECHA_AUDIENCIA"].where(reciente & ~es23)
    inmediata = (d["TIPO_AUDIENCIA"] == "INMEDIATA") & (rng.random(n) < 0.2) & ~es23
    r.loc[inmediata, ["FECHA_PROGRAMACION", "PLAZO_AGENDAMIENTO"]] = [pd.NaT, pd.NA]
    # Lote 2023 con las columnas corridas
    r.loc[es23, "RIT"] = ruc[es23]
    r.loc[es23, "TIPO_AUDIENCIA"] = d.loc[es23, "TIPO_PROCEDIMIENTO"].str.capitalize()
    r.loc[es23, "TIPO_PROCEDIMIENTO"] = d.loc[es23, "TIPO_PROCEDIMIENTO"].map(prefijo).fillna("C")
    r.loc[es23, "FECHA_INGRESO"] = pd.NaT

    x, fecha = d[es23], lambda s: s.dt.strftime("%d-%m-%Y")
    oficial = pd.DataFrame({
        "CRR AUD": r.loc[es23, "ID_AUDIENCIA"], "CÓDIGO CORTE": x["COD_CORTE"], "RUC": ruc[es23], "RIT": x["RIT"],
        "GLOSA TIPO CAUSA": x["TIPO_PROCEDIMIENTO"].str.capitalize(), "TIPO AUDIENCIA": x["TIPO_AUDIENCIA"].str.capitalize(),
        "FECHA INGRESO CAUSA": fecha(x["FECHA_INGRESO"]), "FECHA PROGRAMACIÓN AUDIENCIA": fecha(x["FECHA_PROGRAMACION"]),
        "FECHA AUDIENCIA PROGRAMADA": fecha(x["FECHA_AUDIENCIA"])})
    orden = ["COD_CORTE", "CORTE", "COD_TRIBUNAL", "TRIBUNAL", "RIT", "TIPO_PROCEDIMIENTO", "TIPO_AUDIENCIA",
             "FECHA_INGRESO", "FECHA_PROGRAMACION", "FECHA_AUDIENCIA", "PLAZO_AGENDAMIENTO", "HORA_INICIO",
             "HORA_FIN", "ANO_AUDIENCIA", "COMPETENCIA", "TOTAL_AUDIENCIAS", "ID_CAUSA", "RUC", "ID_AUDIENCIA",
             "VIDEOCONFERENCIA", "ANO_PROCESO", "FECHA_FIRMA"]
    return r[orden], oficial


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for region, archivo, n in (("valparaiso", "audiencias_preparadas_modelo", 80_000),
                               ("metropolitana", "audiencias_rm_modelo", 60_000)):
        par = json.loads((PARAM_DIR / f"{region}.json").read_text(encoding="utf-8"))
        rng = np.random.default_rng([SEED, n])
        d = simular_audiencias(par, n, rng)
        d.to_parquet(PROCESSED_DIR / f"{archivo}.parquet", index=False)
        print(f"{archivo}: {len(d):,} audiencias simuladas, {d['ID_CAUSA_RIT'].nunique():,} causas ficticias")
        if region == "valparaiso":
            crudo, oficial = simular_crudo(d, par["prefijo"], rng)
            (RAW_DIR / "parquet").mkdir(parents=True, exist_ok=True)
            (RAW_DIR / "excel_pjud").mkdir(parents=True, exist_ok=True)
            crudo.to_parquet(RAW_DIR / "parquet" / "audiencias_realizadas_competencia_detalle.parquet", index=False)
            oficial.to_csv(RAW_DIR / "excel_pjud" / "audiencias_realizadas_2023.csv", sep=";", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
