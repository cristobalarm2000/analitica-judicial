"""Verifica que el repositorio solo contenga causas ficticias."""
from pathlib import Path
import re

import pandas as pd
import pytest

BASE_DIR = Path(__file__).resolve().parents[1]
ROL_REAL = re.compile(r"\b[A-Z]-{1,2}\d{1,5}-20[0-2]\d\b|\b\d{2}- ?[1-9]-\d{6,8}-[\dkK]\b")


@pytest.mark.parametrize("archivo", ["audiencias_preparadas_modelo", "audiencias_rm_modelo"])
def test_solo_roles_ficticios(archivo):
    d = pd.read_parquet(BASE_DIR / "data" / "processed" / f"{archivo}.parquet")
    assert d["RIT"].str.fullmatch(r"[A-Z]-9\d{5}-20\d\d").all()
    assert not {"RUC", "ID_CAUSA", "ID_AUDIENCIA"} & set(d.columns)


def test_textos_sin_identificadores_reales():
    ext = {".py", ".md", ".json", ".ipynb", ".csv", ".html", ".js"}
    hallazgos = []
    for carpeta in ("src", "reports", "notebooks", "data", "tests"):
        for f in (BASE_DIR / carpeta).rglob("*"):
            if f.suffix in ext and "05_muestras" not in f.parts:
                texto = re.sub(r'"image/png": "[^"]*"', "", f.read_text(encoding="utf-8"))
                hallazgos += [(f.name, m) for m in ROL_REAL.findall(texto)]
    assert not hallazgos
