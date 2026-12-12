# LexPlazo · Analítica judicial para tribunales de Familia

¿Cuánto va a demorar una audiencia de Familia en Chile? LexPlazo estima, al momento de agendarla, la probabilidad de que la espera supere los **60 días hábiles**, y explica por qué.

El proyecto cubre el ciclo completo: ingesta desde la API estadística del Poder Judicial (PJUD), limpieza, análisis exploratorio, modelo predictivo explicable y dos aplicaciones web.

> 🧪 **Los datos de este repositorio son simulados.** El estudio original usó registros públicos del PJUD, que no se incluyen porque permiten identificar causas de Familia. Más detalles en [Datos y privacidad](#datos-y-privacidad).

## Resultados del estudio original

Evaluación sobre 2024–2025, años que el modelo no vio al entrenar:

| Región | Audiencias evaluadas | ROC-AUC | PR-AUC | PR-AUC sin modelo |
| :--- | ---: | ---: | ---: | ---: |
| Valparaíso | 83.410 | **0,906** | **0,632** | 0,156 |
| Metropolitana | 174.865 | **0,800** | **0,718** | 0,409 |

- **La congestión reciente del tribunal es lo que más pesa:** explica el 76% del impacto en las predicciones de Valparaíso.
- **El sistema cambió después de 2020:** en Valparaíso, las esperas de más de 60 días pasaron de 1,5% en 2015 a 29% en 2022. Por eso el modelo se entrena solo con años recientes.

El detalle está en el [informe de resultados](reports/03_Resultados_Modelado.md).

## Cómo ejecutarlo

Requiere Python 3.11 o superior.

```bash
git clone https://github.com/cristobalarm2000/analitica-judicial.git
cd analitica-judicial
python -m venv .venv
.venv\Scripts\activate          # En Linux o macOS: source .venv/bin/activate
pip install -r requirements.txt
```

| Qué | Comando | Dónde se abre |
| :--- | :--- | :--- |
| App de análisis (Streamlit) | `streamlit run src/App/Inicio.py` | http://localhost:8501 |
| App web LexPlazo (FastAPI) | `python -m uvicorn src.saas_app:app` | http://localhost:8000 |
| Versión estática de LexPlazo | `python -m src.build_static_saas` | Carpeta `dist/` |
| Notebooks | `jupyter lab notebooks` | http://localhost:8888 |
| Pruebas | `python -m pytest` | 3 se omiten: requieren el modelo completo, no incluido |

Los datos simulados ya vienen incluidos. Para regenerarlos: `python -m src.generar_datos_simulados`.

## Qué incluye

**App de análisis:** ingesta, limpieza paso a paso, dashboard, análisis exploratorio y modelo, con un simulador que explica cada predicción.

**LexPlazo:** la versión pensada para abogados, con predicción de plazos, dashboard, Balanced Scorecard y una página sobre los límites éticos del modelo.

```text
├── data/
│   ├── parametros/      Distribuciones agregadas para simular
│   ├── processed/       Datos simulados listos para usar
│   └── raw/             Datos simulados con los defectos que traía la API
├── notebooks/           01 ETL · 02 Análisis exploratorio · 03 Modelado
├── reports/             Informes técnicos, métricas y modelos entrenados
├── src/
│   ├── App/             App de análisis (Streamlit)
│   ├── saas_web/        Páginas de LexPlazo
│   ├── saas_app.py      API de LexPlazo
│   ├── Api_Caller/      Cliente de la API del PJUD
│   ├── ml_core.py       Variables, validación temporal y calibración
│   ├── avance3_pipeline.py, rm_pipeline.py   Entrenamiento por región
│   ├── export_portable_avance3.py   Exporta los modelos que usan las apps
│   ├── build_static_saas.py   Genera la versión estática
│   └── generar_datos_simulados.py
└── tests/               Pruebas del modelo y de privacidad
```

## Cómo se construyó el modelo

1. **Sin información del futuro.** Las 37 variables usan solo lo que se conoce al agendar. Una prueba automática altera los datos futuros y comprueba que las variables no cambien.
2. **Validación temporal.** Se entrena con el pasado y se evalúa con años posteriores, dejando al menos 60 días hábiles de separación.
3. **Comparación honesta.** El modelo final se midió contra reglas simples, regresión logística, Random Forest, LightGBM y CatBoost.
4. **Explicabilidad.** Cada predicción muestra con SHAP qué factores la suben o la bajan.

**Tecnologías:** Python, pandas, scikit-learn, XGBoost, LightGBM, CatBoost, Optuna, SHAP, Streamlit, FastAPI, Plotly y JavaScript.

## Datos y privacidad

- **Audiencias:** son ficticias. Se sortean a partir de distribuciones agregadas, sin copiar ninguna fila real. Los roles de causa usan números desde 900000 para que se note que son inventados.
- **Grupos pequeños:** se eliminaron las estadísticas basadas en menos de 10 casos, tanto en los parámetros de simulación como en las tablas del simulador.
- **Modelos y métricas:** provienen del estudio original. Por eso las cifras de los informes no coinciden con las de los tableros.

## Limitaciones

- Solo considera audiencias **realizadas**. Las suspendidas casi no aparecen en la fuente.
- Predice plazos, no el resultado del juicio, y no reemplaza el criterio de un abogado.
- El modelo de la Región Metropolitana se entrenó con un error en el identificador de causa de 2023. El código ya está corregido, pero falta reentrenar y actualizar sus métricas.
- Sin los datos originales no es posible reproducir exactamente el entrenamiento.

## Autores

Cristóbal Rojas, Emanuel Herrera y Nicholas Espinoza. Proyecto universitario de ciencia de datos, 2026.

No es un producto oficial del Poder Judicial de Chile.
