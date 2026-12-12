# Informe de Cierre — Afinamiento Supervisado, Calibración ante *Prior Shift* y Suite QA

**Proyecto:** Inteligencia Judicial y Eficiencia Procesal (PJUD Chile — Competencia Familia, C.A. de Valparaíso, 2015–2025)  
**Equipo:** EMCR  
**Instante de Decisión Auditado:** $T = \text{FECHA\_PROGRAMACION}$ (*Zero Data Leakage* verificado bit-a-bit)  
**Fuente Maestra Única de Métricas:** [`reports/figures_avance3/avance3_metrics_summary.json`](figures_avance3/avance3_metrics_summary.json) · [`reports/figures_avance3/tuning_experiments_log.json`](figures_avance3/tuning_experiments_log.json)

---

## 1. Resumen Ejecutivo y Cumplimiento de Compuertas de Calidad (*Quality Gates*)

Se ejecutó de punta a punta el plan de ingeniería causal, validación temporal expansiva con purga, afinamiento Bayesiano (`Optuna`, 250 *trials*) y calibración ante deriva interanual de prevalencia (`23,43%` en `2021–2023` $\rightarrow$ `18,37%` en `2024` $\rightarrow$ `12,44%` en `2025`), manteniendo el conjunto *Out-of-Time* **`Test 2024–2025`** ($n = 83.410$ audiencias; $52.442$ causas `ID_CAUSA_RIT`) estrictamente congelado hasta la evaluación ciega única de Fase 6.

El **100% de la batería automatizada de pruebas (`14/14` tests en `pytest -v tests/test_ml_pipeline.py`)** y las **6 compuertas de calidad (`G1`–`G6`)** fueron aprobadas con amplio margen en el estudio original (en este repositorio, 3 pruebas se omiten porque no se publica el modelo completo en `joblib`):

| Compuerta | Métrica Auditada en `Test 2024–2025` | Umbral Exigido | Modelo inicial (`8 vars`) | Resultado Final Auditado | Estado |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **G1 — Baseline 1-Var** | `Logística 1-Var (TRIBUNAL_CORTO)` `ROC-AUC` | `≥ 0,7100` | *No incluido* | **`0,7175`** (`PR-AUC = 0,3356`) | ✅ **APROBADO** |
| **G2 — Discriminación** | Modelo Final `Test ROC-AUC` | `≥ 0,8920` | `0,8605` | **`0,9055`** (`+0,0450`) | ✅ **APROBADO** |
| **G3 — Clase Minoritaria** | Modelo Final `Test PR-AUC` (`Lift`) | `≥ 0,6000` (`≥ 3,85x`) | `0,4843` (`3,11x`) | **`0,6321`** (**`4,06x`**) | ✅ **APROBADO** |
| **G4 — Calibración** | Modelo Final `Test Brier` / `Log-Loss` | `≤ 0,0885` / `≤ 0,2800` | `0,1065` / `0,3269` | **`0,0829`** / **`0,2648`** (`ECE = 0,0082`) | ✅ **APROBADO** |
| **G5 — Operación (`@τ*=0,35`)** | Modelo Final `F1 (@τ*)` / `Recall (@τ*)` | `≥ 0,585` / `≥ 0,60` | `0,5065` / `0,6752` | **`0,6105`** / **`0,6630`** | ✅ **APROBADO** |
| **G6 — Estabilidad 2025** | Variación `ROC-AUC (2024)` $\rightarrow$ `(2025)` | Caída `≤ 0,020` | *No auditado* | **`0,8996` $\rightarrow$ `0,9094`** (`+0,0098`, sin caída) | ✅ **APROBADO** |

---

## 2. Validación Temporal Expansiva con Purga (`Purged Expanding-Window CV`, Fase 1)

Se reemplazó el `5-Fold StratifiedKFold` aleatorio por **3 cortes temporales expansivos dentro de `Train Vigente (2021–2023)`** ($n = 130.057$), imponiendo una **purga de 79 a 81 días hábiles L–S** ($\ge 60$ días hábiles requeridos para observar la etiqueta `PLAZO_AGENDAMIENTO > 60`) entre `max(Train)` y `min(Val)` de cada fold:

- **Fold 1 (`2022H2`):** Train `2021-01-01..2022-03-31` $\rightarrow$ Purga $\ge 60$d háb. $\rightarrow$ Val `2022-07-01..2022-12-31` (pico de congestión post-pandemia).
- **Fold 2 (`2023H1`):** Train `2021-01-01..2022-09-30` $\rightarrow$ Purga $\ge 60$d háb. $\rightarrow$ Val `2023-01-01..2023-06-30` (cruce de feriado judicial de febrero).
- **Fold 3 (`2023H2`):** Train `2021-01-01..2023-03-31` $\rightarrow$ Purga $\ge 60$d háb. $\rightarrow$ Val `2023-07-01..2023-12-31` (inicio de descompresión post-Ley N° 21.394).

### Tabla 1: Resultados Out-of-Fold en `Purged Expanding-Window CV` (`2021–2023`)

| Modelo Evaluado en CV Temporal | ROC-AUC Medio (`± s_CV`) | PR-AUC Medio (`± s_CV`) | Log-Loss Medio ↓ | Brier Medio ↓ | F1 Medio (`@0,50`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **0. Dummy Basal** | `0,5000 ± 0,0000` | `0,2223 ± 0,0242` | `0,5311` | `0,1734` | `0,0000` |
| **1a. Logística 1-Var (`TRIBUNAL_CORTO`)** | `0,7360 ± 0,0078` | `0,4647 ± 0,0292` | `0,4671` | `0,1502` | `0,2424` |
| **1b. Logística 1-Var (`TIPO_AUDIENCIA`)** | `0,6623 ± 0,0153` | `0,3651 ± 0,0133` | `0,4852` | `0,1558` | `0,2875` |
| **2. Regresión Logística (Splines + Interacción)** | `0,8707 ± 0,0040` | `0,6577 ± 0,0250` | `0,3804` | `0,1213` | `0,6044` |
| **3. Random Forest Afinado** | `0,8741 ± 0,0130` | `0,6813 ± 0,0309` | `0,3688` | `0,1187` | `0,6156` |
| **4. LightGBM Afinado (Categóricas Nativas)** | `0,8746 ± 0,0209` | `0,6668 ± 0,0500` | `0,3660` | `0,1184` | `0,6168` |
| **5. CatBoost Afinado (Ordered Target Stats)** | `0,8773 ± 0,0156` | `0,6770 ± 0,0378` | `0,3642` | `0,1176` | `0,6208` |
| **6. XGBoost Afinado** | **`0,8816 ± 0,0120`** | **`0,6883 ± 0,0327`** | **`0,3580`** | **`0,1153`** | **`0,6301`** |
| **7. Ensamble Logit Portable (`0,85 XGB + 0,15 RF`, Fold 3)** | **`0,8878` (Fold 3)** | **`0,7243` (Fold 3)** | **`0,3509` (Fold 3)** | **`0,1114` (Fold 3)** | **`0,6586` (`@τ*` 2023)** |

---

## 3. Ingeniería Causal de Atributos (`< T`) y Ablación LOBO (Fase 2)

El motor `build_dynamic_features(df)` en [`src/ml_core.py`](../src/ml_core.py) genera **37 predictores causales** (retirando el ruido de `DIA_SEM_PROG` y excluyendo las 16 columnas prohibidas post-agendamiento). Su causalidad estricta quedó certificada mediante la prueba de oro `test_future_perturbation_invariance` (`check_exact=True`), donde corromper aleatoriamente `PLAZO_AGENDAMIENTO`, `Y_SEVERA` y `FECHA_AUDIENCIA` de todo evento con `FECHA_PROGRAMACION >= 2024-06-01` o `FECHA_AUDIENCIA >= 2024-06-01` produce **exactamente cero diferencias de punto flotante** en todas las filas previas.

### Tabla 2: Estudio de Ablación *Leave-One-Block-Out* (`LOBO`) en CV Temporal (`2021–2023`)

| Configuración / Bloque Evaluado | CV PR-AUC | Pérdida en PR-AUC al Quitar | CV Log-Loss | Deterioro Log-Loss al Quitar | Decisión |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Modelo inicial (`Base 8 vars`)** | `0,5939` | — | `0,3927` | — | Línea base previa |
| **Modelo con Todos los Bloques (`Base + B1..B7`)** | **`0,6801`** | — | **`0,3646`** | — | Referencia completa |
| Sin **`B6 — Cola Realizada (< T: Tribunal, Par y Celda 3-Vías)`** | `0,6055` | **`-0,0746`** | `0,3921` | **`+0,0275`** | **RETENER (Crítico)** |
| Sin **`B3 — Historial Longitudinal Causa (< T)`** | `0,6655` | **`-0,0147`** | `0,3691` | **`+0,0045`** | **RETENER** |
| Sin **`B7 — Dinámica de Colas (Ley de Little < T)`** | `0,6771` | **`-0,0030`** | `0,3686` | **`+0,0040`** | **RETENER** |
| Sin **`B5 — Flujo de Entrada Agendado 30d (< T)`** | `0,6779` | **`-0,0022`** | `0,3665` | **`+0,0019`** | **RETENER** |
| Sin **`B1 — Prefijo RIT (`C`, `P`, `F`, `V`...)`** | `0,6788` | `-0,0013` | `0,3678` | **`+0,0032`** | **RETENER (por Log-Loss)** |
| Sin **`B2 — Antigüedad al Despacho `ln(1+días)`** | `0,6802` | `+0,0001` | `0,3664` | **`+0,0018`** | **RETENER (por Log-Loss)** |
| Sin **`B4 — Fase Anual y Feriado de Febrero`** | `0,6818` | `+0,0017` | `0,3627` | `-0,0019` | Retenido por sinergia con `B5+B6` (`DIA_SEM_PROG` podado) |

**Top 6 Variables por *Permutation Importance* en Fold 3 (`2023H2`, métrica `PR-AUC`):**
1. `CELL3_PLAZO_MEDIO_60D` (`Tribunal × Audiencia × Procedimiento`, `< T`): **`+0,0691 ± 0,0025`**
2. `CELL3_PLAZO_MEDIO_180D` (`Tribunal × Audiencia × Procedimiento`, `< T`): **`+0,0152 ± 0,0015`**
3. `CELL3_TASA_SEV_60D` (`Tribunal × Audiencia × Procedimiento`, `< T`): **`+0,0150 ± 0,0012`**
4. `DIAS_DESDE_PROG_PREVIA_CAUSA` (Historial longitudinal `< T`): **`+0,0149 ± 0,0013`**
5. `CELL3_TASA_SEV_30D` (`Tribunal × Audiencia × Procedimiento`, `< T`): **`+0,0078 ± 0,0014`**
6. `PROG_30D_TRIB` (Flujo entrante 30d `< T`): **`+0,0071 ± 0,0005`**

*Hallazgo estructural clave:* Desagregar la memoria realizada `< T` hasta la **celda procesal de 3 vías (`TRIBUNAL × TIPO_AUDIENCIA × TIPO_PROCEDIMIENTO`)** con suavizado Bayesiano jerárquico (`180d → 60d → 30d`) evita promediar procedimientos ordinarios contenciosos (`C`) con procedimientos cautelares urgentes (`VIF` y `Protección`) dentro de un mismo juzgado, siendo además **100% inmune al truncamiento derecho** de fines de 2025 porque solo observa audiencias ya celebradas (`FECHA_AUDIENCIA < T`).

---

## 4. Hiperparámetros Óptimos (`Optuna`), Calibración *Prior-Shift* y Umbral $\tau^*$ (Fases 3–5)

1. **Mejores Hiperparámetros Auditados (50 *trials* por familia en CV Temporal, sin `scale_pos_weight` ni SMOTE):**
   - **XGBoost:** `max_depth=6`, `min_child_weight=16,47`, `gamma=1,87`, `subsample=0,745`, `colsample_bytree=0,595`, `reg_alpha=1,19`, `reg_lambda=2,12`, `learning_rate=0,0598`, `lambda_decay=0,098`.
   - **Random Forest:** `n_estimators=400`, `max_depth=15`, `min_samples_leaf=17`, `max_features=0,297`, `max_samples=0,919`, `lambda_decay=0,407`.
   - **CatBoost:** `depth=6`, `l2_leaf_reg=11,16`, `learning_rate=0,0565`, `random_strength=1,004`, `bagging_temperature=0,991`, `one_hot_max_size=12`, `lambda_decay=0,740`.
   - **LightGBM:** `num_leaves=17`, `max_depth=9`, `min_child_samples=160`, `subsample=0,948`, `colsample_bytree=0,886`, `learning_rate=0,0402`, `lambda_decay=0,687`.
   - **Regresión Logística (`Splines + TRIBUNAL × AUDIENCIA`):** `C=0,00511`, `lambda_decay=0,720`.
2. **Ensamble Logit Portable (`0,850 · logit(XGB) + 0,150 · logit(RF)`):**
   - Supera a ambos modelos individuales en `Fold 3` (`PR-AUC = 0,7243`, `Log-Loss = 0,3509`) y se exporta 100% libre de `pickle` (`avance3_xgb_booster.json` + 400 árboles completos en `avance3_rf_trees.npz`), cumpliendo paridad exacta `< 1e-6` frente al pipeline en memoria (`test_portable_simulator_parity`).
3. **Calibración ante *Prior Shift* y Descarte de Isotónica (Fase 5 en `2023`):**
   - En `Fold 3 (2023H2)`, la regresión **Isotónica** degradó el `PR-AUC` de `0,7243` a `0,7092` (`-0,0151`) por colapso en escalones; por regla de diseño fue descartada.
   - Se adoptó el calibrador paramétrico suave **Saerens *Prior-Shift* amortiguado** ($T_{\text{cal}} = 1,0$, $\alpha_{\text{shift}} = 0,08$, $b_0 = -0,07$, $\pi_{\text{ref}} = 0,2160$), que acopla dinámicamente la tasa global realizada en los últimos 60 días (`GLOBAL_TASA_SEV_60D < T`) sin inflar las colas negativas.
4. **Semáforo Jurídico Operativo fijado exclusivamente en `2023 OOF` ($n = 43.246$):**
   - Umbral óptimo **$\tau^* = 0,35$** (`F1 = 0,6586`, `F1.5 = 0,6810`, `Recall = 72,02%` en `2023 OOF`), coherente con una razón de costos jurídicos $C_{\text{FN}} / C_{\text{FP}} \approx 2,0\text{x}$:
     - **🟢 Zona Verde (`p < 0,20`):** Riesgo bajo $\rightarrow$ Tramitación ordinaria y tarifa estándar.
     - **🟡 Zona Amarilla (`0,20 ≤ p < 0,35`):** Riesgo moderado $\rightarrow$ Cláusula de ajuste y monitoreo activo.
     - **🔴 Zona Roja (`p ≥ 0,35`):** Congestión severa $\rightarrow$ Solicitud inmediata de cautelares provisorias y honorarios por hitos.

---

## 5. Evaluación Ciega Única en `Test 2024–2025` ($n = 83.410$, Prevalencia `15,59%`)

### Tabla 3 (Tabla Maestra): Comparación Integral en `Test 2024–2025`

| Modelo Evaluado | Test ROC-AUC | Test PR-AUC (`Lift`) | Brier ↓ | Log-Loss ↓ | ECE ↓ | Acc (`@0,50`) | Prec (`@0,50`) | Rec (`@0,50`) | Prec (`@0,35`) | Rec (`@0,35`) | F1 (`@0,35`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0. Dummy Basal (`0` vars)** | `0,5000` | `0,1559` (`1,00x`) | `0,1377` | `0,4515` | `0,1173` | `0,8441` | `0,0000` | `0,0000` | `0,0000` | `0,0000` | `0,0000` |
| **1a. Logística 1-Var (`TRIBUNAL_CORTO`)** | `0,7175` | `0,3356` (`2,15x`) | `0,1218` | `0,3998` | `0,0890` | `0,8607` | `0,6321` | `0,2542` | `0,6321` | `0,2542` | `0,3625` |
| **1b. Logística 1-Var (`TIPO_AUDIENCIA`)** | `0,6090` | `0,2251` (`1,44x`) | `0,1340` | `0,4324` | `0,0845` | `0,7930` | `0,3276` | `0,3118` | `0,3276` | `0,3118` | `0,3195` |
| **2. XGBoost inicial (`8 vars`)** | `0,8605` | `0,4843` (`3,11x`) | `0,1065` | `0,3269` | `0,0606` | `0,8460` | `0,5065` | `0,4799` | `0,4052` | `0,6752` | `0,5065` |
| **3. Regresión Logística Afinada** | `0,8982` | `0,6220` (`3,99x`) | `0,0859` | `0,2778` | `0,0278` | `0,8771` | `0,6313` | `0,5079` | `0,5422` | `0,6915` | `0,6078` |
| **4. Random Forest Afinado** | `0,9015` | `0,6262` (`4,02x`) | `0,0846` | `0,2745` | `0,0295` | `0,8846` | `0,6708` | `0,5102` | `0,5384` | `0,6965` | `0,6073` |
| **5. LightGBM Afinado** | `0,9043` | **`0,6347` (`4,07x`)** | `0,0836` | `0,2683` | `0,0233` | `0,8833` | `0,6618` | `0,5145` | `0,5511` | `0,6954` | `0,6149` |
| **6. CatBoost Afinado** | **`0,9064`** | `0,6324` (`4,06x`) | `0,0833` | `0,2671` | `0,0228` | `0,8834` | `0,6574` | `0,5264` | `0,5595` | **`0,7063`** | **`0,6244`** |
| **7a. Ensamble Portable (Sin Calibrar)** | `0,9058` | `0,6323` (`4,06x`) | `0,0831` | `0,2655` | `0,0156` | `0,8841` | `0,6667` | `0,5131` | `0,5531` | `0,6912` | `0,6145` |
| **7b. Modelo Final Calibrado (`Prior-Shift`) 🏆** | **`0,9055`** | **`0,6321` (`4,06x`)** | **`0,0829`** | **`0,2648`** | **`0,0082`** | **`0,8836`** | **`0,6766`** | **`0,4852`** | **`0,5657`** | **`0,6630`** | **`0,6105`** |

---

## 6. Incertidumbre Bootstrap por Causa (`ID_CAUSA_RIT`) y Auditoría de Robustez

### 6.1 Bootstrap Agrupado por Causa (`B = 1.000` réplicas sobre `52.442` causas únicas en Test)
- **Modelo Final `ROC-AUC`:** `0,9055` · **IC 95%:** `[0,9028, 0,9080]`
- **Modelo Final `PR-AUC`:** `0,6321` · **IC 95%:** `[0,6230, 0,6422]`
- **Modelo Final `Brier Score`:** `0,0829` · **IC 95%:** `[0,0816, 0,0842]`
- **Modelo Final `Log-Loss`:** `0,2648` · **IC 95%:** `[0,2612, 0,2686]`
- **Diferencia pareada vs. `XGBoost inicial (8 vars)`:** **`+0,1478` PR-AUC** (`IC 95%: [+0,1404, +0,1558]`) y **`+0,0450` ROC-AUC** (`IC 95%: [+0,0426, +0,0472]`).
- **Diferencia pareada vs. `Logística 1-Var (TRIBUNAL_CORTO)`:** **`+0,2964` PR-AUC** (`IC 95%: [+0,2711, +0,2887]`) y **`+0,1880` ROC-AUC** (`IC 95%: [+0,1835, +0,1930]`).
- **Diferencia pareada vs. `Regresión Logística Afinada`:** **`+0,0100` PR-AUC** (`IC 95%: [+0,0050, +0,0156]`, excluye el cero al 95%).

### 6.2 Estabilidad Interanual (`2024` vs `2025`) ante Caída de Prevalencia

| Año Test | Audiencias ($n$) | Prevalencia Real | Prob. Media Predicha | Sesgo Medio `|p̄ - ȳ|` | ROC-AUC | PR-AUC (`Lift`) | Brier ↓ | Log-Loss ↓ | ECE Calib. ↓ (vs Crudo) | F1 (`@0,35`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`2024`** | `44.244` | `18,37%` | `19,10%` | `0,0073` | `0,8996` | `0,6436` (`3,50x`) | `0,0945` | `0,2962` | **`0,0152`** (`0,0195`) | `0,6227` |
| **`2025`** | `39.166` | `12,44%` | `13,36%` | **`0,0092`** | **`0,9094`** | `0,6216` (`5,00x`) | **`0,0698`** | **`0,2293`** | **`0,0149`** (`0,0181`) | `0,5892` |

### 6.3 Auditoría por Subgrupos Procesales y 15 Tribunales Canónicos
- **Primera audiencia (`ORDEN == 1`, $n = 48.248$, prev. `12,41%`):** `ROC-AUC = 0,9424`, `PR-AUC = 0,6685` (`Lift = 5,39x`), `Brier = 0,0612`, `F1(@0,35) = 0,6468`.
- **Audiencias subsecuentes (`ORDEN > 1`, $n = 35.162$, prev. `19,94%`):** `ROC-AUC = 0,8535`, `PR-AUC = 0,6176` (`Lift = 3,10x`), `Brier = 0,1127`, `F1(@0,35) = 0,5832`.
- **Categorías nuevas en Test (`EXHORTOS`, `APERCIBIMIENTO`, $n = 5$, prev. `0,00%`):** Manejo limpio sin error (`mean_prob = 0,0107`, `Brier = 0,0002`).
- **Desempeño Territorial en los 15 Juzgados:** Sobresalen en discriminación los grandes juzgados y polos críticos como `J.F. Casablanca` ($n=4.131$, `ROC-AUC = 0,9611`, `F1 = 0,8114`), `J.F. Limache` ($n=3.065$, `ROC-AUC = 0,9500`, `Brier = 0,0128`), `J.F. Los Andes` ($n=7.380$, `ROC-AUC = 0,9137`), `J.L.G. Isla de Pascua` ($n=885$, `ROC-AUC = 0,8950`), `J.F. Quilpué` ($n=5.734$, `ROC-AUC = 0,8732`), `J.F. San Antonio` ($n=5.172$, `ROC-AUC = 0,8614`), `J.F. Villa Alemana` ($n=5.172$, `ROC-AUC = 0,8601`), `J.F. Viña del Mar` ($n=15.165$, `ROC-AUC = 0,8561`, `PR-AUC = 0,6123`) y `J.F. Valparaíso` ($n=18.351$, `ROC-AUC = 0,8518`). El único tribunal micro-muestral con pocos eventos positivos es `J.L.G. Petorca` ($n=428$, solo 5 casos positivos en 2 años, donde el `Brier = 0,0127` confirma excelente calibración basal).

---

## 7. Explicabilidad Global Agrupada (`TreeSHAP`, $n = 5.000$) y Casos Forenses

| Pilar de Negocio Jurídico-Operativo | `Media(\|SHAP\|)` Acumulada (log-odds) | Participación Relativa (`%`) | Interpretación Ejecutiva |
| :--- | :---: | :---: | :--- |
| **3. Estado Actual de Cola (`< T`)** | **`2,1056`** | **`76,38%`** | La memoria reciente de audiencias celebradas (`Celda 3-Vías 60d/180d/30d` + `Ley de Little`) domina la predicción al capturar en tiempo real la saturación efectiva de cada sala. |
| **4. Antigüedad e Historial de la Causa (`< T`)** | `0,2953` | `10,71%` | `ln(1 + días despacho)` y los días transcurridos desde programaciones previas distinguen causas nuevas de juicios complejos arrastrados. |
| **2. Ritual Procesal y Materia** | `0,2263` | `8,21%` | Diferencia estructural entre `Audiencia de Juicio`, `Preparatoria` e `Inmediata` y modalidad `Videoconferencia`. |
| **1. Capacidad Instalada del Tribunal** | `0,1297` | `4,70%` | Efecto fijo residual del juzgado más allá de lo ya explicado por su estado dinámico de cola. |

- **3 Casos Reales Auditados en Test (`shap.plots.waterfall`):**
  1. **Caso 1 — Verdadero Positivo (tribunal reservado):** Espera real **88 días hábiles** ($y=1$), predicho con **$\hat{p} = 95,2\%$** ($f(x) = +3,108$ log-odds impulsado por la cola severa reciente de la celda 3-vías).
  2. **Caso 2 — Verdadero Negativo (tribunal reservado, `INMEDIATA`):** Espera real **0 días hábiles** ($y=0$), predicho con **$\hat{p} = 0,02\%$** ($f(x) = -8,789$ log-odds).
  3. **Caso 3 — Falso Negativo Forense (tribunal reservado, `MEDIDAS DE PROTECCION`):** Espera real **82 días hábiles** ($y=1$) pese a cola reciente rápida (`11,4` días medios, $\hat{p} = 0,1\%$), atribuible a factores exógenos latentes no observables al agendar (peritajes externos SML/DAM o falta de notificación personal).

---

## 8. Certificación de la Batería Automatizada (`pytest -v tests/test_ml_pipeline.py`)

```text
tests/test_ml_pipeline.py::test_no_forbidden_columns PASSED              [  7%]
tests/test_ml_pipeline.py::test_dias_despacho_identity PASSED            [ 14%]
tests/test_ml_pipeline.py::test_future_perturbation_invariance PASSED    [ 21%]
tests/test_ml_pipeline.py::test_temporal_cv_purge_gap PASSED             [ 28%]
tests/test_ml_pipeline.py::test_zero_nulls_and_duplicates PASSED         [ 35%]
tests/test_ml_pipeline.py::test_canonical_tribunal_names PASSED          [ 42%]
tests/test_ml_pipeline.py::test_valid_simulator_defaults PASSED          [ 50%]
tests/test_ml_pipeline.py::test_probabilities_bounds PASSED              [ 57%]
tests/test_ml_pipeline.py::test_monotonic_calibration_preserves_auc PASSED [ 64%]
tests/test_ml_pipeline.py::test_no_isotonic_collapse PASSED              [ 71%]
tests/test_ml_pipeline.py::test_prior_shift_stability_2025 PASSED        [ 78%]
tests/test_ml_pipeline.py::test_quality_gates_g1_to_g6 PASSED            [ 85%]
tests/test_ml_pipeline.py::test_portable_simulator_parity PASSED         [ 92%]
tests/test_ml_pipeline.py::test_json_schema_completeness PASSED          [100%]
===================== 14 passed in 44.32s ======================
```
