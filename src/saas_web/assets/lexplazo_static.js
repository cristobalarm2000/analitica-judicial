/**
 * LexPlazo Static Runtime (Netlify / Cloudflare Pages)
 * ---------------------------------------------------
 * Emula en el navegador el 100% del backend FastAPI (`/api/*`) usando artefactos
 * estáticos precompilados (`/data/*.json`, `/data/*.bin`), sin servidor Python:
 *   - `/api/bi/overview`    -> Motor OLAP client-side sobre `bi_cube.json`
 *   - `/api/bsc`            -> `bsc.json`
 *   - `/api/model-audit`    -> `model_audit.json`
 *   - `/api/catalogs`       -> `ml_{region}.json`
 *   - `/api/predict`        -> Inferencia exacta Ensemble (XGBoost JSON + RF .bin)
 *                              + Calibración Saerens Prior-Shift + TreeSHAP (Lundberg)
 */
(function () {
  "use strict";

  const nativeFetch = window.fetch.bind(window);
  const dataCache = new Map();
  const engineCache = new Map();

  const EPS = 1e-6;
  const DOY_BY_MONTH_2025 = [0, 15, 46, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349];
  const MESES_ES = [
    "", "Enero", "Febrero", "Marzo", "Abril", "Mayo", "Junio",
    "Julio", "Agosto", "Septiembre", "Octubre", "Noviembre", "Diciembre",
  ];
  const ACRO_RE = /^(jf|j\.f\.|jlg|j\.l\.g\.|rit|sla|xai|ml)$/i;
  const LOWER_WORDS = new Set(["de", "del", "la", "las", "el", "los", "y", "a", "en", "por", "para", "con"]);

  function roundTo(val, digits) {
    const f = Math.pow(10, digits);
    return Math.round(val * f) / f;
  }

  function clipProb(p) {
    return Math.min(1.0 - EPS, Math.max(EPS, p));
  }

  function logit(p) {
    const c = clipProb(p);
    return Math.log(c / (1.0 - c));
  }

  function expit(z) {
    if (z >= 0) {
      const e = Math.exp(-z);
      return 1.0 / (1.0 + e);
    }
    const e = Math.exp(z);
    return e / (1.0 + e);
  }

  function formatEsTitle(raw) {
    if (!raw) return "";
    const txt = String(raw).trim();
    if (!txt) return "";
    if (txt.includes(".") && (txt.startsWith("J.") || txt.startsWith("1°") || txt.startsWith("2°") || txt.startsWith("3°") || txt.startsWith("4°"))) {
      return txt;
    }
    const parts = txt.split(/\s+/);
    return parts.map((w, idx) => {
      if (ACRO_RE.test(w)) return w.toUpperCase();
      const low = w.toLowerCase();
      if (idx > 0 && LOWER_WORDS.has(low)) return low;
      return low.charAt(0).toUpperCase() + low.slice(1);
    }).join(" ");
  }

  function jsonResponse(payload, status) {
    return new Response(JSON.stringify(payload), {
      status: status || 200,
      headers: { "Content-Type": "application/json; charset=utf-8" },
    });
  }

  function fetchCachedJson(url) {
    if (!dataCache.has(url)) {
      dataCache.set(
        url,
        nativeFetch(url).then((r) => {
          if (!r.ok) throw new Error(`Error cargando ${url}: HTTP ${r.status}`);
          return r.json();
        })
      );
    }
    return dataCache.get(url);
  }

  function fetchCachedBuffer(url) {
    if (!dataCache.has(url)) {
      dataCache.set(
        url,
        nativeFetch(url).then((r) => {
          if (!r.ok) throw new Error(`Error cargando ${url}: HTTP ${r.status}`);
          return r.arrayBuffer();
        })
      );
    }
    return dataCache.get(url);
  }

  // =========================================================================
  // 1. MOTOR OLAP CLIENT-SIDE PARA `/api/bi/overview`
  // =========================================================================
  function addSparseHist(targetArr, sparsePairs) {
    for (let i = 0; i < sparsePairs.length; i++) {
      const pair = sparsePairs[i];
      targetArr[pair[0]] += pair[1];
    }
  }

  function quantileFromHist(counts, edges, q) {
    let total = 0;
    for (let i = 0; i < counts.length; i++) total += counts[i];
    if (total === 0) return 0;

    const target = q * (total - 1);
    let cum = 0;
    for (let i = 0; i < counts.length; i++) {
      const cnt = counts[i];
      if (cnt <= 0) continue;
      if (cum + cnt > target) {
        const lo = edges[i];
        const hi = edges[i + 1];
        // Bins 0..180 son unitarios exactos (días enteros)
        if (hi - lo <= 1) return lo;
        const frac = (target - cum) / cnt;
        return Math.round(lo + frac * (hi - lo));
      }
      cum += cnt;
    }
    return edges[edges.length - 2];
  }

  async function handleBiOverview(params) {
    const cube = await fetchCachedJson("/data/bi_cube.json");
    const region = ["valpo", "rm", "ambas"].includes(params.get("region"))
      ? params.get("region")
      : "valpo";
    const macroParam = params.get("macro") || "TODAS";
    const tribParam = params.get("tribunal") || "TODOS";

    const sources =
      region === "ambas"
        ? [
            { key: "valpo", minAllowedYear: 2020 },
            { key: "rm", minAllowedYear: 0 },
          ]
        : [{ key: region, minAllowedYear: 0 }];

    // Universo disponible de filtros para la región
    const yearSet = new Set();
    const macroSet = new Set();
    const tribSet = new Set();
    let universoTotal = 0;

    for (const src of sources) {
      const rData = cube.regions[src.key];
      for (const y of rData.years) {
        if (y >= src.minAllowedYear) yearSet.add(y);
      }
      for (const m of rData.macros) macroSet.add(m);
      for (const t of rData.tribunals) tribSet.add(t);
      if (src.minAllowedYear === 0) {
        universoTotal += rData.total_rows;
      } else {
        for (const c of rData.cells) {
          if (c.y >= src.minAllowedYear) universoTotal += c.n;
        }
      }
    }

    const years = Array.from(yearSet).sort((a, b) => a - b);
    const macros = Array.from(macroSet).sort();
    const tribunals = Array.from(tribSet).sort();

    let anioMin = parseInt(params.get("anio_min") || String(years[0]), 10);
    let anioMax = parseInt(params.get("anio_max") || String(years[years.length - 1]), 10);
    if (Number.isNaN(anioMin)) anioMin = years[0];
    if (Number.isNaN(anioMax)) anioMax = years[years.length - 1];
    anioMin = Math.max(years[0], anioMin);
    anioMax = Math.min(years[years.length - 1], anioMax);
    if (anioMin > anioMax) anioMin = anioMax;

    const pLen = cube.plazo_edges.length - 1;
    const dLen = cube.dur_edges.length - 1;

    let totalN = 0;
    let totalCausesSum = 0;
    let totalVc = 0;
    let totalLe30 = 0;
    let totalGt30 = 0;
    let totalGt60 = 0;
    const totalTr = new Array(6).fill(0);
    const totalSat = new Array(30).fill(0);
    const totalHp = new Int32Array(pLen);
    const totalHd = new Int32Array(dLen);

    const byYear = new Map();
    const byTrib = new Map();

    for (const src of sources) {
      const rData = cube.regions[src.key];
      const effMinY = Math.max(anioMin, src.minAllowedYear);
      const rMacros = rData.macros;
      const rTribs = rData.tribunals;

      for (let i = 0; i < rData.cells.length; i++) {
        const c = rData.cells[i];
        if (c.y < effMinY || c.y > anioMax) continue;
        const mName = rMacros[c.m];
        if (macroParam !== "TODAS" && mName !== macroParam) continue;
        const tName = rTribs[c.t];
        if (tribParam !== "TODOS" && tName !== tribParam) continue;

        totalN += c.n;
        totalCausesSum += c.c;
        totalVc += c.vc;
        totalLe30 += c.le30;
        totalGt30 += c.gt30;
        totalGt60 += c.gt60;
        for (let k = 0; k < 6; k++) totalTr[k] += c.tr[k];
        for (let k = 0; k < 30; k++) totalSat[k] += c.sat[k];
        addSparseHist(totalHp, c.hp);
        addSparseHist(totalHd, c.hd);

        // Acumulador anual
        let yrAcc = byYear.get(c.y);
        if (!yrAcc) {
          yrAcc = { n: 0, vc: 0, gt30: 0, gt60: 0, hp: new Int32Array(pLen) };
          byYear.set(c.y, yrAcc);
        }
        yrAcc.n += c.n;
        yrAcc.vc += c.vc;
        yrAcc.gt30 += c.gt30;
        yrAcc.gt60 += c.gt60;
        addSparseHist(yrAcc.hp, c.hp);

        // Acumulador por tribunal
        let trAcc = byTrib.get(tName);
        if (!trAcc) {
          trAcc = { n: 0, vc: 0, gt60: 0, hp: new Int32Array(pLen) };
          byTrib.set(tName, trAcc);
        }
        trAcc.n += c.n;
        trAcc.vc += c.vc;
        trAcc.gt60 += c.gt60;
        addSparseHist(trAcc.hp, c.hp);
      }
    }

    if (totalN === 0) {
      return {
        region,
        empty: true,
        filters: { years, macros, tribunals, anio_min: anioMin, anio_max: anioMax },
      };
    }

    // Causas únicas: exacto en cortes sin filtros dimensionales, aproximado por proporción al filtrar
    let causasUnicas = totalCausesSum;
    if (macroParam === "TODAS" && tribParam === "TODOS") {
      if (region === "valpo") {
        if (anioMin === 2015 && anioMax === years[years.length - 1]) {
          causasUnicas = cube.regions.valpo.causas_exactas.total;
        } else if (anioMin === 2020 && anioMax === years[years.length - 1]) {
          causasUnicas = cube.regions.valpo.causas_exactas.desde_2020;
        }
      } else if (region === "rm") {
        if (anioMin === years[0] && anioMax === years[years.length - 1]) {
          causasUnicas = cube.regions.rm.causas_exactas.total;
        }
      } else if (region === "ambas") {
        if (anioMin === years[0] && anioMax === years[years.length - 1]) {
          causasUnicas =
            cube.regions.valpo.causas_exactas.desde_2020 +
            cube.regions.rm.causas_exactas.total;
        }
      }
    }
    causasUnicas = Math.min(totalN, Math.max(1, causasUnicas));

    // Evolución anual
    const evolucionAnual = Array.from(byYear.entries())
      .sort((a, b) => a[0] - b[0])
      .map(([anio, d]) => ({
        anio,
        n: d.n,
        mediana: roundTo(quantileFromHist(d.hp, cube.plazo_edges, 0.5), 1),
        p25: roundTo(quantileFromHist(d.hp, cube.plazo_edges, 0.25), 1),
        p75: roundTo(quantileFromHist(d.hp, cube.plazo_edges, 0.75), 1),
        pct_mas_30d: roundTo((100.0 * d.gt30) / d.n, 1),
        pct_mas_60d: roundTo((100.0 * d.gt60) / d.n, 1),
        pct_vc: roundTo((100.0 * d.vc) / d.n, 1),
      }));

    // Ranking tribunales
    const rankingTribunales = Array.from(byTrib.entries())
      .map(([tribunal, d]) => ({
        tribunal,
        n: d.n,
        mediana: roundTo(quantileFromHist(d.hp, cube.plazo_edges, 0.5), 1),
        p90: roundTo(quantileFromHist(d.hp, cube.plazo_edges, 0.9), 1),
        pct_mas_60d: roundTo((100.0 * d.gt60) / d.n, 1),
        pct_vc: roundTo((100.0 * d.vc) / d.n, 1),
      }))
      .sort((a, b) => b.mediana - a.mediana || b.pct_mas_60d - a.pct_mas_60d || b.n - a.n)
      .slice(0, 15);

    // Tramos SLA
    const tramosSla = cube.tramos_labels.map((tramo, idx) => ({
      tramo,
      n: totalTr[idx],
      pct: roundTo((100.0 * totalTr[idx]) / totalN, 1),
    }));

    // Tipos de audiencia (desde cells_tipo)
    const byTipo = new Map();
    for (const src of sources) {
      const rData = cube.regions[src.key];
      if (!rData.cells_tipo) continue;
      const effMinY = Math.max(anioMin, src.minAllowedYear);
      const rMacros = rData.macros;
      const rTribs = rData.tribunals;
      const rTipos = rData.tipos;

      for (let i = 0; i < rData.cells_tipo.length; i++) {
        const c = rData.cells_tipo[i];
        if (c.y < effMinY || c.y > anioMax) continue;
        if (macroParam !== "TODAS" && rMacros[c.m] !== macroParam) continue;
        if (tribParam !== "TODOS" && rTribs[c.t] !== tribParam) continue;
        const tLabel = formatEsTitle(rTipos[c.ta]);
        let taAcc = byTipo.get(tLabel);
        if (!taAcc) {
          taAcc = { n: 0, gt60: 0, hp: new Int32Array(pLen), hd: new Int32Array(dLen) };
          byTipo.set(tLabel, taAcc);
        }
        taAcc.n += c.n;
        taAcc.gt60 += c.gt60;
        addSparseHist(taAcc.hp, c.hp);
        addSparseHist(taAcc.hd, c.hd);
      }
    }

    const tiposAudiencia = Array.from(byTipo.entries())
      .filter(([, d]) => d.n >= 50)
      .map(([tipo, d]) => ({
        tipo,
        n: d.n,
        mediana_espera: roundTo(quantileFromHist(d.hp, cube.plazo_edges, 0.5), 1),
        pct_mas_60d: roundTo((100.0 * d.gt60) / d.n, 1),
        mediana_duracion: roundTo(quantileFromHist(d.hd, cube.dur_edges, 0.5), 1),
      }))
      .sort((a, b) => b.mediana_espera - a.mediana_espera || b.n - a.n)
      .slice(0, 10);

    // Saturación 6x5
    const matrix = [];
    let maxCell = 1;
    let totalSatCount = 0;
    let col1Count = 0;
    for (let r = 0; r < 6; r++) {
      const row = [];
      for (let col = 0; col < 5; col++) {
        const val = totalSat[r * 5 + col];
        row.push(val);
        totalSatCount += val;
        if (col === 1) col1Count += val;
        if (val > maxCell) maxCell = val;
      }
      matrix.push(row);
    }

    return {
      region,
      empty: false,
      filters: { years, macros, tribunals, anio_min: anioMin, anio_max: anioMax },
      kpis: {
        total_audiencias: totalN,
        universo_total: universoTotal,
        causas_unicas: causasUnicas,
        aud_por_causa: roundTo(totalN / Math.max(causasUnicas, 1), 2),
        mediana_espera: roundTo(quantileFromHist(totalHp, cube.plazo_edges, 0.5), 1),
        p90_espera: roundTo(quantileFromHist(totalHp, cube.plazo_edges, 0.9), 1),
        pct_hasta_30d: roundTo((100.0 * totalLe30) / totalN, 1),
        pct_mas_60d: roundTo((100.0 * totalGt60) / totalN, 1),
        mediana_duracion: roundTo(quantileFromHist(totalHd, cube.dur_edges, 0.5), 1),
        pct_videoconferencia: roundTo((100.0 * totalVc) / totalN, 1),
      },
      evolucion_anual: evolucionAnual,
      ranking_tribunales: rankingTribunales,
      tramos_sla: tramosSla,
      tipos_audiencia: tiposAudiencia,
      saturacion: {
        dias: cube.dias,
        bloques: cube.bloques,
        matrix,
        max_cell: maxCell,
        pct_manana_central: roundTo((100.0 * col1Count) / Math.max(totalSatCount, 1), 1),
      },
    };
  }

  // =========================================================================
  // 2. MOTOR ML CLIENT-SIDE + LUNDBERG TREESHAP (`/api/catalogs` & `/api/predict`)
  // =========================================================================
  function parseXgbBooster(xgbRaw) {
    const learner = xgbRaw.learner;
    const rawBs = String(learner.learner_model_param.base_score || "0.5").replace(/[\[\]\s]/g, "");
    const p0 = clipProb(parseFloat(rawBs));
    const baseMargin = Math.log(p0 / (1.0 - p0));

    const treesRaw = learner.gradient_booster.model.trees;
    const trees = treesRaw.map((t) => {
      const nNodes = t.left_children.length;
      const left = Int32Array.from(t.left_children);
      const right = Int32Array.from(t.right_children);
      const split = Int32Array.from(t.split_indices);
      const defLeft = Uint8Array.from(t.default_left);
      const cond = Float32Array.from(t.split_conditions);
      const weights = Float64Array.from(t.base_weights);
      const hess = t.sum_hessian ? Float64Array.from(t.sum_hessian) : null;
      return { nNodes, left, right, split, defLeft, cond, weights, hess };
    });

    return { baseMargin, trees };
  }

  function parseRfBinary(buf) {
    const dv = new DataView(buf);
    const nTrees = dv.getUint32(0, true);
    const maxNodes = dv.getUint32(4, true);
    const N = nTrees * maxNodes;
    let off = 8;
    const cl = new Int16Array(buf, off, N); off += 2 * N;
    const cr = new Int16Array(buf, off, N); off += 2 * N;
    const feat = new Int16Array(buf, off, N); off += 2 * N;
    // Copia alineada para evitar RangeError cuando N es impar
    const thr = new Float32Array(buf.slice(off, off + 4 * N)); off += 4 * N;
    const prob1U16 = new Uint16Array(buf, off, N);
    return { nTrees, maxNodes, cl, cr, feat, thr, prob1U16 };
  }

  async function loadMlEngine(region) {
    const reg = region === "rm" ? "rm" : "valpo";
    if (!engineCache.has(reg)) {
      engineCache.set(
        reg,
        Promise.all([
          fetchCachedJson(`/data/ml_${reg}.json`),
          fetchCachedJson(`/data/xgb_${reg}.json`),
          fetchCachedBuffer(`/data/rf_${reg}.bin`),
        ]).then(([mlJson, xgbRaw, rfBuf]) => ({
          catalogsPayload: mlJson.catalogs_payload,
          meta: mlJson.meta,
          xgb: parseXgbBooster(xgbRaw),
          rf: parseRfBinary(rfBuf),
        }))
      );
    }
    return engineCache.get(reg);
  }

  function buildCausalRow(req, meta) {
    const tribunal = req.tribunal;
    const tipoAudiencia = req.tipo_audiencia;
    const tipoProcedimiento = req.tipo_procedimiento;
    const macroMateria = req.macro_materia;
    const vc = parseInt(req.videoconferencia || 0, 10) ? 1 : 0;
    const orden = Math.max(1, parseInt(req.orden_audiencia || 1, 10));
    const diasIng = Math.max(0, parseInt(req.dias_desde_ingreso || 0, 10));
    const mes = Math.min(12, Math.max(1, parseInt(req.mes_solicitud || 1, 10)));

    const tState = meta.latest_tribunal_state[tribunal] || meta.default_tribunal_state;
    const pState = meta.latest_pair_state[`${tribunal}|||${tipoAudiencia}`] || {
      PAR_TASA_SEV_REAL_60D: tState.TASA_SEV_REALIZADA_60D_TRIB,
      PAR_TASA_SLA30_REAL_60D: tState.TASA_SLA30_REAL_60D_TRIB,
      PAR_PLAZO_MEDIO_REAL_60D: tState.PLAZO_MEDIO_REALIZADO_60D_TRIB,
      PAR_TASA_SEV_REAL_30D: tState.TASA_SEV_REAL_30D_TRIB,
    };
    const tpState = (meta.latest_trib_proc_state || {})[`${tribunal}|||${tipoProcedimiento}`] || {
      TRIB_PROC_TASA_SEV_60D: tState.TASA_SEV_REALIZADA_60D_TRIB,
      TRIB_PROC_PLAZO_MEDIO_60D: tState.PLAZO_MEDIO_REALIZADO_60D_TRIB,
    };
    let c3State = (meta.latest_cell3_state || {})[`${tribunal}|||${tipoAudiencia}|||${tipoProcedimiento}`];
    if (!c3State) {
      const baseSev = 0.5 * Number(pState.PAR_TASA_SEV_REAL_60D) + 0.5 * Number(tpState.TRIB_PROC_TASA_SEV_60D);
      const basePlz = 0.5 * Number(pState.PAR_PLAZO_MEDIO_REAL_60D) + 0.5 * Number(tpState.TRIB_PROC_PLAZO_MEDIO_60D);
      c3State = {
        CELL3_TASA_SEV_180D: baseSev,
        CELL3_PLAZO_MEDIO_180D: basePlz,
        CELL3_TASA_SEV_60D: baseSev,
        CELL3_TASA_SLA30_60D: Number(pState.PAR_TASA_SLA30_REAL_60D),
        CELL3_PLAZO_MEDIO_60D: basePlz,
        CELL3_TASA_SEV_30D: baseSev,
      };
    }

    const prefRit = (meta.proc_to_prefijo_rit || {})[tipoProcedimiento] || "C";
    const esPrim = orden <= 1 ? 1 : 0;
    const prevAud = esPrim === 1 ? "NINGUNA" : (tipoAudiencia.includes("JUICIO") ? "AUDIENCIA PREPARATORIA" : tipoAudiencia);
    const mismoPrev = esPrim === 1 ? 0 : (prevAud === tipoAudiencia ? 1 : 0);
    const diasPrevProg = esPrim === 1 ? -1.0 : Math.max(15, Math.min(Math.floor(diasIng / Math.max(orden - 1, 1)), 90));
    const plazoPrev = esPrim === 1 ? -1.0 : Number(tState.PLAZO_MEDIO_REALIZADO_60D_TRIB);

    const doy = DOY_BY_MONTH_2025[mes];
    const cruzaFeb = mes === 1 || mes === 2 || mes === 12 ? 1 : 0;

    return {
      TRIBUNAL_CORTO: tribunal,
      TIPO_AUDIENCIA: tipoAudiencia,
      TIPO_PROCEDIMIENTO: tipoProcedimiento,
      MACRO_MATERIA: macroMateria,
      VIDEOCONFERENCIA_INT: vc,
      ORDEN_AUDIENCIA_CAUSA: orden,
      MES_PROG: mes,
      DIA_SEM_PROG: 1,
      PREFIJO_RIT: prefRit,
      LOG_DIAS_DESPACHO: Math.log1p(diasIng),
      ES_PRIMERA_AUDIENCIA: esPrim,
      DIAS_DESDE_PROG_PREVIA_CAUSA: diasPrevProg,
      PREV_TIPO_AUD: prevAud,
      MISMO_TIPO_AUD_PREVIA: mismoPrev,
      PLAZO_AUD_PREVIA_CAUSA: plazoPrev,
      SIN_DOY: Math.sin((2.0 * Math.PI * doy) / 365.25),
      COS_DOY: Math.cos((2.0 * Math.PI * doy) / 365.25),
      DIA_MES_PROG: 15,
      CRUZA_FERIADO_FEBRERO: cruzaFeb,
      PROG_30D_TRIB: Number(tState.PROG_30D_TRIB),
      JUICIOS_30D_TRIB: Number(tState.JUICIOS_30D_TRIB),
      RATIO_PRESION_30D_TRIB: Number(tState.RATIO_PRESION_30D_TRIB),
      TASA_SEV_REALIZADA_60D_TRIB: Number(tState.TASA_SEV_REALIZADA_60D_TRIB),
      TASA_SLA30_REAL_60D_TRIB: Number(tState.TASA_SLA30_REAL_60D_TRIB),
      PLAZO_MEDIO_REALIZADO_60D_TRIB: Number(tState.PLAZO_MEDIO_REALIZADO_60D_TRIB),
      TASA_SEV_REAL_30D_TRIB: Number(tState.TASA_SEV_REAL_30D_TRIB),
      PAR_TASA_SEV_REAL_60D: Number(pState.PAR_TASA_SEV_REAL_60D),
      PAR_TASA_SLA30_REAL_60D: Number(pState.PAR_TASA_SLA30_REAL_60D),
      PAR_PLAZO_MEDIO_REAL_60D: Number(pState.PAR_PLAZO_MEDIO_REAL_60D),
      PAR_TASA_SEV_REAL_30D: Number(pState.PAR_TASA_SEV_REAL_30D),
      TRIB_PROC_TASA_SEV_60D: Number(tpState.TRIB_PROC_TASA_SEV_60D),
      TRIB_PROC_PLAZO_MEDIO_60D: Number(tpState.TRIB_PROC_PLAZO_MEDIO_60D),
      CELL3_TASA_SEV_180D: Number(c3State.CELL3_TASA_SEV_180D),
      CELL3_PLAZO_MEDIO_180D: Number(c3State.CELL3_PLAZO_MEDIO_180D),
      CELL3_TASA_SEV_60D: Number(c3State.CELL3_TASA_SEV_60D),
      CELL3_TASA_SLA30_60D: Number(c3State.CELL3_TASA_SLA30_60D),
      CELL3_PLAZO_MEDIO_60D: Number(c3State.CELL3_PLAZO_MEDIO_60D),
      CELL3_TASA_SEV_30D: Number(c3State.CELL3_TASA_SEV_30D),
      RATIO_INFLOW_OUTFLOW_30D: Number(tState.RATIO_INFLOW_OUTFLOW_30D || 1.0),
    };
  }

  function encodeFeatureVector(row, meta) {
    const out = new Float32Array(meta.all_feature_names.length);
    let idx = 0;
    for (let ci = 0; ci < meta.cat_cols.length; ci++) {
      const valStr = String(row[meta.cat_cols[ci]]);
      const cats = meta.ohe_categories[ci];
      for (let k = 0; k < cats.length; k++) {
        out[idx++] = String(cats[k]) === valStr ? 1.0 : 0.0;
      }
    }
    for (let ni = 0; ni < meta.num_cols.length; ni++) {
      const col = meta.num_cols[ni];
      const v = Number(row[col]);
      out[idx++] = Number.isFinite(v) ? Math.fround(v) : 0.0;
    }
    return out;
  }

  function scoreXgbMargin(xgbModel, xVec) {
    let margin = xgbModel.baseMargin;
    const trees = xgbModel.trees;
    for (let t = 0; t < trees.length; t++) {
      const tr = trees[t];
      let node = 0;
      while (tr.left[node] >= 0) {
        const f = tr.split[node];
        const xv = xVec[f];
        if (Number.isNaN(xv)) {
          node = tr.defLeft[node] ? tr.left[node] : tr.right[node];
        } else {
          node = xv < tr.cond[node] ? tr.left[node] : tr.right[node];
        }
      }
      margin += tr.weights[node];
    }
    return margin;
  }

  // Algoritmo TreeSHAP (Lundberg et al., 2020 - Path-Dependent exact TreeSHAP)
  // `path` tiene longitud `m` (índice 0 es raíz dummy con w inicial 1.0; índices 1..m-1 son features).
  function extendPath(path, m, pZ, pO, feat) {
    const next = new Array(m + 1);
    for (let i = 0; i < m; i++) {
      next[i] = { feat: path[i].feat, z: path[i].z, o: path[i].o, w: path[i].w };
    }
    next[m] = { feat, z: pZ, o: pO, w: m === 0 ? 1.0 : 0.0 };
    const denom = m + 1;
    for (let i = m - 1; i >= 0; i--) {
      next[i + 1].w += (pO * next[i].w * (i + 1)) / denom;
      next[i].w = (pZ * next[i].w * (m - i)) / denom;
    }
    return next;
  }

  function unwindPath(path, m, idx) {
    const out = new Array(m - 1);
    for (let i = 0; i < m - 1; i++) {
      out[i] = { feat: path[i].feat, z: path[i].z, o: path[i].o, w: 0.0 };
    }
    const pO = path[idx].o;
    const pZ = path[idx].z;
    let n = path[m - 1].w;
    if (pO !== 0) {
      for (let i = m - 2; i >= 0; i--) {
        const tmp = path[i].w;
        out[i].w = (n * m) / ((i + 1) * pO);
        n = tmp - out[i].w * pZ * ((m - 1 - i) / m);
      }
    } else {
      for (let i = m - 2; i >= 0; i--) {
        out[i].w = (path[i].w * m) / (pZ * (m - 1 - i));
      }
    }
    for (let i = idx; i < m - 1; i++) {
      out[i].feat = path[i + 1].feat;
      out[i].z = path[i + 1].z;
      out[i].o = path[i + 1].o;
    }
    return out;
  }

  function unwoundSum(path, m, idx) {
    let total = 0.0;
    const pO = path[idx].o;
    const pZ = path[idx].z;
    let n = path[m - 1].w;
    if (pO !== 0) {
      for (let i = m - 2; i >= 0; i--) {
        const tmp = (n * m) / ((i + 1) * pO);
        total += tmp;
        n = path[i].w - tmp * pZ * ((m - 1 - i) / m);
      }
    } else {
      for (let i = m - 2; i >= 0; i--) {
        total += (path[i].w * m) / (pZ * (m - 1 - i));
      }
    }
    return total;
  }

  function computeXgbTreeShap(xgbModel, xVec, nFeatures) {
    const phi = new Float64Array(nFeatures);
    const trees = xgbModel.trees;

    for (let t = 0; t < trees.length; t++) {
      const tr = trees[t];
      const hasHess = Boolean(tr.hess);

      function recurse(node, path, mLen, pZ, pO, pFeat) {
        const curPath = extendPath(path, mLen, pZ, pO, pFeat);
        const curLen = mLen + 1;

        const l = tr.left[node];
        if (l < 0) {
          const val = tr.weights[node];
          for (let i = 1; i < curLen; i++) {
            const wSum = unwoundSum(curPath, curLen, i);
            phi[curPath[i].feat] += wSum * (curPath[i].o - curPath[i].z) * val;
          }
          return;
        }

        const r = tr.right[node];
        const f = tr.split[node];
        const xv = xVec[f];
        const hot = Number.isNaN(xv)
          ? (tr.defLeft[node] ? l : r)
          : (xv < tr.cond[node] ? l : r);
        const cold = hot === l ? r : l;

        const wNode = hasHess ? Math.max(tr.hess[node], 1e-12) : 1.0;
        const wHot = hasHess ? tr.hess[hot] : 0.5;
        const wCold = hasHess ? tr.hess[cold] : 0.5;

        let nextPath = curPath;
        let nextLen = curLen;
        let inZ = 1.0;
        let inO = 1.0;
        let kIdx = -1;
        for (let i = 1; i < curLen; i++) {
          if (curPath[i].feat === f) {
            kIdx = i;
            break;
          }
        }
        if (kIdx >= 0) {
          inZ = curPath[kIdx].z;
          inO = curPath[kIdx].o;
          nextPath = unwindPath(curPath, curLen, kIdx);
          nextLen = curLen - 1;
        }

        recurse(hot, nextPath, nextLen, (inZ * wHot) / wNode, inO, f);
        recurse(cold, nextPath, nextLen, (inZ * wCold) / wNode, 0.0, f);
      }

      recurse(0, [], 0, 1.0, 1.0, -1);
    }
    return phi;
  }

  function scoreRfProbability(rfModel, xVec) {
    const { nTrees, maxNodes, cl, cr, feat, thr, prob1U16 } = rfModel;
    let sum = 0.0;
    for (let t = 0; t < nTrees; t++) {
      const base = t * maxNodes;
      let node = 0;
      while (true) {
        const f = feat[base + node];
        if (f < 0) break;
        node = xVec[f] <= thr[base + node] ? cl[base + node] : cr[base + node];
      }
      sum += prob1U16[base + node] / 65535.0;
    }
    return sum / nTrees;
  }

  function humanizeShapDriver(rawCol, req) {
    const trib = req.tribunal;
    const aud = formatEsTitle(req.tipo_audiencia);
    const proc = formatEsTitle(req.tipo_procedimiento);
    const mes = parseInt(req.mes_solicitud, 10);
    const mod = parseInt(req.videoconferencia, 10) ? "Telemática / Videoconferencia" : "Presencial";
    const mapa = {
      CELL3_PLAZO_MEDIO_60D: `Tiempo promedio real de espera en los últimos 60 días para ${aud} en ${trib}`,
      CELL3_PLAZO_MEDIO_180D: "Plazo medio semestral observado en esta sala y procedimiento",
      CELL3_TASA_SEV_60D: `Carga reciente (últimos 60 días) de ${trib} en ${aud} (${proc})`,
      CELL3_TASA_SEV_180D: "Tendencia semestral de congestión del juzgado en esta materia",
      CELL3_TASA_SEV_30D: `Congestión inmediata del último mes en ${trib}`,
      CELL3_TASA_SLA30_60D: "Frecuencia reciente con que el juzgado supera el plazo legal de 30 días (Ley N° 19.968)",
      PAR_PLAZO_MEDIO_REAL_60D: `Demora media reciente en ${aud} dentro del tribunal`,
      PAR_TASA_SEV_REAL_60D: `Nivel de saturación reciente en ${trib} para ${aud}`,
      PAR_TASA_SEV_REAL_30D: `Presión del último mes para ${aud}`,
      PAR_TASA_SLA30_REAL_60D: "Proporción de audiencias sobre 30 días en este juzgado",
      PLAZO_MEDIO_REALIZADO_60D_TRIB: `Tiempo promedio general de respuesta de ${trib}`,
      TASA_SEV_REALIZADA_60D_TRIB: "Nivel general de saturación del juzgado en los últimos 60 días",
      TASA_SEV_REAL_30D_TRIB: "Presión general del tribunal durante los últimos 30 días",
      TRIB_PROC_PLAZO_MEDIO_60D: `Plazo medio reciente para causas ${proc} en este juzgado`,
      TRIB_PROC_TASA_SEV_60D: `Carga reciente de causas ${proc} en ${trib}`,
      RATIO_INFLOW_OUTFLOW_30D: "Balance entre nuevas audiencias programadas y audiencias realizadas en sala",
      RATIO_PRESION_30D_TRIB: "Ritmo actual de ingreso de solicitudes frente al promedio anual del tribunal",
      PROG_30D_TRIB: `Volumen total de audiencias agendadas en el último mes en ${trib}`,
      JUICIOS_30D_TRIB: `Cantidad de juicios agendados que compiten por bloque de sala en ${trib}`,
      SIN_DOY: `Ciclo estacional anual de la agenda judicial (Mes ${mes})`,
      COS_DOY: `Ciclo estacional anual de carga de tribunales (Mes ${mes})`,
      MES_PROG: `Estacionalidad del mes de ingreso de la solicitud (Mes ${mes})`,
      DIA_MES_PROG: "Ubicación del ingreso dentro del calendario mensual",
      CRUZA_FERIADO_FEBRERO: "Proximidad o cruce de la ventana de espera con turnos de verano en febrero",
      LOG_DIAS_DESPACHO: `Antigüedad acumulada de la causa desde el ingreso (${req.dias_desde_ingreso} días)`,
      ORDEN_AUDIENCIA_CAUSA: `Instancia procesal de la solicitud (audiencia N° ${req.orden_audiencia} de la causa)`,
      ES_PRIMERA_AUDIENCIA: "Tratarse de primera comparecencia o audiencia posterior dentro del expediente",
      DIAS_DESDE_PROG_PREVIA_CAUSA: "Tiempo transcurrido desde la audiencia anterior de esta misma causa",
      PLAZO_AUD_PREVIA_CAUSA: "Espera registrada en la audiencia previa de la causa",
      MISMO_TIPO_AUD_PREVIA: "Reprogramación o continuación del mismo tipo de audiencia",
      PREV_TIPO_AUD: "Historial procesal previo de la causa",
      TIPO_AUDIENCIA: `Tipo de audiencia solicitada (${aud})`,
      TIPO_PROCEDIMIENTO: `Naturaleza del procedimiento (${proc})`,
      MACRO_MATERIA: `Grupo de materia jurídica (${req.macro_materia})`,
      TRIBUNAL_CORTO: `Capacidad instalada y dotación estructural de ${trib}`,
      VIDEOCONFERENCIA_INT: `Modalidad de comparecencia elegida (${mod})`,
      PREFIJO_RIT: "Clasificación administrativa de la causa (RIT)",
    };
    return mapa[rawCol] || rawCol;
  }

  function lookupEmpiricalStats(req, meta) {
    const pairKey = `${req.tribunal}|||${req.tipo_audiencia}`;
    const empPair = (meta.empirical_pair || {})[pairKey];
    const empTrib = (meta.empirical_tribunal || {})[req.tribunal];
    const emp = empPair || empTrib || { p25: 15, mediana: 30, p75: 55, p90: 85, n: 0 };

    const tramoMap = meta.tramo_probs_2425 || {};
    const exactKey = `${req.tribunal}|||${req.tipo_procedimiento}|||${req.tipo_audiencia}`;
    let probs = tramoMap[exactKey];

    if (!probs) {
      // Fallback promedio por par tribunal + audiencia o por tipo de audiencia
      const matches = [];
      const prefix = `${req.tribunal}|||`;
      const suffix = `|||${req.tipo_audiencia}`;
      for (const [k, v] of Object.entries(tramoMap)) {
        if (k.startsWith(prefix) && k.endsWith(suffix)) matches.push(v);
      }
      if (matches.length === 0) {
        for (const [k, v] of Object.entries(tramoMap)) {
          if (k.endsWith(suffix)) matches.push(v);
        }
      }
      if (matches.length > 0) {
        const s = [0, 0, 0];
        for (const m of matches) {
          s[0] += m[0]; s[1] += m[1]; s[2] += m[2];
        }
        probs = [s[0] / matches.length, s[1] / matches.length, s[2] / matches.length];
      } else {
        probs = [0.30, 0.25, 0.45];
      }
    }

    return {
      rango_dias: {
        p25: Math.round(emp.p25),
        mediana: Math.round(emp.mediana),
        p75: Math.round(emp.p75),
        p90: Math.round(emp.p90),
        n_observaciones: Math.round(emp.n || 0),
      },
      tramos_sla: {
        rapido_15d: roundTo(probs[0] * 100.0, 1),
        estandar_30d: roundTo(probs[1] * 100.0, 1),
        sobre_30d: roundTo(probs[2] * 100.0, 1),
      },
    };
  }

  async function handlePredict(rawBody) {
    const req = JSON.parse(rawBody || "{}");
    const reg = req.region === "rm" ? "rm" : "valpo";
    const engine = await loadMlEngine(reg);
    const { meta, xgb, rf } = engine;

    const row = buildCausalRow(req, meta);
    const xVec = encodeFeatureVector(row, meta);

    // 1. Probabilidades por modelo
    const marginXgb = scoreXgbMargin(xgb, xVec);
    const pXgb = expit(marginXgb);
    const pRf = scoreRfProbability(rf, xVec);

    const bw = meta.portable_blend_weights || { xgb: 1.0, rf: 0.0 };
    const pRaw = expit(Number(bw.xgb || 0) * logit(pXgb) + Number(bw.rf || 0) * logit(pRf));

    // 2. Calibración Saerens Prior-Shift + Temperatura
    const cal = meta.calibrator || { method: "temperature", temperature: 1.0 };
    let pFinal = pRaw;
    if (cal.method === "saerens_temperature") {
      const piDyn = Number(meta.latest_global_pi_60d || cal.pi_ref || 0.2);
      const temp = Number(cal.temperature || 1.0);
      const z =
        (logit(pRaw) + Number(cal.bias_shift || 0.0)) / temp +
        Number(cal.alpha_shift || 0.0) * (logit(piDyn) - logit(Number(cal.pi_ref || piDyn)));
      pFinal = expit(z);
    } else if (cal.method === "temperature") {
      pFinal = expit(logit(pRaw) / Number(cal.temperature || 1.0));
    }

    // 3. Clasificación semáforo
    const tauGreen = Number(meta.tau_green || 0.20);
    const tauOpt = Number(meta.tau_opt || 0.35);
    let etiqueta, tier, resumenCorto, explicacion;
    const pPct = roundTo(pFinal * 100.0, 1);

    if (pFinal >= tauOpt) {
      etiqueta = "Demora Alta";
      tier = "alta";
      resumenCorto = "Alta probabilidad de superar los 60 días hábiles de espera (>2× el SLA legal).";
      explicacion =
        `El caso supera el umbral crítico de la jurisdicción (${Math.round(tauOpt * 100)}%), ` +
        `obteniendo un ${pPct}% de probabilidad calibrada de superar los 60 días hábiles L–S. ` +
        `Esto duplica el plazo legal ordinario de 30 días establecido en la Ley N° 19.968.`;
    } else if (pFinal >= tauGreen) {
      etiqueta = "Demora Media";
      tier = "media";
      resumenCorto = "Riesgo intermedio: posible superación del plazo legal de 30 días.";
      explicacion =
        `Con un ${pPct}% de riesgo severo (entre ${Math.round(tauGreen * 100)}% y ${Math.round(tauOpt * 100)}%), ` +
        `es probable que la audiencia tarde entre 30 y 60 días hábiles L–S según la congestión de agenda.`;
    } else {
      etiqueta = "Demora Baja";
      tier = "baja";
      resumenCorto = "Trámite fluido: alta probabilidad de agendamiento dentro del SLA legal.";
      explicacion =
        `El caso se ubica bajo el umbral verde (${Math.round(tauGreen * 100)}%) con solo ${pPct}% ` +
        `de probabilidad de demora severa, lo que anticipa agenda rápida dentro del estándar legal.`;
    }

    // 4. TreeSHAP agrupado por variable causal original
    const phi = computeXgbTreeShap(xgb, xVec, meta.all_feature_names.length);
    const groupedShap = new Map();
    const rawMap = meta.feature_to_raw_col;
    for (let j = 0; j < phi.length; j++) {
      const rc = rawMap[j];
      groupedShap.set(rc, (groupedShap.get(rc) || 0.0) + phi[j]);
    }
    const top5 = Array.from(groupedShap.entries())
      .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
      .slice(0, 5);

    const factoresClave = top5.map(([rc, val]) => ({
      factor: humanizeShapDriver(rc, req),
      direccion: val >= 0 ? "aumenta" : "reduce",
      impacto_abs: roundTo(Math.abs(val), 3),
      texto_impacto: val >= 0 ? "Aumenta el tiempo de espera" : "Reduce el tiempo de espera",
    }));

    // 5. Acciones recomendadas contextuales
    const acciones = [];
    if (tier === "alta") {
      acciones.push("Solicitar alimentos provisorios o medidas cautelares desde el primer escrito para evitar perjuicio durante la espera.");
      acciones.push("Evitar tarifa plana rígida: estructurar honorarios por hitos procesales o etapa de comparecencia.");
      acciones.push("Si existe competencia territorial alternativa legítima (domicilio del alimentario/demandado), evaluar otro juzgado con menor carga.");
    } else if (tier === "media") {
      acciones.push("Ingresar prueba documental anticipada y minutas claras antes de la audiencia para evitar suspensiones que sumen otro ciclo de espera.");
      acciones.push("Informar al cliente una expectativa realista de 4 a 9 semanas corridas antes de la comparecencia en sala.");
    } else {
      acciones.push("Tramitación ordinaria compatible con tarifa estándar y cronograma regular.");
      acciones.push("Preparar minuta de conciliación y prueba con anticipación, dada la cercanía probable de la sala.");
      acciones.push("Considerar únicamente contingencias externas posteriores al agendamiento (ej. notificaciones pendientes).");
    }
    if (parseInt(req.videoconferencia, 10) === 0 && tier !== "baja") {
      acciones.push("Evaluar comparecencia por videoconferencia (telemática) conforme a la Ley N° 21.394 para mitigar riesgo de reprogramación por inasistencia.");
    }

    const emp = lookupEmpiricalStats(req, meta);

    return {
      etiqueta,
      tier,
      probabilidad_severa: roundTo(pFinal, 4),
      probabilidad_pct: pPct,
      thresholds: { tau_green: tauGreen, tau_opt: tauOpt },
      rango_dias: emp.rango_dias,
      tramos_sla: emp.tramos_sla,
      resumen_corto: resumenCorto,
      explicacion_etiqueta: explicacion,
      factores_clave: factoresClave,
      acciones_recomendadas: acciones,
    };
  }

  // =========================================================================
  // 3. INTERCEPTOR TRANSPARENTE DE `window.fetch`
  // =========================================================================
  window.fetch = async function (input, init) {
    const rawUrl = typeof input === "string" ? input : (input && input.url) || "";
    let urlObj;
    try {
      urlObj = new URL(rawUrl, window.location.origin);
    } catch (_) {
      return nativeFetch(input, init);
    }

    if (urlObj.origin !== window.location.origin || !urlObj.pathname.startsWith("/api/")) {
      return nativeFetch(input, init);
    }

    try {
      const path = urlObj.pathname;
      const params = urlObj.searchParams;

      if (path === "/api/bi/regions") {
        const bsc = await fetchCachedJson("/data/bsc.json");
        return jsonResponse({ regions: Object.keys(bsc) });
      }
      if (path === "/api/bi/overview") {
        return jsonResponse(await handleBiOverview(params));
      }
      if (path === "/api/bsc") {
        const all = await fetchCachedJson("/data/bsc.json");
        const reg = params.get("region") in all ? params.get("region") : "valpo";
        return jsonResponse(all[reg]);
      }
      if (path === "/api/model-audit") {
        const all = await fetchCachedJson("/data/model_audit.json");
        const reg = params.get("region") === "rm" ? "rm" : "valpo";
        return jsonResponse(all[reg]);
      }
      if (path === "/api/catalogs") {
        const reg = params.get("region") === "rm" ? "rm" : "valpo";
        const engine = await loadMlEngine(reg);
        return jsonResponse(engine.catalogsPayload);
      }
      if (path === "/api/predict") {
        const bodyText = init && init.body ? String(init.body) : "{}";
        return jsonResponse(await handlePredict(bodyText));
      }
      return jsonResponse({ detail: `Endpoint estático no implementado: ${path}` }, 404);
    } catch (err) {
      console.error("[LexPlazo Static Runtime]", err);
      return jsonResponse({ detail: String(err && err.message ? err.message : err) }, 500);
    }
  };
})();
