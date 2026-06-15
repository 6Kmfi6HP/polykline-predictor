let chart;

function pct(v, digits = 1) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return '-';
  return `${(Number(v) * 100).toFixed(digits)}%`;
}


function money(v) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return '-';
  const n = Number(v);
  const digits = n >= 100 ? 2 : n >= 1 ? 4 : 6;
  return `$${n.toLocaleString(undefined, { maximumFractionDigits: digits, minimumFractionDigits: Math.min(2, digits) })}`;
}

function signedPct(v, digits = 3) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return '-';
  const n = Number(v) * 100;
  return `${n >= 0 ? '+' : ''}${n.toFixed(digits)}%`;
}

function hasValue(v) {
  return v !== null && v !== undefined && Number.isFinite(Number(v));
}

function clamp01(v) {
  if (!hasValue(v)) return null;
  const n = Number(v);
  return Math.max(0, Math.min(1, n));
}

function directionFromProb(p) {
  if (p >= 0.56) return { label: '看涨', cls: 'up', word: '上涨' };
  if (p <= 0.44) return { label: '看跌', cls: 'down', word: '下跌' };
  return { label: '震荡/不确定', cls: 'neutral', word: '震荡' };
}

function confidenceLabel(c) {
  if (c >= 0.7) return '高';
  if (c >= 0.58) return '中等';
  return '低';
}

async function getJson(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

function setText(id, text) {
  const el = document.getElementById(id);
  if (el) el.textContent = text;
}

function setClass(el, base, cls) {
  if (el) el.className = `${base} ${cls}`;
}

function updateHorizon(prefix, prob, ret, price, bars) {
  const dir = directionFromProb(prob);
  setText(`${prefix}Badge`, dir.label);
  setClass(document.getElementById(`${prefix}Badge`), 'badge', dir.cls);
  setText(`${prefix}Prob`, pct(prob));
  setText(`${prefix}Return`, signedPct(ret));
  setText(`${prefix}Price`, money(price));
  const meter = document.getElementById(`${prefix}Meter`);
  if (meter) {
    meter.style.width = `${clamp01(prob) * 100}%`;
    meter.className = dir.cls;
  }
  setText(`${prefix}Text`, `含义：模型认为未来 ${bars} 根 K 线更可能${dir.word}，UP 概率为 ${pct(prob)}。`);
}

function buildPlainSummary(p) {
  const d1 = directionFromProb(p.prob_up_1);
  const d3 = directionFromProb(p.prob_up_3);
  const d5 = directionFromProb(p.prob_up_5);
  const agree = p.pm_up_prob === null || p.pm_up_prob === undefined
    ? '暂无 Polymarket 对照数据。'
    : (Math.sign(p.prob_up_1 - 0.5) === Math.sign(p.pm_up_prob - 0.5)
      ? `Polymarket 也偏向同一方向，UP 概率 ${pct(p.pm_up_prob)}。`
      : `Polymarket 与模型出现分歧，PM UP 概率 ${pct(p.pm_up_prob)}，需要谨慎。`);
  return `当前 ${p.asset}/${p.interval} 的主判断：下一根 K 线偏${d1.word}，3 根偏${d3.word}，5 根偏${d5.word}。模型置信度为${confidenceLabel(Number(p.confidence || 0))}。${agree}`;
}

function updateVerdict(p) {
  const dir = directionFromProb(p.prob_up_1);
  const verdict = document.getElementById('mainVerdict');
  setClass(verdict, 'verdict', dir.cls);
  verdict.textContent = `${p.asset} 下一根 ${p.interval} K 线：${dir.label}`;
  setText('plainSummary', buildPlainSummary(p));
  setText('pairLabel', `${p.asset} / ${p.interval}`);
  setText('predTime', p.ts ? new Date(p.ts).toLocaleString() : '-');
  setText('confidencePill', `${pct(p.confidence)}（${confidenceLabel(Number(p.confidence || 0))}）`);
  setText('latestPrice', money(p.latest_price));
  setText('dataStatus', p.data_status || 'ok');
  setText('modelVersion', p.model_version || '-');
}

function updateComparison(p) {
  const model = clamp01(p.prob_up_1);
  const pm = clamp01(p.pm_up_prob);
  const hasPm = pm !== null;
  const edge = hasValue(p.pm_edge) ? Number(p.pm_edge) : null;

  document.getElementById('modelBar').style.width = `${(model ?? 0) * 100}%`;
  document.getElementById('pmBar').style.width = hasPm ? `${pm * 100}%` : '0%';
  document.getElementById('edgeBar').style.width = edge !== null ? `${Math.min(1, Math.abs(edge) * 2) * 100}%` : '0%';
  setText('modelBarText', pct(model));
  setText('pmBarText', hasPm ? pct(pm) : '暂无');
  setText('edgeBarText', edge !== null ? signedPct(edge, 1) : '暂无');

  const box = document.getElementById('signalStatus');
  let cls = 'status';
  let text = '';
  const strongModel = model !== null && Math.abs(model - 0.5) >= 0.08;

  if (!hasPm) {
    cls += ' warn';
    text = '当前没有匹配到 BTC/ETH/SOL/XRP 的 5m/15m 短期 Polymarket Up/Down 市场，所以 Polymarket UP 和 PM Edge 暂无数据。这里不是 0%，只是没有可用的预测市场价格；当前页面主要显示 Binance K 线 + Futures + 模型预测。';
  } else {
    const sameSide = Math.sign(model - 0.5) === Math.sign(pm - 0.5);
    const strongPm = Math.abs(pm - 0.5) >= 0.08;
    if (sameSide && strongModel && strongPm) {
      cls += ' good';
      text = `信号较清晰：模型和 Polymarket 都偏向${model >= 0.5 ? '上涨' : '下跌'}。这不是下单建议，但说明两个信息源方向一致，适合进入观察名单。`;
    } else if (!sameSide && (strongModel || strongPm)) {
      cls += ' warn';
      text = '信号有分歧：模型和 Polymarket 方向不一致。此时更适合等待下一根 K 线确认，或者降低仓位/只做研究记录。';
    } else {
      cls += ' warn';
      text = '信号不强：概率接近 50%，方向优势不足。此时最有价值的是继续观察，而不是强行解释。';
    }
  }
  box.className = cls;
  box.textContent = text;
}



function eventSeverityClass(severity) {
  const s = String(severity || '').toLowerCase();
  if (s === 'error' || s === 'critical') return 'error';
  if (s === 'warn' || s === 'warning') return 'warn';
  return '';
}

function shortMessage(message, maxLen = 280) {
  const text = String(message || '-');
  return text.length > maxLen ? `${text.slice(0, maxLen)}…` : text;
}

async function updateQualityEvents() {
  const box = document.getElementById('qualityEvents');
  if (!box) return;
  try {
    const events = await getJson('/api/data-quality/events?limit=8');
    if (!events.length) {
      box.innerHTML = '<div class="status good">暂无数据质量事件。后台采集、训练和预测没有记录异常。</div>';
      return;
    }
    box.innerHTML = events.map(e => {
      const cls = eventSeverityClass(e.severity);
      const when = e.ts ? new Date(Number(e.ts) * 1000).toLocaleString() : '-';
      const scope = [e.asset, e.interval].filter(Boolean).join(' / ') || 'global';
      return `<div class="event-item ${cls}">
        <div class="event-head"><span>${e.source || '-'}</span><span>${String(e.severity || '-').toUpperCase()}</span></div>
        <div class="event-meta">${scope} · ${when}</div>
        <div class="event-msg">${shortMessage(e.message)}</div>
      </div>`;
    }).join('');
  } catch (err) {
    box.innerHTML = `<div class="status warn">数据质量事件读取失败：${String(err.message || err)}</div>`;
  }
}

function workerFreshness(w) {
  if (!w || w.age_seconds === null || w.age_seconds === undefined) return { pct: 0, label: '无心跳', cls: 'down' };
  const age = Number(w.age_seconds);
  const staleAfter = Number(w.stale_after_seconds || 600);
  const pctVal = Math.max(0, Math.min(1, 1 - age / Math.max(1, staleAfter)));
  const health = w.health_status || (w.is_stale ? 'stale' : w.status || '-');
  let cls = 'up';
  if (health === 'stale' || health === 'error' || health === 'missing') cls = 'down';
  else if (health === 'degraded' || health === 'disabled') cls = 'neutral';
  const label = `${health} / ${w.status || '-'} / ${age}s`;
  return { pct: pctVal, label, cls };
}

function updateWorkerRow(name, worker) {
  const fresh = workerFreshness(worker);
  const bar = document.getElementById(`${name}WorkerBar`);
  if (bar) {
    bar.style.width = `${fresh.pct * 100}%`;
    bar.className = fresh.cls;
  }
  setText(`${name}WorkerText`, fresh.label);
}

function latestTrainingRun(system) {
  return system?.latest_training_run || null;
}

function buildSystemStatusText(system) {
  const counts = system.counts || {};
  const predAge = system.latest_prediction_age_seconds;
  const modelCount = counts.model_registry ?? 0;
  const featureCount = counts.feature_bars ?? 0;
  const predictionCount = counts.predictions ?? 0;
  const dataOk = Boolean(system.data_available);
  const modelsOk = Boolean(system.models_available);
  const predOk = predictionCount > 0 && (predAge === null || predAge === undefined || Number(predAge) < 600);
  const workers = Object.values(system.workers || {});
  const workersOk = workers.every((w) => !['stale', 'error', 'missing'].includes(w.health_status));
  const health = dataOk && modelsOk && predOk && workersOk;
  const cls = health ? 'status good' : 'status warn';
  const staleWorkers = workers.filter((w) => ['stale', 'error', 'missing'].includes(w.health_status)).map((w) => `${w.name || 'worker'}:${w.health_status}`);
  const workerMsg = staleWorkers.length ? `，异常 worker ${staleWorkers.join(', ')}` : '';
  const msg = `数据行 ${featureCount}，模型记录 ${modelCount}，预测记录 ${predictionCount}，最新预测延迟 ${predAge ?? '-'} 秒${workerMsg}。`;
  return { cls, msg: health ? `后台闭环正常：${msg}` : `后台闭环需要观察：${msg}` };
}

async function updateSystemPanel() {
  try {
    const system = await getJson('/api/system/status');
    const workers = system.workers || {};
    updateWorkerRow('data', workers['data-worker']);
    updateWorkerRow('trainer', workers.trainer);
    updateWorkerRow('predictor', workers.predictor);
    const status = buildSystemStatusText(system);
    const box = document.getElementById('systemStatus');
    if (box) {
      box.className = status.cls;
      box.textContent = status.msg;
    }
    const trainerPhase = workers.trainer?.details?.phase;
    const trainerTarget = workers.trainer?.details?.target;
    const trainerAsset = workers.trainer?.details?.asset;
    const trainerInterval = workers.trainer?.details?.interval;
    const hint = trainerPhase
      ? `训练状态：${trainerPhase}${trainerAsset ? ` / ${trainerAsset} ${trainerInterval || ''}` : ''}${trainerTarget ? ` / ${trainerTarget}` : ''}`
      : '训练状态：等待下一次 heartbeat。';
    setText('systemStatusHint', hint);
  } catch (err) {
    const box = document.getElementById('systemStatus');
    if (box) {
      box.className = 'status warn';
      box.textContent = `系统状态读取失败：${String(err.message || err)}`;
    }
  }
}

function showPredictionError(err) {
  document.getElementById('hero').innerHTML = `<div class="error"><b>没有读到最新预测。</b><br/>可能还没有运行训练/推理，或当前资产周期暂无数据。错误：${String(err.message || err)}</div>`;
}

async function refreshAll(force = true) {
  const asset = document.getElementById('asset').value;
  const interval = document.getElementById('interval').value;
  try {
    const p = await getJson(`/api/predictions/latest?asset=${asset}&interval=${interval}&refresh=${force ? 'true' : 'false'}`);
    updateVerdict(p);
    updateHorizon('h1', p.prob_up_1, p.pred_return_1, p.pred_price_1, 1);
    updateHorizon('h3', p.prob_up_3, p.pred_return_3, p.pred_price_3, 3);
    updateHorizon('h5', p.prob_up_5, p.pred_return_5, p.pred_price_5, 5);
    updateComparison(p);
  } catch (err) {
    console.error(err);
    showPredictionError(err);
  }

  try {
    const features = await getJson(`/api/features/latest?asset=${asset}&interval=${interval}`);
    setText('features', JSON.stringify(features, null, 2));
  } catch (err) {
    setText('features', String(err.message || err));
  }

  try {
    const counts = await getJson('/api/counts');
    setText('counts', JSON.stringify(counts, null, 2));
  } catch (err) {
    setText('counts', String(err.message || err));
  }

  try {
    const history = await getJson(`/api/predictions/history?asset=${asset}&interval=${interval}&limit=80`);
    drawHistory(history.reverse());
  } catch (err) {
    console.error(err);
  }

  await updateSystemPanel();
  await updateQualityEvents();
}

function drawHistory(rows) {
  const labels = rows.map(r => new Date(r.ts).toLocaleTimeString());
  const data1 = rows.map(r => r.prob_up_1);
  const data3 = rows.map(r => r.prob_up_3);
  const data5 = rows.map(r => r.prob_up_5);
  const ctx = document.getElementById('historyChart');
  if (chart) chart.destroy();
  chart = new Chart(ctx, {
    type: 'line',
    data: {
      labels,
      datasets: [
        { label: '下一根 UP 概率', data: data1, tension: 0.25 },
        { label: '3 根 UP 概率', data: data3, tension: 0.25 },
        { label: '5 根 UP 概率', data: data5, tension: 0.25 }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      plugins: { legend: { labels: { color: '#dce7fb', boxWidth: 12, usePointStyle: true } } },
      scales: {
        y: { min: 0, max: 1, ticks: { color: '#9aa8c3' }, grid: { color: 'rgba(255,255,255,.08)' } },
        x: { ticks: { color: '#9aa8c3', maxTicksLimit: window.innerWidth < 520 ? 4 : 8 }, grid: { color: 'rgba(255,255,255,.04)' } }
      }
    }
  });
}

refreshAll(false);
setInterval(() => refreshAll(false), 30000);
