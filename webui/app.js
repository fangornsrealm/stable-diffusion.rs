// sdrsc classic WebUI frontend. Vanilla JS, no build step.
(() => {
  const $ = (id) => document.getElementById(id);
  let paused = false;

  // ---------- slider/number pairs ----------
  function pair(rangeId, numId) {
    const r = $(rangeId), n = $(numId);
    r.addEventListener('input', () => { n.value = r.value; });
    n.addEventListener('change', () => {
      let v = clampNum(parseFloat(n.value), parseFloat(r.min), parseFloat(r.max));
      n.value = v; r.value = v;
    });
  }
  function clampNum(v, lo, hi) {
    if (isNaN(v)) v = lo;
    return Math.min(hi, Math.max(lo, v));
  }
  pair('steps', 'steps_num');
  pair('cfg_scale', 'cfg_scale_num');

  // ---------- resolution presets ----------
  const RES = [
    [512, 512], [512, 768], [768, 512], [640, 640], [448, 448],
    [768, 768], [1024, 1024], [384, 640], [640, 384],
  ];
  for (const [w, h] of RES) {
    const b = document.createElement('button');
    b.className = 'gr-button res-btn';
    b.textContent = `${w}\u00d7${h}`;
    b.title = 'set size';
    b.addEventListener('click', () => { $('w').value = w; $('h').value = h; });
    $('resButtons').appendChild(b);
  }

  // ---------- config ----------
  let CFG = null;
  async function loadConfig() {
    try {
      const r = await fetch('/api/config');
      CFG = await r.json();
      $('cfgHost').value = CFG.server.host || '';
      $('cfgPort').value = CFG.server.port || '';
      $('cfgProxy').value = CFG.server.proxy || '';
      $('cfgOutputDir').value = CFG.output_dir || '';
      $('configPath').textContent = CFG.config_path || '';
      const d = CFG.defaults || {};
      if (d.steps) { $('steps').value = d.steps; $('steps_num').value = d.steps; }
      if (d.cfg_scale != null) { $('cfg_scale').value = d.cfg_scale; $('cfg_scale_num').value = d.cfg_scale; }
      if (d.w) $('w').value = d.w;
      if (d.h) $('h').value = d.h;
      if (d.backend) $('backend').value = d.backend;
      if (d.seed != null) $('seed').value = d.seed;
      if (d.batch) $('batch').value = d.batch;
    } catch (e) { console.error('config', e); }
  }
  $('saveConfig').addEventListener('click', async () => {
    const body = {
      server: {
        host: $('cfgHost').value.trim(),
        port: parseInt($('cfgPort').value, 10) || 0,
        proxy: $('cfgProxy').value.trim(),
      },
      output_dir: $('cfgOutputDir').value.trim(),
    };
    try {
      const r = await fetch('/api/config', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      const j = await r.json();
      if (!r.ok) throw new Error(j.error || ('HTTP ' + r.status));
      addLogLocal('settings saved to ' + (j.config?.config_path || 'config'));
      if (j.config?.server) {
        $('cfgHost').value = j.config.server.host; $('cfgPort').value = j.config.server.port;
      }
    } catch (e) { addLogLocal('save failed: ' + e.message); }
  });

  // ---------- models (grouped by typed model directories, sd-next style) ----------
  // model type per selectable model name (checkpoints / loras / upscalers / ...)
  const MODEL_TYPE = new Map();
  let modelRandom = false;

  function fillSelect(sel, entries, placeholder) {
    const prev = sel.value;
    sel.innerHTML = '';
    let total = 0;
    for (const g of entries) {
      if (!g.models || g.models.length === 0) continue;
      total += g.models.length;
      const grp = document.createElement('optgroup');
      grp.label = g.type + ' (' + g.dir + ')';
      for (const m of g.models) {
        const o = document.createElement('option');
        o.value = m; o.textContent = m; o.title = g.dir;
        MODEL_TYPE.set(m, g.type);
        grp.appendChild(o);
      }
      sel.appendChild(grp);
    }
    if (total === 0 && placeholder) {
      const o = document.createElement('option');
      o.value = ''; o.textContent = placeholder;
      sel.appendChild(o);
    }
    if (prev) sel.value = [...sel.options].some(o => o.value === prev) ? prev : sel.value;
  }

  async function loadModels() {
    try {
      const r = await fetch('/api/models');
      const j = await r.json();
      const groups = j.groups || [];
      fillSelect($('model'), groups.filter(g => g.type === 'checkpoints'), '(no models found — add dirs in config)');
      fillSelect($('loraPicker'), groups.filter(g => g.type === 'loras'), '');
      if (modelRandom) $('model').value = 'random';
      fillUpscalers(groups);
    } catch (e) { console.error(e); }
  }

  // upscalers: dedicated group first, then anything from an upscaler-ish directory
  function fillUpscalers(groups) {
    const sel = $('upscale');
    const prev = sel.value;
    sel.innerHTML = '';
    const none = document.createElement('option');
    none.value = ''; none.textContent = '(none)';
    sel.appendChild(none);
    const addGroup = (label, names) => {
      if (!names.length) return;
      const grp = document.createElement('optgroup');
      grp.label = label;
      for (const n of names) {
        const o = document.createElement('option');
        o.value = n; o.textContent = n;
        MODEL_TYPE.set(n, 'upscalers');
        grp.appendChild(o);
      }
      sel.appendChild(grp);
    };
    const ups = [];
    for (const g of groups) {
      if (g.type === 'upscalers') ups.push(...(g.models || []));
    }
    addGroup('upscalers', ups);
    if (prev) sel.value = [...sel.options].some(o => o.value === prev) ? prev : '';
  }
  $('modelRandom').addEventListener('click', () => {
    modelRandom = !modelRandom;
    $('modelRandom').classList.toggle('toolbutton-selected', modelRandom);
    if (modelRandom) $('model').value = 'random';
    else if ($('model').value === 'random') $('model').value = '';
  });
  $('model').addEventListener('change', () => { modelRandom = $('model').value === 'random'; });
  $('refreshModels').addEventListener('click', loadModels);

  async function loadSchedules() {
    try {
      const r = await fetch('/api/schedules');
      const j = await r.json();
      const sel = $('schedule');
      sel.innerHTML = '';
      for (const s of j.schedules || []) {
        const o = document.createElement('option');
        o.value = s; o.textContent = s;
        sel.appendChild(o);
      }
      if (CFG?.defaults?.schedule) sel.value = CFG.defaults.schedule;
      else sel.value = localStorage.getItem('sdrsc.schedule') || 'dpm2';
    } catch (e) { console.error(e); }
  }
  $('schedule').addEventListener('change', () => localStorage.setItem('sdrsc.schedule', $('schedule').value));
  $('w').addEventListener('change', saveSize); $('h').addEventListener('change', saveSize);
  function saveSize() {
    localStorage.setItem('sdrsc.w', $('w').value);
    localStorage.setItem('sdrsc.h', $('h').value);
  }
  if (localStorage.getItem('sdrsc.w')) $('w').value = localStorage.getItem('sdrsc.w');
  if (localStorage.getItem('sdrsc.h')) $('h').value = localStorage.getItem('sdrsc.h');

  // ---------- seed buttons ----------
  $('seedRandom').addEventListener('click', () => { $('seed').value = '-1'; });
  $('seedRecycle').addEventListener('click', () => {
    const last = localStorage.getItem('sdrsc.lastSeed');
    if (last) $('seed').value = last;
  });

  // ---------- LORA management ----------
  let activeLoras = JSON.parse(localStorage.getItem('sdrsc.loras') || '[]');
  function saveLoras() {
    localStorage.setItem('sdrsc.loras', JSON.stringify(activeLoras));
    const ul = $('loraList');
    ul.innerHTML = '';
    for (const l of activeLoras) {
      const li = document.createElement('li');
      li.textContent = l.name;
      li.title = 'click to remove';
      li.addEventListener('click', () => {
        activeLoras = activeLoras.filter(x => x !== l.name);
        saveLoras();
      });
      ul.appendChild(li);
    }
    if (!activeLoras.length) {
      const li = document.createElement('li');
      li.className = 'infotext';
      li.textContent = '(none — pick LORAs above and press ＋ Add)';
      ul.appendChild(li);
    }
  }
  $('loraAdd').addEventListener('click', () => {
    const strength = parseFloat($('loraStrength').value);
    for (const o of $('loraPicker').selectedOptions) {
      if (!activeLoras.includes(o.value)) activeLoras.push(o.value);
    }
    void strength;
    saveLoras();
  });
  $('loraRemove').addEventListener('click', () => {
    const sel = new Set([...$('loraPicker').selectedOptions].map(o => o.value));
    activeLoras = activeLoras.filter(n => !sel.has(n));
    saveLoras();
  });
  $('loraClear').addEventListener('click', () => { activeLoras = []; saveLoras(); });
  saveLoras();

  // ---------- clear ----------
  $('clearAll').addEventListener('click', () => {
    $('prompt').value = ''; $('negative_prompt').value = ''; $('seed').value = '-1';
    $('resultImg').style.display = 'none'; $('resultMeta').textContent = '';
    $('placeholder').style.display = '';
  });

  // ---------- lightbox ----------
  const lb = document.createElement('div');
  lb.id = 'lightbox';
  lb.innerHTML = '<img alt=""><div class="lbname"></div>';
  document.body.appendChild(lb);
  lb.addEventListener('click', () => { lb.style.display = 'none'; });
  function showLightbox(src, name) {
    lb.querySelector('img').src = src;
    lb.querySelector('.lbname').textContent = name;
    lb.style.display = 'flex';
  }
  $('resultImg').addEventListener('click', () => {
    if ($('resultImg').src) showLightbox($('resultImg').src, $('resultMeta').textContent.trim().split('\n')[0] || '');
  });

  // ---------- generate / enqueue ----------
  let lastFile = null;
  let busy = false;

  $('generate').addEventListener('click', () => generate(false));
  $('enqueue').addEventListener('click', () => generate(true));
  $('prompt').addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) generate(false);
  });

  function currentParams() {
    let seed = $('seed').value.trim();
    if (seed === '' ) seed = '-1';
    const modelName = modelRandom ? 'random' : $('model').value;
    let strength = parseFloat($('loraStrength').value);
    if (isNaN(strength) || strength < 0) strength = 1.0;
    return {
      prompt: $('prompt').value,
      negative_prompt: $('negative_prompt').value,
      model: modelName,
      model_type: MODEL_TYPE.get(modelName) || 'checkpoints',
      backend: $('backend').value,
      schedule: $('schedule').value,
      upscale: $('upscale').value,
      upscale_scale: parseInt($('upscaleScale').value, 10) || 4,
      loras: activeLoras.map(name => ({ name, strength })),
      lora_strength: strength,
      output_dir: $('cfgOutputDir').value.trim(),
      steps: parseInt($('steps').value, 10) || 1,
      cfg_scale: parseFloat($('cfg_scale').value) || 1,
      w: parseInt($('w').value, 10) || 8,
      h: parseInt($('h').value, 10) || 8,
      seed: seed,
      batch: Math.max(1, parseInt($('batch').value, 10) || 1),
    };
  }

  async function generate(track) {
    let body;
    try { body = JSON.stringify(currentParams()); }
    catch (e) { addLogLocal('bad parameters: ' + e.message); return; }
    try {
      const r = await fetch('/txt2img', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body,
      });
      const j = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(j.error || ('HTTP ' + r.status));
      lastFile = j.file;
      const seedName = (lastFile || '').replace(/-\d+\.png$/, '').replace('.png', '');
      if (/^\d+$/.test(seedName)) localStorage.setItem('sdrsc.lastSeed', seedName);
      if (track) { busy = true; $('generate').disabled = true; pollUntilDone(); }
    } catch (e) {
      addLogLocal('request failed: ' + e.message);
      setStatus('idle');
      busy = false; $('generate').disabled = false;
    }
  }

  // ---------- pause / resume ----------
  $('pauseBtn').addEventListener('click', async () => {
    const url = paused ? '/api/queue/resume' : '/api/queue/pause';
    try {
      const r = await fetch(url, { method: 'POST' });
      const j = await r.json();
      paused = !!j.paused;
      renderPause();
      addLogLocal(paused ? 'queue paused' : 'queue resumed');
    } catch (e) { addLogLocal('pause failed: ' + e.message); }
  });
  function renderPause() {
    $('pauseBtn').textContent = paused ? '▶ Resume' : '⏸ Pause';
    $('pauseBtn').classList.toggle('primary', paused);
  }

  // ---------- queue table ----------
  function renderQueue(q) {
    const tb = $('queueBody');
    tb.innerHTML = '';
    const rows = [];
    if (q.current) rows.push({ state: 'running', j: q.current });
    for (const j of q.jobs) rows.push({ state: paused ? 'paused' : 'queued', j });
    let i = 1;
    for (const r of rows) {
      const tr = document.createElement('tr');
      tr.className = r.state;
      const cell = (t, title) => {
        const td = document.createElement('td');
        td.textContent = t; td.title = title || '';
        return td;
      };
      tr.appendChild(cell(i++));
      tr.appendChild(cell(r.state));
      tr.appendChild(cell((r.j.model || '').split('/').pop(), r.j.model));
      tr.appendChild(cell(`${r.j.w}\u00d7${r.j.h}`));
      tr.appendChild(cell(r.j.steps + (r.j.batch > 1 ? `\u00d7${r.j.batch}` : '')));
      tr.appendChild(cell(r.j.batch));
      tr.appendChild(cell(r.j.seed));
      tr.appendChild(cell(r.j.waiting_secs + 's'));
      tb.appendChild(tr);
    }
    $('queueCount').textContent = rows.length ? `(${rows.length})` : '';
    $('queueInfo').textContent = paused
      ? 'paused — the current job finishes, then the queue waits'
      : (q.running ? 'running' : 'idle');
  }

  // ---------- polling ----------
  let pollTimer = null;
  let lastLogLen = 0;
  function pollUntilDone() {
    clearTimeout(pollTimer);
    let lastProgress = -1;
    const tick = async () => {
      try {
        const q = await (await fetch('/api/queue')).json();
        await refreshLog();
        renderQueue(q);
        paused = !!q.paused; renderPause();
        const total = Math.max(1, q.progress_total || 1);
        setProgress(q.progress || 0, total, q.running ? etaText(q) : '');
        setStatus(q.paused ? 'pending' : (q.running ? 'running' : (q.jobs.length ? 'pending' : 'idle')));
        const done = !q.running && q.jobs.length === 0;
        if (done && lastProgress >= 0) { onDone(); return; }
        lastProgress = q.progress || 0;
      } catch (e) { /* server restarting */ }
      pollTimer = setTimeout(tick, 700);
    };
    tick();
  }

  function etaText(q) {
    const total = Math.max(1, q.progress_total || 1);
    if (!q.running || !q.progress) return '';
    return `${q.progress}/${total} steps` + (q.jobs.length ? `, ${q.jobs.length} queued` : '');
  }

  function onDone() {
    busy = false;
    $('generate').disabled = false;
    setProgress(1, 1, '');
    if (lastFile) {
      const src = '/outputs/' + encodeURIComponent(lastFile) + '?t=' + Date.now();
      $('resultImg').src = src;
      $('resultImg').style.display = '';
      $('placeholder').style.display = 'none';
      $('resultMeta').textContent =
        `${lastFile} · ${$('w').value}\u00d7${$('h').value} · steps ${$('steps').value}` +
        ` · cfg ${$('cfg_scale').value} · batch ${$('batch').value}`;
      addToGallery(lastFile);
    }
    refreshLog();
  }

  function setProgress(done, total, text) {
    const pct = total > 0 ? Math.round((done / total) * 100) : 0;
    $('progressPct').style.width = pct + '%';
    $('progressPct').textContent = pct > 0 ? pct + '%' : '';
    $('etaText').textContent = text;
  }

  function setStatus(s) {
    const el = $('statusLight');
    el.className = 'status ' + s;
    el.textContent = s;
  }

  // ---------- gallery ----------
  let galleryFiles = [];
  function addToGallery(file) {
    if (galleryFiles.includes(file)) galleryFiles = galleryFiles.filter(f => f !== file);
    galleryFiles.unshift(file);
    galleryFiles = galleryFiles.slice(0, 60);
    renderGallery();
  }
  function renderGallery() {
    const g = $('gallery');
    g.innerHTML = '';
    $('galleryCount').textContent = galleryFiles.length ? `(${galleryFiles.length})` : '';
    for (const f of galleryFiles) {
      const d = document.createElement('div');
      d.className = 'gitem';
      d.title = f;
      const img = document.createElement('img');
      img.loading = 'lazy';
      img.src = '/outputs/' + encodeURIComponent(f);
      const name = document.createElement('div');
      name.className = 'gname';
      name.textContent = f;
      d.appendChild(img); d.appendChild(name);
      d.addEventListener('click', () => showLightbox(img.src, f));
      g.appendChild(d);
    }
  }

  // ---------- log monitor ----------
  async function refreshLog() {
    try {
      const j = await (await fetch('/api/log')).json();
      const lines = j.log || [];
      if (lines.length !== lastLogLen) {
        lastLogLen = lines.length;
        $('logText').textContent = lines.join('\n');
        $('logText').scrollTop = $('logText').scrollHeight;
      }
    } catch (e) { /* ignore */ }
  }
  function addLogLocal(msg) {
    const el = $('logText');
    el.textContent += (el.textContent ? '\n' : '') + msg;
    el.scrollTop = el.scrollHeight;
    lastLogLen++;
  }
  setInterval(async () => {
    await refreshLog();
    try {
      const q = await (await fetch('/api/queue')).json();
      renderQueue(q);
      paused = !!q.paused; renderPause();
      setStatus(q.paused ? 'pending' : (q.running ? 'running' : (q.jobs.length ? 'pending' : 'idle')));
      if (!busy && q.running) {
        busy = true;
        $('generate').disabled = true;
        pollUntilDone();
      }
    } catch (e) { /* ignore */ }
  }, 2000);

  // ---------- boot ----------
  (async () => {
    await loadConfig();
    await loadModels();
    await loadSchedules();
    refreshLog();
  })();
})();