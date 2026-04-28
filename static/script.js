/* ============================================================
   script.js — CBAR Frontend Logic (Spotify UI)
   ============================================================ */

// ── DOM ─────────────────────────────────────────────────────
const dropZone    = document.getElementById('drop-zone');
const fileInput   = document.getElementById('file-input');
const previewBox  = document.getElementById('preview-box');
const previewName = document.getElementById('preview-name');
const previewSize = document.getElementById('preview-size');
const queryAudio  = document.getElementById('query-audio');
const btnRemove   = document.getElementById('btn-remove');
const btnSearch   = document.getElementById('btn-search');
const btnRetry    = document.getElementById('btn-retry');

// Right panel states
const stateIdle    = document.getElementById('state-idle');
const stateLoading = document.getElementById('state-loading');
const stateResults = document.getElementById('state-results');
const stateError   = document.getElementById('state-error');
const loadMsg      = document.getElementById('load-msg');
const errMsg       = document.getElementById('err-msg');
const resultsTbody = document.getElementById('results-tbody');


// Loading step elements
const lsItems = [
  document.getElementById('ls-1'),
  document.getElementById('ls-2'),
  document.getElementById('ls-3'),
  document.getElementById('ls-4'),
];

let selectedFile = null;
let stepTimers   = [];


// ── HELPERS ──────────────────────────────────────────────────
function fmtBytes(b) {
  if (b < 1024) return b + ' B';
  if (b < 1048576) return (b / 1024).toFixed(1) + ' KB';
  return (b / 1048576).toFixed(2) + ' MB';
}

function showState(name) {
  stateIdle.classList.add('hidden');
  stateLoading.classList.add('hidden');
  stateResults.classList.add('hidden');
  stateError.classList.add('hidden');
  if (name === 'idle')    stateIdle.classList.remove('hidden');
  if (name === 'loading') stateLoading.classList.remove('hidden');
  if (name === 'results') stateResults.classList.remove('hidden');
  if (name === 'error')   stateError.classList.remove('hidden');
}

function dialectLabel(d) {
  const m = { north:'Miền Bắc', central:'Miền Trung', south:'Miền Nam',
              North:'Miền Bắc', Central:'Miền Trung', South:'Miền Nam' };
  return m[d] || d || '—';
}

function deltaClass(v, t1, t2) {
  if (v <= t1) return 'low';
  if (v <= t2) return 'mid';
  return 'high';
}

// ── FILE HANDLING ─────────────────────────────────────────────
function applyFile(file) {
  if (!file) return;
  selectedFile = file;
  previewName.textContent = file.name;
  previewSize.textContent = fmtBytes(file.size);
  queryAudio.src = URL.createObjectURL(file);
  previewBox.classList.remove('hidden');
  btnSearch.disabled = false;
  showState('idle');
}

function clearFile() {
  selectedFile = null;
  fileInput.value = '';
  queryAudio.src = '';
  previewBox.classList.add('hidden');
  btnSearch.disabled = true;
  showState('idle');
}

// ── DRAG AND DROP ─────────────────────────────────────────────
dropZone.addEventListener('dragover', e => {
  e.preventDefault();
  dropZone.classList.add('drag-over');
});
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
dropZone.addEventListener('drop', e => {
  e.preventDefault();
  dropZone.classList.remove('drag-over');
  const f = e.dataTransfer.files[0];
  if (f) applyFile(f);
});
dropZone.addEventListener('click', e => {
  if (e.target !== fileInput) fileInput.click();
});
dropZone.addEventListener('keydown', e => {
  if (e.key === 'Enter' || e.key === ' ') fileInput.click();
});
fileInput.addEventListener('change', () => {
  if (fileInput.files.length) applyFile(fileInput.files[0]);
});
btnRemove.addEventListener('click', clearFile);

// ── LOADING STEPS ─────────────────────────────────────────────
const STEP_LABELS = [
  '⚙️ Đang trích xuất Custom Vector 26D...',
  '⚖️ Đang chuẩn hóa Min-Max + Trọng số...',
  '🔎 Đang quét ChromaDB (Cosine Similarity)...',
  '📊 Đang xếp hạng Top-5...',
];

function resetSteps() {
  stepTimers.forEach(clearTimeout);
  stepTimers = [];
  lsItems.forEach(el => { el.className = 'ls-item'; el.textContent = el.textContent.replace(/[✅🔄]/,'⏳'); });
}

function animateSteps() {
  resetSteps();
  const delays = [500, 1500, 2800, 4200];
  delays.forEach((d, i) => {
    const t = setTimeout(() => {
      if (i > 0) { lsItems[i-1].className = 'ls-item done'; }
      lsItems[i].className = 'ls-item active';
      lsItems[i].textContent = '🔄 ' + STEP_LABELS[i].slice(3);
      loadMsg.textContent = STEP_LABELS[i];
    }, d);
    stepTimers.push(t);
  });
}

// ── RENDER RESULTS ────────────────────────────────────────────
function renderResults(data) {
  const { query_meta: qm, results, elapsed_ms, num_chunks, gender_warning } = data;

  // ── Gender warning banner ─────────────────────────
  let warnBanner = document.getElementById('gender-warning-banner');
  if (!warnBanner) {
    warnBanner = document.createElement('div');
    warnBanner.id = 'gender-warning-banner';
    warnBanner.style.cssText = [
      'background:rgba(255,180,0,0.12)',
      'border:1.5px solid rgba(255,180,0,0.6)',
      'border-radius:10px',
      'color:#ffc844',
      'font-size:0.85rem',
      'font-weight:600',
      'line-height:1.5',
      'padding:10px 16px',
      'margin-bottom:16px',
      'display:none',
    ].join(';');
    stateResults.insertBefore(warnBanner, stateResults.firstChild);
  }
  if (gender_warning) {
    warnBanner.textContent = '\u26A0\uFE0F  ' + gender_warning;
    warnBanner.style.display = 'block';
  } else {
    warnBanner.style.display = 'none';
  }

  // Stats
  document.getElementById('r-time').textContent   = elapsed_ms;
  document.getElementById('r-chunks').textContent = num_chunks;

  // Features
  document.getElementById('f-pitch').textContent    = qm.pitch > 0 ? qm.pitch.toFixed(0) : 'N/A';
  document.getElementById('f-zcr').textContent      = qm.zcr.toFixed(4);
  document.getElementById('f-centroid').textContent = qm.centroid.toFixed(0);
  document.getElementById('f-bandwidth').textContent = qm.bandwidth.toFixed(0);

  // Table
  resultsTbody.innerHTML = '';
  results.forEach(r => {
    const pct        = (r.similarity * 100).toFixed(1);
    const pitchDelta = Math.abs((r.pitch_mean || 0) - qm.pitch);
    const centDelta  = Math.abs(r.centroid_mean - qm.centroid);
    const zcrDelta   = Math.abs(r.zcr_mean - qm.zcr);
    const audioSrc   = `/api/audio/${encodeURIComponent(r.file_name)}`;
    const audioId    = `audio-row-${r.rank}`;

    const tr = document.createElement('tr');
    tr.dataset.rank = r.rank;
    tr.innerHTML = `
      <td><span class="td-rank">${r.rank}</span></td>
      <td><div class="td-file" title="${r.file_name}">${r.file_name}</div></td>
      <td style="color:var(--text-silver);font-weight:600">${r.speaker || '—'}</td>
      <td><span class="td-dialect">${dialectLabel(r.dialect)}</span></td>
      <td class="td-sim">
        <div class="sim-wrap">
          <span class="sim-pct">${pct}%</span>
          <div class="sim-bar-track">
            <div class="sim-bar-fill" data-pct="${r.similarity}"></div>
          </div>
        </div>
      </td>
      <td style="color:var(--text-silver);font-variant-numeric:tabular-nums">
        ${r.pitch_mean > 0 ? r.pitch_mean.toFixed(0) : 'N/A'}
      </td>
      <td class="td-delta ${deltaClass(pitchDelta, 10, 25)}" title="Chênh lệch Pitch so với query">
        ${r.pitch_mean > 0 ? '±' + pitchDelta.toFixed(0) + ' Hz' : '—'}
      </td>
      <td style="color:var(--text-silver);font-variant-numeric:tabular-nums">
        ${r.centroid_mean.toFixed(0)}
      </td>
      <td class="td-delta ${deltaClass(centDelta, 100, 300)}" title="Chênh lệch Centroid so với query">
        ±${centDelta.toFixed(0)} Hz
      </td>
      <td style="color:var(--text-silver);font-variant-numeric:tabular-nums">
        ${r.zcr_mean.toFixed(4)}
      </td>
      <td class="td-delta ${deltaClass(zcrDelta, 0.005, 0.015)}" title="Chênh lệch ZCR so với query">
        ${zcrDelta.toFixed(4)}
      </td>
      <td style="color:var(--text-silver);font-variant-numeric:tabular-nums">
        ${r.bandwidth_mean.toFixed(0)}
      </td>
      <td>
        <button class="btn-play" data-src="${audioSrc}" data-id="${audioId}" title="Nghe">
          <svg viewBox="0 0 16 16" fill="currentColor"><path d="M4 2l10 6-10 6V2z"/></svg>
        </button>
        <audio id="${audioId}" class="row-audio" src="${audioSrc}" preload="none"></audio>
      </td>
    `;
    resultsTbody.appendChild(tr);

    // Animate bar on next frame
    requestAnimationFrame(() => {
      const fill = tr.querySelector('.sim-bar-fill');
      fill.style.width = (r.similarity * 100).toFixed(1) + '%';
    });
  });

  // Play buttons
  resultsTbody.querySelectorAll('.btn-play').forEach(btn => {
    btn.addEventListener('click', () => {
      const audioEl = document.getElementById(btn.dataset.id);
      if (!audioEl) return;
      // Pause others
      resultsTbody.querySelectorAll('.row-audio').forEach(a => {
        if (a !== audioEl) { a.pause(); a.currentTime = 0; }
      });
      if (audioEl.paused) {
        audioEl.play();
        btn.style.background = '#23f778';
        audioEl.addEventListener('ended', () => { btn.style.background = ''; }, { once: true });
      } else {
        audioEl.pause();
        btn.style.background = '';
      }
    });
  });

  showState('results');
}

// ── SEARCH ────────────────────────────────────────────────────
async function doSearch() {
  if (!selectedFile) return;
  btnSearch.disabled = true;
  animateSteps();
  showState('loading');

  const form = new FormData();
  form.append('audio', selectedFile);

  try {
    const res  = await fetch('/api/search', { method: 'POST', body: form });
    const data = await res.json();

    resetSteps();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    renderResults(data);

  } catch (err) {
    resetSteps();
    errMsg.textContent = 'Lỗi: ' + err.message;
    showState('error');
  } finally {
    btnSearch.disabled = false;
  }
}

btnSearch.addEventListener('click', doSearch);
btnRetry.addEventListener('click', () => { showState('idle'); doSearch(); });
