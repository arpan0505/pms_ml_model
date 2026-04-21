/* ═══════════════════════════════════════════════════════════════
   PMS Predictor — Frontend JavaScript
   ═══════════════════════════════════════════════════════════════ */

const API_BASE = '';  // same origin

// ── DOM refs ──────────────────────────────────────────────────────────────────
const statusPill       = document.getElementById('statusPill');
const statusText       = document.getElementById('statusText');
const roadCodeInput    = document.getElementById('roadCodeInput');
const suggestionsBox   = document.getElementById('suggestionsBox');
const predictBtn       = document.getElementById('predictBtn');
const predictBtnLabel  = document.getElementById('predictBtnLabel');
const progressOverlay  = document.getElementById('progressOverlay');
const progressBar      = document.getElementById('progressBar');
const progressLabel    = document.getElementById('progressLabel');
const uploadSection    = document.getElementById('uploadSection');
const resultsSection   = document.getElementById('resultsSection');
const newUploadBtn     = document.getElementById('newUploadBtn');
const exportBtn        = document.getElementById('exportBtn');
const resultsMeta      = document.getElementById('resultsMeta');
const kpiGrid          = document.getElementById('kpiGrid');
const barChartWrap     = document.getElementById('barChartWrap');
const histogramWrap    = document.getElementById('histogramWrap');
const tableHead        = document.getElementById('tableHead');
const tableBody        = document.getElementById('tableBody');
const tableSearch      = document.getElementById('tableSearch');
const treatmentFilter  = document.getElementById('treatmentFilter');
const tableCount       = document.getElementById('tableCount');
const pagination       = document.getElementById('pagination');
const toastContainer   = document.getElementById('toastContainer');

// ── State ─────────────────────────────────────────────────────────────────────
let selectedFile   = null;
let allRecords     = [];
let filteredRecords = [];
let exportCsvData  = '';
let currentPage    = 1;
const PAGE_SIZE    = 20;
let sortCol        = '';
let sortDir        = 'asc';


// ── Status check ──────────────────────────────────────────────────────────────
async function checkStatus() {
  try {
    const res = await fetch(`${API_BASE}/api/status`);
    if (res.ok) {
      statusPill.classList.add('ready');
      statusPill.classList.remove('error');
      statusText.textContent = 'Models Ready';
    } else {
      throw new Error();
    }
  } catch {
    statusPill.classList.add('error');
    statusText.textContent = 'Service Offline';
  }
}
checkStatus();

// ── Autocomplete / Universal Search ─────────────────────────────────────────────
let searchTimeout = null;

roadCodeInput.addEventListener('input', (e) => {
  const q = e.target.value.trim();
  if (q.length < 2) {
    suggestionsBox.style.display = 'none';
    return;
  }
  
  clearTimeout(searchTimeout);
  searchTimeout = setTimeout(async () => {
    try {
      const res = await fetch(`${API_BASE}/universalsearch/universal_search/`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: q })
      });
      const data = await res.json();
      
      if (data && data.length > 0) {
        suggestionsBox.innerHTML = '';
        data.forEach((item, index) => {
          const div = document.createElement('div');
          div.className = 'suggestion-item';
          div.style.padding = '12px 18px';
          div.style.cursor = 'pointer';
          div.style.borderBottom = '1px solid var(--border2)';
          div.style.transition = 'background 0.2s';
          div.style.animationDelay = `${index * 0.04}s`;
          
          div.innerHTML = `<strong style="color:var(--text);">${item.jrdcn_name}</strong> - 
                           <span style="color:var(--primary2); font-family: monospace;">${item.road_code}</span>
                           <div style="font-size: 0.8rem; color: var(--text3); margin-top: 2px;">
                              ${item.road_name} (${item.lkp_road_category})
                           </div>`;
                           
          div.addEventListener('click', () => {
            roadCodeInput.value = item.road_code;
            suggestionsBox.style.display = 'none';
            // Optionally auto-run prediction:
            // runPrediction();
          });
          div.addEventListener('mouseenter', () => div.style.background = 'rgba(99,102,241,0.1)');
          div.addEventListener('mouseleave', () => div.style.background = 'transparent');
          suggestionsBox.appendChild(div);
        });
        suggestionsBox.style.display = 'block';
      } else {
        suggestionsBox.style.display = 'none';
      }
    } catch (err) {
      console.error("Universal search error:", err);
      suggestionsBox.style.display = 'none';
    }
  }, 300); // 300ms debounce
});

document.addEventListener('click', (e) => {
  if (!suggestionsBox.contains(e.target) && e.target !== roadCodeInput) {
    suggestionsBox.style.display = 'none';
  }
});

// -- No file handling --

// ── Prediction ────────────────────────────────────────────────────────────────
predictBtn.addEventListener('click', runPrediction);

async function runPrediction() {
  const roadCode = roadCodeInput.value.trim();
  if (!roadCode) { showToast('Please enter a road code.', 'error'); return; }

  predictBtn.disabled = true;
  predictBtnLabel.textContent = 'Running…';

  // Show progress
  progressOverlay.classList.remove('hidden');
  animateProgress();

  try {
    const res = await fetch(`${API_BASE}/api/predict?road_code=${encodeURIComponent(roadCode)}`, { method: 'GET' });
    const data = await res.json();

    if (!res.ok || !data.success) {
      throw new Error(data.detail || data.error || 'Prediction failed.');
    }

    progressBar.style.width = '100%';
    await sleep(400);

    renderResults(data);
    progressOverlay.classList.add('hidden');
    uploadSection.classList.add('hidden');
    resultsSection.classList.remove('hidden');
    window.scrollTo({ top: 0, behavior: 'smooth' });
    showToast(`✓ Predicted ${data.summary.total_sections} road sections`, 'success');

  } catch (err) {
    progressOverlay.classList.add('hidden');
    showToast(err.message, 'error');
    console.error(err);
  } finally {
    predictBtn.disabled = false;
    predictBtnLabel.textContent = 'Run Prediction';
    progressBar.style.width = '0%';
  }
}

function animateProgress() {
  const steps = [
    [25,  'Loading and parsing file…'],
    [50,  'Running PCI regression model…'],
    [75,  'Running treatment classifier…'],
    [90,  'Compiling results…'],
  ];
  let i = 0;
  const iv = setInterval(() => {
    if (i >= steps.length) { clearInterval(iv); return; }
    progressBar.style.width = steps[i][0] + '%';
    progressLabel.textContent = steps[i][1];
    i++;
  }, 600);
}

// ── New search ────────────────────────────────────────────────────────────────
newUploadBtn.addEventListener('click', () => {
  resultsSection.classList.add('hidden');
  uploadSection.classList.remove('hidden');
  roadCodeInput.value = '';
  window.scrollTo({ top: 0, behavior: 'smooth' });
});

// ── Export CSV ────────────────────────────────────────────────────────────────
exportBtn.addEventListener('click', () => {
  if (!exportCsvData) return;
  const blob = new Blob([exportCsvData], { type: 'text/csv' });
  const url  = URL.createObjectURL(blob);
  const a    = document.createElement('a');
  a.href = url; a.download = 'pci_predictions.csv';
  a.click(); URL.revokeObjectURL(url);
  showToast('CSV downloaded', 'success');
});

// ── Render results ────────────────────────────────────────────────────────────
function renderResults(data) {
  const { summary, records, export_csv } = data;

  allRecords    = records;
  exportCsvData = export_csv;

  // Meta
  const now = new Date().toLocaleString();
  resultsMeta.textContent = `${summary.total_sections} sections analysed · Generated ${now}`;

  // KPIs
  renderKPIs(summary);

  // Charts & Details
  renderBarChart(summary.treatment_counts);
  renderRoadDetails(summary);
  renderHistogram(records);

  // Populate treatment filter
  treatmentFilter.innerHTML = '<option value="">All Treatments</option>';
  Object.keys(summary.treatment_counts).sort().forEach(t => {
    treatmentFilter.innerHTML += `<option value="${t}">${t}</option>`;
  });

  // Table
  filteredRecords = [...allRecords];
  currentPage     = 1;
  renderTable();
}

// ── Road Details ──────────────────────────────────────────────────────────────
function renderRoadDetails(summary) {
  const wrap = document.getElementById('roadDetailsWrap');
  if (!wrap) return;
  
  wrap.innerHTML = `
    <div class="rd-item">
      <span class="rd-label">Road Name</span>
      <span class="rd-val highlight">${summary.road_name || 'Unknown Road'}</span>
    </div>
    <div class="rd-item">
      <span class="rd-label">Road Code</span>
      <span class="rd-val highlight">${summary.road_code || 'N/A'}</span>
    </div>
    <div class="rd-item">
      <span class="rd-label">Zone / Jurisdiction</span>
      <span class="rd-val">${summary.jrdcn_name || 'Unknown Zone'}</span>
    </div>
    <div class="rd-item">
      <span class="rd-label">District</span>
      <span class="rd-val">${summary.district || 'Unknown District'}</span>
    </div>
    <div class="rd-item">
      <span class="rd-label">Category</span>
      <span class="rd-val">${summary.category || 'Unknown Category'}</span>
    </div>
  `;
}

// ── KPI Cards ─────────────────────────────────────────────────────────────────
const CONDITION_ORDER = ['Excellent','Good','Satisfactory','Fair','Poor','Very Poor','Failed'];
const CONDITION_COLOR = {
  Excellent: '#22c55e', Good: '#4ade80', Satisfactory: '#facc15',
  Fair: '#fb923c', Poor: '#f87171', 'Very Poor': '#ef4444', Failed: '#991b1b',
};

function renderKPIs(summary) {
  const mainCondition = topKey(summary.condition_counts);
  kpiGrid.innerHTML = `
    ${kpiCard('Total Sections', summary.total_sections, 'Road sections analysed')}
    ${kpiCard('Average PCI', summary.avg_pci, 'Network mean PCI score', pciGrad(summary.avg_pci))}
    ${kpiCard('Min PCI', summary.min_pci, 'Worst-scoring section')}
    ${kpiCard('Max PCI', summary.max_pci, 'Best-scoring section')}
    ${kpiCard('Dominant Condition', mainCondition, `${summary.condition_counts[mainCondition] || 0} sections`)}
    ${kpiCard('Unique Treatments', Object.keys(summary.treatment_counts).length, 'Treatment types recommended')}
  `;
}

function kpiCard(label, value, sub, color = '') {
  let isStr = typeof value === 'string' && isNaN(Number(value));
  let fs = isStr && value.length > 7 ? 'font-size: 1.3rem; font-family: Inter, sans-serif;' : (isStr ? 'font-family: Inter, sans-serif;' : '');
  let bgStyle = color ? `background:${color};-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;` : '';
  
  return `<div class="kpi-card">
    <div class="kpi-label">${label}</div>
    <div class="kpi-value" style="${fs} ${bgStyle}">${value}</div>
    <div class="kpi-sub">${sub}</div>
  </div>`;
}

function pciGrad(v) {
  if (v >= 70) return 'linear-gradient(135deg,#22c55e,#86efac)';
  if (v >= 40) return 'linear-gradient(135deg,#facc15,#fb923c)';
  return 'linear-gradient(135deg,#f87171,#dc2626)';
}


// ── Bar Chart ─────────────────────────────────────────────────────────────────
function renderBarChart(counts) {
  barChartWrap.innerHTML = '';
  const sorted = Object.entries(counts).sort((a,b) => b[1]-a[1]);
  const max    = sorted[0]?.[1] || 1;

  for (const [name, val] of sorted) {
    const pct = ((val / max) * 100).toFixed(1);
    barChartWrap.innerHTML += `
      <div class="bar-row">
        <div class="bar-name" title="${name}">${name}</div>
        <div class="bar-track"><div class="bar-fill" style="width:${pct}%"></div></div>
        <div class="bar-val">${val}</div>
      </div>`;
  }
}

// ── Histogram ─────────────────────────────────────────────────────────────────
function renderHistogram(records) {
  histogramWrap.innerHTML = '';
  const bins = [0,10,20,30,40,50,60,70,80,90,100];
  const counts = new Array(bins.length - 1).fill(0);
  for (const r of records) {
    const idx = Math.min(Math.floor(r.predicted_pci / 10), counts.length - 1);
    if (idx >= 0) counts[idx]++;
  }
  const maxC = Math.max(...counts, 1);

  for (let i = 0; i < counts.length; i++) {
    const h = Math.max((counts[i] / maxC) * 100, counts[i] > 0 ? 4 : 0);
    const tip = `PCI ${bins[i]}–${bins[i+1]}: ${counts[i]} sections`;
    histogramWrap.innerHTML += `
      <div class="hist-col">
        <div class="hist-bar" style="height:${h}%" data-tip="${tip}"></div>
        <div class="hist-label">${bins[i]}</div>
      </div>`;
  }
}

// ── Table ─────────────────────────────────────────────────────────────────────
const TABLE_COLS = [
  { key: 'row_index',           label: '#',           align: 'right' },
  { key: 'st_ch',               label: 'Start Ch.',   align: 'right' },
  { key: 'ed_ch',               label: 'End Ch.',     align: 'right' },
  { key: 'predicted_pci',       label: 'Pred. PCI',   align: 'right' },
  { key: 'predicted_treatment', label: 'Treatment',   align: 'left'  },
  { key: 'cway_width',          label: 'Cway Width',       align: 'left'  },
  { key: 'cway_type',           label: 'CWay Type',   align: 'left'  },
  { key: 'predicted_crack_sealing', label: 'Crack Sealing', align: 'left' },
  { key: 'predicted_patching',      label: 'Patching',      align: 'left' },
  { key: 'predicted_renewal',       label: 'Renewal/Rehab', align: 'left' },
  { key: 'predicted_overlay',       label: 'Overlay',       align: 'left' },
];

function renderTable() {
  // Header
  tableHead.innerHTML = '<tr>' + TABLE_COLS.map(c =>
    `<th data-key="${c.key}" class="${sortCol===c.key ? 'sorted-'+sortDir : ''}">${c.label}</th>`
  ).join('') + '</tr>';

  tableHead.querySelectorAll('th').forEach(th => {
    th.addEventListener('click', () => {
      const key = th.dataset.key;
      if (sortCol === key) sortDir = sortDir === 'asc' ? 'desc' : 'asc';
      else { sortCol = key; sortDir = 'asc'; }
      filteredRecords.sort((a,b) => {
        const va = a[key] ?? '', vb = b[key] ?? '';
        const n = typeof va === 'number' && typeof vb === 'number';
        const res = n ? va - vb : String(va).localeCompare(String(vb));
        return sortDir === 'asc' ? res : -res;
      });
      currentPage = 1;
      renderTable();
    });
  });

  // Paginate
  const total = filteredRecords.length;
  const pages = Math.max(1, Math.ceil(total / PAGE_SIZE));
  currentPage = Math.min(currentPage, pages);
  const slice = filteredRecords.slice((currentPage-1)*PAGE_SIZE, currentPage*PAGE_SIZE);

  tableBody.innerHTML = slice.map(r => {
    const condStyle = `color:${r.pci_color};border-color:${r.pci_color}40;`;
    return `<tr>
      ${TABLE_COLS.map(c => {
        const v = r[c.key];
        if (c.key === 'predicted_pci') {
          return `<td class="pci-cell" style="color:${r.pci_color}">${v ?? '—'}</td>`;
        }
        if (c.key === 'actual_pci') {
          return `<td class="pci-cell" style="color:#94a3b8">${v != null ? v : '—'}</td>`;
        }
        
        // Handle NA logic for missing items
        if (v == null || v === '' || v === 'NaN' || Number.isNaN(v)) {
            return `<td><span style="color:var(--text3);font-size:0.85em;">NA</span></td>`;
        }
        return `<td>${v}</td>`;
      }).join('')}
    </tr>`;
  }).join('');

  // Footer
  tableCount.textContent = `Showing ${Math.min((currentPage-1)*PAGE_SIZE+1, total)}–${Math.min(currentPage*PAGE_SIZE, total)} of ${total} sections`;
  renderPagination(pages);
}

function renderPagination(pages) {
  pagination.innerHTML = '';
  const range = visiblePages(currentPage, pages);
  for (const p of range) {
    if (p === '…') {
      const el = document.createElement('span');
      el.className = 'page-btn'; el.textContent = '…'; el.style.cursor = 'default';
      pagination.appendChild(el);
    } else {
      const btn = document.createElement('button');
      btn.className = 'page-btn' + (p === currentPage ? ' active' : '');
      btn.textContent = p;
      btn.addEventListener('click', () => { currentPage = p; renderTable(); });
      pagination.appendChild(btn);
    }
  }
}

function visiblePages(cur, total) {
  if (total <= 7) return Array.from({length:total},(_,i)=>i+1);
  if (cur <= 4)   return [1,2,3,4,5,'…',total];
  if (cur >= total-3) return [1,'…',total-4,total-3,total-2,total-1,total];
  return [1,'…',cur-1,cur,cur+1,'…',total];
}

// ── Filter & Search ───────────────────────────────────────────────────────────
function applyFilters() {
  const q  = tableSearch.value.toLowerCase();
  const tf = treatmentFilter.value;
  filteredRecords = allRecords.filter(r => {
    const matchQ  = !q || Object.values(r).some(v => String(v).toLowerCase().includes(q));
    const matchTF = !tf || r.predicted_treatment === tf;
    return matchQ && matchTF;
  });
  currentPage = 1;
  renderTable();
}
tableSearch.addEventListener('input', applyFilters);
treatmentFilter.addEventListener('change', applyFilters);

// ── Toast ─────────────────────────────────────────────────────────────────────
function showToast(msg, type = 'info') {
  const t = document.createElement('div');
  t.className = `toast ${type}`;
  const icon = type === 'success' ? '✓' : type === 'error' ? '✕' : 'ℹ';
  t.innerHTML = `<span style="font-size:1rem">${icon}</span> ${escHtml(msg)}`;
  toastContainer.appendChild(t);
  setTimeout(() => {
    t.style.animation = 'toastOut .3s ease forwards';
    setTimeout(() => t.remove(), 300);
  }, 4000);
}

function escHtml(s) {
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}

function topKey(obj) {
  return Object.entries(obj || {}).sort((a,b)=>b[1]-a[1])[0]?.[0] ?? '—';
}

function sleep(ms) { return new Promise(r => setTimeout(r, ms)); }
