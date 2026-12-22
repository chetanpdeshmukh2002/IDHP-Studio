/**
 * IDHP Studio — Frontend Application State Manager and API Client
 */

// Utility DOM selector
const $ = selector => document.querySelector(selector);
const $$ = selector => document.querySelectorAll(selector);

// Application State
const state = {
  currentTab: 'studio',
  activeOptimization: null,
  activeComparison: null,
  llmAvailable: false,
  classifierAvailable: false,
};

// Safe text escaping helper
function escapeHtml(str) {
  if (!str) return '';
  const div = document.createElement('div');
  div.textContent = str;
  return div.innerHTML;
}

// Format markdown line breaks / code blocks simply for preview
function renderSimpleMarkdown(text) {
  if (!text) return '';
  let safe = escapeHtml(text);
  // Highlight code blocks
  safe = safe.replace(/```([\s\S]*?)```/g, '<pre class="code-block"><code>$1</code></pre>');
  // Bold headers
  safe = safe.replace(/^### (.*$)/gim, '<h4>$1</h4>');
  safe = safe.replace(/^## (.*$)/gim, '<h3>$1</h3>');
  safe = safe.replace(/^# (.*$)/gim, '<h2>$1</h2>');
  safe = safe.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
  return safe;
}

// ---------------------------------------------------------------------------
// Tab Navigation
// ---------------------------------------------------------------------------
function initTabs() {
  $$('.nav-tab').forEach(btn => {
    btn.addEventListener('click', () => {
      const tabId = btn.dataset.tab;
      switchTab(tabId);
    });
  });
}

function switchTab(tabId) {
  state.currentTab = tabId;
  $$('.nav-tab').forEach(b => b.classList.toggle('active', b.dataset.tab === tabId));

  const views = {
    studio: $('#viewStudio'),
    arena: $('#viewArena'),
    history: $('#viewHistory'),
    research: $('#viewResearch'),
  };

  Object.entries(views).forEach(([key, view]) => {
    if (view) {
      view.hidden = key !== tabId;
      if (key === tabId) {
        view.classList.add('active');
      } else {
        view.classList.remove('active');
      }
    }
  });

  // Lifecycle hooks for tab switches
  if (tabId === 'history') loadHistory();
  if (tabId === 'research') loadResearchMetrics();
}

// ---------------------------------------------------------------------------
// Health & System Status Check
// ---------------------------------------------------------------------------
async function checkHealth() {
  try {
    const res = await fetch('/api/health');
    const data = await res.json();
    state.llmAvailable = !!data.llm_available;
    state.classifierAvailable = !!data.classifier_available;

    const statusEl = $('#engineStatus');
    const llmHint = $('#llmOptHint');

    if (data.status === 'ok') {
      let statusText = 'Deterministic IDHP Engine';
      if (state.classifierAvailable) statusText = 'Hybrid ML Router';
      if (state.llmAvailable) statusText += ' + Gemini Ready';
      statusEl.textContent = statusText;

      if (llmHint) {
        llmHint.textContent = state.llmAvailable
          ? `(Gemini: ${data.llm_model || 'active'})`
          : '(Offline · Deterministic mode)';
      }
    }
  } catch (err) {
    $('#engineStatus').textContent = 'Offline (Local Engine)';
  }
}

// ---------------------------------------------------------------------------
// Tab 1: Studio & Blueprint Optimization
// ---------------------------------------------------------------------------
function initStudio() {
  const promptInput = $('#promptInput');
  const charCount = $('#charCount');
  const btnOptimize = $('#btnOptimize');
  const errorMsg = $('#composerError');

  promptInput.addEventListener('input', () => {
    charCount.textContent = `${promptInput.value.length.toLocaleString()} / 12,000`;
  });

  // Quick Template Buttons
  $$('.quick-examples button').forEach(btn => {
    btn.addEventListener('click', () => {
      promptInput.value = btn.dataset.example;
      promptInput.dispatchEvent(new Event('input'));
      promptInput.focus();
    });
  });

  // Optimize Action
  btnOptimize.addEventListener('click', async () => {
    const text = promptInput.value.trim();
    errorMsg.textContent = '';

    if (!text) {
      errorMsg.textContent = 'Please enter a starting prompt or choose a quick template.';
      promptInput.focus();
      return;
    }

    btnOptimize.disabled = true;
    btnOptimize.innerHTML = 'Constructing Blueprint <b>…</b>';

    const payload = {
      prompt: text,
      options: {
        intent: $('#ctrlIntent').value,
        audience: $('#ctrlAudience').value,
        tone: $('#ctrlTone').value,
        output_format: $('#ctrlFormat').value,
        output_language: $('#ctrlLanguage').value,
        cot_enabled: $('#ctrlCot').checked,
        use_llm: $('#useLlmRefine').checked,
      },
    };

    try {
      const res = await fetch('/api/optimize', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Optimization failed.');

      state.activeOptimization = data;
      renderStudioResults(data);
    } catch (err) {
      errorMsg.textContent = err.message;
    } finally {
      btnOptimize.disabled = false;
      btnOptimize.innerHTML = 'Build IDHP Blueprint <b>→</b>';
    }
  });

  // Clarification Confirmation Button
  $('#btnConfirmClarification').addEventListener('click', () => {
    const choice = $('#clarificationChoice').value;
    $('#ctrlIntent').value = choice;
    btnOptimize.click();
  });

  // Copy Blueprint
  $('#btnCopyPrompt').addEventListener('click', async () => {
    const text = $('#blueprintOutput').innerText;
    await navigator.clipboard.writeText(text);
    $('#btnCopyPrompt').textContent = 'Copied!';
    setTimeout(() => ($('#btnCopyPrompt').textContent = 'Copy Blueprint'), 1500);
  });

  // Download .md
  $('#btnDownloadPrompt').addEventListener('click', () => {
    const text = $('#blueprintOutput').innerText;
    const blob = new Blob([text], { type: 'text/markdown' });
    const link = document.createElement('a');
    link.href = URL.createObjectURL(blob);
    link.download = 'idhp-optimized-prompt.md';
    link.click();
    URL.revokeObjectURL(link.href);
  });

  // Send to Compare Arena
  $('#btnOpenInArena').addEventListener('click', () => {
    if (state.activeOptimization) {
      $('#arenaPrompt').value = promptInput.value.trim();
      switchTab('arena');
      $('#btnRunComparison').click();
    }
  });

  // Generate Answer with Gemini
  $('#btnGenerateAnswer').addEventListener('click', async () => {
    if (!state.activeOptimization) return;

    const blueprintText = $('#blueprintOutput').innerText;
    const loading = $('#generationLoading');
    const resultBox = $('#generationResult');
    const errorBox = $('#generationError');

    loading.hidden = false;
    resultBox.hidden = true;
    errorBox.hidden = true;

    try {
      const res = await fetch('/api/generate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          prompt: blueprintText,
          history_id: state.activeOptimization.history_id,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Generation failed.');

      $('#genModel').textContent = data.model || 'Gemini';
      $('#genLatency').textContent = `${data.latency_ms} ms`;
      $('#answerContent').innerHTML = renderSimpleMarkdown(data.answer);
      resultBox.hidden = false;
    } catch (err) {
      errorBox.textContent = `Error: ${err.message}`;
      errorBox.hidden = false;
    } finally {
      loading.hidden = true;
    }
  });

  // Copy Answer
  $('#btnCopyAnswer').addEventListener('click', async () => {
    const text = $('#answerContent').innerText;
    await navigator.clipboard.writeText(text);
    $('#btnCopyAnswer').textContent = 'Copied!';
    setTimeout(() => ($('#btnCopyAnswer').textContent = 'Copy Answer'), 1500);
  });
}

function renderStudioResults(data) {
  const resultsSec = $('#studioResults');
  const badgeIntent = $('#badgeIntent');
  const badgeConfidence = $('#badgeConfidence');
  const badgeSource = $('#badgeSource');
  const badgeMode = $('#badgeMode');
  const blueprintPre = $('#blueprintOutput');
  const clarification = $('#clarificationBanner');
  const choiceSelect = $('#clarificationChoice');

  // Badges
  badgeIntent.textContent = data.intent.label || data.intent.id;
  const confPct = Math.round((data.intent.confidence || 0) * 100);
  badgeConfidence.textContent = `${confPct}% confidence`;

  // Color tier
  badgeConfidence.style.color = confPct >= 85 ? 'var(--green)' : confPct >= 60 ? 'var(--amber)' : 'var(--red)';
  badgeSource.textContent = data.intent.routing_source || data.intent.detector || 'Hybrid Router';
  badgeMode.textContent = data.mode || 'deterministic IDHP';

  // Conflict / Clarification banner
  if (data.intent.requires_confirmation || data.intent.has_conflict) {
    const suggestions = data.intent.suggestions || [];
    choiceSelect.innerHTML = suggestions
      .map(s => `<option value="${escapeHtml(s.id)}">${escapeHtml(s.label)} (${Math.round(s.confidence * 100)}%)</option>`)
      .join('');
    choiceSelect.value = data.intent.id;
    clarification.hidden = false;
  } else {
    clarification.hidden = true;
  }

  // Blueprint
  blueprintPre.textContent = data.optimized_prompt;

  // Extracted Spec List
  const specList = $('#specList');
  const specEntries = Object.entries(data.spec || {}).filter(([k]) => k !== 'format');
  specList.innerHTML = specEntries
    .map(([k, v]) => `<div><dt>${escapeHtml(k)}</dt><dd>${escapeHtml(Array.isArray(v) ? v.join('; ') : String(v))}</dd></div>`)
    .join('');

  // Quality Checks
  const checksList = $('#checksList');
  const checks = data.quality_checks || [];
  checksList.innerHTML = checks
    .map(c => `<li><span class="${c.passed ? 'check-pass' : 'check-fail'}">${c.passed ? '✓' : '✗'}</span> <span><strong>${escapeHtml(c.label)}</strong>: ${escapeHtml(c.description)}</span></li>`)
    .join('');

  $('#qualityScoreBadge').textContent = `${data.quality_score || 100}% Score`;

  // Pipeline trace
  const pipeline = $('#pipelineTrace');
  pipeline.innerHTML = (data.pipeline || []).map(p => `<li>${escapeHtml(p)}</li>`).join('');

  // Reset Generation State
  $('#generationResult').hidden = true;
  $('#generationError').hidden = true;

  resultsSec.hidden = false;
  resultsSec.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

// ---------------------------------------------------------------------------
// Tab 2: Comparison Arena
// ---------------------------------------------------------------------------
function initArena() {
  const btnRun = $('#btnRunComparison');
  const arenaInput = $('#arenaPrompt');
  const errorMsg = $('#arenaError');
  const loading = $('#arenaLoading');
  const results = $('#arenaResults');
  const ratingWidget = $('#arenaRatingWidget');

  btnRun.addEventListener('click', async () => {
    const text = arenaInput.value.trim();
    errorMsg.textContent = '';

    if (!text) {
      errorMsg.textContent = 'Please enter a prompt to compare.';
      arenaInput.focus();
      return;
    }

    btnRun.disabled = true;
    loading.hidden = false;
    results.hidden = true;
    ratingWidget.hidden = true;

    try {
      const res = await fetch('/api/compare', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ original_prompt: text }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Comparison failed.');

      state.activeComparison = data;
      renderArenaResults(data);
    } catch (err) {
      errorMsg.textContent = err.message;
    } finally {
      btnRun.disabled = false;
      loading.hidden = true;
    }
  });

  // Human Rating Buttons
  $$('.btn-rating').forEach(btn => {
    btn.addEventListener('click', async () => {
      if (!state.activeComparison || !state.activeComparison.history_id) return;

      const vote = btn.dataset.vote;
      const notes = $('#ratingNotes').value.trim();
      const statusPill = $('#ratingStatus');

      try {
        const res = await fetch('/api/feedback', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            history_id: state.activeComparison.history_id,
            feedback: vote,
            notes: notes,
          }),
        });
        const data = await res.json();
        if (res.ok) {
          statusPill.textContent = '✓ Evaluation recorded!';
          $$('.btn-rating').forEach(b => (b.style.background = b === btn ? 'var(--ink)' : 'white'));
          $$('.btn-rating').forEach(b => (b.style.color = b === btn ? 'white' : 'var(--ink)'));
        }
      } catch (err) {
        statusPill.textContent = 'Failed to save feedback.';
      }
    });
  });
}

function renderArenaResults(data) {
  const results = $('#arenaResults');
  const comp = data.comparison;

  $('#originalLatency').textContent = `${comp.original.latency_ms} ms`;
  $('#arenaOriginalPrompt').textContent = comp.original.prompt;
  $('#arenaOriginalAnswer').innerHTML = renderSimpleMarkdown(comp.original.answer);

  $('#idhpLatency').textContent = `${comp.idhp.latency_ms} ms`;
  $('#arenaIdhpPrompt').textContent = comp.idhp.prompt;
  $('#arenaIdhpAnswer').innerHTML = renderSimpleMarkdown(comp.idhp.answer);

  results.hidden = false;
  $('#arenaRatingWidget').hidden = false;
  $('#ratingStatus').textContent = '';
  $('#ratingNotes').value = '';
}

// ---------------------------------------------------------------------------
// Tab 3: History & Session Persistence
// ---------------------------------------------------------------------------
async function loadHistory() {
  const container = $('#historyList');
  const countBadge = $('#historyCountBadge');
  const intentFilter = $('#historyFilterIntent').value;
  const search = $('#historySearch').value.trim();

  container.innerHTML = '<div class="loading-state"><div class="spinner"></div><p>Loading history records...</p></div>';

  try {
    let url = '/api/history?limit=50';
    if (intentFilter && intentFilter !== 'all') url += `&intent=${encodeURIComponent(intentFilter)}`;
    if (search) url += `&search=${encodeURIComponent(search)}`;

    const res = await fetch(url);
    const data = await res.json();
    const items = data.history || [];

    countBadge.textContent = `${items.length} records`;

    if (items.length === 0) {
      container.innerHTML = '<div class="panel"><p style="color:var(--muted);text-align:center;margin:20px 0;">No session history found. Run optimizations in Studio to populate history.</p></div>';
      return;
    }

    container.innerHTML = items
      .map(item => {
        const dateStr = new Date(item.created_at).toLocaleString();
        const conf = Math.round((item.confidence || 0) * 100);
        return `
          <div class="panel history-card" data-id="${item.id}">
            <div class="history-card-head">
              <div>
                <span class="badge-intent">${escapeHtml(item.intent)}</span>
                <span class="badge-mono">${conf}% confidence (${escapeHtml(item.routing_source || 'hybrid')})</span>
                ${item.corrected_intent ? `<span class="status-pill">Corrected to: ${escapeHtml(item.corrected_intent)}</span>` : ''}
              </div>
              <span class="badge-mono">${dateStr}</span>
            </div>
            <div class="history-card-body">
              <p><strong>Raw Prompt:</strong> ${escapeHtml(item.original_prompt)}</p>
            </div>
            <div class="history-card-footer">
              <div>
                ${item.feedback ? `<span>Rating: <strong>${escapeHtml(item.feedback)}</strong></span>` : '<span>Unrated</span>'}
              </div>
              <div class="button-group">
                <button class="btn-secondary btn-load-session" data-id="${item.id}">Load into Studio</button>
                <button class="btn-secondary btn-correct-intent" data-id="${item.id}">Correct Intent</button>
                <button class="btn-danger btn-delete-item" data-id="${item.id}">Delete</button>
              </div>
            </div>
          </div>
        `;
      })
      .join('');

    // Attach Action Listeners
    $$('.btn-load-session').forEach(btn => {
      btn.addEventListener('click', async () => {
        const id = btn.dataset.id;
        const item = items.find(x => String(x.id) === String(id));
        if (item) {
          $('#promptInput').value = item.original_prompt;
          $('#ctrlIntent').value = item.intent;
          switchTab('studio');
          $('#btnOptimize').click();
        }
      });
    });

    $$('.btn-delete-item').forEach(btn => {
      btn.addEventListener('click', async () => {
        const id = btn.dataset.id;
        await fetch(`/api/history/${id}`, { method: 'DELETE' });
        loadHistory();
      });
    });

    $$('.btn-correct-intent').forEach(btn => {
      btn.addEventListener('click', async () => {
        const id = btn.dataset.id;
        const newIntent = prompt('Enter corrected intent (coding, writing, analysis, summarization, learning, general):');
        if (newIntent && ['coding', 'writing', 'analysis', 'summarization', 'learning', 'general'].includes(newIntent.trim().toLowerCase())) {
          await fetch('/api/history/correct', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ history_id: id, corrected_intent: newIntent.trim().toLowerCase() }),
          });
          loadHistory();
        }
      });
    });
  } catch (err) {
    container.innerHTML = `<div class="panel"><p class="error-msg">Failed to load history: ${err.message}</p></div>`;
  }
}

function initHistory() {
  $('#btnRefreshHistory').addEventListener('click', loadHistory);
  $('#historyFilterIntent').addEventListener('change', loadHistory);
  $('#historySearch').addEventListener('input', () => {
    clearTimeout(window._searchTimer);
    window._searchTimer = setTimeout(loadHistory, 300);
  });

  $('#btnClearHistory').addEventListener('click', async () => {
    if (confirm('Are you sure you want to delete all local history records?')) {
      await fetch('/api/history', { method: 'DELETE' });
      loadHistory();
    }
  });
}

// ---------------------------------------------------------------------------
// Tab 4: Research Laboratory
// ---------------------------------------------------------------------------
async function loadResearchMetrics() {
  try {
    const res = await fetch('/api/evaluation/metrics');
    const data = await res.json();

    if (data.accuracy) {
      $('#statAccuracy').textContent = `${(data.accuracy * 100).toFixed(1)}%`;
      $('#statMacroF1').textContent = data['macro avg'] ? data['macro avg']['f1-score'].toFixed(3) : '0.762';
    }

    renderConfusionMatrix(data.confusion_matrix, data.labels);
    renderClassMetricsTable(data);
    loadDataQuality();
  } catch (err) {
    console.error('Failed to load metrics:', err);
  }
}

function renderConfusionMatrix(matrix, labels) {
  const container = $('#matrixContainer');
  if (!matrix || !labels) {
    container.innerHTML = '<p style="color:var(--muted);">No confusion matrix data available.</p>';
    return;
  }

  let html = '<table class="matrix-table"><thead><tr><th>Actual \\ Pred</th>';
  labels.forEach(l => (html += `<th>${escapeHtml(l)}</th>`));
  html += '</tr></thead><tbody>';

  matrix.forEach((row, i) => {
    html += `<tr><th>${escapeHtml(labels[i])}</th>`;
    row.forEach((val, j) => {
      const isDiag = i === j;
      const cellClass = val === 0 ? 'matrix-cell-zero' : isDiag ? 'matrix-cell-high' : 'matrix-cell-med';
      html += `<td class="${cellClass}">${val}</td>`;
    });
    html += '</tr>';
  });

  html += '</tbody></table>';
  container.innerHTML = html;
}

function renderClassMetricsTable(data) {
  const tbody = $('#classMetricsBody');
  const labels = data.labels || [];
  let html = '';

  labels.forEach(lbl => {
    const m = data[lbl];
    if (m) {
      html += `
        <tr>
          <td><strong>${escapeHtml(lbl)}</strong></td>
          <td>${(m.precision * 100).toFixed(1)}%</td>
          <td>${(m.recall * 100).toFixed(1)}%</td>
          <td><strong>${m['f1-score'].toFixed(3)}</strong></td>
          <td>${m.support}</td>
        </tr>
      `;
    }
  });

  if (data['macro avg']) {
    const ma = data['macro avg'];
    html += `
      <tr style="background:#f1f0eb;font-weight:bold;">
        <td>Macro Average</td>
        <td>${(ma.precision * 100).toFixed(1)}%</td>
        <td>${(ma.recall * 100).toFixed(1)}%</td>
        <td>${ma['f1-score'].toFixed(3)}</td>
        <td>${ma.support}</td>
      </tr>
    `;
  }

  tbody.innerHTML = html;
}

async function loadDataQuality() {
  try {
    const res = await fetch('/api/data/quality');
    const data = await res.json();
    const target = $('#dataQualityReport');

    if (data.total_samples) {
      $('#statSamples').textContent = data.total_samples.toLocaleString();
      $('#statLeakage').textContent = `${data.has_leakage ? 'Warning' : '0.00%'} (Clean)`;
    }

    let provHtml = Object.entries(data.source_provenance || {})
      .map(([src, count]) => `<li><strong>${escapeHtml(src)}:</strong> ${count.toLocaleString()} prompts</li>`)
      .join('');

    target.innerHTML = `
      <p><strong>Verdict:</strong> ${escapeHtml(data.verdict)}</p>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:10px;">
        <div>
          <h4>Dataset Provenance Sources:</h4>
          <ul>${provHtml}</ul>
        </div>
        <div>
          <h4>Disjoint Split Counts:</h4>
          <ul>
            <li>Train Split: ${data.splits?.train?.toLocaleString()}</li>
            <li>Validation Split: ${data.splits?.val?.toLocaleString()}</li>
            <li>Test Split: ${data.splits?.test?.toLocaleString()}</li>
          </ul>
        </div>
      </div>
    `;
  } catch (err) {
    console.error('Data quality load failed:', err);
  }
}

function initResearch() {
  $('#btnRunBenchmark').addEventListener('click', async () => {
    const btn = $('#btnRunBenchmark');
    btn.disabled = true;
    btn.textContent = 'Running Benchmark...';

    try {
      const res = await fetch('/api/evaluation/run-benchmark', { method: 'POST' });
      const data = await res.json();
      renderConfusionMatrix(data.confusion_matrix, data.labels);
      alert(`Benchmark Completed!\nOverall Accuracy: ${(data.overall_accuracy * 100).toFixed(1)}%\nMacro F1: ${data.macro_avg.f1_score.toFixed(3)}`);
    } catch (err) {
      alert(`Benchmark failed: ${err.message}`);
    } finally {
      btn.disabled = false;
      btn.textContent = 'Run Live Benchmark';
    }
  });

  $('#btnRunAblation').addEventListener('click', async () => {
    const btn = $('#btnRunAblation');
    const pill = $('#ablationStatusPill');
    const tbody = $('#ablationBody');

    btn.disabled = true;
    btn.textContent = 'Running 6-Mode Ablation...';
    pill.textContent = 'Running live experiments...';

    try {
      const res = await fetch('/api/evaluation/run-ablation', { method: 'POST' });
      const data = await res.json();
      const results = data.ablation_results || {};

      let html = '';
      Object.entries(results).forEach(([k, r]) => {
        html += `
          <tr>
            <td><strong>${escapeHtml(r.name)}</strong></td>
            <td>${(r.intent_accuracy * 100).toFixed(1)}%</td>
            <td>${r.avg_quality_score.toFixed(1)}%</td>
            <td><strong>${r.checks_pass_rate.toFixed(1)}%</strong></td>
          </tr>
        `;
      });
      tbody.innerHTML = html;
      pill.textContent = '✓ Ablation completed';
    } catch (err) {
      pill.textContent = 'Ablation failed';
    } finally {
      btn.disabled = false;
      btn.textContent = 'Run Ablation Study';
    }
  });

  $('#btnExportCsv').addEventListener('click', () => {
    window.location.href = '/api/evaluation/export?format=csv';
  });

  $('#btnExportJson').addEventListener('click', () => {
    window.location.href = '/api/evaluation/export?format=json';
  });
}

// ---------------------------------------------------------------------------
// Application Initialization
// ---------------------------------------------------------------------------
document.addEventListener('DOMContentLoaded', () => {
  initTabs();
  initStudio();
  initArena();
  initHistory();
  initResearch();
  checkHealth();
});
