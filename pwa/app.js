/* ── State ───────────────────────────────────────────────────────────────── */
const state = {
  stagedFiles:  [],
  streaming:    false,
  documents:    [],
  totalChunks:  0,
};

/* ── DOM refs ────────────────────────────────────────────────────────────── */
const $ = id => document.getElementById(id);

const dropZone      = $('drop-zone');
const fileInput     = $('file-input');
const stagedList    = $('staged-list');
const ingestBtn     = $('ingest-btn');
const uploadStatus  = $('upload-status');
const docList       = $('doc-list');
const docEmpty      = $('doc-empty');
const dbStats       = $('db-stats');
const clearDbBtn    = $('clear-db-btn');
const messages      = $('messages');
const emptyState    = $('empty-state');
const msgInput      = $('msg-input');
const sendBtn       = $('send-btn');
const sourcesList   = $('sources-list');
const sourcesCount  = $('sources-count');
const modelSelect   = $('model-select');
const topkSlider    = $('topk');
const topkVal       = $('topk-val');
const headerStatus  = $('header-status');
const toastEl       = $('toast');
const progressEl    = $('progress');

// Menu & dialog
const menuBtn       = $('menu-btn');
const menuDropdown  = $('menu-dropdown');
const menuAbout     = $('menu-about');
const menuTheme     = $('menu-theme');
const menuClearChat = $('menu-clear-chat');
const aboutOverlay  = $('about-overlay');
const aboutClose    = $('about-close');

/* ── Toast ───────────────────────────────────────────────────────────────── */
let toastTimer;
function showToast(msg, type = '') {
  toastEl.textContent = msg;
  toastEl.className = 'show ' + type;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { toastEl.className = ''; }, 2800);
}

/* ── Progress bar ────────────────────────────────────────────────────────── */
function setProgress(pct) {
  progressEl.style.width = pct + '%';
  if (pct >= 100) setTimeout(() => { progressEl.style.width = '0%'; }, 400);
}

/* ── Menu ────────────────────────────────────────────────────────────────── */
function openMenu() {
  menuDropdown.classList.remove('hidden');
  menuBtn.classList.add('active');
}

function closeMenu() {
  menuDropdown.classList.add('hidden');
  menuBtn.classList.remove('active');
}

menuBtn.addEventListener('click', e => {
  e.stopPropagation();
  menuDropdown.classList.contains('hidden') ? openMenu() : closeMenu();
});

document.addEventListener('click', e => {
  if (!menuDropdown.contains(e.target) && e.target !== menuBtn) closeMenu();
});

document.addEventListener('keydown', e => {
  if (e.key === 'Escape') {
    closeMenu();
    closeAbout();
  }
});

/* ── About dialog ────────────────────────────────────────────────────────── */
function openAbout() {
  aboutOverlay.classList.remove('hidden');
  closeMenu();
}

function closeAbout() {
  aboutOverlay.classList.add('hidden');
}

menuAbout.addEventListener('click', openAbout);
aboutClose.addEventListener('click', closeAbout);
aboutOverlay.addEventListener('click', e => {
  if (e.target === aboutOverlay) closeAbout();
});

/* ── Clear chat (from menu) ──────────────────────────────────────────────── */
menuClearChat.addEventListener('click', () => {
  clearChat();
  closeMenu();
});

/* ── Theme toggle ────────────────────────────────────────────────────────── */
const THEME_KEY = 'ollama-rag-theme';

function applyTheme(theme) {
  const isLight = theme === 'light';
  document.body.classList.toggle('light', isLight);
  menuTheme.textContent = isLight ? '\u2600 Dark mode' : '\u263E Light mode';
  // Update the PWA theme-color meta tag
  document.querySelector('meta[name="theme-color"]')
    .setAttribute('content', isLight ? '#f4f2ed' : '#0f0f13');
}

function toggleTheme() {
  const isLight = document.body.classList.contains('light');
  const next = isLight ? 'dark' : 'light';
  localStorage.setItem(THEME_KEY, next);
  applyTheme(next);
  closeMenu();
}

menuTheme.addEventListener('click', toggleTheme);

// Apply saved theme on load (before first paint)
applyTheme(localStorage.getItem(THEME_KEY) || 'dark');

/* ── Models ──────────────────────────────────────────────────────────────── */
async function loadModels() {
  try {
    const r = await fetch('/api/models');
    const { models } = await r.json();
    modelSelect.innerHTML = models.map(m =>
      `<option value="${m}">${m}</option>`
    ).join('');
    headerStatus.textContent = 'ready';
    headerStatus.className = 'header-status ready';
    sendBtn.disabled = false;
  } catch {
    headerStatus.textContent = 'ollama offline';
    modelSelect.innerHTML = '<option>llama3.2</option>';
  }
}

/* ── Documents ───────────────────────────────────────────────────────────── */
async function loadDocuments() {
  try {
    const r = await fetch('/api/documents');
    const { documents, total_chunks } = await r.json();
    state.documents = documents;
    state.totalChunks = total_chunks || 0;
    renderDocList();
    dbStats.textContent = `${state.totalChunks.toLocaleString()} chunks`;
  } catch {}
}

function renderDocList() {
  docList.querySelectorAll('.doc-item').forEach(el => el.remove());
  if (!state.documents.length) {
    docEmpty.style.display = '';
    return;
  }
  docEmpty.style.display = 'none';
  state.documents.forEach(src => {
    const fname = src.split('/').pop().split('\\').pop();
    const el = document.createElement('div');
    el.className = 'doc-item';
    el.innerHTML = `<span class="doc-icon">&#x1F4C4;</span>
                    <span class="doc-name" title="${escHtml(src)}">${escHtml(fname)}</span>`;
    docList.insertBefore(el, docEmpty);
  });
}

/* ── File staging ────────────────────────────────────────────────────────── */
function stageFiles(files) {
  Array.from(files).forEach(f => {
    if (!f.name.toLowerCase().endsWith('.pdf')) return;
    if (state.stagedFiles.find(s => s.name === f.name)) return;
    state.stagedFiles.push(f);
  });
  renderStaged();
}

function renderStaged() {
  stagedList.innerHTML = '';
  state.stagedFiles.forEach((f, i) => {
    const el = document.createElement('div');
    el.className = 'staged-file';
    el.innerHTML = `<span>${escHtml(f.name)}</span>
                    <button class="remove-file" data-i="${i}" title="Remove">&#x2715;</button>`;
    stagedList.appendChild(el);
  });
  ingestBtn.disabled = state.stagedFiles.length === 0;
}

stagedList.addEventListener('click', e => {
  const btn = e.target.closest('.remove-file');
  if (!btn) return;
  state.stagedFiles.splice(+btn.dataset.i, 1);
  renderStaged();
});

/* ── Drag & drop ─────────────────────────────────────────────────────────── */
dropZone.addEventListener('dragover',  e => { e.preventDefault(); dropZone.classList.add('dragover'); });
dropZone.addEventListener('dragleave', ()  => dropZone.classList.remove('dragover'));
dropZone.addEventListener('drop', e => {
  e.preventDefault();
  dropZone.classList.remove('dragover');
  stageFiles(e.dataTransfer.files);
});
fileInput.addEventListener('change', () => {
  stageFiles(fileInput.files);
  fileInput.value = '';
});

/* ── Ingest ──────────────────────────────────────────────────────────────── */
ingestBtn.addEventListener('click', async () => {
  if (!state.stagedFiles.length) return;
  ingestBtn.disabled = true;
  ingestBtn.textContent = 'Ingesting\u2026';
  uploadStatus.textContent = '';
  uploadStatus.className = 'upload-status';
  setProgress(20);

  const form = new FormData();
  state.stagedFiles.forEach(f => form.append('files', f));

  try {
    setProgress(50);
    const r = await fetch('/api/upload', { method: 'POST', body: form });
    setProgress(90);
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || 'Upload failed');
    uploadStatus.textContent = `\u2713 Ingested ${data.ingested.length} file(s)`;
    uploadStatus.className = 'upload-status ok';
    state.stagedFiles = [];
    renderStaged();
    showToast(`Ingested ${data.ingested.length} PDF(s)`, 'ok');
    await loadDocuments();
  } catch (e) {
    uploadStatus.textContent = '\u2717 ' + e.message;
    uploadStatus.className = 'upload-status err';
    showToast(e.message, 'err');
  } finally {
    setProgress(100);
    ingestBtn.disabled = state.stagedFiles.length === 0;
    ingestBtn.textContent = 'Ingest files';
  }
});

/* ── Clear DB ────────────────────────────────────────────────────────────── */
clearDbBtn.addEventListener('click', async () => {
  if (!confirm('Clear the entire knowledge base? This cannot be undone.')) return;
  try {
    await fetch('/api/documents', { method: 'DELETE' });
    state.documents = [];
    state.totalChunks = 0;
    renderDocList();
    dbStats.textContent = '0 chunks';
    showToast('Knowledge base cleared', 'ok');
    renderSources([]);
  } catch (e) {
    showToast('Error: ' + e.message, 'err');
  }
});

/* ── Top-K slider ────────────────────────────────────────────────────────── */
topkSlider.addEventListener('input', () => { topkVal.textContent = topkSlider.value; });

/* ── Auto-resize textarea ────────────────────────────────────────────────── */
msgInput.addEventListener('input', () => {
  msgInput.style.height = 'auto';
  msgInput.style.height = Math.min(msgInput.scrollHeight, 120) + 'px';
});

/* ── Chat ────────────────────────────────────────────────────────────────── */
let chatHistory = [];

function clearChat() {
  // Remove all message rows but keep emptyState
  messages.querySelectorAll('.msg-row').forEach(el => el.remove());
  emptyState.style.display = '';
  chatHistory = [];
  renderSources([]);
}

function hideEmptyState() {
  emptyState.style.display = 'none';
}

function addMessage(role, content = '') {
  const row = document.createElement('div');
  row.className = `msg-row ${role}`;
  const initials = role === 'user' ? 'U' : 'AI';
  row.innerHTML = `<div class="msg-avatar">${initials}</div>
                   <div class="msg-bubble"></div>`;
  messages.appendChild(row);
  const bubble = row.querySelector('.msg-bubble');
  if (content) bubble.innerHTML = formatContent(content);
  messages.scrollTop = messages.scrollHeight;
  return bubble;
}

function formatContent(text) {
  return text
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/```([\s\S]*?)```/g, '<pre><code>$1</code></pre>')
    .replace(/`([^`]+)`/g, '<code>$1</code>')
    .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
    .replace(/\*(.*?)\*/g, '<em>$1</em>')
    .replace(/\n\n/g, '</p><p>')
    .replace(/\n/g, '<br>')
    .replace(/^(.+)$/, '<p>$1</p>');
}

function addTypingIndicator() {
  const row = document.createElement('div');
  row.className = 'msg-row assistant';
  row.id = 'typing-row';
  row.innerHTML = `<div class="msg-avatar">AI</div>
                   <div class="msg-bubble">
                     <div class="typing-dots"><span></span><span></span><span></span></div>
                   </div>`;
  messages.appendChild(row);
  messages.scrollTop = messages.scrollHeight;
}

function removeTypingIndicator() {
  const el = $('typing-row');
  if (el) el.remove();
}

async function sendMessage() {
  const text = msgInput.value.trim();
  if (!text || state.streaming) return;

  hideEmptyState();
  chatHistory.push({ role: 'user', content: text });
  addMessage('user', text);
  msgInput.value = '';
  msgInput.style.height = 'auto';
  sendBtn.disabled = true;
  state.streaming = true;

  addTypingIndicator();
  renderSources(null);

  try {
    const resp = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        question: text,
        model:    modelSelect.value,
        top_k:    parseInt(topkSlider.value),
      }),
    });

    if (!resp.ok) throw new Error('Server error ' + resp.status);

    const reader  = resp.body.getReader();
    const decoder = new TextDecoder();
    let buf             = '';
    let assistantBubble = null;
    let fullAnswer      = '';

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });

      const lines = buf.split('\n');
      buf = lines.pop();

      for (const line of lines) {
        if (!line.startsWith('data: ')) continue;
        let evt;
        try { evt = JSON.parse(line.slice(6)); } catch { continue; }

        if (evt.type === 'sources') {
          renderSources(evt.payload);
        } else if (evt.type === 'token') {
          if (!assistantBubble) {
            removeTypingIndicator();
            assistantBubble = addMessage('assistant');
            assistantBubble.innerHTML = '<span class="cursor"></span>';
          }
          fullAnswer += evt.payload;
          assistantBubble.innerHTML =
            formatContent(fullAnswer) + '<span class="cursor"></span>';
          messages.scrollTop = messages.scrollHeight;
        } else if (evt.type === 'done') {
          if (assistantBubble) assistantBubble.innerHTML = formatContent(fullAnswer);
          chatHistory.push({ role: 'assistant', content: fullAnswer });
        } else if (evt.type === 'error') {
          removeTypingIndicator();
          if (!assistantBubble) assistantBubble = addMessage('assistant');
          assistantBubble.innerHTML = `<span style="color:var(--red)">\u26A0 ${escHtml(evt.payload)}</span>`;
          showToast(evt.payload, 'err');
        }
      }
    }
  } catch (e) {
    removeTypingIndicator();
    addMessage('assistant').innerHTML =
      `<span style="color:var(--red)">\u26A0 ${escHtml(e.message)}</span>`;
    showToast(e.message, 'err');
  } finally {
    state.streaming = false;
    sendBtn.disabled = false;
    msgInput.focus();
  }
}

sendBtn.addEventListener('click', sendMessage);
msgInput.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
});

/* ── Source rendering ────────────────────────────────────────────────────── */
function renderSources(sources) {
  if (sources === null) {
    sourcesList.innerHTML = `
      <div class="sources-empty">
        <div class="typing-dots"><span></span><span></span><span></span></div>
        <div>Retrieving sources\u2026</div>
      </div>`;
    sourcesCount.textContent = '\u2026';
    return;
  }
  if (!sources || !sources.length) {
    sourcesList.innerHTML = `
      <div class="sources-empty">
        <div>&#9672;</div>
        <div>Sources will appear here after your first query</div>
      </div>`;
    sourcesCount.textContent = '\u2014';
    return;
  }

  sourcesCount.textContent = sources.length;
  sourcesList.innerHTML = '';

  if (sources.some(s => s.low_confidence)) {
    const banner = document.createElement('div');
    banner.className = 'low-confidence-banner';
    banner.textContent = '\u26A0 Low relevance scores \u2014 answer may not be well-supported by the documents.';
    sourcesList.appendChild(banner);
  }

  sources.forEach((s, i) => {
    const MIN    = -5.0;
    const score  = s.score;
    const pct    = Math.max(0, Math.min(100, Math.round((score + 10) / 20 * 100)));
    const color  = score > 0 ? 'var(--green)' : score > MIN ? 'var(--amber)' : 'var(--red)';
    const scoreStr = (score >= 0 ? '+' : '') + score.toFixed(2);
    const snippet  = s.text.length > 300 ? s.text.slice(0, 300) + '\u2026' : s.text;

    const card = document.createElement('div');
    card.className = 'source-card';
    card.innerHTML = `
      <div class="source-card-header">
        <span class="source-num">#${i + 1}</span>
        <div class="source-meta">
          <div class="source-filename" title="${escHtml(s.full_source)}">${escHtml(s.source)}</div>
          <div class="source-chunk">chunk ${s.chunk}</div>
        </div>
        <div class="source-score-wrap">
          <div class="source-score" style="color:${color}">${scoreStr}</div>
          <div class="score-bar-track">
            <div class="score-bar-fill" style="width:${pct}%;background:${color}"></div>
          </div>
        </div>
      </div>
      <div class="source-snippet">${escHtml(snippet)}</div>`;
    sourcesList.appendChild(card);
  });
}

/* ── Helpers ─────────────────────────────────────────────────────────────── */
function escHtml(t) {
  return String(t)
    .replace(/&/g,'&amp;')
    .replace(/</g,'&lt;')
    .replace(/>/g,'&gt;')
    .replace(/"/g,'&quot;');
}

/* ── Init ────────────────────────────────────────────────────────────────── */
(async () => {
  await Promise.all([loadModels(), loadDocuments()]);
  msgInput.focus();
})();
