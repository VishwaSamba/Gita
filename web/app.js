// Empty string = same origin (works in production). Falls back to localhost for local dev.
const API_BASE = window.location.hostname === 'localhost' ? 'http://localhost:8000' : '';

// ── Session ─────────────────────────────────────────
function getSessionId() {
    let id = localStorage.getItem('gita_session_id');
    if (!id) {
        id = crypto.randomUUID();
        localStorage.setItem('gita_session_id', id);
    }
    return id;
}

// ── DOM refs ─────────────────────────────────────────
const chatArea      = document.getElementById('chatArea');
const messages      = document.getElementById('messages');
const welcome       = document.getElementById('welcome');
const input         = document.getElementById('questionInput');
const sendBtn       = document.getElementById('sendBtn');
const clearBtn      = document.getElementById('clearBtn');
const chapterItems  = document.getElementById('chapterItems');
const chapterContent = document.getElementById('chapterContent');

let isLoading = false;
let activeChapter = null;

// ── Tab switching ────────────────────────────────────
document.querySelectorAll('.tab').forEach(tab => {
    tab.addEventListener('click', () => {
        document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
        tab.classList.add('active');

        const target = tab.dataset.tab;
        document.getElementById('chatPanel').classList.toggle('hidden', target !== 'chat');
        document.getElementById('readerPanel').classList.toggle('hidden', target !== 'reader');

        if (target === 'reader') loadChapterList();
    });
});

function switchToReader(chapterNum) {
    document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
    document.querySelector('[data-tab="reader"]').classList.add('active');
    document.getElementById('chatPanel').classList.add('hidden');
    document.getElementById('readerPanel').classList.remove('hidden');
    loadChapterList().then(() => loadChapter(chapterNum));
}

// ── Clear chat ────────────────────────────────────────
clearBtn.addEventListener('click', async () => {
    try {
        await fetch(`${API_BASE}/chat/${getSessionId()}`, { method: 'DELETE' });
    } catch (_) {}
    localStorage.removeItem('gita_session_id');
    messages.innerHTML = '';
    welcome.style.display = 'block';
});

// ── Suggestion chips ──────────────────────────────────
function useSuggestion(btn) {
    input.value = btn.textContent;
    input.dispatchEvent(new Event('input'));
    sendMessage();
}

// ── Auto-resize textarea ──────────────────────────────
input.addEventListener('input', () => {
    input.style.height = 'auto';
    input.style.height = Math.min(input.scrollHeight, 130) + 'px';
});

input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        sendMessage();
    }
});

sendBtn.addEventListener('click', sendMessage);

// ── Chat helpers ──────────────────────────────────────
function scrollToBottom() { chatArea.scrollTop = chatArea.scrollHeight; }

function hideWelcome() {
    if (welcome.style.display !== 'none') welcome.style.display = 'none';
}

function escapeHtml(text) {
    return text
        .replace(/&/g, '&amp;').replace(/</g, '&lt;')
        .replace(/>/g, '&gt;').replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
}

function addUserBubble(text) {
    hideWelcome();
    const el = document.createElement('div');
    el.className = 'message user';
    el.innerHTML = `<div class="message-label">You</div>
                    <div class="bubble">${escapeHtml(text)}</div>`;
    messages.appendChild(el);
    scrollToBottom();
}

function addTypingIndicator() {
    const el = document.createElement('div');
    el.className = 'message krishna';
    el.id = 'typing-indicator';
    el.innerHTML = `<div class="message-label">Krishna</div>
                    <div class="typing"><span></span><span></span><span></span></div>`;
    messages.appendChild(el);
    scrollToBottom();
}

function removeTypingIndicator() {
    document.getElementById('typing-indicator')?.remove();
}

function addKrishnaBubble(answer, chapters) {
    const badges = chapters.length
        ? `<div class="chapters">${chapters.map(c =>
            `<button class="chapter-badge" onclick="switchToReader(${c})">Chapter ${c}</button>`
          ).join('')}</div>`
        : '';

    const el = document.createElement('div');
    el.className = 'message krishna';
    el.innerHTML = `<div class="message-label">Krishna</div>
                    <div class="bubble">${escapeHtml(answer)}</div>
                    ${badges}`;
    messages.appendChild(el);
    scrollToBottom();
}

function addErrorBubble(msg) {
    const el = document.createElement('div');
    el.className = 'message krishna';
    el.innerHTML = `<div class="message-label">Krishna</div>
                    <div class="error-bubble">${escapeHtml(msg)}</div>`;
    messages.appendChild(el);
    scrollToBottom();
}

// ── Send message ──────────────────────────────────────
async function sendMessage() {
    const question = input.value.trim();
    if (!question || isLoading) return;

    isLoading = true;
    sendBtn.disabled = true;
    input.value = '';
    input.style.height = 'auto';

    addUserBubble(question);
    addTypingIndicator();

    try {
        const res = await fetch(`${API_BASE}/chat`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ question, session_id: getSessionId() }),
        });

        if (!res.ok) {
            const err = await res.json().catch(() => ({}));
            throw new Error(err.detail || `Server error ${res.status}`);
        }

        const data = await res.json();
        removeTypingIndicator();
        addKrishnaBubble(data.answer, data.chapters_referenced ?? []);
    } catch (err) {
        removeTypingIndicator();
        addErrorBubble(
            err.message.includes('fetch')
                ? 'Could not reach the server. Make sure the API is running:\n\npython -m uvicorn main:app --reload'
                : err.message
        );
    } finally {
        isLoading = false;
        sendBtn.disabled = false;
        input.focus();
    }
}

// ── Reader: chapter list ──────────────────────────────
let chaptersLoaded = false;

async function loadChapterList() {
    if (chaptersLoaded) return;

    try {
        const res = await fetch(`${API_BASE}/book/chapters`);
        const chapters = await res.json();
        chaptersLoaded = true;

        chapterItems.innerHTML = chapters.map(ch => `
            <div class="chapter-item" data-num="${ch.num}" onclick="loadChapter(${ch.num})">
                <span class="chapter-num">${ch.roman}</span>
                <span class="chapter-name">${ch.title}</span>
            </div>
        `).join('');
    } catch (_) {
        chapterItems.innerHTML = '<div class="reader-loading">Could not load chapters.</div>';
    }
}

// ── Reader: chapter content ───────────────────────────
async function loadChapter(num) {
    if (activeChapter === num) return;
    activeChapter = num;

    // Highlight active item in sidebar
    document.querySelectorAll('.chapter-item').forEach(el => {
        el.classList.toggle('active', +el.dataset.num === num);
    });

    // Scroll sidebar item into view
    const activeItem = document.querySelector(`.chapter-item[data-num="${num}"]`);
    activeItem?.scrollIntoView({ block: 'nearest', behavior: 'smooth' });

    chapterContent.innerHTML = `<div class="reader-placeholder">
        <div class="reader-placeholder-om">ॐ</div>
        <p>Loading…</p>
    </div>`;

    try {
        const res = await fetch(`${API_BASE}/book/chapters/${num}`);
        if (!res.ok) throw new Error();
        const ch = await res.json();
        renderChapter(ch);
    } catch (_) {
        chapterContent.innerHTML = `<div class="reader-placeholder">
            <p style="color:#C97070">Could not load chapter ${num}.</p>
        </div>`;
    }
}

function renderChapter(ch) {
    const blocksHtml = ch.blocks.map(block => {
        const isKrishna = block.speaker === 'Krishna';
        const noSpeaker = !block.speaker;

        const labelHtml = noSpeaker ? '' :
            `<div class="speaker-label ${isKrishna ? 'krishna' : 'other'}">${block.speaker}</div>`;

        const textClass = isKrishna ? 'krishna-text' : 'other-text';

        return `<div class="ch-block">
            ${labelHtml}
            <div class="block-text ${textClass}">${escapeHtml(block.text)}</div>
        </div>`;
    }).join('');

    chapterContent.innerHTML = `
        <div class="ch-header">
            <div class="ch-roman">Chapter ${ch.roman}</div>
            <div class="ch-title">${escapeHtml(ch.title)}</div>
            <div class="ch-subtitle">Bhagavad Gita · Sir Edwin Arnold</div>
        </div>
        <div class="ch-blocks">${blocksHtml}</div>
    `;

    chapterContent.scrollTop = 0;
}
