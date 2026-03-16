/**
 * kiosk.js — shared utilities for mode_idea / mode_question / mode_answer
 *
 * Loaded before each template's inline <script>. Exposes globals:
 *   navigateMode(direction)
 *   flash(msg, type?, ms?)
 *   flashEditor()
 *   doBackup()
 *   mkTitle(prefix?)
 *   makeIdleTimer(callback) → resetFn
 *   IDLE_MS
 *
 * Each template provides only its mode-specific logic (idleReset, submit, etc.).
 */

// ── Kiosk lockdown — block browser escape shortcuts ──────────────────────────
// Runs at capture phase before any template handler.
// Blocks: reload, devtools, address bar, find, print, view-source, zoom,
//         browser back/forward, new tab/window.
// Does NOT block OS-level shortcuts (Alt+Tab, Win-key, Cmd+Tab) — those
// require OS-level kiosk mode (Windows Assigned Access / macOS Guided Access).
(function () {
  const BLOCKED = new Set([
    'F1','F2','F3','F5','F7','F11','F12',
  ]);
  window.addEventListener('keydown', function (e) {
    // Named function keys
    if (BLOCKED.has(e.key)) { e.preventDefault(); e.stopPropagation(); return; }

    if (e.ctrlKey || e.metaKey) {
      const k = e.key.toLowerCase();
      // Reload
      if (k === 'r') { e.preventDefault(); e.stopPropagation(); return; }
      // DevTools / Inspector
      if (k === 'i' || k === 'j') { e.preventDefault(); e.stopPropagation(); return; }
      // View source
      if (k === 'u') { e.preventDefault(); e.stopPropagation(); return; }
      // Address bar
      if (k === 'l') { e.preventDefault(); e.stopPropagation(); return; }
      // Find in page
      if (k === 'f' || k === 'g') { e.preventDefault(); e.stopPropagation(); return; }
      // Print
      if (k === 'p') { e.preventDefault(); e.stopPropagation(); return; }
      // New tab / new window
      if (k === 't' || k === 'n') { e.preventDefault(); e.stopPropagation(); return; }
      // Close tab
      if (k === 'w') { e.preventDefault(); e.stopPropagation(); return; }
      // Zoom in / out / reset  (keep +/- for nothing else here anyway)
      if (k === '=' || k === '-' || k === '0') { e.preventDefault(); e.stopPropagation(); return; }
      // Save page
      if (k === 's' && !e.shiftKey) { e.preventDefault(); e.stopPropagation(); return; }
    }

    // Alt+Left / Alt+Right — browser back/forward
    if (e.altKey && (e.key === 'ArrowLeft' || e.key === 'ArrowRight')) {
      e.preventDefault(); e.stopPropagation();
    }
    // Alt+F4 (Windows close)
    if (e.altKey && e.key === 'F4') { e.preventDefault(); e.stopPropagation(); }
  }, { capture: true, passive: false });
}());

// ── Mode navigation ───────────────────────────────────────────────────────────
window.navigateMode = function (direction) {
  const modes = ['idea', 'question', 'answer'];
  let i = modes.indexOf(location.pathname.split('/').pop());
  if (i === -1) i = 0;
  i = direction === 'up' ? (i - 1 + modes.length) % modes.length
                         : (i + 1) % modes.length;
  const next = `/mode/${modes[i]}`;
  if (document.startViewTransition) {
    document.startViewTransition(() => { location.href = next; });
  } else {
    location.href = next;
  }
};

// ── Status flash — reads #status ─────────────────────────────────────────────
window.flash = function (msg, type = 'info', ms = 1400) {
  const el = document.getElementById('status');
  if (!el) return;
  el.className = 'status' + (type === 'ok' ? ' ok' : type === 'err' ? ' err' : '');
  el.innerHTML = msg;
  if (ms > 0) setTimeout(() => { el.textContent = ''; el.className = 'status'; }, ms);
};

// ── Editor submit flash — reads #editor ──────────────────────────────────────
window.flashEditor = function () {
  const el = document.getElementById('editor');
  if (!el) return;
  el.classList.remove('submitted');
  void el.offsetWidth; // force reflow to restart animation
  el.classList.add('submitted');
  setTimeout(() => el.classList.remove('submitted'), 600);
};

// ── DB backup (Ctrl+Shift+S) ─────────────────────────────────────────────────
window.doBackup = function () {
  fetch('/api/backup', { method: 'POST' })
    .then(r => r.json())
    .then(d => flash(d.ok ? '✓ Backup: ' + d.file : '⚠️ Backup fehlgeschlagen', d.ok ? 'ok' : 'err', 2500))
    .catch(() => flash('⚠️ Backup fehlgeschlagen', 'err', 2000));
};

// ── Timestamp title ───────────────────────────────────────────────────────────
window.mkTitle = function (prefix = 'Eintrag') {
  const d = new Date(), p = n => String(n).padStart(2, '0');
  return `${prefix} ${p(d.getDate())}.${p(d.getMonth() + 1)}.${d.getFullYear()} ${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`;
};

// ── Idle timer factory ────────────────────────────────────────────────────────
// Usage:  const resetIdleTimer = makeIdleTimer(() => { /* mode-specific reset */ });
// Call resetIdleTimer() on every keydown and after every submit.
window.IDLE_MS = 2 * 60 * 1000;

window.makeIdleTimer = function (callback) {
  let timer;
  return function reset() {
    clearTimeout(timer);
    timer = setTimeout(callback, window.IDLE_MS);
  };
};
