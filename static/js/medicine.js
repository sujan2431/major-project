// =============================================================================
//  medicine.js — Medicine App & Pharmacy Hub (Demo Reminder + Pharmacy Links)
//  All user-entered text is rendered strictly via textContent (XSS-safe).
// =============================================================================

(function () {
  const STORAGE_KEY = 'pneumodetect_medicine_reminders_v1';

  function loadReminders() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      const parsed = raw ? JSON.parse(raw) : [];
      return Array.isArray(parsed) ? parsed : [];
    } catch (e) {
      return [];
    }
  }

  function saveReminders(list) {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(list));
    } catch (e) {
      // Ignore storage quota errors
    }
  }

  document.addEventListener('DOMContentLoaded', () => {
    const modal = document.getElementById('medicine-modal');
    const btnOpenNav = document.getElementById('btn-open-medicine');
    const btnOpenResults = document.getElementById('btn-open-medicine-results');
    const btnClose = document.getElementById('btn-close-medicine');

    const tabPharmacies = document.getElementById('med-tab-pharmacies');
    const tabReminders = document.getElementById('med-tab-reminders');
    const panelPharmacies = document.getElementById('med-panel-pharmacies');
    const panelReminders = document.getElementById('med-panel-reminders');

    const form = document.getElementById('med-reminder-form');
    const nameInput = document.getElementById('med-name-input');
    const timeInput = document.getElementById('med-time-input');
    const noteInput = document.getElementById('med-note-input');
    const listContainer = document.getElementById('med-reminder-list');
    const countBadge = document.getElementById('med-reminder-count');

    if (!modal) return;

    function openModal() {
      modal.classList.add('active');
      renderReminders();
    }

    function closeModal() {
      modal.classList.remove('active');
    }

    if (btnOpenNav) btnOpenNav.addEventListener('click', openModal);
    if (btnOpenResults) btnOpenResults.addEventListener('click', openModal);
    if (btnClose) btnClose.addEventListener('click', closeModal);

    modal.addEventListener('click', (e) => {
      if (e.target === modal) closeModal();
    });

    function switchTab(tab) {
      const showPharm = tab === 'pharmacies';
      if (tabPharmacies) tabPharmacies.classList.toggle('active', showPharm);
      if (tabReminders) tabReminders.classList.toggle('active', !showPharm);
      if (panelPharmacies) panelPharmacies.style.display = showPharm ? 'block' : 'none';
      if (panelReminders) panelReminders.style.display = showPharm ? 'none' : 'block';
    }

    if (tabPharmacies) tabPharmacies.addEventListener('click', () => switchTab('pharmacies'));
    if (tabReminders) tabReminders.addEventListener('click', () => switchTab('reminders'));

    function renderReminders() {
      if (!listContainer) return;
      const reminders = loadReminders();
      if (countBadge) countBadge.textContent = String(reminders.length);
      listContainer.textContent = '';

      if (reminders.length === 0) {
        const empty = document.createElement('div');
        empty.style.cssText = 'text-align:center; padding:1.4rem 1rem; color:var(--text-muted); font-size:0.88rem; border:1px dashed rgba(148,163,184,0.25); border-radius:10px;';
        empty.textContent = 'No medicine reminders saved yet. Add a prescribed medicine above.';
        listContainer.appendChild(empty);
        return;
      }

      reminders.forEach((item, idx) => {
        const row = document.createElement('div');
        row.style.cssText = 'display:flex; align-items:center; justify-content:space-between; gap:0.75rem; padding:0.85rem 1rem; border-radius:10px; background:rgba(15,23,42,0.65); border:1px solid ' + (item.taken ? 'rgba(16,185,129,0.45)' : 'rgba(56,189,248,0.25)') + '; flex-wrap:wrap;';

        const info = document.createElement('div');
        info.style.cssText = 'flex:1; min-width:180px;';

        const title = document.createElement('div');
        title.style.cssText = 'font-weight:600; font-size:0.95rem; color:' + (item.taken ? '#6ee7b7' : '#f8fafc') + ';' + (item.taken ? ' text-decoration:line-through;' : '');
        title.textContent = item.name;

        const meta = document.createElement('div');
        meta.style.cssText = 'font-size:0.8rem; color:#94a3b8; margin-top:0.2rem;';
        meta.textContent = 'Time: ' + (item.time || 'Anytime') + (item.note ? ' · ' + item.note : '');

        info.appendChild(title);
        info.appendChild(meta);

        const actions = document.createElement('div');
        actions.style.cssText = 'display:flex; gap:0.45rem; align-items:center;';

        const toggleBtn = document.createElement('button');
        toggleBtn.type = 'button';
        toggleBtn.className = 'btn';
        toggleBtn.style.cssText = 'padding:0.4rem 0.75rem; font-size:0.78rem; border-radius:8px; cursor:pointer; background:' + (item.taken ? 'rgba(16,185,129,0.22)' : 'rgba(6,182,212,0.16)') + '; border:1px solid ' + (item.taken ? 'rgba(16,185,129,0.5)' : 'rgba(6,182,212,0.4)') + '; color:' + (item.taken ? '#6ee7b7' : '#7dd3fc') + ';';
        toggleBtn.textContent = item.taken ? '✓ Taken' : 'Mark Taken';
        toggleBtn.addEventListener('click', () => {
          const current = loadReminders();
          if (current[idx]) {
            current[idx].taken = !current[idx].taken;
            saveReminders(current);
            renderReminders();
          }
        });

        const delBtn = document.createElement('button');
        delBtn.type = 'button';
        delBtn.className = 'btn';
        delBtn.style.cssText = 'padding:0.4rem 0.65rem; font-size:0.78rem; border-radius:8px; cursor:pointer; background:rgba(239,68,68,0.15); border:1px solid rgba(239,68,68,0.4); color:#fca5a5;';
        delBtn.textContent = 'Delete';
        delBtn.addEventListener('click', () => {
          const current = loadReminders();
          current.splice(idx, 1);
          saveReminders(current);
          renderReminders();
        });

        actions.appendChild(toggleBtn);
        actions.appendChild(delBtn);
        row.appendChild(info);
        row.appendChild(actions);
        listContainer.appendChild(row);
      });
    }

    if (form) {
      form.addEventListener('submit', (e) => {
        e.preventDefault();
        const name = (nameInput.value || '').trim();
        if (!name) return;
        const reminders = loadReminders();
        reminders.unshift({
          name: name.slice(0, 80),
          time: (timeInput.value || '').trim(),
          note: (noteInput.value || '').trim().slice(0, 120),
          taken: false,
        });
        saveReminders(reminders);
        form.reset();
        renderReminders();
      });
    }

    renderReminders();
  });
})();
