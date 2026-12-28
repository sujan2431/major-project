/* =============================================================================
   PneumoDetect AI — Main Frontend JavaScript Engine
   Multi-Modal Logic, Web Audio API Recorder, Dynamic Dashboard & SocketIO Chat
   ============================================================================= */

document.addEventListener('DOMContentLoaded', () => {

  // Global State for Multi-Modal Data
  const appState = {
    xray: null,       // { result, confidence, description, image_url, image_path }
    xrayError: null,  // rejection/error message when uploaded image is not a valid X-Ray
    cough: null,      // { result, risk_level, confidence, features, audio_url }
    breathing: null,  // { result, risk_level, confidence, crackles_detected, wheezes_detected, features, audio_url }
    xrayFile: null,
    coughFile: null,
    breathingFile: null,
    patientInfo: {
      name: '',
      patient_id: '',
      age: '',
      gender: 'Male',
      date: new Date().toISOString().split('T')[0]
    }
  };

  // SocketIO Connection State
  let socket = null;

  // Initialize UI Event Handlers
  initDropzones();
  initAudioRecorders();
  initPatientForm();
  initActionButtons();
  initChatbot();
  initDoctorConsultation();
  initPwaInstall();
  initEmailModal();

  // ---------------------------------------------------------------------------
  // 1. Dropzones & File Preview Logic
  // ---------------------------------------------------------------------------
  function initDropzones() {
    setupSingleDropzone('xray-dropzone', 'xray-file-input', (file) => {
      appState.xrayFile = file;
      appState.xray = null;
      appState.xrayError = null;
      const errAlert = document.getElementById('xray-error-alert');
      if (errAlert) errAlert.style.display = 'none';
      const dashboard = document.getElementById('results-dashboard');
      if (dashboard) dashboard.style.display = 'none';
      const reader = new FileReader();
      reader.onload = (e) => {
        const preview = document.getElementById('xray-preview');
        preview.src = e.target.result;
        preview.style.display = 'block';
        document.getElementById('xray-dropzone-content').style.display = 'none';
      };
      reader.readAsDataURL(file);
    });

    setupSingleDropzone('cough-dropzone', 'cough-file-input', (file) => {
      appState.coughFile = file;
      document.getElementById('cough-file-label').textContent = `Loaded: ${file.name}`;
    });

    setupSingleDropzone('breathing-dropzone', 'breathing-file-input', (file) => {
      appState.breathingFile = file;
      document.getElementById('breathing-file-label').textContent = `Loaded: ${file.name}`;
    });
  }

  function setupSingleDropzone(zoneId, inputId, callback) {
    const zone = document.getElementById(zoneId);
    const input = document.getElementById(inputId);
    if (!zone || !input) return;

    // Click anywhere on zone (or child elements) → open file picker
    zone.addEventListener('click', (e) => {
      e.stopPropagation();
      input.click();
    });

    // Drag over — use dragenter/dragleave counter to handle child elements
    let dragCounter = 0;

    zone.addEventListener('dragenter', (e) => {
      e.preventDefault();
      dragCounter++;
      zone.classList.add('dragover');
    });

    zone.addEventListener('dragover', (e) => {
      e.preventDefault();
      e.dataTransfer.dropEffect = 'copy';
      zone.classList.add('dragover');
    });

    zone.addEventListener('dragleave', (e) => {
      dragCounter--;
      if (dragCounter <= 0) {
        dragCounter = 0;
        zone.classList.remove('dragover');
      }
    });

    zone.addEventListener('drop', (e) => {
      e.preventDefault();
      e.stopPropagation();
      dragCounter = 0;
      zone.classList.remove('dragover');
      const files = e.dataTransfer.files;
      if (files && files.length > 0) {
        callback(files[0]);
      }
    });

    // File input change handler
    input.addEventListener('change', (e) => {
      if (input.files && input.files.length > 0) {
        callback(input.files[0]);
        // Reset so same file can be re-selected
        input.value = '';
      }
    });
  }

  // ---------------------------------------------------------------------------
  // 2. Microphone Recording Logic (Web Audio API / MediaRecorder)
  // ---------------------------------------------------------------------------
  function initAudioRecorders() {
    setupAudioRecorder('btn-rec-cough', 'cough-waveform', (blob) => {
      appState.coughFile = new File([blob], 'cough_record.wav', { type: 'audio/wav' });
      document.getElementById('cough-file-label').textContent = 'Recorded Cough Clip Ready';
    });

    setupAudioRecorder('btn-rec-breathing', 'breathing-waveform', (blob) => {
      appState.breathingFile = new File([blob], 'breathing_record.wav', { type: 'audio/wav' });
      document.getElementById('breathing-file-label').textContent = 'Recorded Breathing Clip Ready';
    });
  }

  function setupAudioRecorder(btnId, canvasId, onRecordComplete) {
    const btn = document.getElementById(btnId);
    const canvas = document.getElementById(canvasId);
    if (!btn || !canvas) return;

    let mediaRecorder = null;
    let audioChunks = [];
    let isRecording = false;

    btn.addEventListener('click', async (e) => {
      e.stopPropagation();
      if (!isRecording) {
        try {
          const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
          mediaRecorder = new MediaRecorder(stream);
          audioChunks = [];

          mediaRecorder.ondataavailable = (ev) => audioChunks.push(ev.data);
          mediaRecorder.onstop = () => {
            const blob = new Blob(audioChunks, { type: 'audio/wav' });
            onRecordComplete(blob);
            stream.getTracks().forEach(track => track.stop());
          };

          mediaRecorder.start();
          isRecording = true;
          btn.classList.add('recording');
          btn.innerHTML = '⏹ Stop Recording';
          drawLiveAudioWaveform(stream, canvas, () => isRecording);
        } catch (err) {
          alert('Microphone access permission denied or unavailable: ' + err.message);
        }
      } else {
        if (mediaRecorder && mediaRecorder.state !== 'inactive') {
          mediaRecorder.stop();
        }
        isRecording = false;
        btn.classList.remove('recording');
        btn.innerHTML = '🎤 Mic Record';
      }
    });
  }

  function drawLiveAudioWaveform(stream, canvas, isRecordingCheck) {
    const ctx = canvas.getContext('2d');
    const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const source = audioCtx.createMediaStreamSource(stream);
    const analyser = audioCtx.createAnalyser();
    analyser.fftSize = 256;
    source.connect(analyser);

    const bufferLength = analyser.frequencyBinCount;
    const dataArray = new Uint8Array(bufferLength);

    function draw() {
      if (!isRecordingCheck()) {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        return;
      }
      requestAnimationFrame(draw);

      analyser.getByteFrequencyData(dataArray);
      ctx.fillStyle = 'rgba(15, 23, 42, 0.5)';
      ctx.fillRect(0, 0, canvas.width, canvas.height);

      const barWidth = (canvas.width / bufferLength) * 2.5;
      let x = 0;

      for (let i = 0; i < bufferLength; i++) {
        const barHeight = (dataArray[i] / 255) * canvas.height;
        ctx.fillStyle = `hsl(${180 + i * 2}, 100%, 50%)`;
        ctx.fillRect(x, canvas.height - barHeight, barWidth, barHeight);
        x += barWidth + 1;
      }
    }
    draw();
  }

  // ---------------------------------------------------------------------------
  // 3. Patient Info Form Initialization
  // ---------------------------------------------------------------------------
  function initPatientForm() {
    const today = new Date().toISOString().split('T')[0];
    document.getElementById('input-patient-date').value = today;

    ['input-patient-name', 'input-patient-id', 'input-patient-age', 'input-patient-gender', 'input-patient-date'].forEach(id => {
      const el = document.getElementById(id);
      if (el) {
        el.addEventListener('input', updatePatientStateFromForm);
        el.addEventListener('change', updatePatientStateFromForm);
      }
    });
  }

  function updatePatientStateFromForm() {
    appState.patientInfo.name = document.getElementById('input-patient-name').value || 'Patient';
    appState.patientInfo.patient_id = document.getElementById('input-patient-id').value || 'PT-00123';
    appState.patientInfo.age = document.getElementById('input-patient-age').value || '-';
    appState.patientInfo.gender = document.getElementById('input-patient-gender').value || 'Male';
    appState.patientInfo.date = document.getElementById('input-patient-date').value || new Date().toISOString().split('T')[0];
  }

  // ---------------------------------------------------------------------------
  // 4. Action Buttons (Submit Multi-Modal & Generate PDF Report)
  // ---------------------------------------------------------------------------
  function initActionButtons() {
    const btnSubmit = document.getElementById('btn-analyze-all');
    const btnPdf = document.getElementById('btn-download-pdf');

    if (btnSubmit) {
      btnSubmit.addEventListener('click', runMultiModalScreening);
    }

    if (btnPdf) {
      btnPdf.addEventListener('click', downloadPdfReport);
    }
  }

  async function runMultiModalScreening() {
    if (!appState.xrayFile && !appState.coughFile && !appState.breathingFile) {
      alert('Please upload or record at least one modality (Chest X-Ray, Cough sound, or Breathing sound) to proceed.');
      return;
    }

    updatePatientStateFromForm();

    const btnSubmit = document.getElementById('btn-analyze-all');
    btnSubmit.disabled = true;
    btnSubmit.innerHTML = '⏳ Processing Multi-Modal Signals...';

    try {
      const errAlert = document.getElementById('xray-error-alert');
      const errMsgEl = document.getElementById('xray-error-msg');
      const dashboard = document.getElementById('results-dashboard');
      if (errAlert) errAlert.style.display = 'none';

      // 1. Process X-Ray if provided
      if (appState.xrayFile) {
        appState.xray = null;
        appState.xrayError = null;
        const formData = new FormData();
        formData.append('file', appState.xrayFile);
        const res = await fetch('/predict_xray', { method: 'POST', body: formData });
        const data = await res.json().catch(() => ({}));
        if (res.ok) {
          appState.xray = data;
        } else {
          appState.xrayError = data.details || data.error || 'Only genuine chest X-ray images can be analyzed. Please upload a standard chest radiograph.';
          if (errMsgEl) errMsgEl.textContent = appState.xrayError;
          if (errAlert) {
            errAlert.style.display = 'block';
            errAlert.scrollIntoView({ behavior: 'smooth', block: 'center' });
          } else {
            alert('Non-X-Ray Image Detected: ' + appState.xrayError);
          }
        }
      }

      // 2. Process Cough Sound if provided
      if (appState.coughFile) {
        appState.cough = null;
        const formData = new FormData();
        formData.append('file', appState.coughFile);
        const res = await fetch('/predict_cough', { method: 'POST', body: formData });
        const data = await res.json().catch(() => ({}));
        if (res.ok) appState.cough = data;
        else alert(data.error || 'Cough audio analysis failed.');
      }

      // 3. Process Breathing Sound if provided
      if (appState.breathingFile) {
        appState.breathing = null;
        const formData = new FormData();
        formData.append('file', appState.breathingFile);
        const res = await fetch('/predict_breathing', { method: 'POST', body: formData });
        const data = await res.json().catch(() => ({}));
        if (res.ok) appState.breathing = data;
        else alert(data.error || 'Breathing audio analysis failed.');
      }

      // Render Dashboard Results only if at least one valid result exists
      if (appState.xray || appState.cough || appState.breathing) {
        renderUnifiedDashboard();
      } else if (dashboard) {
        dashboard.style.display = 'none';
      }
    } catch (err) {
      alert('Screening execution error: ' + err.message);
    } finally {
      btnSubmit.disabled = false;
      btnSubmit.innerHTML = '🔬 Analyze X-Ray with AI';
    }
  }

  // ---------------------------------------------------------------------------
  // 5. Dynamic Dashboard Renderer
  // ---------------------------------------------------------------------------
  function renderUnifiedDashboard() {
    const dashboard = document.getElementById('results-dashboard');
    dashboard.style.display = 'block';

    // 1. Render Overall Banner
    renderOverallBanner();

    // 2. Render X-Ray Card
    renderModalityCard('res-xray-card', appState.xray, {
      title: 'Chest X-Ray Analysis',
      badgeNormal: 'Normal',
      badgeDanger: 'Pneumonia Detected'
    });

    // 3. Render Cough Card
    renderModalityCard('res-cough-card', appState.cough, {
      title: 'Cough Sound Analysis',
      badgeNormal: 'Healthy',
      badgeDanger: appState.cough ? appState.cough.result : 'Elevated Risk'
    });

    // 4. Render Breathing Card
    renderModalityCard('res-breathing-card', appState.breathing, {
      title: 'Breathing Sound Analysis',
      badgeNormal: 'Healthy Breathing',
      badgeDanger: appState.breathing ? appState.breathing.result : 'Abnormal Sound'
    });

    // Scroll smoothly to dashboard
    dashboard.scrollIntoView({ behavior: 'smooth' });
  }

  function renderOverallBanner() {
    const banner = document.getElementById('overall-banner');
    const title = document.getElementById('banner-title');
    const text = document.getElementById('banner-text');

    let isHighRisk = false;
    let isMediumRisk = false;

    if (appState.xray && appState.xray.result && appState.xray.result !== 'Normal') isHighRisk = true;
    if (appState.cough && (appState.cough.risk_level === 'High' || appState.cough.risk_level === 'Medium')) {
      if (appState.cough.risk_level === 'High') isHighRisk = true; else isMediumRisk = true;
    }
    if (appState.breathing && (appState.breathing.risk_level === 'High' || appState.breathing.risk_level === 'Medium')) {
      if (appState.breathing.risk_level === 'High') isHighRisk = true; else isMediumRisk = true;
    }

    banner.className = 'overall-banner ' + (isHighRisk ? 'banner-high' : isMediumRisk ? 'banner-medium' : 'banner-low');

    if (isHighRisk) {
      title.textContent = '⚠️ Elevated Pneumonia Risk Flags Identified';
      text.textContent = 'One or more evaluated inputs flagged elevated risk patterns. Live doctor consultation recommended.';
    } else if (isMediumRisk) {
      title.textContent = '⚡ Moderate Clinical Risk Indicators';
      text.textContent = 'Intermediate findings detected. Monitor symptoms and consider clinical review.';
    } else {
      title.textContent = '✅ Normal Multi-Modal Screening Result';
      text.textContent = 'All evaluated inputs indicate healthy / low-risk respiration and clear lungs.';
    }
  }

  function renderModalityCard(cardId, data, config) {
    const card = document.getElementById(cardId);
    if (!card) return;

    if (!data) {
      card.style.opacity = '0.5';
      const badge = card.querySelector('.result-badge');
      if (badge) {
        badge.className = 'result-badge badge-normal';
        badge.textContent = appState.xrayError && cardId === 'res-xray-card' ? 'Rejected' : 'Not Evaluated';
      }
      card.querySelector('.meter-class').textContent = appState.xrayError && cardId === 'res-xray-card' ? 'Not a Chest X-Ray' : 'Not Submitted';
      card.querySelector('.confidence-val').textContent = '0%';
      card.querySelector('.confidence-radial').style.setProperty('--val', 0);
      card.querySelector('.card-desc').textContent = (appState.xrayError && cardId === 'res-xray-card')
        ? appState.xrayError
        : 'No input provided for this method.';
      return;
    }

    card.style.opacity = '1';
    const isNormal = (data.result === 'Normal' || data.result === 'Healthy' || data.risk_level === 'Healthy');

    const badge = card.querySelector('.result-badge');
    badge.className = 'result-badge ' + (isNormal ? 'badge-normal' : 'badge-danger');
    badge.textContent = data.result;

    const conf = data.confidence || 0;
    card.querySelector('.confidence-val').textContent = `${conf.toFixed(1)}%`;
    card.querySelector('.confidence-radial').style.setProperty('--val', conf);
    card.querySelector('.meter-class').textContent = data.result;
    card.querySelector('.card-desc').textContent = data.description || '';
  }

  // ---------------------------------------------------------------------------
  // 6. PDF Report Generator Download Trigger
  // ---------------------------------------------------------------------------
  async function downloadPdfReport() {
    updatePatientStateFromForm();

    const payload = {
      patient_name: appState.patientInfo.name,
      patient_id: appState.patientInfo.patient_id,
      age: appState.patientInfo.age,
      gender: appState.patientInfo.gender,
      date: appState.patientInfo.date,
      xray_data: appState.xray,
      cough_data: appState.cough,
      breathing_data: appState.breathing,
      image_path: appState.xray ? appState.xray.image_path : null
    };

    const btnPdf = document.getElementById('btn-download-pdf');
    btnPdf.disabled = true;
    btnPdf.innerHTML = '⏳ Generating PDF...';

    try {
      const res = await fetch('/generate_report', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });

      if (!res.ok) throw new Error('PDF Generation API error');

      const blob = await res.blob();
      const url = window.URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `PneumoDetect_Report_${appState.patientInfo.name.replace(/\s+/g, '_')}.pdf`;
      document.body.appendChild(a);
      a.click();
      a.remove();
    } catch (err) {
      alert('Report download failed: ' + err.message);
    } finally {
      btnPdf.disabled = false;
      btnPdf.innerHTML = '📄 Download Patient PDF Report';
    }
  }

  // ---------------------------------------------------------------------------
  // 7. AI Health Assistant Chatbot Modal Logic
  // ---------------------------------------------------------------------------
  function initChatbot() {
    const modal = document.getElementById('chatbot-modal');
    const btnOpen = document.getElementById('btn-open-assistant');
    const btnClose = document.getElementById('btn-close-assistant');
    const btnSend = document.getElementById('btn-chat-send');
    const btnMic = document.getElementById('btn-chat-mic');
    const btnTts = document.getElementById('btn-chat-tts');
    const voiceStatus = document.getElementById('chat-voice-status');
    const input = document.getElementById('chat-input-text');
    const msgContainer = document.getElementById('chat-messages');

    let voiceReplyEnabled = false;
    let recognition = null;
    let isListening = false;

    function setVoiceStatus(text, isError) {
      if (!voiceStatus) return;
      if (!text) {
        voiceStatus.style.display = 'none';
        voiceStatus.textContent = '';
        return;
      }
      voiceStatus.style.display = 'block';
      voiceStatus.style.color = isError ? '#fca5a5' : '#7dd3fc';
      voiceStatus.textContent = text;
    }

    function stopListening() {
      if (recognition && isListening) {
        try { recognition.stop(); } catch (e) {}
      }
      isListening = false;
      if (btnMic) {
        btnMic.classList.remove('mic-listening');
        btnMic.textContent = '🎤';
        btnMic.setAttribute('aria-label', 'Start voice recognition');
      }
    }

    function speakText(text) {
      if (!voiceReplyEnabled || !('speechSynthesis' in window) || !text) return;
      try {
        window.speechSynthesis.cancel();
        const cleanText = String(text).replace(/[*_#`]/g, '').replace(/\s+/g, ' ').trim();
        const utter = new SpeechSynthesisUtterance(cleanText);
        utter.lang = 'en-IN';
        utter.rate = 1.0;
        window.speechSynthesis.speak(utter);
      } catch (e) {}
    }

    if (btnTts) {
      btnTts.addEventListener('click', () => {
        voiceReplyEnabled = !voiceReplyEnabled;
        btnTts.textContent = voiceReplyEnabled ? '🔊 Voice On' : '🔇 Voice Off';
        btnTts.setAttribute('aria-pressed', voiceReplyEnabled ? 'true' : 'false');
        if (!voiceReplyEnabled && 'speechSynthesis' in window) {
          window.speechSynthesis.cancel();
        }
      });
    }

    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (btnMic) {
      if (!SpeechRecognition) {
        btnMic.addEventListener('click', () => {
          setVoiceStatus('Voice recognition is not supported in this browser. Try Chrome or Edge.', true);
        });
      } else {
        recognition = new SpeechRecognition();
        recognition.lang = 'en-IN';
        recognition.interimResults = true;
        recognition.continuous = false;

        let finalTranscript = '';

        recognition.onstart = () => {
          isListening = true;
          finalTranscript = '';
          btnMic.classList.add('mic-listening');
          btnMic.textContent = '⏹';
          btnMic.setAttribute('aria-label', 'Stop voice recognition');
          setVoiceStatus('Listening... speak your question now.', false);
        };

        recognition.onresult = (event) => {
          let interim = '';
          for (let i = event.resultIndex; i < event.results.length; i++) {
            const transcript = event.results[i][0].transcript;
            if (event.results[i].isFinal) {
              finalTranscript += transcript + ' ';
            } else {
              interim += transcript;
            }
          }
          if (input) input.value = (finalTranscript + interim).trim();
        };

        recognition.onerror = (event) => {
          const msg = event.error === 'not-allowed'
            ? 'Microphone permission denied. Please allow mic access in your browser.'
            : (event.error === 'no-speech'
              ? 'No speech detected. Please try again.'
              : `Voice error: ${event.error}`);
          setVoiceStatus(msg, true);
          stopListening();
        };

        recognition.onend = () => {
          const captured = (input && input.value.trim()) ? input.value.trim() : '';
          const hadFinal = finalTranscript.trim().length > 0;
          stopListening();
          if (hadFinal && captured) {
            setVoiceStatus('', false);
            sendUserMessage();
          }
        };

        btnMic.addEventListener('click', () => {
          if (isListening) {
            stopListening();
            setVoiceStatus('', false);
          } else {
            try {
              recognition.start();
            } catch (e) {
              setVoiceStatus('Could not start microphone. Please try again.', true);
            }
          }
        });
      }
    }

    if (btnOpen) btnOpen.addEventListener('click', () => modal.classList.add('active'));
    if (btnClose) btnClose.addEventListener('click', () => {
      stopListening();
      setVoiceStatus('', false);
      if ('speechSynthesis' in window) window.speechSynthesis.cancel();
      modal.classList.remove('active');
    });

    if (btnSend) {
      btnSend.addEventListener('click', sendUserMessage);
    }

    if (input) {
      input.addEventListener('keypress', (e) => {
        if (e.key === 'Enter') sendUserMessage();
      });
    }

    async function sendUserMessage() {
      const text = input.value.trim();
      if (!text) return;

      stopListening();
      appendChatMessage(msgContainer, 'user', text);
      input.value = '';

      try {
        const res = await fetch('/api/chat/assistant', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            message: text,
            context: {
              xray: appState.xray,
              cough: appState.cough,
              breathing: appState.breathing
            }
          })
        });
        const data = await res.json();
        appendChatMessage(msgContainer, 'assistant', data.response);
        speakText(data.response);
      } catch (err) {
        appendChatMessage(msgContainer, 'assistant', 'Sorry, I am having trouble connecting right now.');
      }
    }
  }

  function appendChatMessage(container, role, text) {
    const div = document.createElement('div');
    div.className = `chat-msg msg-${role}`;
    div.textContent = text;
    container.appendChild(div);
    container.scrollTop = container.scrollHeight;
  }

  // ---------------------------------------------------------------------------
  // 8. India Pulmonologist Directory & Appointment Booking System Logic
  // ---------------------------------------------------------------------------
  function initDoctorConsultation() {
    const modal = document.getElementById('doctor-modal');
    const aptModal = document.getElementById('appointment-modal');
    const receiptModal = document.getElementById('booking-success-modal');

    const btnOpenNav = document.getElementById('btn-open-doctor');
    const btnOpenBanner = document.getElementById('btn-banner-doctor');
    const btnClose = document.getElementById('btn-close-doctor');
    const btnCloseApt = document.getElementById('btn-close-appointment');
    const btnCloseReceipt = document.getElementById('btn-close-receipt');

    const tabBtnDir = document.getElementById('tab-btn-directory');
    const tabBtnChat = document.getElementById('tab-btn-chat');
    const tabContentDir = document.getElementById('tab-content-directory');
    const tabContentChat = document.getElementById('tab-content-chat');

    const searchInput = document.getElementById('doc-search-input');
    const cityContainer = document.getElementById('city-pills-container');
    const grid = document.getElementById('pulmonologist-grid');

    const btnDocSend = document.getElementById('btn-doc-chat-send');
    const docInput = document.getElementById('doc-chat-input');
    const docMsgContainer = document.getElementById('doctor-chat-messages');

    const aptForm = document.getElementById('appointment-form');

    let currentCity = 'all';
    let doctorsList = [];

    const openHandler = () => {
      modal.classList.add('active');
      // Reset to Directory tab by default
      if (tabBtnDir && tabBtnChat) {
        tabBtnDir.classList.add('active');
        tabBtnChat.classList.remove('active');
        tabContentDir.style.display = 'flex';
        tabContentChat.style.display = 'none';
      }
      fetchPulmonologists();
      connectDoctorSocket();
    };

    if (btnOpenNav) btnOpenNav.addEventListener('click', openHandler);
    if (btnOpenBanner) btnOpenBanner.addEventListener('click', openHandler);

    if (btnClose) btnClose.addEventListener('click', () => modal.classList.remove('active'));
    if (btnCloseApt) btnCloseApt.addEventListener('click', () => aptModal.classList.remove('active'));
    if (btnCloseReceipt) btnCloseReceipt.addEventListener('click', () => receiptModal.classList.remove('active'));

    // Tab Switching Logic
    if (tabBtnDir && tabBtnChat) {
      tabBtnDir.addEventListener('click', () => {
        tabBtnDir.classList.add('active');
        tabBtnChat.classList.remove('active');
        tabContentDir.style.display = 'flex';
        tabContentChat.style.display = 'none';
      });

      tabBtnChat.addEventListener('click', () => {
        tabBtnChat.classList.add('active');
        tabBtnDir.classList.remove('active');
        tabContentChat.style.display = 'flex';
        tabContentDir.style.display = 'none';
      });
    }

    // Search and Filter Handlers
    if (searchInput) {
      let debounceTimer = null;
      searchInput.addEventListener('input', () => {
        clearTimeout(debounceTimer);
        debounceTimer = setTimeout(() => fetchPulmonologists(), 300);
      });
    }

    async function fetchPulmonologists() {
      const q = searchInput ? searchInput.value.trim() : '';
      try {
        const res = await fetch(`/api/doctors?city=${encodeURIComponent(currentCity)}&search=${encodeURIComponent(q)}`);
        const data = await res.json();
        doctorsList = data.doctors || [];

        renderCityPills(data.cities || []);
        renderPulmonologistCards(doctorsList);
      } catch (err) {
        if (grid) grid.innerHTML = `<div style="color:var(--text-muted); padding:2rem; text-align:center;">Failed to load pulmonologist directory. Please try again.</div>`;
      }
    }

    function renderCityPills(cities) {
      if (!cityContainer) return;
      let html = `<span class="city-pill ${currentCity === 'all' ? 'active' : ''}" data-city="all">All India</span>`;
      cities.forEach(c => {
        html += `<span class="city-pill ${currentCity.toLowerCase() === c.toLowerCase() ? 'active' : ''}" data-city="${c}">${c}</span>`;
      });
      cityContainer.innerHTML = html;

      cityContainer.querySelectorAll('.city-pill').forEach(pill => {
        pill.addEventListener('click', () => {
          currentCity = pill.getAttribute('data-city');
          fetchPulmonologists();
        });
      });
    }

    function renderPulmonologistCards(doctors) {
      if (!grid) return;
      if (doctors.length === 0) {
        grid.innerHTML = `<div style="grid-column: 1/-1; text-align:center; padding:3rem 1rem; color:var(--text-muted);">No pulmonologists found matching your search. Try selecting 'All India'.</div>`;
        return;
      }

      let html = '';
      doctors.forEach(doc => {
        const docEmail = doc.email || `${doc.name.toLowerCase().replace(/^dr\.\s*/i, '').replace(/[^a-z0-9]+/g, '.').replace(/^\.+|\.+$/g, '')}@gmail.com`;
        html += `
          <div class="pulmonologist-card">
            <div class="doc-card-top">
              <div class="doc-avatar" style="background:${doc.avatar_color || '#3b82f6'};">
                ${doc.name.replace('Dr. ', '').charAt(0)}
              </div>
              <div class="doc-main-info">
                <div class="doc-name">${doc.name}</div>
                <div class="doc-qual">${doc.qualification}</div>
                <div class="doc-specialty">🫁 ${doc.specialty}</div>
                <div class="doc-hospital">🏥 ${doc.hospital} · <strong style="color:var(--text-light);">${doc.city}</strong></div>
                <div class="doc-phone" style="margin-top:0.35rem; font-size:0.86rem; color:#38bdf8; font-weight:600; display:flex; align-items:center; gap:0.4rem; flex-wrap:wrap;">
                  <span>📞</span>
                  <span>${doc.phone}</span>
                  <span style="font-size:0.68rem; font-weight:600; color:#fde68a; background:rgba(245,158,11,0.16); border:1px solid rgba(245,158,11,0.4); padding:0.08rem 0.42rem; border-radius:999px;">Demo contact</span>
                </div>
                <div class="doc-email" style="margin-top:0.2rem; font-size:0.82rem; color:#fca5a5; font-weight:500; display:flex; align-items:center; gap:0.4rem; word-break:break-all; flex-wrap:wrap;">
                  <span>✉️</span> <span>${docEmail}</span>
                  <span style="font-size:0.66rem; font-weight:600; color:#fde68a; background:rgba(245,158,11,0.16); border:1px solid rgba(245,158,11,0.4); padding:0.06rem 0.4rem; border-radius:999px;">Demo</span>
                </div>
              </div>
            </div>

            <div class="doc-card-details">
              <div>
                <div class="doc-badge-fee">₹${doc.fee} <span style="font-weight:400; font-size:0.75rem; color:var(--text-muted);">Consultation</span></div>
                <div class="doc-exp">⭐ ${doc.rating} / 5 · ${doc.experience}</div>
              </div>
              <div style="display:flex; gap:0.5rem; align-items:center; flex-wrap:wrap;">
                <a href="tel:${doc.phone.replace(/\s+/g, '')}" class="btn" title="Demo contact number (not a real hospital line)" style="padding:0.5rem 0.8rem; font-size:0.85rem; background:rgba(6,182,212,0.15); border:1px solid rgba(6,182,212,0.4); color:#38bdf8; text-decoration:none; border-radius:var(--radius-sm); font-weight:600; display:inline-flex; align-items:center; gap:0.3rem;">
                  📞 Call (Demo)
                </a>
                <button type="button" class="btn btn-gmail-doc" data-email="${docEmail}" style="padding:0.5rem 0.8rem; font-size:0.85rem; background:rgba(234,67,53,0.15); border:1px solid rgba(234,67,53,0.45); color:#fca5a5; border-radius:var(--radius-sm); font-weight:600; display:inline-flex; align-items:center; gap:0.3rem; cursor:pointer;">
                  ✉️ Gmail
                </button>
                <button class="btn btn-doctor btn-book-doc" data-id="${doc.id}" style="padding:0.5rem 0.9rem; font-size:0.85rem;">
                  📅 Book
                </button>
              </div>
            </div>
          </div>
        `;
      });
      grid.innerHTML = html;

      // Attach Book Appointment click handlers
      grid.querySelectorAll('.btn-book-doc').forEach(btn => {
        btn.addEventListener('click', () => {
          const docId = btn.getAttribute('data-id');
          const doc = doctorsList.find(d => d.id === docId);
          if (doc) openAppointmentModal(doc);
        });
      });

      // Attach Gmail click handlers to open Email Report modal pre-filled with doctor's Gmail
      grid.querySelectorAll('.btn-gmail-doc').forEach(btn => {
        btn.addEventListener('click', () => {
          const docEmail = btn.getAttribute('data-email');
          const recipientInput = document.getElementById('email-recipient-input');
          const emailModal = document.getElementById('email-modal');
          const statusMsg = document.getElementById('email-status-msg');
          if (recipientInput && docEmail) recipientInput.value = docEmail;
          if (statusMsg) statusMsg.textContent = '';
          if (emailModal) emailModal.classList.add('active');
        });
      });
    }

    function openAppointmentModal(doc) {
      document.getElementById('book-doc-id').value = doc.id;
      
      const header = document.getElementById('booking-doctor-header');
      if (header) {
        header.innerHTML = `
          <div class="doc-avatar" style="background:${doc.avatar_color || '#3b82f6'};">
            ${doc.name.replace('Dr. ', '').charAt(0)}
          </div>
          <div>
            <h4 style="margin:0; font-size:1.1rem; color:var(--text-light);">${doc.name}</h4>
            <p style="margin:0.2rem 0 0; font-size:0.85rem; color:var(--primary-cyan);">${doc.specialty} · ${doc.hospital}, ${doc.city}</p>
            <p style="margin:0.15rem 0 0; font-size:0.85rem; color:#38bdf8; font-weight:600;">📞 ${doc.phone} <span style="font-size:0.68rem; color:#fde68a; background:rgba(245,158,11,0.16); border:1px solid rgba(245,158,11,0.4); padding:0.06rem 0.4rem; border-radius:999px; margin-left:0.25rem;">Demo contact</span></p>
            <span style="font-size:0.8rem; color:#10b981; font-weight:600;">Consultation Fee: ₹${doc.fee}</span>
          </div>
        `;
      }

      // Pre-fill patient name if available in app state
      if (appState.patientInfo.name && appState.patientInfo.name !== 'Patient') {
        document.getElementById('book-patient-name').value = appState.patientInfo.name;
      }

      // Default date to tomorrow
      const tomorrow = new Date();
      tomorrow.setDate(tomorrow.getDate() + 1);
      document.getElementById('book-date').value = tomorrow.toISOString().split('T')[0];

      modal.classList.remove('active');
      aptModal.classList.add('active');
    }

    // Appointment Form Submission
    if (aptForm) {
      aptForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        const payload = {
          doctor_id: document.getElementById('book-doc-id').value,
          patient_name: document.getElementById('book-patient-name').value,
          phone: document.getElementById('book-patient-phone').value,
          email: document.getElementById('book-patient-email').value,
          mode: document.getElementById('book-consult-mode').value,
          date: document.getElementById('book-date').value,
          slot: document.getElementById('book-slot').value,
          symptoms: document.getElementById('book-symptoms').value
        };

        const btnSubmit = document.getElementById('btn-submit-booking');
        btnSubmit.disabled = true;
        btnSubmit.innerHTML = '⏳ Confirming Booking...';

        try {
          const res = await fetch('/api/book_appointment', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
          });
          const data = await res.json();

          if (!res.ok) throw new Error(data.error || 'Failed to book appointment');

          aptModal.classList.remove('active');
          showBookingReceipt(data.booking);
        } catch (err) {
          alert('Booking Error: ' + err.message);
        } finally {
          btnSubmit.disabled = false;
          btnSubmit.innerHTML = '✅ Confirm & Generate Appointment Receipt';
        }
      });
    }

    function showBookingReceipt(booking) {
      document.getElementById('receipt-doc-name').textContent = booking.doctor.name;
      document.getElementById('receipt-doc-hospital').textContent = `${booking.doctor.hospital} · ${booking.doctor.city}, ${booking.doctor.state}`;
      document.getElementById('receipt-token').textContent = booking.token_number;
      document.getElementById('receipt-apt-id').textContent = booking.appointment_id;
      document.getElementById('receipt-patient-name').textContent = booking.patient_name;
      document.getElementById('receipt-datetime').textContent = `${booking.date} | ${booking.slot}`;
      document.getElementById('receipt-mode-fee').textContent = `${booking.mode} (₹${booking.doctor.fee})`;
      document.getElementById('receipt-phone').textContent = booking.phone;

      receiptModal.classList.add('active');
    }

    // Live Consultation Chat Messaging
    if (btnDocSend) btnDocSend.addEventListener('click', sendDoctorChatMessage);
    if (docInput) {
      docInput.addEventListener('keypress', (e) => {
        if (e.key === 'Enter') sendDoctorChatMessage();
      });
    }

    function updateDoctorOnlineUI(status) {
      const statusEl = document.getElementById('doctor-online-status');
      const headerNameEl = document.getElementById('doctor-chat-header-name');
      const isOnline = Boolean(status && status.online);
      const docName = (status && status.doctor_name) ? status.doctor_name : 'Demo Doctor';

      if (headerNameEl) {
        headerNameEl.textContent = `${docName} — Tele-Consult`;
      }
      if (statusEl) {
        statusEl.textContent = isOnline ? `● Doctor online (${docName})` : '● Doctor offline';
        statusEl.style.color = isOnline ? '#10b981' : '#f87171';
      }
    }

    function sendDoctorChatMessage() {
      const text = docInput.value.trim();
      if (!text) return;

      if (socket && socket.connected) {
        socket.emit('send_chat_message', {
          sender: appState.patientInfo.name || 'Patient',
          text: text
        });
        docInput.value = '';
      } else {
        appendChatMessage(docMsgContainer, 'doctor', 'Real-time chat is disconnected. Please refresh the page.');
      }
    }

    function connectDoctorSocket() {
      if (typeof io !== 'undefined' && !socket) {
        try {
          socket = io();
          socket.on('connect', () => {
            socket.emit('join_doctor_room', {
              user: appState.patientInfo.name || 'Patient'
            });
          });

          socket.on('doctor_status', (status) => {
            updateDoctorOnlineUI(status);
          });

          socket.on('room_history', (payload) => {
            if (!payload || !Array.isArray(payload.messages)) return;
            docMsgContainer.textContent = '';
            const welcome = document.createElement('div');
            welcome.className = 'chat-msg msg-doctor';
            welcome.textContent = 'Welcome to your private consultation room. Messages sent here are only visible to you and the logged-in doctor.';
            docMsgContainer.appendChild(welcome);
            payload.messages.forEach((msg) => {
              const role = msg.sender_role === 'patient' ? 'user' : 'doctor';
              appendChatMessage(docMsgContainer, role, `[${msg.time}] ${msg.sender}: ${msg.text}`);
            });
          });

          socket.on('chat_message', (msg) => {
            const role = (msg.sender_role === 'patient') ? 'user' : 'doctor';
            appendChatMessage(docMsgContainer, role, `[${msg.time}] ${msg.sender}: ${msg.text}`);
          });

          socket.on('chat_error', (err) => {
            if (err && err.error) {
              appendChatMessage(docMsgContainer, 'doctor', err.error);
            }
          });
        } catch (e) {
          updateDoctorOnlineUI({ online: false });
        }
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Email Patient Report via Gmail Modal Handler
  // ---------------------------------------------------------------------------
  function initEmailModal() {
    const modal = document.getElementById('email-modal');
    const btnOpen = document.getElementById('btn-open-email-modal');
    const btnClose = document.getElementById('btn-close-email-modal');
    const btnSendSmtp = document.getElementById('btn-send-email-smtp');
    const btnGmailWeb = document.getElementById('btn-open-gmail-web');

    const recipientInput = document.getElementById('email-recipient-input');
    const subjectInput = document.getElementById('email-subject-input');
    const notesInput = document.getElementById('email-notes-input');
    const statusMsg = document.getElementById('email-status-msg');

    if (!modal) return;

    const openModal = () => {
      updatePatientStateFromForm();
      const patientName = appState.patientInfo.name || 'Patient';
      
      if (subjectInput) {
        subjectInput.value = `PneumoDetect AI Patient Screening Report — ${patientName}`;
      }

      let summaryNotes = `Screening Summary for ${patientName} (${appState.patientInfo.age || '-'} / ${appState.patientInfo.gender || '-'})\n`;
      if (appState.xray && appState.xray.result) {
        summaryNotes += `• Chest X-Ray AI: ${appState.xray.result} (${appState.xray.confidence}% confidence)\n`;
      }
      if (appState.cough && appState.cough.result) {
        summaryNotes += `• Cough Sound AI: ${appState.cough.result} (${appState.cough.confidence}% confidence)\n`;
      }
      if (appState.breathing && appState.breathing.result) {
        summaryNotes += `• Respiration Auscultation: ${appState.breathing.result} (${appState.breathing.confidence}% confidence)\n`;
      }

      if (notesInput) {
        notesInput.value = summaryNotes;
      }

      if (statusMsg) statusMsg.innerHTML = '';
      modal.classList.add('active');
    };

    const closeModal = () => {
      modal.classList.remove('active');
    };

    if (btnOpen) btnOpen.addEventListener('click', openModal);
    if (btnClose) btnClose.addEventListener('click', closeModal);

    modal.addEventListener('click', (e) => {
      if (e.target === modal) closeModal();
    });

    // Option 1: Send Direct Email via Server Endpoint
    if (btnSendSmtp) {
      btnSendSmtp.addEventListener('click', async () => {
        const recipient = recipientInput ? recipientInput.value.trim() : '';
        if (!recipient || !recipient.includes('@')) {
          alert('Please enter a valid recipient email address (e.g. patient@gmail.com).');
          return;
        }

        btnSendSmtp.disabled = true;
        btnSendSmtp.innerHTML = '⏳ Sending Email...';
        if (statusMsg) statusMsg.innerHTML = '<span style="color:var(--primary-cyan);">Preparing PDF report and connecting to Gmail server...</span>';

        const payload = {
          recipient_email: recipient,
          subject: subjectInput ? subjectInput.value : '',
          notes: notesInput ? notesInput.value : '',
          patient_name: appState.patientInfo.name || 'Patient',
          patient_id: appState.patientInfo.patient_id,
          age: appState.patientInfo.age,
          gender: appState.patientInfo.gender,
          date: appState.patientInfo.date,
          xray_data: appState.xray,
          cough_data: appState.cough,
          breathing_data: appState.breathing,
          image_path: appState.xray ? appState.xray.image_path : null
        };

        try {
          const res = await fetch('/send_report_email', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
          });
          const data = await res.json();

          if (!res.ok || data.error) {
            throw new Error(data.error || 'Failed to dispatch email');
          }

          if (data.sent_via_smtp) {
            if (statusMsg) statusMsg.innerHTML = `<span style="color:#10b981;">✅ ${data.message}</span>`;
            setTimeout(closeModal, 2500);
          } else {
            if (statusMsg) statusMsg.innerHTML = `<span style="color:#f59e0b;">ℹ️ PDF Report ready! Launching Gmail Web Compose...</span>`;
            launchGmailWebCompose(recipient, subjectInput.value, notesInput.value);
          }
        } catch (err) {
          if (statusMsg) statusMsg.innerHTML = `<span style="color:#f87171;">⚠️ ${err.message}. Launching Gmail Web Compose instead...</span>`;
          launchGmailWebCompose(recipient, subjectInput.value, notesInput.value);
        } finally {
          btnSendSmtp.disabled = false;
          btnSendSmtp.innerHTML = '✉️ Send Direct Email (Attach PDF Report)';
        }
      });
    }

    // Option 2: Open Gmail Web Compose Directly
    if (btnGmailWeb) {
      btnGmailWeb.addEventListener('click', () => {
        const recipient = recipientInput ? recipientInput.value.trim() : '';
        const subject = subjectInput ? subjectInput.value : 'PneumoDetect AI Patient Screening Report';
        const notes = notesInput ? notesInput.value : '';
        launchGmailWebCompose(recipient, subject, notes);
      });
    }

    function launchGmailWebCompose(recipient, subject, notes) {
      // Trigger PDF download so the user has the report ready to attach
      downloadPdfReport();

      const bodyText = `Hello,\n\nPlease find the screening details for patient ${appState.patientInfo.name || 'Patient'} below:\n\n${notes}\n\n[Note: The official PDF report has been downloaded to your computer — drag & drop it into this Gmail compose window to attach it!]\n\nBest regards,\nPneumoDetect AI Diagnostic Platform`;

      const gmailUrl = `https://mail.google.com/mail/?view=cm&fs=1&to=${encodeURIComponent(recipient)}&su=${encodeURIComponent(subject)}&body=${encodeURIComponent(bodyText)}`;
      window.open(gmailUrl, '_blank');
    }
  }

  // ---------------------------------------------------------------------------
  // PWA Service Worker & Desktop Installation Handler
  // ---------------------------------------------------------------------------
  let deferredPwaPrompt = null;

  function initPwaInstall() {
    // Register Service Worker
    if ('serviceWorker' in navigator) {
      window.addEventListener('load', () => {
        navigator.serviceWorker.register('/sw.js', { scope: '/' })
          .then((reg) => console.log('[PWA] Service Worker registered scope:', reg.scope))
          .catch((err) => console.warn('[PWA] Service Worker registration failed:', err));
      });
    }

    const btnInstallNav = document.getElementById('btn-install-pwa');

    // Show button when app can be installed on desktop
    window.addEventListener('beforeinstallprompt', (e) => {
      e.preventDefault();
      deferredPwaPrompt = e;
      if (btnInstallNav) {
        btnInstallNav.style.display = 'inline-flex';
      }
    });

    if (btnInstallNav) {
      btnInstallNav.addEventListener('click', async () => {
        if (!deferredPwaPrompt) {
          alert("To install PneumoDetect AI on your Desktop:\n\n1. Click your browser's menu (⋮ or ⋯) at the top right.\n2. Select 'Install PneumoDetect AI...' or 'Save and share' -> 'Install page as app'.");
          return;
        }
        deferredPwaPrompt.prompt();
        const { outcome } = await deferredPwaPrompt.userChoice;
        console.log('[PWA] Installation prompt choice:', outcome);
        if (outcome === 'accepted') {
          btnInstallNav.style.display = 'none';
        }
        deferredPwaPrompt = null;
      });
    }

    // Hide install button when app is running as desktop standalone app
    window.addEventListener('appinstalled', () => {
      console.log('[PWA] App successfully installed on desktop!');
      if (btnInstallNav) btnInstallNav.style.display = 'none';
      deferredPwaPrompt = null;
    });

    if (window.matchMedia('(display-mode: standalone)').matches || window.navigator.standalone === true) {
      if (btnInstallNav) btnInstallNav.style.display = 'none';
    }
  }

});
