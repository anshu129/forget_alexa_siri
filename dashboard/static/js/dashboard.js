/**
 * dashboard.js
 * Real-time dashboard JavaScript
 * Handles SocketIO events, waveform animation, intent bars, and live updates.
 */

// ─────────────────────────────────────────────
//  SocketIO Connection
// ─────────────────────────────────────────────
const socket = io();

// ─────────────────────────────────────────────
//  DOM References
// ─────────────────────────────────────────────
const el = {
  connectionDot:        document.getElementById('connectionDot'),
  connectionLabel:      document.getElementById('connectionLabel'),
  vadOrb:               document.getElementById('vadOrb'),
  vadRings:             document.getElementById('vadRings'),
  vadProbText:          document.getElementById('vadProbText'),
  vadLabel:             document.getElementById('vadLabel'),
  waveformCanvas:       document.getElementById('waveformCanvas'),
  transcriptPlaceholder:document.getElementById('transcriptPlaceholder'),
  transcriptFeed:       document.getElementById('transcriptFeed'),
  sttLang:              document.getElementById('sttLang'),
  sttTime:              document.getElementById('sttTime'),
  intentBars:           document.getElementById('intentBars'),
  thresholdSlider:      document.getElementById('thresholdSlider'),
  thresholdValue:       document.getElementById('thresholdValue'),
  decisionFeed:         document.getElementById('decisionFeed'),
  triggerCount:         document.getElementById('triggerCount'),
  aiResponseArea:       document.getElementById('aiResponseArea'),
  aiBadge:              document.getElementById('aiBadge'),
  statSpeechEvents:     document.getElementById('statSpeechEvents'),
  statTranscriptions:   document.getElementById('statTranscriptions'),
  statTriggers:         document.getElementById('statTriggers'),
  statAvgScore:         document.getElementById('statAvgScore'),
  systemMessages:       document.getElementById('systemMessages'),
  triggerToast:         document.getElementById('triggerToast'),
  triggerToastText:     document.getElementById('triggerToastText'),
  stepMic:              document.getElementById('step-mic'),
  stepVad:              document.getElementById('step-vad'),
  stepBuffer:           document.getElementById('step-buffer'),
  stepStt:              document.getElementById('step-stt'),
  stepIntent:           document.getElementById('step-intent'),
  stepAi:               document.getElementById('step-ai'),
};

// ─────────────────────────────────────────────
//  Session State
// ─────────────────────────────────────────────
let stats = {
  speechEvents:    0,
  transcriptions:  0,
  triggers:        0,
  intentScores:    [],
};

let triggerToastTimer = null;
let decisionCount = 0;
let firstTranscript = true;
let firstDecision = true;

// ─────────────────────────────────────────────
//  Waveform Visualizer
// ─────────────────────────────────────────────
const canvas  = el.waveformCanvas;
const ctx     = canvas.getContext('2d');
let waveData  = [];
let speaking  = false;
let animFrame = null;
let wavePhase = 0;

function resizeCanvas() {
  canvas.width  = canvas.offsetWidth * window.devicePixelRatio;
  canvas.height = canvas.offsetHeight * window.devicePixelRatio;
  ctx.scale(window.devicePixelRatio, window.devicePixelRatio);
}

window.addEventListener('resize', resizeCanvas);
resizeCanvas();

function drawWaveform() {
  const W = canvas.offsetWidth;
  const H = canvas.offsetHeight;
  ctx.clearRect(0, 0, W, H);

  const pts = 80;
  const amp = speaking ? 16 : 3;
  const freq = speaking ? 3 : 1.5;

  ctx.beginPath();
  for (let i = 0; i <= pts; i++) {
    const x = (i / pts) * W;
    const noise = speaking ? (Math.random() - 0.5) * amp * 0.4 : 0;
    const y = H / 2 + Math.sin((i / pts) * Math.PI * 2 * freq + wavePhase) * amp
              + Math.sin((i / pts) * Math.PI * 4 + wavePhase * 1.3) * (amp * 0.4)
              + noise;
    i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
  }

  const grad = ctx.createLinearGradient(0, 0, W, 0);
  if (speaking) {
    grad.addColorStop(0,   'rgba(16,185,129,0.1)');
    grad.addColorStop(0.5, 'rgba(16,185,129,0.8)');
    grad.addColorStop(1,   'rgba(16,185,129,0.1)');
  } else {
    grad.addColorStop(0,   'rgba(59,130,246,0.05)');
    grad.addColorStop(0.5, 'rgba(59,130,246,0.4)');
    grad.addColorStop(1,   'rgba(59,130,246,0.05)');
  }

  ctx.strokeStyle = grad;
  ctx.lineWidth   = 2;
  ctx.stroke();
  wavePhase += speaking ? 0.12 : 0.03;
  animFrame = requestAnimationFrame(drawWaveform);
}

drawWaveform();

// ─────────────────────────────────────────────
//  Pipeline Step Highlighter
// ─────────────────────────────────────────────
function highlightStep(stepEl, duration = 800, className = 'active') {
  stepEl.classList.add(className);
  setTimeout(() => stepEl.classList.remove(className), duration);
}

// ─────────────────────────────────────────────
//  Toast
// ─────────────────────────────────────────────
function showToast(text) {
  el.triggerToastText.textContent = text;
  el.triggerToast.classList.add('show');
  clearTimeout(triggerToastTimer);
  triggerToastTimer = setTimeout(() => el.triggerToast.classList.remove('show'), 4000);
}

// ─────────────────────────────────────────────
//  System Log
// ─────────────────────────────────────────────
function addSystemMessage(msg) {
  const now = new Date().toLocaleTimeString('en-GB', { hour12: false });
  const div = document.createElement('div');
  div.className = 'sys-msg';
  div.innerHTML = `<span class="ts">${now}</span><span class="msg">${msg}</span>`;
  el.systemMessages.prepend(div);
  // Keep max 30 messages
  while (el.systemMessages.children.length > 30) {
    el.systemMessages.lastChild.remove();
  }
}

// ─────────────────────────────────────────────
//  Update Stats Display
// ─────────────────────────────────────────────
function updateStats() {
  el.statSpeechEvents.textContent  = stats.speechEvents;
  el.statTranscriptions.textContent = stats.transcriptions;
  el.statTriggers.textContent       = stats.triggers;
  if (stats.intentScores.length > 0) {
    const avg = stats.intentScores.reduce((a,b) => a+b, 0) / stats.intentScores.length;
    el.statAvgScore.textContent = avg.toFixed(2);
  }
}

// ─────────────────────────────────────────────
//  SocketIO Event Handlers
// ─────────────────────────────────────────────

// Connection
socket.on('connect', () => {
  el.connectionDot.className   = 'status-dot connected';
  el.connectionLabel.textContent = 'Connected';
  el.stepMic.classList.add('active');
  addSystemMessage('Pipeline connected — listening for speech.');
  fetchStatus();
});

socket.on('disconnect', () => {
  el.connectionDot.className   = 'status-dot disconnected';
  el.connectionLabel.textContent = 'Disconnected';
  el.stepMic.classList.remove('active');
});

// System message
socket.on('system_message', data => {
  addSystemMessage(data.message || '');
});

// VAD update
socket.on('vad_update', data => {
  const prob = Number(data.probability || 0);
  const audioLevel = Number(data.audio_level || 0);
  // Raw RMS from mic is often tiny (e.g. 0.001-0.01), so apply a
  // perceptual gain curve to make quiet voice movement visible.
  const meterLevel = Math.min(1, Math.sqrt(Math.max(0, audioLevel) * 20));
  const isSpeech = data.is_speech || false;

  // Show real mic loudness in the orb. Keep VAD probability in the label.
  el.vadProbText.textContent = meterLevel.toFixed(2);
  el.vadLabel.textContent = isSpeech
    ? `Speech detected (VAD ${(prob * 100).toFixed(0)}%)`
    : `Listening for speech (VAD ${(prob * 100).toFixed(0)}%)`;

  if (isSpeech !== speaking) {
    speaking = isSpeech;
    // Update orb style
    el.vadOrb.classList.toggle('speaking', isSpeech);
    if (isSpeech) {
      stats.speechEvents++;
      updateStats();
      highlightStep(el.stepVad, 1000);
      highlightStep(el.stepBuffer, 1200);
    }
  }
});

// Transcription
socket.on('transcription', data => {
  const text = data.text || '';
  if (!text) return;

  stats.transcriptions++;
  updateStats();

  if (firstTranscript) {
    el.transcriptPlaceholder.style.display = 'none';
    firstTranscript = false;
  }

  const item = document.createElement('div');
  item.className = 'transcript-item';
  item.textContent = text;
  el.transcriptFeed.prepend(item);

  // Keep max 10 transcripts
  while (el.transcriptFeed.children.length > 10) {
    el.transcriptFeed.lastChild.remove();
  }

  el.sttLang.textContent = `lang: ${data.language || '?'}`;
  el.sttTime.textContent = `time: ${data.duration_ms || 0}ms`;
  highlightStep(el.stepStt, 1000);
});

// Intent scores
socket.on('intent_scores', data => {
  const scores = data.scores || {};
  const topLabel = data.top_label || '';
  const topScore = data.top_score || 0;

  stats.intentScores.push(topScore);
  if (stats.intentScores.length > 100) stats.intentScores.shift();
  updateStats();

  el.intentBars.innerHTML = '';
  highlightStep(el.stepIntent, 1000);

  const colorMap = {
    'assistant command':   'bar-command',
    'casual conversation': 'bar-casual',
  };

  const labels = Object.keys(scores).sort((a, b) => scores[b] - scores[a]);
  labels.forEach((label, idx) => {
    const score = scores[label];
    const pct   = Math.round(score * 100);
    const colorClass = colorMap[label] || 'bar-noise';

    const item = document.createElement('div');
    item.className = 'intent-bar-item';
    item.innerHTML = `
      <div class="intent-bar-label">
        <span class="intent-bar-name">${label}</span>
        <span class="intent-bar-score">${pct}%</span>
      </div>
      <div class="intent-bar-track">
        <div class="intent-bar-fill ${colorClass}" style="width:0%"></div>
      </div>
    `;
    el.intentBars.appendChild(item);

    // Animate bar fill
    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        item.querySelector('.intent-bar-fill').style.width = pct + '%';
      });
    });
  });
});

// Decision
socket.on('decision', data => {
  const triggered = data.triggered || false;

  if (firstDecision) {
    el.decisionFeed.innerHTML = '';
    firstDecision = false;
  }

  decisionCount++;

  const item = document.createElement('div');
  item.className = 'decision-item' + (triggered ? ' triggered-item' : '');

  const now = new Date().toLocaleTimeString('en-GB', { hour12: false });
  const icon = triggered ? '🔥' : '⏸️';
  const textPreview = (data.text || '—').substring(0, 60);

  item.innerHTML = `
    <span class="decision-icon">${icon}</span>
    <div class="decision-body">
      <div class="decision-text">"${textPreview}"</div>
      <div class="decision-reason">${data.reason || ''}</div>
    </div>
    <span class="decision-time">${now}</span>
  `;

  el.decisionFeed.prepend(item);

  // Keep max 20 decisions
  while (el.decisionFeed.children.length > 20) {
    el.decisionFeed.lastChild.remove();
  }
});

// Trigger fired
socket.on('trigger_fired', data => {
  stats.triggers++;
  el.triggerCount.textContent = `${stats.triggers} trigger${stats.triggers !== 1 ? 's' : ''}`;
  updateStats();
  highlightStep(el.stepAi, 2000, 'triggered');
  showToast(`"${data.text || ''}" — score: ${data.score || ''}`);
  addSystemMessage(`🔥 TRIGGER FIRED: "${(data.text || '').substring(0, 50)}"`);
});

// AI response
socket.on('ai_response', data => {
  // Clear placeholder
  const placeholder = el.aiResponseArea.querySelector('.ai-placeholder');
  if (placeholder) placeholder.remove();

  el.aiBadge.textContent = data.backend || 'mock';

  const item = document.createElement('div');
  item.className = 'ai-response-item';
  item.innerHTML = `
    <div class="ai-input">Command: <strong>"${data.input || ''}"</strong></div>
    <div class="ai-output">${data.response || ''}</div>
    <div class="ai-meta">backend: ${data.backend || '?'} | ${data.duration_ms || 0}ms</div>
  `;
  el.aiResponseArea.prepend(item);

  // Keep max 5 responses
  while (el.aiResponseArea.children.length > 5) {
    el.aiResponseArea.lastChild.remove();
  }
});

// ─────────────────────────────────────────────
//  Threshold Slider
// ─────────────────────────────────────────────
el.thresholdSlider.addEventListener('input', () => {
  const val = parseFloat(el.thresholdSlider.value);
  el.thresholdValue.textContent = val.toFixed(2);
});

el.thresholdSlider.addEventListener('change', () => {
  const val = parseFloat(el.thresholdSlider.value);
  socket.emit('set_threshold', { threshold: val });
  addSystemMessage(`Threshold changed to ${val.toFixed(2)}`);
});

// ─────────────────────────────────────────────
//  Fetch initial status
// ─────────────────────────────────────────────
async function fetchStatus() {
  try {
    const res = await fetch('/api/status');
    const data = await res.json();
    if (data.config) {
      const cfg = data.config;
      el.aiBadge.textContent = cfg.ai_backend || 'mock';
      if (cfg.threshold) {
        el.thresholdSlider.value = cfg.threshold;
        el.thresholdValue.textContent = parseFloat(cfg.threshold).toFixed(2);
      }
      addSystemMessage(`Config loaded: STT=${cfg.stt_model}, threshold=${cfg.threshold}`);
    }
  } catch (e) {
    // Not critical
  }
}
