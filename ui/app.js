const state = {
  config: null,
  hardware: null,
  engine: null,
  comfyui: null,
  audio: null,
  embeddings: null,
  stt: null,
  web: null,
  forecast: null,
  tsSetupPollTimer: null,
  appVersion: "1.0.0",
  installInfo: null,
  downloadsDir: "",
  waveformPeakCache: {},
  downloadLinks: null,
  cache: null,
  sessions: [],
  sessionCache: {},
  openSessionToken: 0,
  openSessionAbort: null,
  archivedSessions: [],
  archivedSelectedIds: new Set(),
  archiveSearchQuery: "",
  sidebarSearchQuery: "",
  activeSession: null,
  messages: [],
  models: [],
  pendingAttachments: [],
  runsBySession: {},
  queuedBySession: {},
  dispatchingBySession: {},
  draftsBySession: {},
  comfyJobId: null,
  comfyPollTimer: null,
  comfyStatusTimer: null,
  comfyGallery: [],
  comfySelectedIndex: -1,
  loadingModelId: null,
  pendingDeleteSessionId: null,
  pendingBulkEraseIds: null,
  contextMenuSessionId: null,
  renamingSessionId: null,
  contextMenuProjectKey: null,
  contextMenuProjectRoot: null,
  renamingProjectKey: null,
  conversationsCollapsed: false,
  collapsedProjects: {},
  collapsedPlugins: {},
  expandedDisabledPlugins: {},
  sidebarCollapsed: false,
  windowFrameless: false,
  isDesktopWindow: false,
  windowMaximized: false,
  lastChooserHeading: "",
  emptyHeroSessionId: "",
  emptyHeroHeading: "",
  loraStrengthCache: {},
  pendingConfirmCallback: null,
  openPopoverSubmenuId: null,
  presetTargetModelId: null,
  editingPresetId: null,
  sessionChanges: null,
  sessionChangesExpanded: false,
  reviewActiveIndex: 0,
  reviewCustomPayload: null,
  t2aSetupPollTimer: null,
  sttSetupPollTimer: null,
  webSetupPollTimer: null,
  audioBusyLocal: false,
  sttBusyLocal: false,
  webBusyLocal: false,
  pendingUndo: null,
  scrolledUpBySession: {},
};

const CHOOSER_HEADINGS = [
  "What are we building today{name}?",
  "What should we build today{name}?",
  "What would you like to explore today{name}?",
  "Ready to start something new{name}?",
  "What should we tackle next{name}?",
  "What are we creating today{name}?",
  "Which idea should we test first{name}?",
  "Where should we begin today{name}?",
  "What problem are we solving today{name}?",
  "What's next on your mind{name}?",
  "What are we shipping today{name}?",
  "Ready to turn an idea into code{name}?",
  "What shall we experiment with today{name}?",
  "Which workflow are we running today{name}?",
  "Ready for a fresh workspace session{name}?",
];

const TOPIC_WELCOME_TEMPLATES = {
  forecast: [
    "What are we gonna predict today{name}?",
    "Which trend are we forecasting next{name}?",
    "Ready to model the next series{name}?",
    "Which numbers should we project today{name}?",
  ],
  image: [
    "What visual are we generating today{name}?",
    "Ready to craft the next render{name}?",
    "What scene should we bring to life{name}?",
    "Which concept should we visualize next{name}?",
  ],
  audio: [
    "What should we voice or transcribe today{name}?",
    "Ready for the next audio take{name}?",
    "What speech or script are we working on{name}?",
  ],
  web: [
    "What are we researching today{name}?",
    "Ready to dig into fresh sources{name}?",
    "What question should we investigate next{name}?",
  ],
  code: [
    "What are we gonna build today{name}?",
    "Which codebase are we improving next{name}?",
    "What feature or fix comes next{name}?",
  ],
};

const SEQ1_FRAME_SIZE = 160;
const SEQ1_FRAME_COUNT = 46;
const SEQ1_FPS = 30;
const SEQ2_FRAME_SIZE = 80;
const SEQ2_FRAME_COUNT = 44;
const SEQ2_FPS = 30;

const seq1Img = new Image();
seq1Img.src = "/assets/seq1_sheet.png";
let seq1AnimRaf = null;
let seq1PendingPlay = false;

const seq2Img = new Image();
seq2Img.src = "/assets/seq2_sheet.png";
let seq2AnimRaf = null;

function drawSeq1FrameOnCanvas(canvasOrId, frameIdx) {
  const canvas = typeof canvasOrId === "string" ? $(canvasOrId) : canvasOrId;
  if (!canvas || !seq1Img.complete || !seq1Img.naturalWidth) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const clamped = Math.max(0, Math.min(SEQ1_FRAME_COUNT - 1, frameIdx));
  ctx.clearRect(0, 0, SEQ1_FRAME_SIZE, SEQ1_FRAME_SIZE);
  ctx.drawImage(
    seq1Img,
    clamped * SEQ1_FRAME_SIZE,
    0,
    SEQ1_FRAME_SIZE,
    SEQ1_FRAME_SIZE,
    0,
    0,
    SEQ1_FRAME_SIZE,
    SEQ1_FRAME_SIZE
  );
}

function drawChatEmptySeqFrame(frameIdx) {
  drawSeq1FrameOnCanvas("chat-empty-seq-canvas", frameIdx);
}

function playSeq1OnCanvas(canvasId) {
  const targetId = String(canvasId || "chat-empty-seq-canvas");
  if (seq1AnimRaf) {
    cancelAnimationFrame(seq1AnimRaf);
    seq1AnimRaf = null;
  }
  if (!seq1Img.complete || !seq1Img.naturalWidth) {
    seq1PendingPlay = targetId;
    return;
  }
  seq1PendingPlay = false;
  const startTs = performance.now();
  const durationMs = (SEQ1_FRAME_COUNT / SEQ1_FPS) * 1000;

  function step(now) {
    const canvas = $(targetId);
    if (!canvas) {
      seq1AnimRaf = null;
      return;
    }
    const elapsed = Math.max(0, now - startTs);
    const frame = Math.min(
      SEQ1_FRAME_COUNT - 1,
      Math.floor((elapsed / durationMs) * SEQ1_FRAME_COUNT)
    );
    drawSeq1FrameOnCanvas(canvas, frame);
    if (elapsed < durationMs) {
      seq1AnimRaf = requestAnimationFrame(step);
    } else {
      drawSeq1FrameOnCanvas(canvas, SEQ1_FRAME_COUNT - 1);
      seq1AnimRaf = null;
    }
  }
  drawSeq1FrameOnCanvas(targetId, 0);
  seq1AnimRaf = requestAnimationFrame(step);
}

function playChatEmptySeq1() {
  playSeq1OnCanvas("chat-empty-seq-canvas");
}

seq1Img.addEventListener("load", () => {
  if (seq1PendingPlay) {
    const tid = typeof seq1PendingPlay === "string" ? seq1PendingPlay : "chat-empty-seq-canvas";
    playSeq1OnCanvas(tid);
  } else if ($("chat-empty-seq-canvas")) {
    drawChatEmptySeqFrame(SEQ1_FRAME_COUNT - 1);
  }
});

function inferUserTopicFromSessions() {
  const list = Array.isArray(state.sessions) ? state.sessions.slice(0, 18) : [];
  if (!list.length) return "general";
  const titles = list.map((s) => String(s?.title || "").toLowerCase()).join(" ");
  const projCount = list.filter((s) => s?.mode === "project").length;
  const counts = {
    forecast: (titles.match(/predict|forecast|timesfm|chronos|trend|sales|csv/g) || []).length,
    image: (titles.match(/image|comfy|lora|flux|draw|render|art/g) || []).length,
    audio: (titles.match(/audio|voice|speech|whisper|transcribe|stt/g) || []).length,
    web: (titles.match(/web|search|news|url|browse|scrape/g) || []).length,
    code: projCount + (titles.match(/code|bug|app|api|fix|build|repo/g) || []).length,
  };
  let best = "general";
  let bestScore = 0;
  for (const [k, v] of Object.entries(counts)) {
    if (v > bestScore) {
      bestScore = v;
      best = k;
    }
  }
  return bestScore > 0 ? best : "general";
}

function pickNextEmptyHeading() {
  const first = String(state.config?.user_first_name || "").trim();
  const nameSuffix = first ? `, ${first}` : "";
  const topic = inferUserTopicFromSessions();
  const topicPool = (TOPIC_WELCOME_TEMPLATES[topic] || []).map((t) => t.replace(/\{name\}/g, nameSuffix));
  const basePool = CHOOSER_HEADINGS.map((t) => t.replace(/\{name\}/g, nameSuffix));
  let candidates = [...topicPool, ...basePool];

  try {
    const rawAi = localStorage.getItem("alt_ai_welcome_line_v1");
    if (rawAi) {
      const parsed = JSON.parse(rawAi);
      const ageMs = Date.now() - Number(parsed?.ts || 0);
      if (parsed?.line && parsed?.first === first && ageMs < 24 * 3600 * 1000) {
        candidates.unshift(parsed.line);
      }
    }
  } catch (_e) {}

  const pool = candidates.filter((h) => h !== state.lastChooserHeading);
  const next = pool[Math.floor(Math.random() * pool.length)] || candidates[0];
  state.lastChooserHeading = next;
  state.emptyHeroHeading = next;
  return next;
}

async function refreshAiWelcomeSuggestionInBackground() {
  if (!state.engine?.running || getActiveRunId()) return;
  try {
    const first = String(state.config?.user_first_name || "").trim();
    const res = await api("/api/welcome-suggestion?generate=1", { timeoutMs: 5000 });
    if (res && res.ai_generated && res.heading) {
      localStorage.setItem(
        "alt_ai_welcome_line_v1",
        JSON.stringify({ first, line: res.heading, ts: Date.now() })
      );
    }
  } catch (_e) {
    // ignore background suggestion failures
  }
}

function drawSeq2Canvases(now = performance.now()) {
  const canvases = document.querySelectorAll(".seq2-canvas");
  if (!canvases.length) {
    seq2AnimRaf = null;
    return;
  }
  if (seq2Img.complete && seq2Img.naturalWidth) {
    const frame = Math.floor((now / (1000 / SEQ2_FPS)) % SEQ2_FRAME_COUNT);
    const sx = frame * SEQ2_FRAME_SIZE;
    canvases.forEach((canvas) => {
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.clearRect(0, 0, SEQ2_FRAME_SIZE, SEQ2_FRAME_SIZE);
      ctx.drawImage(
        seq2Img,
        sx,
        0,
        SEQ2_FRAME_SIZE,
        SEQ2_FRAME_SIZE,
        0,
        0,
        SEQ2_FRAME_SIZE,
        SEQ2_FRAME_SIZE
      );
    });
  }
  seq2AnimRaf = requestAnimationFrame(drawSeq2Canvases);
}

function ensureSeq2Loop() {
  if (!seq2AnimRaf) {
    seq2AnimRaf = requestAnimationFrame(drawSeq2Canvases);
  }
}

seq2Img.addEventListener("load", () => {
  if (document.querySelectorAll(".seq2-canvas").length) {
    drawSeq2Canvases(performance.now());
  }
});

const $ = (id) => document.getElementById(id);

function getActiveRun(sid = state.activeSession?.id) {
  if (!sid) return null;
  return state.runsBySession[sid] || null;
}

function getActiveRunId(sid = state.activeSession?.id) {
  return getActiveRun(sid)?.runId || null;
}

function getQueuedTurns(sid = state.activeSession?.id) {
  if (!sid) return [];
  const q = state.queuedBySession[sid];
  return Array.isArray(q) ? q : [];
}

function getQueuedTurn(sid = state.activeSession?.id) {
  return getQueuedTurns(sid)[0] || null;
}

function hasQueuedTurns(sid = state.activeSession?.id) {
  return getQueuedTurns(sid).length > 0;
}

function isSessionBusyForSend(sid = state.activeSession?.id) {
  if (!sid) return false;
  return Boolean(state.loadingModelId || state.dispatchingBySession[sid] || getActiveRunId(sid));
}

function isExplicitPluginTag(text) {
  return /@(comfy|audio|stt|transcribe)\b/i.test(String(text || ""));
}

function takeNextQueuedBatch(sid) {
  const q = getQueuedTurns(sid);
  if (!q.length) return [];
  const first = q.shift();
  const batch = [first];
  if (!isExplicitPluginTag(first.message)) {
    while (q.length && !isExplicitPluginTag(q[0].message)) {
      batch.push(q.shift());
    }
  }
  if (!q.length) {
    delete state.queuedBySession[sid];
  } else {
    state.queuedBySession[sid] = q;
  }
  return batch;
}

const SESSION_DRAFTS_KEY = "alt_session_drafts_v1";

function persistSessionDrafts() {
  try {
    const compact = {};
    for (const [sid, d] of Object.entries(state.draftsBySession || {})) {
      const txt = String(d?.text || "");
      const hasAtt = Array.isArray(d?.attachments) && d.attachments.length > 0;
      if (txt.trim() || hasAtt) {
        compact[sid] = {
          text: txt.slice(0, 8000),
          attachments: hasAtt ? d.attachments : [],
        };
      }
    }
    localStorage.setItem(SESSION_DRAFTS_KEY, JSON.stringify(compact));
  } catch (_e) {
    // ignore quota errors
  }
}

function loadPersistedDrafts() {
  try {
    const raw = localStorage.getItem(SESSION_DRAFTS_KEY);
    if (!raw) return;
    const parsed = JSON.parse(raw);
    if (parsed && typeof parsed === "object") {
      state.draftsBySession = { ...parsed, ...(state.draftsBySession || {}) };
    }
  } catch (_e) {
    // ignore
  }
}

function hasUnsentDraft(sid) {
  if (!sid) return false;
  if (state.activeSession && state.activeSession.id === sid) {
    const inp = $("composer-input");
    const txt = inp ? inp.value : state.draftsBySession[sid]?.text || "";
    const hasAtt = (state.pendingAttachments || []).length > 0;
    return Boolean(txt.trim() || hasAtt);
  }
  const d = state.draftsBySession[sid];
  if (!d) return false;
  return Boolean(String(d.text || "").trim() || (Array.isArray(d.attachments) && d.attachments.length > 0));
}

function clearDraftFor(sid) {
  if (!sid) return;
  delete state.draftsBySession[sid];
  persistSessionDrafts();
}

function saveCurrentDraft() {
  const sid = state.activeSession?.id;
  if (!sid) return;
  const inp = $("composer-input");
  const txt = inp ? inp.value : "";
  const atts = Array.isArray(state.pendingAttachments) ? [...state.pendingAttachments] : [];
  if (txt.trim() || atts.length) {
    state.draftsBySession[sid] = { text: txt, attachments: atts };
  } else {
    delete state.draftsBySession[sid];
  }
  persistSessionDrafts();
}

function restoreDraftFor(sid) {
  const draft = sid ? state.draftsBySession[sid] : null;
  const inp = $("composer-input");
  const nextVal = draft ? draft.text || "" : "";
  if (inp && inp.value !== nextVal) inp.value = nextVal;
  state.pendingAttachments = draft && Array.isArray(draft.attachments) ? [...draft.attachments] : [];
  autoResizeComposer();
}

function autoResizeComposer() {
  const inp = $("composer-input");
  if (!inp || !inp.style) return;
  inp.style.height = "auto";
  const maxH = 200;
  const minH = 44;
  const sh = Number(inp.scrollHeight) || minH;
  const nextH = Math.min(maxH, Math.max(minH, sh));
  inp.style.height = `${nextH}px`;
  inp.style.overflowY = sh > maxH ? "auto" : "hidden";
}

const TEXT_ACCEPT = ".txt,.md,.markdown,.py,.js,.ts,.json,.csv,.tsv,.yaml,.yml,.log,.pdf,.html,.css,.sql,.ps1,.bat,.wav,.mp3,.ogg,.flac,.m4a,.aac,.webm,.opus";
const VISION_ACCEPT = `image/*,${TEXT_ACCEPT}`;

const ICONS = {
  folder: `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M20 20a2 2 0 0 0 2-2V8a2 2 0 0 0-2-2h-7.9a2 2 0 0 1-1.69-.9L9.6 3.9A2 2 0 0 0 7.93 3H4a2 2 0 0 0-2 2v13a2 2 0 0 0 2 2Z"/></svg>`,
  file: `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z"/><path d="M14 2v4a2 2 0 0 0 2 2h4"/></svg>`,
  audio: `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M9 18V5l12-2v13"/><circle cx="6" cy="18" r="3"/><circle cx="18" cy="16" r="3"/></svg>`,
  play: `<svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><polygon points="6,4 20,12 6,20"/></svg>`,
  pause: `<svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><rect x="6" y="4" width="4" height="16"/><rect x="14" y="4" width="4" height="16"/></svg>`,
  image: `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect width="18" height="18" x="3" y="3" rx="2" ry="2"/><circle cx="9" cy="9" r="2"/><path d="m21 15-3.086-3.086a2 2 0 0 0-2.828 0L6 21"/></svg>`,
  vision: `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2 12s3-7 10-7 10 7 10 7-3 7-10 7-10-7-10-7Z"/><circle cx="12" cy="12" r="3"/></svg>`,
  warn: `<svg class="warn-icon" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><path d="M12 9v4"/><path d="M12 17h.01"/></svg>`,
  check: `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M20 6 9 17l-5-5"/></svg>`,
  close: `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M18 6 6 18M6 6l12 12"/></svg>`,
  copy: `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect width="14" height="14" x="8" y="8" rx="2" ry="2"/><path d="M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2"/></svg>`,
  chevronRight: `<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m9 18 6-6-6-6"/></svg>`,
  chevronDown: `<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m6 9 6 6 6-6"/></svg>`,
  plus: `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 5v14M5 12h14"/></svg>`,
  archive: `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect width="20" height="5" x="2" y="3" rx="1"/><path d="M4 8v11a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8"/><path d="M10 12h4"/><path d="M12 12v5"/><path d="m9.5 15 2.5 2.5 2.5-2.5"/></svg>`,
  pin: `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 17v5"/><path d="M9 10.76a2 2 0 0 1-1.11 1.79l-1.78.9A2 2 0 0 0 5 15.24V16a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1v-.76a2 2 0 0 0-1.11-1.79l-1.78-.9A2 2 0 0 1 15 10.76V7a1 1 0 0 1 1-1 2 2 0 0 0 0-4H8a2 2 0 0 0 0 4 1 1 0 0 1 1 1z"/></svg>`,
  pinFilled: `<svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M16 4a2 2 0 0 1 0 4v3a1 1 0 0 0 .55.89l1.79.9A2 2 0 0 1 19 14.58V16a1 1 0 0 1-1 1h-5v5h-2v-5H6a1 1 0 0 1-1-1v-1.42a2 2 0 0 1 1.11-1.79l1.78-.9A1 1 0 0 0 9 11V8a2 2 0 0 1 0-4h7Z"/></svg>`,
  dotsVertical: `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="5" r="1"/><circle cx="12" cy="12" r="1"/><circle cx="12" cy="19" r="1"/></svg>`,
  undo: `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M9 14 4 9l5-5"/><path d="M4 9h10.5a5.5 5.5 0 0 1 5.5 5.5a5.5 5.5 0 0 1-5.5 5.5H11"/></svg>`,
  branch: `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 20V5"/><path d="m8 9 4-4 4 4"/><path d="M12 13H6"/><path d="m8 10-3 3 3 3"/></svg>`,
  draftPencil: `<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M17 3a2.85 2.85 0 1 1 4 4L7.5 20.5 2 22l1.5-5.5Z"/><path d="M12 21h9"/></svg>`,
  stopSquare: `<svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><rect x="4" y="4" width="16" height="16" rx="2"/></svg>`,
  download: `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>`,
  sendArrow: `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 19V5"/><path d="m5 12 7-7 7 7"/></svg>`,
  spinner: `<svg class="composer-spinner-svg" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.3" stroke-linecap="round" aria-hidden="true"><path d="M21 12a9 9 0 1 1-6.219-8.56"/></svg>`,
  forceStop: `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="5" y="5" width="14" height="14" rx="2"/><path d="m9 9 6 6M15 9l-6 6"/></svg>`,
  queueStack: `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 6h12M4 12h12M4 18h7M17 15v6M14 18h6"/></svg>`,
};

let saveToastTimer = null;

function showSaveToast(savedPath, folderPath) {
  if (!document.body || typeof document.createElement !== "function") return;
  let toast = $("alt-save-toast");
  const openDlg = typeof document.querySelector === "function" ? document.querySelector("dialog[open]") : null;
  const host = openDlg || document.body;
  if (!toast) {
    toast = document.createElement("div");
    toast.id = "alt-save-toast";
    toast.className = "alt-save-toast hidden";
  }
  if (toast.parentNode !== host && typeof host.appendChild === "function") {
    host.appendChild(toast);
  }
  const fileLabel = folderBaseName(savedPath);
  toast.innerHTML = `
    <span class="alt-save-toast-text" title="${escapeHtml(savedPath)}">${ICONS.check} Saved <b>${escapeHtml(fileLabel)}</b> to ${escapeHtml(folderPath)}</span>
    <button type="button" class="btn btn-xs btn-outline js-toast-open-dl">Open Folder</button>
  `;
  toast.classList.remove("hidden");
  toast.querySelector(".js-toast-open-dl")?.addEventListener("click", async () => {
    await api("/api/downloads/open", { method: "POST" }).catch(() => {});
  });
  if (saveToastTimer) clearTimeout(saveToastTimer);
  saveToastTimer = setTimeout(() => {
    toast?.classList.add("hidden");
  }, 4200);
}

async function saveAttachmentFile(url, filename = "", triggerBtn = null) {
  if (!url) return;
  if (triggerBtn) triggerBtn.disabled = true;
  try {
    const res = await api("/api/files/save", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url, filename }),
    });
    showSaveToast(res.saved_path || filename, res.folder || "");
    if (triggerBtn) {
      const origHtml = triggerBtn.innerHTML;
      triggerBtn.innerHTML = `${ICONS.check} <span>Saved</span>`;
      setTimeout(() => {
        if (triggerBtn) triggerBtn.innerHTML = origHtml;
      }, 1800);
    }
  } catch (err) {
    if (triggerBtn) {
      pulseButton(triggerBtn, err?.message || "Failed", null, 2000);
    }
  } finally {
    if (triggerBtn) triggerBtn.disabled = false;
  }
}

let activeSelectMenuEl = null;
let activeSelectOwner = null;

function closeActiveCustomSelect() {
  if (activeSelectMenuEl) {
    activeSelectMenuEl.remove();
    activeSelectMenuEl = null;
  }
  if (activeSelectOwner) {
    activeSelectOwner.classList.remove("is-open");
    activeSelectOwner = null;
  }
}

function syncCustomSelectLabel(sel) {
  const wrap = sel?._altWrap;
  if (!wrap) return;
  const trigger = wrap.querySelector(".alt-select-trigger");
  const labelEl = wrap.querySelector(".alt-select-label");
  if (!trigger || !labelEl) return;
  const opts = Array.from(sel.options || []);
  const curOpt = opts.find((o) => o.value === sel.value) || opts[sel.selectedIndex] || opts[0];
  labelEl.textContent = curOpt ? curOpt.textContent : "";
  trigger.disabled = Boolean(sel.disabled);
}

function enhanceSelectControl(sel) {
  if (
    !sel ||
    typeof document.createElement !== "function" ||
    typeof sel.getBoundingClientRect !== "function" ||
    !sel.parentNode ||
    !document.body ||
    typeof document.body.appendChild !== "function"
  ) {
    return;
  }
  if (sel._altWrap) {
    syncCustomSelectLabel(sel);
    return;
  }
  const wrap = document.createElement("div");
  wrap.className = "alt-select-wrap";
  if (sel.style && sel.style.maxWidth) wrap.style.maxWidth = sel.style.maxWidth;
  sel.parentNode.insertBefore(wrap, sel);
  wrap.appendChild(sel);
  sel.classList.add("alt-select-native");
  sel.tabIndex = -1;
  sel._altWrap = wrap;

  const trigger = document.createElement("button");
  trigger.type = "button";
  trigger.className = "alt-select-trigger";
  trigger.setAttribute("aria-haspopup", "listbox");
  trigger.innerHTML = `<span class="alt-select-label"></span><span class="alt-select-chevron">${ICONS.chevronDown}</span>`;
  wrap.appendChild(trigger);
  syncCustomSelectLabel(sel);

  if (typeof MutationObserver === "function") {
    const mo = new MutationObserver(() => syncCustomSelectLabel(sel));
    mo.observe(sel, { childList: true, subtree: true, attributes: true });
  }
  sel.addEventListener("change", () => syncCustomSelectLabel(sel));

  trigger.addEventListener("click", (e) => {
    e.stopPropagation();
    if (sel.disabled) return;
    if (activeSelectOwner === trigger) {
      closeActiveCustomSelect();
      return;
    }
    closeActiveCustomSelect();
    const menu = document.createElement("div");
    menu.className = "alt-select-menu";
    menu.setAttribute("role", "listbox");
    const opts = Array.from(sel.options || []);
    opts.forEach((opt) => {
      const item = document.createElement("button");
      item.type = "button";
      item.className = `alt-select-option${opt.value === sel.value ? " is-selected" : ""}`;
      item.innerHTML = `<span>${escapeHtml(opt.textContent || "")}</span>${opt.value === sel.value ? ICONS.check : ""}`;
      item.addEventListener("click", (ev) => {
        ev.stopPropagation();
        if (sel.value !== opt.value) {
          sel.value = opt.value;
          sel.dispatchEvent(new Event("change", { bubbles: true }));
        } else {
          syncCustomSelectLabel(sel);
        }
        closeActiveCustomSelect();
        trigger.focus();
      });
      menu.appendChild(item);
    });
    document.body.appendChild(menu);
    const rect = trigger.getBoundingClientRect();
    const menuW = Math.max(rect.width, 160);
    menu.style.minWidth = `${menuW}px`;
    const estH = Math.min(240, opts.length * 34 + 12);
    const spaceBelow = (window.innerHeight || 800) - rect.bottom - 10;
    const topPos = spaceBelow >= estH || rect.top < estH ? rect.bottom + 4 : Math.max(8, rect.top - estH - 4);
    const leftPos = Math.min((window.innerWidth || 1200) - menuW - 8, Math.max(8, rect.left));
    menu.style.top = `${topPos}px`;
    menu.style.left = `${leftPos}px`;
    trigger.classList.add("is-open");
    activeSelectMenuEl = menu;
    activeSelectOwner = trigger;
  });
}

function upgradeAllSelects(root = document) {
  if (!root || typeof root.querySelectorAll !== "function") return;
  root.querySelectorAll("select").forEach((sel) => enhanceSelectControl(sel));
}

function openImageLightbox(url, name = "image.png") {
  const dlg = $("image-lightbox-dialog");
  if (!dlg || !url) return;
  $("lightbox-img").src = url;
  $("lightbox-filename").textContent = name || "image.png";
  const dl = $("lightbox-download");
  if (dl) {
    dl.dataset.url = url;
    dl.dataset.name = name || "image.png";
  }
  if (typeof dlg.showModal === "function") {
    dlg.showModal();
  }
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function formatBytes(bytes) {
  const n = Number(bytes || 0);
  if (n < 1024) return `${n} B`;
  if (n < 1024 ** 2) return `${(n / 1024).toFixed(1)} KB`;
  if (n < 1024 ** 3) return `${(n / 1024 ** 2).toFixed(1)} MB`;
  return `${(n / 1024 ** 3).toFixed(2)} GB`;
}

function formatTimeStamp(epochSec) {
  if (!epochSec) return "";
  const nowSec = Date.now() / 1000;
  const diff = Math.max(0, Math.floor(nowSec - Number(epochSec)));
  if (diff < 45) return "Just now";
  if (diff < 3600) return `${Math.floor(diff / 60)}m ago`;
  if (diff < 86400) return `${Math.floor(diff / 3600)}h ago`;
  const d = new Date(Number(epochSec) * 1000);
  return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

function formatCompactAge(epochSec) {
  if (!epochSec) return "";
  const diff = Math.max(0, Math.floor(Date.now() / 1000 - Number(epochSec)));
  if (diff < 60) return "Now";
  if (diff < 3600) return `${Math.floor(diff / 60)}m`;
  if (diff < 86400) return `${Math.floor(diff / 3600)}h`;
  const days = Math.floor(diff / 86400);
  if (days < 30) return `${days}d`;
  const months = Math.floor(days / 30);
  if (months < 12) return `${months}mo`;
  return `${Math.floor(days / 365)}y`;
}

function folderBaseName(fullPath) {
  if (!fullPath) return "Project";
  const cleaned = String(fullPath).replace(/[\\/]+$/, "");
  const parts = cleaned.split(/[\\/]/);
  return parts[parts.length - 1] || cleaned;
}

function pulseButton(btn, tempLabel, originalLabel = null, delayMs = 1800) {
  if (!btn) return;
  const orig = originalLabel ?? btn.textContent;
  btn.textContent = tempLabel;
  setTimeout(() => {
    btn.textContent = orig;
  }, delayMs);
}

const LATEX_SYMBOLS = {
  cdot: "&middot;",
  times: "&times;",
  div: "&divide;",
  pm: "&plusmn;",
  mp: "&#8723;",
  ast: "*",
  circ: "&#8728;",
  leq: "&le;",
  le: "&le;",
  geq: "&ge;",
  ge: "&ge;",
  neq: "&ne;",
  ne: "&ne;",
  approx: "&asymp;",
  equiv: "&equiv;",
  sim: "&sim;",
  simeq: "&#8771;",
  propto: "&prop;",
  to: "&rarr;",
  rightarrow: "&rarr;",
  leftarrow: "&larr;",
  leftrightarrow: "&harr;",
  Rightarrow: "&rArr;",
  Leftarrow: "&lArr;",
  Leftrightarrow: "&hArr;",
  implies: "&rArr;",
  iff: "&hArr;",
  infty: "&infin;",
  sum: "&sum;",
  prod: "&prod;",
  int: "&int;",
  oint: "&#8750;",
  partial: "&part;",
  nabla: "&nabla;",
  forall: "&forall;",
  exists: "&exist;",
  in: "&isin;",
  notin: "&notin;",
  subset: "&sub;",
  subseteq: "&sube;",
  supset: "&sup;",
  supseteq: "&supe;",
  cup: "&cup;",
  cap: "&cap;",
  emptyset: "&empty;",
  dots: "&hellip;",
  ldots: "&hellip;",
  cdots: "&ctdot;",
  vdots: "&#8942;",
  ddots: "&#8945;",
  deg: "&deg;",
  angle: "&ang;",
  perp: "&perp;",
  parallel: "&parallel;",
  alpha: "&alpha;",
  beta: "&beta;",
  gamma: "&gamma;",
  delta: "&delta;",
  epsilon: "&epsilon;",
  varepsilon: "&epsilon;",
  zeta: "&zeta;",
  eta: "&eta;",
  theta: "&theta;",
  vartheta: "&thetasym;",
  iota: "&iota;",
  kappa: "&kappa;",
  lambda: "&lambda;",
  mu: "&mu;",
  nu: "&nu;",
  xi: "&xi;",
  pi: "&pi;",
  rho: "&rho;",
  sigma: "&sigma;",
  tau: "&tau;",
  upsilon: "&upsilon;",
  phi: "&phi;",
  varphi: "&#981;",
  chi: "&chi;",
  psi: "&psi;",
  omega: "&omega;",
  Gamma: "&Gamma;",
  Delta: "&Delta;",
  Theta: "&Theta;",
  Lambda: "&Lambda;",
  Xi: "&Xi;",
  Pi: "&Pi;",
  Sigma: "&Sigma;",
  Upsilon: "&Upsilon;",
  Phi: "&Phi;",
  Psi: "&Psi;",
  Omega: "&Omega;",
};

const LATEX_FUNCS = new Set([
  "sin", "cos", "tan", "cot", "sec", "csc", "arcsin", "arccos", "arctan",
  "sinh", "cosh", "tanh", "log", "ln", "exp", "lim", "max", "min",
  "sup", "inf", "det", "dim", "arg", "mod", "gcd", "lcm",
]);

function readLatexGroup(src, startIdx) {
  let i = startIdx;
  while (i < src.length && /\s/.test(src[i])) i++;
  if (i >= src.length) return { content: "", nextPos: i };
  if (src[i] === "{") {
    let depth = 1;
    let j = i + 1;
    while (j < src.length && depth > 0) {
      if (src[j] === "\\" && j + 1 < src.length) {
        j += 2;
        continue;
      }
      if (src[j] === "{") depth++;
      else if (src[j] === "}") depth--;
      j++;
    }
    const end = depth === 0 ? j - 1 : j;
    return { content: src.slice(i + 1, end), nextPos: j };
  }
  if (src[i] === "\\") {
    const m = src.slice(i).match(/^\\([A-Za-z]+|.)/);
    if (m) return { content: m[0], nextPos: i + m[0].length };
  }
  const ent = src.slice(i).match(/^&(?:lt|gt|amp|quot|#39);/);
  if (ent) return { content: ent[0], nextPos: i + ent[0].length };
  return { content: src[i], nextPos: i + 1 };
}

function renderLatexExpr(rawExpr, depth = 0) {
  if (depth > 16) return rawExpr;
  const s = String(rawExpr || "").trim();
  let out = "";
  let i = 0;

  while (i < s.length) {
    const rest = s.slice(i);

    if (/\s/.test(s[i])) {
      i++;
      continue;
    }

    const envMatch = rest.match(/^\\begin\{([a-zA-Z*]+)\}([\s\S]*?)\\end\{\1\}/);
    if (envMatch) {
      const env = envMatch[1].replace(/\*$/, "");
      const body = envMatch[2];
      const rows = body
        .split(/\\\\/)
        .map((r) => r.trim())
        .filter((r) => r.length > 0)
        .map((row) =>
          row
            .split(/&amp;|&(?!lt;|gt;|amp;|quot;|#\d+;|#x[0-9a-f]+;)/i)
            .map((cell) => `<span class="math-matrix-cell">${renderLatexExpr(cell, depth + 1)}</span>`)
            .join("")
        )
        .map((cellsHtml) => `<div class="math-matrix-row">${cellsHtml}</div>`)
        .join("");
      const cls = ["bmatrix", "pmatrix", "vmatrix", "Bmatrix", "cases"].includes(env)
        ? `is-${env}`
        : "is-matrix";
      out += `<span class="math-matrix ${cls}"><span class="math-matrix-grid">${rows}</span></span>`;
      i += envMatch[0].length;
      continue;
    }

    if (s[i] === "^" || s[i] === "_") {
      const tag = s[i] === "^" ? "sup" : "sub";
      const cls = s[i] === "^" ? "math-sup" : "math-sub";
      const grp = readLatexGroup(s, i + 1);
      out += `<${tag} class="${cls}">${renderLatexExpr(grp.content, depth + 1)}</${tag}>`;
      i = grp.nextPos;
      continue;
    }

    const ent = rest.match(/^(&(?:lt|gt|amp|quot|#39);)/);
    if (ent) {
      const token = ent[1];
      if (token === "&#39;") {
        out += "&#8242;";
      } else if (token === "&lt;" || token === "&gt;") {
        out += `<span class="math-op">${token}</span>`;
      } else {
        out += token;
      }
      i += token.length;
      continue;
    }

    if (s[i] === "{") {
      const grp = readLatexGroup(s, i);
      out += renderLatexExpr(grp.content, depth + 1);
      i = grp.nextPos;
      continue;
    }

    if (s[i] === "\\") {
      const cmdMatch = rest.match(/^\\([A-Za-z]+|[{}$%&#_,;!: ]|\\)/);
      if (cmdMatch) {
        const cmd = cmdMatch[1];
        i += cmdMatch[0].length;
        if (cmd === "frac" || cmd === "dfrac" || cmd === "tfrac") {
          const num = readLatexGroup(s, i);
          const den = readLatexGroup(s, num.nextPos);
          i = den.nextPos;
          out += `<span class="math-frac"><span class="math-frac-num">${renderLatexExpr(num.content, depth + 1)}</span><span class="math-frac-den">${renderLatexExpr(den.content, depth + 1)}</span></span>`;
          continue;
        }
        if (cmd === "sqrt") {
          let rootHtml = "";
          let cur = i;
          while (cur < s.length && /\s/.test(s[cur])) cur++;
          if (s[cur] === "[") {
            const closeIdx = s.indexOf("]", cur + 1);
            if (closeIdx !== -1) {
              rootHtml = `<sup class="math-sqrt-root">${renderLatexExpr(s.slice(cur + 1, closeIdx), depth + 1)}</sup>`;
              cur = closeIdx + 1;
            }
          }
          const body = readLatexGroup(s, cur);
          i = body.nextPos;
          out += `<span class="math-sqrt">${rootHtml}<span class="math-sqrt-sign">&radic;</span><span class="math-sqrt-body">${renderLatexExpr(body.content, depth + 1)}</span></span>`;
          continue;
        }
        if (cmd === "text" || cmd === "mathrm" || cmd === "textrm" || cmd === "operatorname") {
          const grp = readLatexGroup(s, i);
          i = grp.nextPos;
          out += `<span class="math-fn">${grp.content}</span>`;
          continue;
        }
        if (cmd === "mathbf" || cmd === "textbf" || cmd === "mathbb") {
          const grp = readLatexGroup(s, i);
          i = grp.nextPos;
          out += `<strong class="math-fn">${renderLatexExpr(grp.content, depth + 1)}</strong>`;
          continue;
        }
        if (cmd === "mathit") {
          const grp = readLatexGroup(s, i);
          i = grp.nextPos;
          out += `<em class="math-var">${renderLatexExpr(grp.content, depth + 1)}</em>`;
          continue;
        }
        if (cmd === "overline" || cmd === "bar") {
          const grp = readLatexGroup(s, i);
          i = grp.nextPos;
          out += `<span class="math-overbar">${renderLatexExpr(grp.content, depth + 1)}</span>`;
          continue;
        }
        if (cmd === "vec" || cmd === "hat" || cmd === "tilde") {
          const grp = readLatexGroup(s, i);
          i = grp.nextPos;
          const accent = cmd === "vec" ? "&#8407;" : cmd === "hat" ? "&#770;" : "&#771;";
          out += `<span>${renderLatexExpr(grp.content, depth + 1)}${accent}</span>`;
          continue;
        }
        if (cmd === "left" || cmd === "right") {
          let cur = i;
          while (cur < s.length && /\s/.test(s[cur])) cur++;
          if (s[cur] === ".") {
            i = cur + 1;
          } else if (s.startsWith("\\{", cur) || s.startsWith("\\}", cur)) {
            out += s[cur + 1];
            i = cur + 2;
          }
          continue;
        }
        if (cmd === "quad") {
          out += `<span class="math-space-quad"></span>`;
          continue;
        }
        if (cmd === "qquad") {
          out += `<span class="math-space-qquad"></span>`;
          continue;
        }
        if (cmd === "," || cmd === ";" || cmd === ":" || cmd === " ") {
          out += `<span class="math-space-thin"></span>`;
          continue;
        }
        if (cmd === "!") {
          continue;
        }
        if (cmd === "\\") {
          out += "<br/>";
          continue;
        }
        if (LATEX_SYMBOLS[cmd]) {
          out += `<span class="math-op">${LATEX_SYMBOLS[cmd]}</span>`;
          continue;
        }
        if (LATEX_FUNCS.has(cmd)) {
          out += `<span class="math-fn">${cmd}</span>`;
          continue;
        }
        if (cmd.length === 1) {
          out += cmd;
          continue;
        }
        out += `<span class="math-fn">${cmd}</span>`;
        continue;
      }
      i++;
      continue;
    }

    if (/[A-Za-z]/.test(s[i])) {
      out += `<span class="math-var">${s[i]}</span>`;
      i++;
      continue;
    }

    if (/[+\-=<>]/.test(s[i])) {
      out += `<span class="math-op">${s[i]}</span>`;
      i++;
      continue;
    }

    if (s[i] === ",") {
      out += ", ";
      i++;
      continue;
    }

    out += s[i];
    i++;
  }
  return out;
}

function isLikelyCurrencyMath(inner) {
  const trimmed = String(inner || "").trim();
  if (!trimmed) return true;
  if (/^\d+(?:[.,]\d+)?(?:\s+[A-Za-z]|$)/.test(trimmed) && !/[\\^_={}]/.test(trimmed)) {
    return true;
  }
  return false;
}

function renderMarkdown(raw) {
  let text = escapeHtml(raw || "");
  const codeBlocks = [];
  text = text.replace(/```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g, (_, _lang, code) => {
    const idx = codeBlocks.length;
    codeBlocks.push(`<pre><code>${code}</code></pre>`);
    return `\u0000CODEBLOCK_${idx}\u0000`;
  });

  const inlineCodes = [];
  text = text.replace(/`([^`\n]+)`/g, (_, code) => {
    const idx = inlineCodes.length;
    inlineCodes.push(`<code>${code}</code>`);
    return `\u0000INLINECODE_${idx}\u0000`;
  });

  const mathBlocks = [];
  const stashDisplayMath = (expr) => {
    const idx = mathBlocks.length;
    mathBlocks.push(`<div class="math-block">${renderLatexExpr(expr)}</div>`);
    return `\u0000MATHBLOCK_${idx}\u0000`;
  };
  text = text.replace(/\$\$([\s\S]+?)\$\$/g, (_, expr) => stashDisplayMath(expr));
  text = text.replace(/\\\[([\s\S]+?)\\\]/g, (_, expr) => stashDisplayMath(expr));

  const inlineMaths = [];
  const stashInlineMath = (expr) => {
    const idx = inlineMaths.length;
    inlineMaths.push(`<span class="math-inline">${renderLatexExpr(expr)}</span>`);
    return `\u0000MATHINLINE_${idx}\u0000`;
  };
  text = text.replace(/\\\(([\s\S]+?)\\\)/g, (_, expr) => stashInlineMath(expr));
  text = text.replace(/(^|[^\\])\$(?!\s)((?:[^$\n\\]|\\.)+?)(?<!\s)\$(?!\d)/g, (full, pre, expr) => {
    if (isLikelyCurrencyMath(expr)) return full;
    return `${pre}${stashInlineMath(expr)}`;
  });

  text = text.replace(/^### (.+)$/gm, "<h4>$1</h4>");
  text = text.replace(/^## (.+)$/gm, "<h3>$1</h3>");
  text = text.replace(/^# (.+)$/gm, "<h2>$1</h2>");
  text = text.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
  text = text.replace(/\*([^*\n]+)\*/g, "<em>$1</em>");
  text = text.replace(/\n/g, "<br/>");
  text = text.replace(/(?:<br\/>)?\u0000MATHBLOCK_(\d+)\u0000(?:<br\/>)?/g, (_, i) => mathBlocks[Number(i)]);
  text = text.replace(/\u0000MATHINLINE_(\d+)\u0000/g, (_, i) => inlineMaths[Number(i)]);
  text = text.replace(/\u0000INLINECODE_(\d+)\u0000/g, (_, i) => inlineCodes[Number(i)]);
  text = text.replace(/\u0000CODEBLOCK_(\d+)\u0000/g, (_, i) => codeBlocks[Number(i)]);
  return text;
}

async function api(url, opts = {}) {
  const { timeoutMs = 0, signal: userSignal, ...fetchOpts } = opts || {};
  let timerId = null;
  let controller = null;
  let signal = userSignal;
  if (timeoutMs > 0) {
    controller = new AbortController();
    if (userSignal) {
      if (userSignal.aborted) {
        controller.abort();
      } else {
        userSignal.addEventListener("abort", () => controller.abort(), { once: true });
      }
    }
    signal = controller.signal;
    timerId = setTimeout(() => controller.abort(), timeoutMs);
  }
  try {
    const res = await fetch(url, { ...fetchOpts, ...(signal ? { signal } : {}) });
    const contentType = res.headers.get("content-type") || "";
    const body = contentType.includes("application/json") ? await res.json() : await res.text();
    if (!res.ok) {
      const msg = typeof body === "object" && body !== null ? (body.detail || JSON.stringify(body)) : String(body);
      throw new Error(msg || `HTTP ${res.status}`);
    }
    return body;
  } finally {
    if (timerId) clearTimeout(timerId);
  }
}

function cacheSessionData(session, messages) {
  if (!session || !session.id) return;
  const keys = Object.keys(state.sessionCache);
  if (keys.length >= 30 && !state.sessionCache[session.id]) {
    delete state.sessionCache[keys[0]];
  }
  state.sessionCache[session.id] = {
    session: { ...session },
    messages: Array.isArray(messages) ? [...messages] : [],
    cachedAt: Date.now(),
  };
}

function setSidebarCollapsed(collapsed) {
  state.sidebarCollapsed = Boolean(collapsed);
  const grid = $("workspace-grid");
  grid.classList.toggle("sidebar-collapsed", state.sidebarCollapsed);
  $("chooser-top-strip").classList.toggle("hidden", !state.sidebarCollapsed);
  $("btn-expand-sidebar-chat").classList.toggle("hidden", !state.sidebarCollapsed);
  try {
    localStorage.setItem("alt_sidebar_collapsed", state.sidebarCollapsed ? "1" : "0");
  } catch (_err) {
    // ignore storage limits
  }
}

function initSidebarLayout() {
  try {
    const savedWidth = Number(localStorage.getItem("alt_sidebar_width") || 0);
    if (savedWidth >= 180 && savedWidth <= 480) {
      document.documentElement.style.setProperty("--sidebar-width", `${savedWidth}px`);
    }
    const savedCollapsed = localStorage.getItem("alt_sidebar_collapsed") === "1";
    setSidebarCollapsed(savedCollapsed);
  } catch (_err) {
    setSidebarCollapsed(false);
  }

  const resizer = $("sidebar-resizer");
  const grid = $("workspace-grid");
  let dragging = false;

  resizer.addEventListener("mousedown", (e) => {
    if (state.sidebarCollapsed) return;
    e.preventDefault();
    dragging = true;
    grid.classList.add("is-resizing");
  });

  document.addEventListener("mousemove", (e) => {
    if (!dragging) return;
    const rect = grid.getBoundingClientRect();
    const rawW = e.clientX - rect.left;
    if (rawW < 110) {
      dragging = false;
      grid.classList.remove("is-resizing");
      setSidebarCollapsed(true);
      return;
    }
    const clamped = Math.max(180, Math.min(480, Math.round(rawW)));
    document.documentElement.style.setProperty("--sidebar-width", `${clamped}px`);
  });

  document.addEventListener("mouseup", () => {
    if (!dragging) return;
    dragging = false;
    grid.classList.remove("is-resizing");
    const cur = getComputedStyle(document.documentElement).getPropertyValue("--sidebar-width").trim();
    const num = parseInt(cur, 10);
    if (!Number.isNaN(num)) {
      try {
        localStorage.setItem("alt_sidebar_width", String(num));
      } catch (_err) {
        // ignore
      }
    }
  });

  resizer.addEventListener("dblclick", () => {
    document.documentElement.style.setProperty("--sidebar-width", "260px");
    try {
      localStorage.setItem("alt_sidebar_width", "260");
    } catch (_err) {
      // ignore
    }
  });
}

function switchTab(tabName) {
  document.querySelectorAll(".tab-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === tabName);
  });
  document.querySelectorAll(".tab-panel").forEach((p) => {
    p.classList.toggle("active", p.id === `tab-${tabName}`);
  });
  closeModelPopover();
  closeContextMenu();
  if (tabName === "models") {
    requestAnimationFrame(() => updateModelTableMarquees());
    renderModelsPresetSection();
  }
  if (tabName === "settings") {
    refreshArchive();
    refreshCache().catch(() => {});
  }
  if (tabName === "plugins") {
    refreshComfyStatus();
    ensureComfyDownloadLinks();
    refreshAudioStatus();
    refreshSttStatus();
    refreshEmbeddingsStatus();
    refreshWebStatus();
    refreshForecastStatus();
  }
}

function activeModelSupportsVision() {
  if (!state.engine?.running) return false;
  if (state.engine.mode === "external") return true;
  return Boolean(state.engine.active_mmproj_path);
}

function syncComposerState() {
  const input = $("file-input");
  const label = $("btn-attach-label");
  const composer = $("composer-input");
  const sendBtn = $("btn-send");
  const modelPillBtn = $("btn-model-pill");
  const canVision = activeModelSupportsVision();

  if (canVision) {
    input.accept = VISION_ACCEPT;
    label.title = "Attach images, audio, .txt, .md, code, or .pdf";
  } else {
    input.accept = TEXT_ACCEPT;
    label.title = "Attach audio, .txt, .md, code, or .pdf (add mmproj in Settings for images)";
  }

  const sid = state.activeSession?.id;
  const activeRun = getActiveRun(sid);
  const activeRunId = activeRun?.runId || null;
  const queuedList = getQueuedTurns(sid);
  const queuedCount = queuedList.length;
  const queueBtn = $("btn-queue-msg");
  const hasTypedDraft = Boolean(
    composer.value.trim() || (Array.isArray(state.pendingAttachments) && state.pendingAttachments.length > 0)
  );
  const engineLoading = Boolean(state.engine?.loading && !state.engine?.ready);
  const engineBusy = Boolean(
    state.loadingModelId || engineLoading || state.engine?.unloading || state.dispatchingBySession[sid]
  );

  if (modelPillBtn) {
    modelPillBtn.classList.toggle("is-fluid-loading", Boolean(state.loadingModelId || engineLoading || state.engine?.unloading || activeRunId));
  }

  composer.disabled = false;
  if (queueBtn) {
    const showQueue = Boolean((activeRunId || engineBusy) && hasTypedDraft);
    queueBtn.classList.toggle("hidden", !showQueue);
    queueBtn.disabled = false;
    queueBtn.innerHTML = ICONS.queueStack;
    queueBtn.title = "Queue message after current turn";
    queueBtn.setAttribute("aria-label", "Queue message");
  }

  if (activeRunId) {
    if (activeRun?.stopping && activeRun?.canForceStop) {
      sendBtn.className = "composer-icon-btn warn";
      sendBtn.disabled = false;
      sendBtn.innerHTML = ICONS.forceStop;
      sendBtn.title = "Force Stop active turn";
      sendBtn.setAttribute("aria-label", "Force Stop");
    } else if (activeRun?.stopping) {
      sendBtn.className = "composer-icon-btn outline";
      sendBtn.disabled = true;
      sendBtn.innerHTML = ICONS.spinner;
      sendBtn.title = "Stopping…";
      sendBtn.setAttribute("aria-label", "Stopping");
    } else {
      sendBtn.className = "composer-icon-btn outline";
      sendBtn.disabled = false;
      sendBtn.innerHTML = ICONS.stopSquare;
      sendBtn.title = "Pause / Stop response";
      sendBtn.setAttribute("aria-label", "Pause");
    }
    composer.placeholder = queuedCount
      ? `${queuedCount} queued (press Pause first to send, or click Queue)...`
      : "AI is responding (press Pause first before sending, or type & click Queue)...";
  } else if (engineBusy) {
    sendBtn.disabled = true;
    sendBtn.className = "composer-icon-btn outline";
    sendBtn.innerHTML = ICONS.spinner;
    const busyTitle = state.engine?.unloading
      ? "Unloading model…"
      : state.loadingModelId || engineLoading
        ? "Loading model…"
        : "Sending…";
    sendBtn.title = busyTitle;
    sendBtn.setAttribute("aria-label", busyTitle);
    composer.placeholder = queuedCount
      ? `${queuedCount} queued (waiting for model, type & click Queue to stack)...`
      : "Model busy (type & click Queue to queue)...";
  } else {
    sendBtn.disabled = false;
    sendBtn.className = "composer-icon-btn primary";
    sendBtn.innerHTML = ICONS.sendArrow;
    sendBtn.title = "Send message";
    sendBtn.setAttribute("aria-label", "Send message");
    const tagList = [];
    if (state.config?.t2i_enabled) tagList.push("@comfy");
    if (state.config?.t2a_enabled) tagList.push("@audio");
    if (state.config?.stt_enabled) tagList.push("@stt");
    const pluginHint = tagList.length ? `, or use ${tagList.join(" / ")}` : "";
    composer.placeholder = canVision
      ? `Ask anything, paste images (Ctrl+V), drag audio or docs${pluginHint}…`
      : `Ask anything or attach audio, .txt, .md, .pdf${pluginHint}…`;
  }
}

function renderHeaderActions() {
  const eng = state.engine;
  const popStopBtn = $("btn-popover-stop-engine");
  if (popStopBtn) {
    const canStop = Boolean(eng && eng.running && eng.mode === "managed");
    popStopBtn.classList.toggle("hidden", !canStop);
  }
  syncComposerState();
}

function isPluginBusy(key) {
  if (key === "t2i") {
    return Boolean(
      state.comfyui?.starting ||
        (state.comfyui?.running && state.comfyui?.managed) ||
        state.comfyJobId
    );
  }
  if (key === "embed") {
    return Boolean(state.embeddings?.running && state.embeddings?.mode === "managed");
  }
  if (key === "t2a") {
    return Boolean(
      state.audioBusyLocal ||
        state.audio?.busy ||
        state.audio?.setup_runtime?.state === "creating"
    );
  }
  if (key === "stt") {
    return Boolean(
      state.sttBusyLocal ||
        state.stt?.busy ||
        state.stt?.setup_runtime?.state === "creating"
    );
  }
  if (key === "web") {
    return Boolean(
      state.webBusyLocal ||
        state.web?.busy ||
        state.web?.setup_runtime?.state === "creating"
    );
  }
  if (key === "ts" || key === "forecast") {
    return Boolean(
      state.forecastBusyLocal ||
        state.forecast?.busy ||
        state.forecast?.setup_runtime?.state === "creating"
    );
  }
  return false;
}

function hasMissingRequired(reqMap) {
  return Object.values(reqMap || {}).some((req) => req && !req.ok && !req.optional);
}

function syncPluginToggleLock(checkboxId, busy, lockMsg, stateFlags = false) {
  const chk = $(checkboxId);
  if (!chk) return;
  const opts = typeof stateFlags === "boolean" ? { settingUp: stateFlags, warningHold: false } : (stateFlags || {});
  const locked = Boolean(chk.checked && busy);
  const settingUp = Boolean(chk.checked && opts.settingUp);
  const warningHold = Boolean(chk.checked && !settingUp && opts.warningHold);
  chk.disabled = locked;
  chk.title = locked ? lockMsg : warningHold ? "Setup needed: complete required items (!) below" : "";
  chk.classList?.toggle("is-locked", locked);
  chk.classList?.toggle("is-setting-up", settingUp);
  chk.classList?.toggle("is-warning-hold", warningHold);
  const card = chk.closest?.(".plugin-master-card");
  if (card) {
    card.classList?.toggle("is-warning", warningHold);
  }
}

function syncPluginCardVisibility(pluginId, bodyEl, enabled) {
  const isExpanded = enabled ? !state.collapsedPlugins?.[pluginId] : Boolean(state.expandedDisabledPlugins?.[pluginId]);
  if (bodyEl) bodyEl.classList.toggle("hidden", !isExpanded);
  const card = document.querySelector?.(
    `.plugin-card-section[data-plugin-id="${pluginId}"] .plugin-master-card`
  );
  if (card) {
    card.classList?.toggle("is-enabled", Boolean(enabled));
    card.classList?.toggle("is-expanded", Boolean(isExpanded));
    card.classList?.toggle("is-collapsed", !isExpanded);
    card.setAttribute?.("aria-expanded", String(Boolean(isExpanded)));
  }
}

function wirePluginCardAccordions() {
  const sections = document.querySelectorAll?.(".plugin-card-section[data-plugin-id]") || [];
  sections.forEach((sec) => {
    const pid = sec.dataset?.pluginId;
    const card = sec.querySelector?.(".plugin-master-card");
    const hit = sec.querySelector?.(".plugin-toggle-hit");
    const chk = card?.querySelector?.("input.toggle-switch");
    if (!pid || !card) return;
    if (chk) {
      chk.addEventListener?.("click", (e) => e.stopPropagation());
    }
    if (hit && chk) {
      hit.addEventListener?.("click", (e) => {
        e.stopPropagation();
        if (e.target !== chk && !chk.disabled) {
          chk.click();
        }
      });
    }
    const toggleFold = () => {
      const isEnabled = Boolean(chk?.checked);
      if (isEnabled) {
        state.collapsedPlugins[pid] = !state.collapsedPlugins[pid];
      } else {
        state.expandedDisabledPlugins[pid] = !state.expandedDisabledPlugins[pid];
      }
      const body = sec.querySelector?.(".plugin-children");
      syncPluginCardVisibility(pid, body, isEnabled);
    };
    card.addEventListener?.("click", (e) => {
      if (e?.target?.closest?.("a, button, input, select, .toggle-switch, .plugin-toggle-hit")) return;
      toggleFold();
    });
    card.addEventListener?.("keydown", (e) => {
      if (e?.target === card && (e.key === "Enter" || e.key === " ")) {
        e.preventDefault?.();
        toggleFold();
      }
    });
  });
}

function getModelPresets(model) {
  return Array.isArray(model?.presets) ? model.presets : [];
}

function getActiveModelPreset(model) {
  const presets = getModelPresets(model);
  if (!presets.length) return null;
  return presets.find((p) => p.id === model.active_preset_id) || presets[0] || null;
}

function formatPresetShortMeta(p) {
  if (!p) return "";
  const nglLabel = p.n_gpu_layers === "auto" || p.n_gpu_layers == null ? "ngl auto" : `ngl ${p.n_gpu_layers}`;
  const ctxK = Math.round((Number(p.ctx_size) || 16384) / 1024);
  const kv = p.kv_cache_type || "q8_0";
  const fa = p.flash_attn === false ? "fa off" : "fa on";
  const temp = p.temperature ?? 0.6;
  const minP = p.min_p ?? 0.05;
  return `${nglLabel} · ${ctxK}k · ${kv} · ${fa} · T ${temp} / min_p ${minP}`;
}

function renderComposerModelPill() {
  const dot = $("model-pill-dot");
  const label = $("model-pill-label");
  const hint = $("model-status-hint");
  const popList = $("model-popover-list");
  const hwMini = $("popover-hw-mini");
  const pillBtn = $("btn-model-pill");

  if (state.hardware) {
    const gpu = state.hardware.primary_gpu;
    hwMini.textContent =
      gpu && gpu.vram_total_gb > 0
        ? `${(gpu.vram_free_gb ?? gpu.vram_total_gb).toFixed(1)} / ${gpu.vram_total_gb.toFixed(1)} GB VRAM`
        : `${state.hardware.ram_available_gb.toFixed(1)} GB RAM free`;
  }

  const curRunId = getActiveRunId();
  const isLoadingEng = Boolean(!state.engine?.unloading && (state.loadingModelId || (state.engine?.loading && !state.engine?.ready)));
  const isUnloadingEng = Boolean(state.engine?.unloading);

  if (pillBtn) {
    pillBtn.classList.toggle("is-fluid-loading", Boolean(isLoadingEng || isUnloadingEng || curRunId));
  }

  if (isLoadingEng) {
    const loadingM = state.models.find(
      (m) => m.id === state.loadingModelId || (state.engine?.active_model_path && m.path === state.engine.active_model_path)
    );
    dot.className = "status-dot loading";
    label.textContent = `Loading ${loadingM ? loadingM.name.replace(/\.gguf$/i, "") : "model"}…`;
    hint.textContent = "Preparing memory";
  } else if (isUnloadingEng) {
    dot.className = "status-dot loading";
    label.textContent = "Unloading model…";
    hint.textContent = "Freeing VRAM";
  } else if (!state.engine?.running) {
    dot.className = "status-dot";
    if (!state.models.length) {
      label.textContent = "Add model in Models";
      hint.textContent = "";
    } else if (curRunId) {
      label.textContent = "Model unloaded (VRAM free)";
      hint.textContent = "";
    } else {
      label.textContent = `Select Model (${state.models.length})`;
      hint.textContent = "No model loaded";
    }
  } else if (curRunId) {
    const active = state.models.find((m) => m.path === state.engine?.active_model_path);
    dot.className = "status-dot loading";
    label.textContent = active
      ? `${active.name.replace(/\.gguf$/i, "")} (Running)`
      : state.engine?.external_base_url || "Running…";
    hint.textContent = "";
  } else {
    const active = state.models.find((m) => m.path === state.engine.active_model_path);
    dot.className = "status-dot ready";
    if (active) {
      const presetTag = state.engine?.active_preset_name || getActiveModelPreset(active)?.name || active.quant;
      label.textContent = `${active.name.replace(/\.gguf$/i, "")} (${presetTag})`;
      hint.innerHTML = active.supports_vision
        ? `<span class="vision-eye-icon" title="Vision (mmproj paired)">${ICONS.vision}</span>`
        : "Text only";
    } else {
      label.textContent = state.engine.external_base_url || "External model";
      hint.textContent = "";
    }
  }

  if (!state.models.length) {
    popList.innerHTML = `<div class="empty-muted">No models added in Models yet.</div>`;
    closePresetFlyout();
    return;
  }

  popList.innerHTML = state.models
    .map((m) => {
      const isActive = state.engine?.running && state.engine?.active_model_path === m.path;
      const disabled = !m.runnable;
      const hasWarn = Boolean(m.has_memory_warning);
      const est = m.memory_estimate;
      const shortName = m.name.replace(/\.gguf$/i, "");
      const presets = disabled ? [] : getModelPresets(m);
      const activePreset = getActiveModelPreset(m);
      const hasPresets = presets.length > 0 && Boolean(activePreset);
      const isSubOpen = hasPresets && state.openPopoverSubmenuId === m.id;

      let tipText = "";
      if (disabled) {
        tipText = m.disabled_reason || "Unsupported format";
      } else if (hasWarn) {
        tipText = `Est. ~${est?.total_estimated_gb ?? "?"} GB exceeds GPU/RAM estimate (can still try)`;
      } else if (est) {
        tipText = `${m.quant} · ${m.size_gb.toFixed(1)} GB · Est. ~${est.total_estimated_gb} GB (${est.label})`;
      }

      const activePresetLabel = isActive && state.engine?.active_preset_name
        ? state.engine.active_preset_name
        : activePreset?.name;

      return `
        <div class="popover-model-group ${isSubOpen ? "is-open" : ""}" data-model-id="${escapeHtml(m.id)}" data-has-presets="${hasPresets ? "1" : "0"}">
          <div class="popover-item-row">
            <button
              type="button"
              class="popover-item ${isActive ? "active" : ""} ${disabled ? "is-disabled" : ""} ${hasWarn ? "has-warning" : ""}"
              data-model-id="${escapeHtml(m.id)}"
              ${tipText ? `title="${escapeHtml(tipText)}"` : ""}
              ${disabled ? 'disabled aria-disabled="true"' : ""}
              role="option"
              aria-selected="${isActive ? "true" : "false"}"
            >
              <div class="popover-item-main">
                <div class="popover-item-title">
                  ${disabled || hasWarn ? ICONS.warn : ""}
                  <span class="popover-item-name">${escapeHtml(shortName)}</span>
                  ${hasPresets && activePresetLabel ? `<span class="popover-preset-tag">${escapeHtml(activePresetLabel)}</span>` : ""}
                  ${m.supports_vision && !disabled ? `<span class="vision-eye-icon" title="Vision enabled">${ICONS.vision}</span>` : ""}
                </div>
              </div>
              ${isActive ? ICONS.check : ""}
            </button>
            ${hasPresets ? `
              <button
                type="button"
                class="popover-sub-btn"
                data-model-id="${escapeHtml(m.id)}"
                title="Presets"
                aria-expanded="${isSubOpen ? "true" : "false"}"
              >${ICONS.chevronRight}</button>
            ` : ""}
          </div>
        </div>
      `;
    })
    .join("");

  popList.querySelectorAll(".popover-item:not(:disabled)").forEach((btn) => {
    btn.addEventListener("click", () => {
      const id = btn.dataset.modelId;
      closeModelPopover();
      loadModelById(id);
    });
  });

  popList.querySelectorAll(".popover-model-group").forEach((grp) => {
    const id = grp.dataset.modelId;
    const hasPresets = grp.dataset.hasPresets === "1";
    const subBtn = grp.querySelector(".popover-sub-btn");
    if (subBtn) {
      subBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        if (state.openPopoverSubmenuId === id && activePresetFlyoutEl) {
          closePresetFlyout();
        } else {
          openPresetFlyoutForModel(id, grp);
        }
      });
    }
    grp.addEventListener("mouseenter", () => {
      if (presetFlyoutCloseTimer) {
        clearTimeout(presetFlyoutCloseTimer);
        presetFlyoutCloseTimer = null;
      }
      if (hasPresets) {
        openPresetFlyoutForModel(id, grp);
      } else {
        closePresetFlyout();
      }
    });
    grp.addEventListener("mouseleave", () => {
      schedulePresetFlyoutClose();
    });
  });
}

let activePresetFlyoutEl = null;
let presetFlyoutCloseTimer = null;

function closePresetFlyout() {
  if (presetFlyoutCloseTimer) {
    clearTimeout(presetFlyoutCloseTimer);
    presetFlyoutCloseTimer = null;
  }
  if (activePresetFlyoutEl) {
    activePresetFlyoutEl.remove();
    activePresetFlyoutEl = null;
  }
  state.openPopoverSubmenuId = null;
  document.querySelectorAll(".popover-model-group.is-open").forEach((g) => g.classList.remove("is-open"));
}

function schedulePresetFlyoutClose() {
  if (presetFlyoutCloseTimer) clearTimeout(presetFlyoutCloseTimer);
  presetFlyoutCloseTimer = setTimeout(() => {
    closePresetFlyout();
  }, 160);
}

function openPresetFlyoutForModel(modelId, rowEl) {
  const model = state.models.find((m) => m.id === modelId);
  const presets = model ? getModelPresets(model) : [];
  if (!model || !presets.length) {
    closePresetFlyout();
    return;
  }
  const pop = $("model-popover");
  if (
    !pop ||
    typeof document.createElement !== "function" ||
    typeof pop.getBoundingClientRect !== "function" ||
    !document.body ||
    typeof document.body.appendChild !== "function"
  ) {
    return;
  }

  closePresetFlyout();
  state.openPopoverSubmenuId = modelId;
  rowEl?.classList?.add("is-open");

  const activePreset = getActiveModelPreset(model);
  const fly = document.createElement("div");
  fly.id = "model-preset-flyout";
  fly.className = "popover-flyout-menu";
  fly.setAttribute("role", "menu");
  fly.innerHTML = `
    <div class="popover-flyout-head">
      <span>Preset</span>
      <button type="button" class="link-btn js-flyout-edit">Edit</button>
    </div>
    <div class="popover-flyout-list">
      ${presets
        .map((p) => {
          const selected = activePreset && p.id === activePreset.id;
          return `
            <button type="button" class="popover-flyout-opt ${selected ? "is-selected" : ""}" data-preset-id="${escapeHtml(p.id)}" title="${escapeHtml(formatPresetShortMeta(p))}">
              <span>${escapeHtml(p.name)}</span>
              ${selected ? ICONS.check : ""}
            </button>
          `;
        })
        .join("")}
    </div>
  `;

  document.body.appendChild(fly);
  const popRect = pop.getBoundingClientRect();
  const rowRect = rowEl && typeof rowEl.getBoundingClientRect === "function" ? rowEl.getBoundingClientRect() : popRect;
  const flyW = fly.offsetWidth || 220;
  const flyH = fly.offsetHeight || 160;
  const winW = window.innerWidth || 1200;
  const winH = window.innerHeight || 800;

  let leftPos = popRect.right + 8;
  if (leftPos + flyW > winW - 8) {
    leftPos = Math.max(8, popRect.left - flyW - 8);
  }
  const topPos = Math.max(8, Math.min(winH - flyH - 8, rowRect.top));
  fly.style.left = `${leftPos}px`;
  fly.style.top = `${topPos}px`;

  fly.addEventListener("mouseenter", () => {
    if (presetFlyoutCloseTimer) {
      clearTimeout(presetFlyoutCloseTimer);
      presetFlyoutCloseTimer = null;
    }
  });
  fly.addEventListener("mouseleave", () => {
    schedulePresetFlyoutClose();
  });

  fly.querySelector(".js-flyout-edit")?.addEventListener("click", (e) => {
    e.stopPropagation();
    state.presetTargetModelId = modelId;
    state.editingPresetId = activePreset?.id || null;
    closeModelPopover();
    switchTab("models");
  });

  fly.querySelectorAll(".popover-flyout-opt").forEach((btn) => {
    btn.addEventListener("click", async (e) => {
      e.stopPropagation();
      const chosenId = btn.dataset.presetId;
      const chosen = presets.find((p) => p.id === chosenId) || presets[0] || null;
      if (model && chosen && chosen.id !== model.active_preset_id) {
        try {
          const updated = await api(`/api/models/${modelId}`, {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ active_preset_id: chosen.id }),
          });
          applyModelBundle(updated);
        } catch (_err) {
          // continue loading with chosen preset
        }
      }
      closeModelPopover();
      await loadModelById(modelId, chosen);
    });
  });

  activePresetFlyoutEl = fly;
}

function closeModelPopover() {
  closePresetFlyout();
  $("model-popover").classList.add("hidden");
  $("btn-model-pill").setAttribute("aria-expanded", "false");
}

function toggleModelPopover() {
  const pop = $("model-popover");
  const open = pop.classList.contains("hidden");
  if (open) {
    renderComposerModelPill();
    pop.classList.remove("hidden");
    $("btn-model-pill").setAttribute("aria-expanded", "true");
  } else {
    closeModelPopover();
  }
}

async function loadModelById(modelId, presetOverride = null) {
  const model = state.models.find((m) => m.id === modelId);
  if (!model || !model.runnable) return;
  const presets = getModelPresets(model);
  const preset = presetOverride || (presets.length ? getActiveModelPreset(model) : null);

  const ctxSize = preset
    ? Number(preset.ctx_size || state.config?.default_context_size || 16384)
    : Number($("select-context").value || state.config?.default_context_size || 16384);
  const kvQuant = preset
    ? preset.kv_cache_type || state.config?.default_kv_quant || "q8_0"
    : $("select-kv-quant").value || state.config?.default_kv_quant || "q8_0";
  const gpuLayers = preset ? preset.n_gpu_layers ?? "auto" : "auto";
  const flashAttn = preset
    ? preset.flash_attn !== false
    : $("select-flash-attn")
    ? $("select-flash-attn").checked
    : state.config?.default_flash_attn !== false;
  const sampling = preset
    ? {
        temperature: preset.temperature,
        min_p: preset.min_p,
        repeat_penalty: preset.repeat_penalty,
        max_tokens: preset.max_tokens,
        reasoning_effort: preset.reasoning_effort,
      }
    : {};

  state.loadingModelId = modelId;
  syncComposerState();
  renderComposerModelPill();

  let loadedOk = false;
  try {
    const res = await api("/api/models/load", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model_path: model.path,
        mmproj_path: model.mmproj_path,
        context_size: ctxSize,
        gpu_layers: gpuLayers,
        kv_quant: kvQuant,
        flash_attn: flashAttn,
        preset_id: preset ? preset.id : "",
        preset_name: preset ? preset.name : "",
        sampling,
      }),
    });
    if (res?.engine) {
      syncEngineFromSnapshot(res.engine);
    }
    loadedOk = true;
  } catch (err) {
    $("model-status-hint").textContent = err.message;
    const queuedEntries = Object.entries(state.queuedBySession);
    if (queuedEntries.length) {
      const [qSid, qList] = queuedEntries[0];
      if (!getActiveRunId(qSid)) {
        delete state.queuedBySession[qSid];
        const arr = Array.isArray(qList) ? qList : [];
        const combinedText = arr.map((x) => x.message || "").filter(Boolean).join("\n\n");
        const combinedAtts = arr.flatMap((x) => x.attachments || []);
        if (state.activeSession && state.activeSession.id === qSid) {
          const inp = $("composer-input");
          inp.value = inp.value.trim() && combinedText ? `${inp.value.trim()}\n\n${combinedText}` : combinedText || inp.value;
          state.pendingAttachments = [...state.pendingAttachments, ...combinedAtts];
          renderPendingAttachments();
          renderMessages();
        } else if (combinedText || combinedAtts.length) {
          state.draftsBySession[qSid] = { text: combinedText, attachments: combinedAtts };
        }
      }
    }
  } finally {
    state.loadingModelId = null;
    renderHeaderActions();
    renderComposerModelPill();
  }

  if (loadedOk) {
    const queuedSids = Object.keys(state.queuedBySession);
    for (const qSid of queuedSids) {
      if (!getActiveRunId(qSid) && hasQueuedTurns(qSid)) {
        await drainSessionQueue(qSid);
      }
    }
  }
}

function openConfirmDialog({ title, desc, confirmLabel = "Delete", onConfirm }) {
  state.pendingDeleteSessionId = null;
  state.pendingBulkEraseIds = null;
  state.pendingConfirmCallback = typeof onConfirm === "function" ? onConfirm : null;
  $("del-dialog-title").textContent = title || "Confirm deletion";
  $("del-dialog-desc").textContent = desc || "Are you sure you want to delete this item?";
  $("btn-del-confirm").textContent = confirmLabel;
  const cancelBtn = $("btn-del-cancel");
  if (cancelBtn) cancelBtn.style.display = typeof onConfirm === "function" ? "" : "none";
  const dlg = $("delete-confirm-dialog");
  if (typeof dlg.showModal === "function") {
    dlg.showModal();
  } else if (state.pendingConfirmCallback) {
    const fn = state.pendingConfirmCallback;
    state.pendingConfirmCallback = null;
    fn();
  }
}

function requestDeleteSession(session) {
  const msgCount = Number(session.message_count || 0);
  const isActiveEmpty =
    state.activeSession &&
    state.activeSession.id === session.id &&
    state.messages.length === 0 &&
    !getActiveRunId(session.id) &&
    !getQueuedTurn(session.id);

  if (msgCount === 0 || isActiveEmpty) {
    performDeleteSession(session.id);
    return;
  }

  openConfirmDialog({
    title: "Delete conversation?",
    desc: `Conversation "${session.title}" and its attachments will be permanently deleted.`,
    confirmLabel: "Delete",
    onConfirm: () => performDeleteSession(session.id),
  });
}

function requestBulkErase(ids) {
  if (!ids || !ids.length) return;
  openConfirmDialog({
    title: `Erase ${ids.length} archived ${ids.length === 1 ? "session" : "sessions"}?`,
    desc: "Selected archived conversations and their uploaded attachments will be permanently erased.",
    confirmLabel: "Erase permanently",
    onConfirm: () => performBulkArchive("erase", [...ids]),
  });
}

async function performDeleteSession(id) {
  await api(`/api/sessions/${id}`, { method: "DELETE" });
  delete state.sessionCache[id];
  delete state.queuedBySession[id];
  clearDraftFor(id);
  if (state.runsBySession[id]) {
    if (state.runsBySession[id].timer) clearTimeout(state.runsBySession[id].timer);
    delete state.runsBySession[id];
  }
  if (state.activeSession && state.activeSession.id === id) {
    state.activeSession = null;
    state.messages = [];
    try {
      if (localStorage.getItem("alt_last_session_id") === id) localStorage.removeItem("alt_last_session_id");
    } catch (_e) {
      // ignore
    }
    showModeChooser();
  }
  await refreshSessions();
  await refreshArchive();
  await refreshCache();
  syncComposerState();
}

function closeContextMenu() {
  const menu = $("session-context-menu");
  if (menu) menu.classList.add("hidden");
  const projMenu = $("project-context-menu");
  if (projMenu) projMenu.classList.add("hidden");
  state.contextMenuSessionId = null;
  state.contextMenuProjectKey = null;
  state.contextMenuProjectRoot = null;
  document.querySelectorAll(".session-item.menu-open").forEach((el) => el.classList.remove("menu-open"));
  document.querySelectorAll(".project-folder-row.menu-open").forEach((el) => el.classList.remove("menu-open"));
}

function positionFloatingMenu(menu, anchorBtn, fallbackWidth = 180, fallbackHeight = 170) {
  menu.classList.remove("hidden");
  const rect = anchorBtn.getBoundingClientRect();
  const mw = menu.offsetWidth || fallbackWidth;
  const mh = menu.offsetHeight || fallbackHeight;
  const left = Math.max(8, Math.min(window.innerWidth - mw - 8, rect.left));
  const top = rect.bottom + 4 + mh > window.innerHeight ? Math.max(8, rect.top - mh - 4) : rect.bottom + 4;
  menu.style.left = `${Math.round(left)}px`;
  menu.style.top = `${Math.round(top)}px`;
}

function openContextMenu(sessionId, anchorBtn) {
  const s = state.sessions.find((x) => x.id === sessionId);
  if (!s) return;
  const menu = $("session-context-menu");

  if (state.contextMenuSessionId === sessionId && !menu.classList.contains("hidden")) {
    closeContextMenu();
    return;
  }

  closeContextMenu();
  state.contextMenuSessionId = sessionId;
  const rowEl = anchorBtn.closest(".session-item");
  if (rowEl) rowEl.classList.add("menu-open");

  const toggleUnreadItem = menu.querySelector('[data-action="toggle-unread"]');
  if (toggleUnreadItem) {
    toggleUnreadItem.textContent = s.unread ? "Mark Read" : "Mark Unread";
  }

  positionFloatingMenu(menu, anchorBtn, 170, 150);
}

function normalizeProjectKey(raw) {
  return String(raw || "")
    .trim()
    .replace(/\//g, "\\")
    .replace(/\\+$/, (m, off, s) => (off === 2 && /^[a-z]:/i.test(s) ? "\\" : ""))
    .toLowerCase();
}

function getProjectMeta(projectRoot) {
  const map = state.config?.project_folders;
  if (!map || typeof map !== "object") return {};
  const key = normalizeProjectKey(projectRoot);
  if (map[key] && typeof map[key] === "object") return map[key];
  for (const [k, v] of Object.entries(map)) {
    if (normalizeProjectKey(k) === key && v && typeof v === "object") return v;
  }
  return {};
}

function getProjectDisplayName(projectRoot) {
  const meta = getProjectMeta(projectRoot);
  const custom = String(meta.name || "").trim();
  return custom || folderBaseName(projectRoot);
}

function openProjectContextMenu(folderKey, projectRoot, anchorEl) {
  const menu = $("project-context-menu");
  if (!menu || !projectRoot) return;
  if (state.contextMenuProjectKey === folderKey && !menu.classList.contains("hidden")) {
    closeContextMenu();
    return;
  }
  closeContextMenu();
  state.contextMenuProjectKey = folderKey;
  state.contextMenuProjectRoot = projectRoot;
  const rowEl = anchorEl?.closest?.(".project-folder-row") || anchorEl;
  if (rowEl?.classList) rowEl.classList.add("menu-open");

  const meta = getProjectMeta(projectRoot);
  const pinLabel = menu.querySelector('[data-action="pin"] .ctx-label');
  if (pinLabel) {
    pinLabel.textContent = meta.pinned ? "Unpin Project" : "Pin Project";
  }
  positionFloatingMenu(menu, anchorEl, 195, 190);
}

async function patchProjectFolder(projectRoot, patch) {
  const res = await api("/api/projects", {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ project_root: projectRoot, ...patch }),
  });
  if (res.config) state.config = res.config;
  renderSessions();
  return res;
}

async function copyPlainText(text) {
  const val = String(text || "");
  if (!val) return;
  try {
    await navigator.clipboard.writeText(val);
  } catch (_err) {
    const ta = document.createElement("textarea");
    ta.value = val;
    document.body.appendChild(ta);
    ta.select();
    try {
      document.execCommand("copy");
    } finally {
      document.body.removeChild(ta);
    }
  }
}

async function openProjectInExplorer(projectRoot) {
  try {
    await api("/api/projects/open-explorer", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ project_root: projectRoot }),
    });
  } catch (err) {
    openConfirmDialog({
      title: "Unable to open folder",
      desc: err?.message || `Folder "${projectRoot}" was not found on disk.`,
      confirmLabel: "OK",
    });
  }
}

function requestDeleteProjectFolder(folderKey, projectRoot) {
  const matching = state.sessions.filter(
    (s) => s.mode === "project" && normalizeProjectKey(s.project_root || "") === folderKey
  );
  const activeRunSess = matching.find((s) => Boolean(getActiveRunId(s.id)));
  if (activeRunSess) {
    openConfirmDialog({
      title: "Active response running",
      desc: `Stop the running response in "${activeRunSess.title || getProjectDisplayName(projectRoot)}" before deleting this project.`,
      confirmLabel: "OK",
    });
    return;
  }

  const displayName = getProjectDisplayName(projectRoot);
  const count = matching.length;
  openConfirmDialog({
    title: `Delete project "${displayName}"?`,
    desc: `All ${count} active ${count === 1 ? "conversation" : "conversations"} (plus any archived ones) and uploaded files linked to this project in Alternatives will be permanently deleted. Your folder on disk (${projectRoot}) will not be deleted.`,
    confirmLabel: "Delete Project",
    onConfirm: () => performDeleteProjectFolder(folderKey, projectRoot),
  });
}

async function performDeleteProjectFolder(folderKey, projectRoot) {
  const res = await api("/api/projects/delete", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ project_root: projectRoot }),
  });
  if (res.config) state.config = res.config;
  const deletedIds = Array.isArray(res.deleted_ids) ? res.deleted_ids : [];
  for (const sid of deletedIds) {
    delete state.sessionCache[sid];
    delete state.queuedBySession[sid];
    clearDraftFor(sid);
    if (state.runsBySession[sid]) {
      if (state.runsBySession[sid].timer) clearTimeout(state.runsBySession[sid].timer);
      delete state.runsBySession[sid];
    }
  }
  delete state.collapsedProjects[folderKey];
  try {
    localStorage.setItem("alt_collapsed_projects", JSON.stringify(state.collapsedProjects));
    const savedLast = localStorage.getItem("alt_last_session_id");
    if (savedLast && deletedIds.includes(savedLast)) {
      localStorage.removeItem("alt_last_session_id");
    }
  } catch (_e) {
    // ignore
  }

  if (
    state.activeSession &&
    (deletedIds.includes(state.activeSession.id) ||
      (state.activeSession.mode === "project" && normalizeProjectKey(state.activeSession.project_root || "") === folderKey))
  ) {
    state.activeSession = null;
    state.messages = [];
    showModeChooser();
  }
  await refreshSessions();
  await refreshArchive();
  await refreshCache();
  syncComposerState();
}

async function patchSession(sessionId, patch) {
  const res = await api(`/api/sessions/${sessionId}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(patch),
  });
  const updated = res.session;
  if (updated && state.activeSession && state.activeSession.id === sessionId) {
    if (updated.archived) {
      state.activeSession = null;
      state.messages = [];
      try {
        if (localStorage.getItem("alt_last_session_id") === sessionId) localStorage.removeItem("alt_last_session_id");
      } catch (_e) {
        // ignore
      }
      showModeChooser();
    } else {
      state.activeSession = updated;
      $("active-session-title").textContent = updated.title;
    }
  }
  await refreshSessions();
  if (patch.archived !== undefined) {
    await refreshArchive();
  }
  return updated;
}

async function duplicateSessionById(sessionId) {
  const res = await api(`/api/sessions/${sessionId}/duplicate`, { method: "POST" });
  await refreshSessions();
  if (res.session) {
    await openSession(res.session.id);
  }
}

function clearSidebarSearch() {
  state.sidebarSearchQuery = "";
  const inp = $("sidebar-search-input");
  const clr = $("btn-sidebar-search-clear");
  if (inp) inp.value = "";
  if (clr) clr.classList.add("hidden");
}

async function createQuickChat() {
  clearSidebarSearch();
  const s = await api("/api/sessions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ mode: "chat" }),
  });
  await refreshSessions();
  await openSession(s.id);
}

async function createProjectSessionInFolder(folderPath) {
  if (!folderPath) return;
  clearSidebarSearch();
  const s = await api("/api/sessions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ mode: "project", project_root: folderPath }),
  });
  await refreshSessions();
  await openSession(s.id);
}

async function pickFolderAndStartProject() {
  const res = await api("/api/pick-folder", { method: "POST" });
  if (res.path) {
    await createProjectSessionInFolder(res.path);
  } else {
    state.activeSession = null;
    renderSessions();
    showModeChooser();
    if (res.note) {
      const warn = $("chooser-warning");
      warn.textContent = res.note;
      warn.classList.remove("hidden");
    }
  }
}

function renderSessionRowHtml(s) {
  const isActive = state.activeSession && state.activeSession.id === s.id;
  const isRenaming = state.renamingSessionId === s.id;
  const isMenuOpen = state.contextMenuSessionId === s.id;
  const classes = [
    "session-item",
    isActive ? "active" : "",
    s.unread ? "is-unread" : "",
    isMenuOpen ? "menu-open" : "",
  ]
    .filter(Boolean)
    .join(" ");

  const titleInner = isRenaming
    ? `<input type="text" class="session-rename-input" data-rename-id="${escapeHtml(s.id)}" value="${escapeHtml(s.title)}" />`
    : `<span class="session-name" title="${escapeHtml(s.title)}">${escapeHtml(s.title)}</span>`;

  const isBgRunning = Boolean(state.runsBySession[s.id] || s.is_running);
  const showDraftPencil = !isBgRunning && hasUnsentDraft(s.id);
  return `
    <div class="${classes}" data-id="${escapeHtml(s.id)}">
      <div class="session-main-left">
        ${isBgRunning ? `<span class="step-loading-ring" title="Running"></span>` : s.unread ? `<span class="unread-dot" title="Unread"></span>` : ""}
        ${s.pinned ? `<span class="pin-mini-icon" title="Pinned">${ICONS.pinFilled}</span>` : ""}
        ${titleInner}
        ${showDraftPencil ? `<span class="draft-pencil-icon" title="Unsent draft">${ICONS.draftPencil}</span>` : ""}
      </div>
      <div class="session-right-slot">
        <span class="session-age">${escapeHtml(formatCompactAge(s.updated_at || s.created_at))}</span>
        <div class="session-row-actions">
          <button type="button" class="row-icon-btn session-act-archive" data-id="${escapeHtml(s.id)}" title="Archive">${ICONS.archive}</button>
          <button type="button" class="row-icon-btn session-act-pin ${s.pinned ? "is-pinned" : ""}" data-id="${escapeHtml(s.id)}" title="${s.pinned ? "Unpin" : "Pin"}">${s.pinned ? ICONS.pinFilled : ICONS.pin}</button>
          <button type="button" class="row-icon-btn session-act-more" data-id="${escapeHtml(s.id)}" title="More options">${ICONS.dotsVertical}</button>
        </div>
      </div>
    </div>
  `;
}

function renderSessions() {
  const list = $("session-list");
  if (!state.sessions.length) {
    list.innerHTML = `<div class="empty-muted">No conversations or projects yet.</div>`;
    return;
  }

  const query = String(state.sidebarSearchQuery || "").trim().toLowerCase();
  const isSearching = query.length > 0;

  const chatSessions = state.sessions.filter((s) => s.mode === "chat");
  const projectSessions = state.sessions.filter((s) => s.mode === "project");

  const matchesSession = (s) => {
    if (!isSearching) return true;
    return String(s.title || "").toLowerCase().includes(query);
  };

  const pinnedChats = chatSessions
    .filter((s) => s.pinned && matchesSession(s))
    .sort((a, b) => Number(b.pinned_at || b.updated_at || 0) - Number(a.pinned_at || a.updated_at || 0));

  const unpinnedChats = chatSessions
    .filter((s) => !s.pinned && matchesSession(s))
    .sort((a, b) => Number(b.updated_at || 0) - Number(a.updated_at || 0));

  const folderMap = new Map();
  for (const s of projectSessions) {
    const root = s.project_root || "Other Project";
    const key = normalizeProjectKey(root);
    if (!folderMap.has(key)) {
      const meta = getProjectMeta(root);
      folderMap.set(key, {
        key,
        root,
        name: String(meta.name || "").trim() || folderBaseName(root),
        pinned: Boolean(meta.pinned),
        pinned_at: Number(meta.pinned_at || 0),
        items: [],
        latest: 0,
      });
    }
    const group = folderMap.get(key);
    group.items.push(s);
    group.latest = Math.max(group.latest, Number(s.updated_at || 0));
  }

  const projectGroups = Array.from(folderMap.values())
    .map((g) => {
      if (!isSearching) return g;
      const folderMatched =
        g.name.toLowerCase().includes(query) ||
        String(g.root || "").toLowerCase().includes(query);
      const matchedItems = folderMatched ? g.items : g.items.filter(matchesSession);
      return matchedItems.length ? { ...g, items: matchedItems } : null;
    })
    .filter(Boolean)
    .sort((a, b) => {
      if (a.pinned !== b.pinned) return a.pinned ? -1 : 1;
      if (a.pinned && b.pinned && a.pinned_at !== b.pinned_at) return b.pinned_at - a.pinned_at;
      return b.latest - a.latest;
    });
  for (const g of projectGroups) {
    g.items.sort((a, b) => {
      if (Boolean(a.pinned) !== Boolean(b.pinned)) return a.pinned ? -1 : 1;
      if (a.pinned && b.pinned) {
        return Number(b.pinned_at || b.updated_at || 0) - Number(a.pinned_at || a.updated_at || 0);
      }
      return Number(b.updated_at || 0) - Number(a.updated_at || 0);
    });
  }

  if (isSearching && !pinnedChats.length && !projectGroups.length && !unpinnedChats.length) {
    list.innerHTML = `<div class="empty-muted" style="padding: 12px 8px;">No matching conversations.</div>`;
    return;
  }

  const sections = [];

  if (pinnedChats.length) {
    sections.push(`
      <div class="tree-section">
        <div class="tree-group-header">
          <span>Pinned</span>
        </div>
        <div class="tree-items-list">
          ${pinnedChats.map((s) => renderSessionRowHtml(s)).join("")}
        </div>
      </div>
    `);
  }

  if (!isSearching || projectGroups.length) {
    sections.push(`
      <div class="tree-section">
        <div class="tree-group-header">
          <span>Projects</span>
          <button id="btn-new-project-tree" type="button" class="row-icon-btn" title="New Project Folder">${ICONS.plus}</button>
        </div>
        ${
          projectGroups.length
            ? projectGroups
                .map((g) => {
                  const isCollapsed = isSearching ? false : Boolean(state.collapsedProjects[g.key]);
                  const isRenaming = state.renamingProjectKey === g.key;
                  const menuOpen = state.contextMenuProjectKey === g.key ? "menu-open" : "";
                  return `
                    <div class="project-folder-block">
                      <div class="project-folder-row ${menuOpen} ${g.pinned ? "is-pinned" : ""}" data-folder-key="${escapeHtml(g.key)}" data-project-root="${escapeHtml(g.root)}" title="${escapeHtml(g.root)}">
                        <div class="project-folder-main">
                          ${isCollapsed ? ICONS.chevronRight : ICONS.chevronDown}
                          ${ICONS.folder}
                          ${
                            isRenaming
                              ? `<input type="text" class="session-rename-input project-rename-input" data-rename-project="${escapeHtml(g.key)}" value="${escapeHtml(g.name)}" maxlength="80" />`
                              : `<span class="project-folder-name">${escapeHtml(g.name)}</span>${g.pinned ? `<span class="project-pin-badge" title="Pinned project">${ICONS.pinFilled}</span>` : ""}`
                          }
                        </div>
                        <div class="project-row-actions">
                          <button type="button" class="row-icon-btn project-add-chat" data-project-root="${escapeHtml(g.root)}" title="New chat in ${escapeHtml(g.name)}">${ICONS.plus}</button>
                          <button type="button" class="row-icon-btn project-act-pin ${g.pinned ? "is-pinned" : ""}" data-folder-key="${escapeHtml(g.key)}" data-project-root="${escapeHtml(g.root)}" title="${g.pinned ? "Unpin project" : "Pin project"}">${g.pinned ? ICONS.pinFilled : ICONS.pin}</button>
                          <button type="button" class="row-icon-btn project-act-more" data-folder-key="${escapeHtml(g.key)}" data-project-root="${escapeHtml(g.root)}" title="Project actions">${ICONS.dotsVertical}</button>
                        </div>
                      </div>
                      ${
                        isCollapsed
                          ? ""
                          : `<div class="project-folder-children">${g.items.map((s) => renderSessionRowHtml(s)).join("")}</div>`
                      }
                    </div>
                  `;
                })
                .join("")
            : `<div class="empty-muted" style="padding: 8px 6px; text-align:left;">No project folders yet.</div>`
        }
      </div>
    `);
  }

  if (!isSearching || unpinnedChats.length) {
    sections.push(`
      <div class="tree-section">
        <div class="tree-group-header">
          <button id="btn-toggle-convs" type="button" class="tree-group-toggle">
            <span>Conversations</span>
            ${(isSearching ? false : state.conversationsCollapsed) ? ICONS.chevronRight : ICONS.chevronDown}
          </button>
          <button id="btn-new-chat-tree" type="button" class="row-icon-btn" title="New Chat">${ICONS.plus}</button>
        </div>
        ${
          !isSearching && state.conversationsCollapsed
            ? ""
            : `<div class="tree-items-list">${
                unpinnedChats.length
                  ? unpinnedChats.map((s) => renderSessionRowHtml(s)).join("")
                  : `<div class="empty-muted" style="padding: 8px 6px; text-align:left;">${pinnedChats.length ? "All chats are pinned above." : "No conversations yet."}</div>`
              }</div>`
        }
      </div>
    `);
  }

  list.innerHTML = sections.join("");

  const btnNewProj = $("btn-new-project-tree");
  if (btnNewProj) {
    btnNewProj.addEventListener("click", (e) => {
      e.stopPropagation();
      pickFolderAndStartProject();
    });
  }

  const btnNewChat = $("btn-new-chat-tree");
  if (btnNewChat) {
    btnNewChat.addEventListener("click", (e) => {
      e.stopPropagation();
      createQuickChat();
    });
  }

  const btnToggleConvs = $("btn-toggle-convs");
  if (btnToggleConvs) {
    btnToggleConvs.addEventListener("click", () => {
      state.conversationsCollapsed = !state.conversationsCollapsed;
      try {
        localStorage.setItem("alt_convs_collapsed", state.conversationsCollapsed ? "1" : "0");
      } catch (_e) {
        // ignore
      }
      renderSessions();
    });
  }

  list.querySelectorAll(".project-folder-row").forEach((row) => {
    row.addEventListener("click", (e) => {
      if (e.target.closest(".project-row-actions") || e.target.closest(".project-rename-input")) return;
      const key = row.dataset.folderKey;
      state.collapsedProjects[key] = !state.collapsedProjects[key];
      try {
        localStorage.setItem("alt_collapsed_projects", JSON.stringify(state.collapsedProjects));
      } catch (_err) {
        // ignore
      }
      renderSessions();
    });
    row.addEventListener("contextmenu", (e) => {
      e.preventDefault();
      e.stopPropagation();
      openProjectContextMenu(row.dataset.folderKey, row.dataset.projectRoot, row);
    });
  });

  list.querySelectorAll(".project-add-chat").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      closeContextMenu();
      createProjectSessionInFolder(btn.dataset.projectRoot);
    });
  });

  list.querySelectorAll(".project-act-pin").forEach((btn) => {
    btn.addEventListener("click", async (e) => {
      e.stopPropagation();
      closeContextMenu();
      const root = btn.dataset.projectRoot;
      const meta = getProjectMeta(root);
      await patchProjectFolder(root, { pinned: !meta.pinned });
    });
  });

  list.querySelectorAll(".project-act-more").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      openProjectContextMenu(btn.dataset.folderKey, btn.dataset.projectRoot, btn);
    });
  });

  if (state.renamingProjectKey) {
    const pInp = list.querySelector(".project-rename-input");
    if (pInp) {
      const targetRow = pInp.closest(".project-folder-row");
      const targetRoot = targetRow?.dataset?.projectRoot || "";
      pInp.focus();
      pInp.select();
      let done = false;
      const commitProjRename = async (save) => {
        if (done) return;
        done = true;
        const val = pInp.value.trim();
        state.renamingProjectKey = null;
        if (save && targetRoot && val) {
          await patchProjectFolder(targetRoot, { name: val });
        } else {
          renderSessions();
        }
      };
      pInp.addEventListener("keydown", (e) => {
        if (e.key === "Enter") {
          e.preventDefault();
          commitProjRename(true);
        } else if (e.key === "Escape") {
          e.preventDefault();
          commitProjRename(false);
        }
      });
      pInp.addEventListener("blur", () => commitProjRename(true));
    }
  }

  list.querySelectorAll(".session-item").forEach((el) => {
    el.addEventListener("click", (e) => {
      if (e.target.closest(".session-row-actions") || e.target.closest(".session-rename-input")) return;
      openSession(el.dataset.id);
    });
  });

  list.querySelectorAll(".session-act-archive").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      closeContextMenu();
      patchSession(btn.dataset.id, { archived: true });
    });
  });

  list.querySelectorAll(".session-act-pin").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      closeContextMenu();
      const s = state.sessions.find((x) => x.id === btn.dataset.id);
      if (s) patchSession(s.id, { pinned: !s.pinned });
    });
  });

  list.querySelectorAll(".session-act-more").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      openContextMenu(btn.dataset.id, btn);
    });
  });

  if (state.renamingSessionId) {
    const inp = list.querySelector(`.session-rename-input[data-rename-id="${state.renamingSessionId}"]`);
    if (inp) {
      inp.focus();
      inp.select();
      let done = false;
      const commit = async (save) => {
        if (done) return;
        done = true;
        const sid = state.renamingSessionId;
        const val = inp.value.trim();
        state.renamingSessionId = null;
        if (save && val) {
          await patchSession(sid, { title: val });
        } else {
          renderSessions();
        }
      };
      inp.addEventListener("keydown", (e) => {
        if (e.key === "Enter") {
          e.preventDefault();
          commit(true);
        } else if (e.key === "Escape") {
          e.preventDefault();
          commit(false);
        }
      });
      inp.addEventListener("blur", () => commit(true));
    }
  }
}

function showModeChooser() {
  saveCurrentDraft();
  state.activeSession = null;
  state.sessionChanges = null;
  renderSessionChangesBar();
  stopChatEmptySlashField();
  $("chat-empty-slash-bg")?.classList.add("hidden");
  setBootLoaderVisible(false);
  $("approval-banner")?.classList.add("hidden");
  $("mode-chooser").classList.remove("hidden");
  $("chat-view").classList.add("hidden");
  $("project-files-card").classList.add("hidden");
  $("chooser-warning").classList.add("hidden");
  $("chooser-slash-bg")?.classList.remove("hidden");
  startChooserSlashField();
  syncComposerState();
  renderComposerModelPill();
}

function showChatView(session) {
  stopChooserSlashField();
  $("chooser-slash-bg")?.classList.add("hidden");
  setBootLoaderVisible(false);
  $("mode-chooser").classList.add("hidden");
  $("chat-view").classList.remove("hidden");
  if (session.mode === "project") {
    $("active-scope-path").textContent = session.project_root || "";
    $("project-files-card").classList.remove("hidden");
    $("project-root-label").textContent = session.project_root || "";
    refreshProjectFiles();
  } else {
    state.sessionChanges = null;
    renderSessionChangesBar();
    $("active-scope-path").textContent = "(No folder access)";
    $("project-files-card").classList.add("hidden");
  }
  $("active-session-title").textContent = session.title;
}

async function refreshProjectFiles() {
  if (!state.activeSession || state.activeSession.mode !== "project") return;
  const box = $("project-files-list");
  try {
    const data = await api(`/api/sessions/${state.activeSession.id}/files?path=.`);
    if (!data.entries.length) {
      box.innerHTML = `<div class="empty-muted">(Empty folder)</div>`;
      return;
    }
    box.innerHTML = data.entries
      .map((e) => {
        const icon = e.type === "dir" ? ICONS.folder : ICONS.file;
        const size = e.type === "file" ? ` (${formatBytes(e.size_bytes)})` : "";
        return `<div class="file-tree-item" title="${escapeHtml(e.relative_path)}">${icon} <span>${escapeHtml(e.name)}${size}</span></div>`;
      })
      .join("");
  } catch (err) {
    box.innerHTML = `<div class="empty-muted">${escapeHtml(err.message)}</div>`;
  }
}

function summarizeEvents(events) {
  if (!events || !events.length) return "";
  const reads = events.filter((e) => ["read_file", "list_directory", "search_text"].includes(e.tool)).length;
  const edits = events.filter((e) => ["write_file", "edit_file"].includes(e.tool)).length;
  const cmds = events.filter((e) => e.tool === "run_command").length;
  const subs = events.filter((e) => e.tool === "spawn_subagent").length;
  const hasComfy = events.some((e) => ["comfyui_txt2img", "enhance_prompt", "generate_image"].includes(e.tool));
  const hasAudio = events.some((e) => e.tool === "generate_audio");
  const hasEmbed = events.some((e) => ["semantic_search", "compute_embedding"].includes(e.tool));
  const hasWeb = events.some((e) => ["web_search", "web_read_page", "web_browser_action"].includes(e.tool));
  const parts = [];
  if (hasComfy) parts.push("generated image");
  if (hasAudio) parts.push("generated audio");
  if (hasEmbed) parts.push("ran semantic embedding");
  if (hasWeb) parts.push("browsed the web");
  if (subs) parts.push(`delegated ${subs} sub-agent${subs === 1 ? "" : "s"}`);
  if (reads) parts.push(`explored ${reads} ${reads === 1 ? "source" : "sources"}`);
  if (edits) parts.push(`edited ${edits} ${edits === 1 ? "file" : "files"}`);
  if (cmds) parts.push(`ran ${cmds} ${cmds === 1 ? "command" : "commands"}`);
  if (!parts.length) return `${events.length} steps`;
  const text = parts.join(", ");
  return text.charAt(0).toUpperCase() + text.slice(1);
}

function formatActivityParts(ev) {
  const running = ev.status === "running";
  const a = ev.arguments || {};
  const r = ev.result && typeof ev.result === "object" ? ev.result : {};
  let verb = ev.tool;
  let target = "";
  let meta = "";

  switch (ev.tool) {
    case "write_file":
      verb = running ? "Creating" : "Created";
      target = a.path || "";
      if (r.bytes) meta = formatBytes(r.bytes);
      break;
    case "edit_file":
      verb = running ? "Editing" : "Edited";
      target = a.path || "";
      break;
    case "read_file":
      verb = running ? "Reading" : "Read";
      target = a.path || "";
      break;
    case "list_directory":
      verb = running ? "Listing" : "Listed";
      target = a.path || ".";
      break;
    case "search_text":
      verb = running ? "Searching" : "Searched";
      target = a.query ? `"${a.query}"` : "";
      break;
    case "run_command":
      verb = running ? "Running" : "Ran";
      target = String(a.command || "").trim().slice(0, 56);
      break;
    case "spawn_subagent": {
      const role = a.role || r.role || "researcher";
      const taskPreview = String(a.task || "").trim().slice(0, 48);
      verb = running ? `Delegating (${role})` : `Sub-agent (${role})`;
      target = taskPreview;
      if (r.steps_used) meta = `${r.steps_used} step${r.steps_used === 1 ? "" : "s"}`;
      else if (Array.isArray(ev.sub_events) && ev.sub_events.length) meta = `${ev.sub_events.length} ops`;
      break;
    }
    case "generate_image":
    case "comfyui_txt2img":
      verb = running ? "Generating image" : "Generated image";
      target = r.checkpoint || a.checkpoint_name || "";
      if (r.seed !== undefined && r.seed !== null) meta = `seed ${r.seed}`;
      break;
    case "enhance_prompt":
      verb = running ? "Enhancing prompt" : "Enhanced prompt";
      break;
    case "generate_audio":
      verb = running ? "Generating audio" : "Generated audio";
      target = r.voice || a.voice || "";
      break;
    case "transcribe_audio":
      verb = running ? "Transcribing" : "Transcribed";
      target = a.file || a.path || "audio";
      break;
    case "semantic_search":
      verb = running ? "Searching semantics" : "Semantic search";
      target = a.query ? `"${a.query}"` : "";
      break;
    case "compute_embedding":
      verb = running ? "Computing embeddings" : "Computed embeddings";
      if (r.dimensions) meta = `${r.dimensions}D`;
      break;
    case "web_search":
      verb = running ? "Searching web" : "Searched web";
      target = a.query ? `"${a.query}"` : "";
      if (r.count !== undefined) meta = `${r.count} results`;
      break;
    case "web_read_page":
      verb = running ? "Reading page" : "Read page";
      target = r.title || a.url || "";
      break;
    case "web_browser_action":
      verb = running ? "Browsing" : "Browsed";
      target = a.url || "";
      break;
    default:
      target = a.path || a.command || a.query || a.url || "";
      break;
  }
  return { verb, target, meta };
}

function renderActivityDetails(events, isOpen = false) {
  if (!events || !events.length) return "";
  const summary = summarizeEvents(events);
  const stepsHtml = events
    .map((ev) => {
      const { verb, target, meta } = formatActivityParts(ev);
      let leftIcon = `<span class="step-check-icon">${ICONS.check}</span>`;
      let rightMeta = meta ? `<span class="step-meta">${escapeHtml(meta)}</span>` : "";
      if (ev.status === "running") {
        leftIcon = `<span class="step-loading-ring" aria-hidden="true"></span>`;
      } else if (ev.status === "denied") {
        leftIcon = `<span class="step-err-icon">${ICONS.warn}</span>`;
        rightMeta = `<span class="step-meta is-warn">stopped</span>`;
      } else if (ev.status === "error") {
        leftIcon = `<span class="step-err-icon">${ICONS.warn}</span>`;
        rightMeta = `<span class="step-meta is-err">error</span>`;
      }
      let subStepsHtml = "";
      const nestedSubs = Array.isArray(ev.sub_events) && ev.sub_events.length
        ? ev.sub_events
        : Array.isArray(ev.result?.sub_events)
        ? ev.result.sub_events
        : [];
      if (nestedSubs.length) {
        subStepsHtml = `<div class="activity-sub-steps">${nestedSubs
          .map((sev) => {
            const sp = formatActivityParts(sev);
            const stIcon = sev.status === "error" || sev.status === "denied" ? ICONS.warn : ICONS.check;
            return `<div class="activity-sub-step-row"><span>${stIcon} <b>${escapeHtml(sp.verb)}</b> ${escapeHtml(sp.target)}</span><span class="mono-sub">${escapeHtml(sev.status || "ok")}</span></div>`;
          })
          .join("")}</div>`;
      }
      return `
        <details class="activity-step">
          <summary>
            <span class="activity-step-left">
              ${leftIcon}
              <span class="step-verb">${escapeHtml(verb)}</span>
              ${target ? `<span class="step-target">${escapeHtml(target)}</span>` : ""}
            </span>
            ${rightMeta}
          </summary>
          ${subStepsHtml}
          <pre class="code-mini">Args: ${escapeHtml(JSON.stringify(ev.arguments, null, 2))}\n\nResult: ${escapeHtml(JSON.stringify(ev.result, null, 2))}</pre>
        </details>
      `;
    })
    .join("");

  return `
    <details class="activity-summary-details" ${isOpen ? "open" : ""}>
      <summary>${escapeHtml(summary)} ${ICONS.chevronRight}</summary>
      <div class="activity-list">${stepsHtml}</div>
    </details>
  `;
}

function isLongUserText(text) {
  if (!text) return false;
  return text.length > 260 || text.split(/\r?\n/).length > 5;
}

function formatAudioTime(sec) {
  if (sec === null || sec === undefined || Number.isNaN(Number(sec))) return "";
  const total = Math.max(0, Math.round(Number(sec)));
  const m = Math.floor(total / 60);
  const s = total % 60;
  return `${m}:${String(s).padStart(2, "0")}`;
}

function defaultWaveBars(seedStr, count = 40) {
  let h = 2166136261;
  const s = String(seedStr || "audio");
  for (let i = 0; i < s.length; i += 1) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  const bars = [];
  for (let i = 0; i < count; i += 1) {
    h = (Math.imul(h ^ (i + 7), 1664525) + 1013904223) >>> 0;
    bars.push(0.18 + ((h % 75) / 100));
  }
  return bars;
}

function renderAudioAttachmentHtml(a) {
  const name = escapeHtml(a.name || "audio.wav");
  const url = escapeHtml(a.url || "");
  const isWave = a.display_mode === "waveform";
  const durStr = a.duration_sec ? formatAudioTime(a.duration_sec) : "";
  const metaBadge = [durStr, a.size_bytes ? formatBytes(a.size_bytes) : ""].filter(Boolean).join(", ");
  const transcriptHtml = a.transcript
    ? `<div class="chat-audio-transcript"><b>Transcript:</b> ${escapeHtml(a.transcript)}</div>`
    : "";
  const saveBtnHtml = `<button type="button" class="btn btn-xs btn-outline js-save-attachment" data-url="${url}" data-name="${name}">${ICONS.download} <span>Save</span></button>`;

  if (!isWave) {
    return `
      <div class="chat-audio-card is-file" data-audio-url="${url}">
        <div class="chat-audio-head">
          <span class="mono-sub">${ICONS.audio} ${name}${metaBadge ? ` (${escapeHtml(metaBadge)})` : ""}</span>
          ${saveBtnHtml}
        </div>
        <div class="audio-player-row">
          <button type="button" class="audio-wave-play" aria-label="Play audio">${ICONS.play}</button>
          <div class="audio-track-wrap" role="slider" aria-label="Seek audio">
            <div class="audio-track-bg"><div class="audio-track-fill"></div></div>
          </div>
          <span class="audio-wave-time">${escapeHtml(durStr || "0:00")}</span>
          <audio class="hidden" preload="metadata" src="${url}"></audio>
        </div>
        ${transcriptHtml}
      </div>
    `;
  }

  const peaksJson = escapeHtml(JSON.stringify(Array.isArray(a.waveform_peaks) ? a.waveform_peaks : []));
  return `
    <div class="chat-audio-card is-waveform" data-audio-url="${url}">
      <div class="chat-audio-head">
        <span class="mono-sub">${ICONS.audio} ${name}${metaBadge ? ` (${escapeHtml(metaBadge)})` : ""}</span>
        ${saveBtnHtml}
      </div>
      <div class="audio-wave-row">
        <button type="button" class="audio-wave-play" aria-label="Play audio">${ICONS.play}</button>
        <canvas class="audio-wave-canvas" width="220" height="30" data-peaks="${peaksJson}"></canvas>
        <span class="audio-wave-time">${escapeHtml(durStr || "0:00")}</span>
        <audio class="hidden" preload="metadata" src="${url}"></audio>
      </div>
      ${transcriptHtml}
    </div>
  `;
}

function drawWaveBars(canvas, bars, ratio = 0) {
  if (!canvas || !bars || !bars.length) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  const gap = 2;
  const barW = Math.max(2, (w - gap * (bars.length - 1)) / bars.length);
  for (let i = 0; i < bars.length; i += 1) {
    const val = Math.max(0.1, Math.min(1, Number(bars[i] || 0.2)));
    const bh = Math.max(3, Math.round(val * (h - 4)));
    const x = i * (barW + gap);
    const y = Math.round((h - bh) / 2);
    const barRatio = (i + 0.5) / bars.length;
    ctx.fillStyle = ratio > 0 && barRatio <= ratio ? "#171717" : "#D1D5DB";
    ctx.fillRect(x, y, barW, bh);
  }
}

function _pauseOtherAudioElements(activeAudio) {
  if (!document || typeof document.querySelectorAll !== "function") return;
  document.querySelectorAll("audio").forEach((other) => {
    if (other !== activeAudio && !other.paused) {
      other.pause();
    }
  });
}

function initAudioWaveformWidgets(root) {
  if (!root || typeof root.querySelectorAll !== "function") return;

  root.querySelectorAll(".chat-audio-card, .audio-mini-player").forEach((card) => {
    const audio = card.querySelector("audio");
    const playBtn = card.querySelector(".audio-wave-play, .audio-mini-btn");
    const timeEl = card.querySelector(".audio-wave-time, .audio-mini-time");
    const canvas = card.querySelector(".audio-wave-canvas");
    const trackWrap = card.querySelector(".audio-track-wrap, .audio-mini-track");
    const fillEl = card.querySelector(".audio-track-fill");
    if (!audio || !playBtn) return;

    const url = card.dataset.audioUrl || audio.getAttribute("src") || "";
    let peaks = [];
    if (canvas) {
      try {
        const parsed = JSON.parse(canvas.dataset.peaks || "[]");
        if (Array.isArray(parsed) && parsed.length) peaks = parsed;
      } catch (_e) {
        peaks = [];
      }
      if (!peaks.length && state.waveformPeakCache[url]) {
        peaks = state.waveformPeakCache[url];
      }
    }

    let bars = canvas ? (peaks.length ? peaks : defaultWaveBars(url, 40)) : [];
    if (canvas) drawWaveBars(canvas, bars, 0);

    const decodeSmallAudioOnce = async () => {
      if (!canvas || peaks.length || state.waveformPeakCache[url] || !url) return;
      try {
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        if (!AudioCtx) return;
        const resp = await fetch(url);
        const buf = await resp.arrayBuffer();
        if (buf.byteLength > 2.2 * 1024 * 1024) return;
        const actx = new AudioCtx();
        const decoded = await actx.decodeAudioData(buf);
        const ch = decoded.getChannelData(0);
        const bucketCount = 40;
        const bucketSize = Math.max(1, Math.floor(ch.length / bucketCount));
        const stride = Math.max(1, Math.floor(bucketSize / 24));
        const computed = [];
        for (let i = 0; i < bucketCount; i += 1) {
          let peak = 0;
          const start = i * bucketSize;
          const end = Math.min(ch.length, (i + 1) * bucketSize);
          for (let j = start; j < end; j += stride) {
            const amp = Math.abs(ch[j]);
            if (amp > peak) peak = amp;
          }
          computed.push(Math.min(1, Math.max(0.1, Number(peak.toFixed(3)))));
        }
        try {
          await actx.close();
        } catch (_c) {}
        state.waveformPeakCache[url] = computed;
        bars = computed;
        const curRatio = audio.duration ? audio.currentTime / audio.duration : 0;
        drawWaveBars(canvas, bars, curRatio);
      } catch (_err) {
        // Keep clean fallback bars
      }
    };

    if (canvas && !peaks.length && url) {
      decodeSmallAudioOnce();
    }

    const syncProgressUi = (ratioOverride = null) => {
      const dur = Number.isFinite(audio.duration) ? audio.duration : 0;
      const ratio = ratioOverride !== null ? ratioOverride : dur > 0 ? audio.currentTime / dur : 0;
      if (canvas) drawWaveBars(canvas, bars, ratio);
      if (fillEl) fillEl.style.width = `${Math.max(0, Math.min(100, ratio * 100)).toFixed(1)}%`;
      if (timeEl && dur > 0) {
        timeEl.textContent = audio.paused
          ? formatAudioTime(dur)
          : `${formatAudioTime(audio.currentTime)} / ${formatAudioTime(dur)}`;
      }
    };

    playBtn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      if (audio.paused) {
        _pauseOtherAudioElements(audio);
        audio.play().catch(() => {});
      } else {
        audio.pause();
      }
    });
    audio.addEventListener("loadedmetadata", () => syncProgressUi());
    audio.addEventListener("timeupdate", () => syncProgressUi());
    audio.addEventListener("play", () => {
      playBtn.innerHTML = ICONS.pause;
    });
    audio.addEventListener("pause", () => {
      playBtn.innerHTML = ICONS.play;
      syncProgressUi();
    });
    audio.addEventListener("ended", () => {
      playBtn.innerHTML = ICONS.play;
      syncProgressUi(0);
    });

    const seekEl = canvas || trackWrap;
    if (seekEl) {
      seekEl.addEventListener("click", (ev) => {
        ev.stopPropagation();
        if (!audio.duration || !Number.isFinite(audio.duration)) return;
        const rect = seekEl.getBoundingClientRect();
        const ratio = Math.max(0, Math.min(1, (ev.clientX - rect.left) / Math.max(1, rect.width)));
        audio.currentTime = ratio * audio.duration;
        syncProgressUi(ratio);
      });
    }
  });
}

function isFeedNearBottom(feed, threshold = 52) {
  if (!feed) return true;
  return feed.scrollHeight - feed.scrollTop - feed.clientHeight <= threshold;
}

function renderMessages(liveRun = null) {
  const feed = $("messages-feed");
  const sid = state.activeSession?.id || "";
  const curRun = getActiveRun(sid);
  const curRunId = curRun?.runId || null;
  const effectiveLive = liveRun || curRun?.data || null;
  const curQueuedList = getQueuedTurns(sid);
  const hasQueued = curQueuedList.length > 0;
  const keepScrolledUp = Boolean(curRunId && state.scrolledUpBySession[sid]);
  const prevScrollTop = feed ? feed.scrollTop : 0;

  if (!state.messages.length && !effectiveLive && !curRunId && !hasQueued) {
    feed.dataset.baseSig = "";
    const heroKey = sid || "__none__";
    const alreadyRendered =
      state.emptyHeroSessionId === heroKey && Boolean(feed.querySelector(".chat-empty-hero"));
    if (!alreadyRendered) {
      state.emptyHeroSessionId = heroKey;
      const heading = pickNextEmptyHeading();
      feed.innerHTML = `
        <div class="chat-empty-hero">
          <div class="chat-empty-hero-top">
            <canvas id="chat-empty-seq-canvas" class="chat-empty-seq-canvas" width="160" height="160" aria-label="alternatives"></canvas>
          </div>
          <h2 id="chat-empty-heading" class="chat-empty-heading">${escapeHtml(heading)}</h2>
          <p class="chat-empty-sub">Select a model below the chatbox, attach files or images, or use standalone tags (<code>@comfy</code>, <code>@audio</code>, <code>@stt</code>).</p>
        </div>
      `;
      playChatEmptySeq1();
    }
    $("chat-empty-slash-bg")?.classList.remove("hidden");
    startChatEmptySlashField();
    return;
  }

  stopChatEmptySlashField();
  $("chat-empty-slash-bg")?.classList.add("hidden");
  state.emptyHeroSessionId = "";

  const baseSig = `${sid}:${state.messages.map((m) => m.id).join(",")}:${curQueuedList.map((q) => q.id).join(",")}`;

  // Update live turn in place when history/queue hasn't changed so seq2 loader and selection stay continuous
  if (curRunId && feed.dataset.baseSig === baseSig) {
    const existingLive = feed.querySelector("#live-assistant-turn");
    if (existingLive) {
      const events = effectiveLive?.events || [];
      const phase = effectiveLive?.phase || "Thinking…";
      const elapsed = effectiveLive?.elapsed_sec !== undefined ? `${Math.floor(effectiveLive.elapsed_sec)}s` : "";
      const liveText = effectiveLive?.live_content || "";
      const eventsKey = JSON.stringify(events);

      const activitySlot = existingLive.querySelector("#live-activity-slot");
      if (activitySlot && existingLive.dataset.eventsKey !== eventsKey) {
        const prevDetails = activitySlot.querySelector("details");
        const keepOpen = prevDetails ? prevDetails.open : true;
        activitySlot.innerHTML = renderActivityDetails(events, keepOpen);
        existingLive.dataset.eventsKey = eventsKey;
      }

      const phaseEl = existingLive.querySelector("#live-phase-text");
      if (phaseEl && phaseEl.textContent !== phase) phaseEl.textContent = phase;

      const elapsedEl = existingLive.querySelector("#live-phase-elapsed");
      if (elapsedEl) {
        elapsedEl.textContent = elapsed;
        elapsedEl.classList.toggle("hidden", !elapsed);
      }

      const bodyEl = existingLive.querySelector("#live-msg-body");
      if (bodyEl && existingLive.dataset.liveText !== liveText) {
        existingLive.dataset.liveText = liveText;
        if (liveText) {
          bodyEl.innerHTML = renderMarkdown(liveText);
          bodyEl.classList.remove("hidden");
        } else {
          bodyEl.innerHTML = "";
          bodyEl.classList.add("hidden");
        }
        if (!keepScrolledUp && !state.scrolledUpBySession[sid]) {
          feed.scrollTop = feed.scrollHeight;
        }
      }
      ensureSeq2Loop();
      return;
    }
  }

  const html = state.messages
    .map((m, idx) => {
      const attList = m.attachments || [];
      const imageAtts = attList.filter((a) => a.kind === "image" && a.url);
      const audioAtts = attList.filter((a) => a.kind === "audio" && a.url);
      const nonImgAtts = attList
        .filter((a) => !((a.kind === "image" || a.kind === "audio") && a.url))
        .map((a) =>
          a.url
            ? `<button type="button" class="pill pill-neutral js-save-attachment" data-url="${escapeHtml(a.url)}" data-name="${escapeHtml(a.name)}" title="Save ${escapeHtml(a.name)}">${a.kind === "image" ? ICONS.image : ICONS.file} <span>${escapeHtml(a.name)}</span> ${ICONS.download}</button>`
            : `<span class="pill pill-neutral">${a.kind === "image" ? ICONS.image : ICONS.file} ${escapeHtml(a.name)}</span>`
        )
        .join("");

      if (m.role === "user") {
        const long = isLongUserText(m.content || "");
        const ts = formatTimeStamp(m.created_at);
        const userThumbs = imageAtts
          .map(
            (a) => `
              <button type="button" class="user-thumb-btn js-open-lightbox" data-url="${escapeHtml(a.url)}" data-name="${escapeHtml(a.name)}" title="View ${escapeHtml(a.name)}">
                <img src="${escapeHtml(a.url)}" alt="${escapeHtml(a.name)}" />
              </button>
            `
          )
          .join("");
        const hasTextOrFile = Boolean((m.content || "").trim()) || Boolean(nonImgAtts);
        const userAudioCards = audioAtts.map((a) => renderAudioAttachmentHtml(a)).join("");
        const undoDisabled = Boolean(curRunId || hasQueued);
        return `
          <div class="user-turn">
            ${userThumbs ? `<div class="user-thumb-grid">${userThumbs}</div>` : ""}
            ${
              hasTextOrFile || userAudioCards
                ? `
                  <div class="user-bubble">
                    ${(m.content || "").trim() ? `<div class="user-bubble-text ${long ? "is-collapsed" : ""}" data-msg-idx="${idx}">${escapeHtml(m.content || "")}</div>` : ""}
                    ${long ? `<button type="button" class="link-btn see-more-btn" data-toggle-idx="${idx}">See more</button>` : ""}
                    ${userAudioCards ? `<div class="chat-audio-grid">${userAudioCards}</div>` : ""}
                    ${nonImgAtts ? `<div class="msg-attachments">${nonImgAtts}</div>` : ""}
                  </div>
                `
                : ""
            }
            <div class="turn-meta-right">
              <button type="button" class="icon-copy-btn" data-copy-idx="${idx}" title="Copy message">
                ${ICONS.copy}
              </button>
              <button type="button" class="undo-point-btn" data-undo-id="${escapeHtml(m.id)}" ${undoDisabled ? "disabled" : ""} title="Undo to this point" aria-label="Undo to this point">
                ${ICONS.undo}
              </button>
              ${ts ? `<span>${escapeHtml(ts)}</span>` : ""}
            </div>
          </div>
        `;
      }

      const imgCards = imageAtts
        .map(
          (a) => `
            <div class="chat-image-card">
              <button type="button" class="chat-image-open-btn js-open-lightbox" data-url="${escapeHtml(a.url)}" data-name="${escapeHtml(a.name)}" title="Open preview">
                <img src="${escapeHtml(a.url)}" alt="${escapeHtml(a.name)}" />
              </button>
              <div class="chat-image-foot">
                <span class="mono-sub">${escapeHtml(a.name)}</span>
                <button type="button" class="btn btn-xs btn-outline js-save-attachment" data-url="${escapeHtml(a.url)}" data-name="${escapeHtml(a.name)}">${ICONS.download} <span>Save</span></button>
              </div>
            </div>
          `
        )
        .join("");

      const audioCards = audioAtts.map((a) => renderAudioAttachmentHtml(a)).join("");

      const activityHtml = renderActivityDetails(m.tool_events || [], false);
      const ts = formatTimeStamp(m.created_at);
      return `
        <div class="assistant-turn">
          ${activityHtml}
          <div class="msg-body">${renderMarkdown(m.content)}</div>
          ${imgCards ? `<div class="chat-image-grid">${imgCards}</div>` : ""}
          ${audioCards ? `<div class="chat-audio-grid">${audioCards}</div>` : ""}
          ${nonImgAtts ? `<div class="msg-attachments">${nonImgAtts}</div>` : ""}
          <div class="assistant-footer">
            <button type="button" class="icon-copy-btn" data-copy-idx="${idx}" title="Copy message">
              ${ICONS.copy}
            </button>
            <button type="button" class="icon-branch-btn" data-branch-id="${escapeHtml(m.id)}" title="Branch to new chat" aria-label="Branch to new chat">
              ${ICONS.branch}
            </button>
            <span>${escapeHtml(ts)}</span>
          </div>
        </div>
      `;
    })
    .join("");

  let queuedHtml = "";
  if (hasQueued) {
    queuedHtml = curQueuedList
      .map((q, qIdx) => {
        const qAtts = (q.attachments || [])
          .map((a) => `<span class="pill pill-neutral">${a.kind === "image" ? ICONS.image : ICONS.file} ${escapeHtml(a.name)}</span>`)
          .join("");
        const qLabel = curQueuedList.length > 1 ? `Queued (${qIdx + 1}/${curQueuedList.length})` : "Queued";
        return `
          <div class="user-turn is-queued" data-queue-id="${escapeHtml(q.id)}">
            <div class="user-bubble">
              <div class="user-bubble-text">${escapeHtml(q.message || "(Attachment)")}</div>
              ${qAtts ? `<div class="msg-attachments">${qAtts}</div>` : ""}
            </div>
            <div class="turn-meta-right">
              ${escapeHtml(qLabel)} <button type="button" class="link-btn btn-cancel-queue" data-queue-id="${escapeHtml(q.id)}">Cancel</button>
            </div>
          </div>
        `;
      })
      .join("");
  }

  let runningHtml = "";
  if (curRunId) {
    const events = effectiveLive?.events || [];
    const phase = effectiveLive?.phase || "Thinking…";
    const elapsed = effectiveLive?.elapsed_sec !== undefined ? `${Math.floor(effectiveLive.elapsed_sec)}s` : "";
    const liveText = effectiveLive?.live_content || "";
    const activityHtml = renderActivityDetails(events, true);

    runningHtml = `
      <div id="live-assistant-turn" class="assistant-turn is-live">
        <div id="live-activity-slot">${activityHtml}</div>
        <div class="live-phase-row">
          <canvas class="seq2-canvas" width="80" height="80" aria-hidden="true"></canvas>
          <span id="live-phase-text">${escapeHtml(phase)}</span>
          <span id="live-phase-elapsed" class="mono-sub ${elapsed ? "" : "hidden"}">${escapeHtml(elapsed)}</span>
        </div>
        <div id="live-msg-body" class="msg-body ${liveText ? "" : "hidden"}">${liveText ? renderMarkdown(liveText) : ""}</div>
      </div>
    `;
  }

  feed.dataset.baseSig = baseSig;
  feed.innerHTML = html + runningHtml + queuedHtml;

  const newLive = feed.querySelector("#live-assistant-turn");
  if (newLive && effectiveLive) {
    newLive.dataset.eventsKey = JSON.stringify(effectiveLive.events || []);
    newLive.dataset.liveText = effectiveLive.live_content || "";
    ensureSeq2Loop();
  } else if (curRunId) {
    ensureSeq2Loop();
  }

  feed.querySelectorAll(".see-more-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = btn.dataset.toggleIdx;
      const textEl = feed.querySelector(`.user-bubble-text[data-msg-idx="${idx}"]`);
      if (!textEl) return;
      const collapsed = textEl.classList.toggle("is-collapsed");
      btn.textContent = collapsed ? "See more" : "See less";
    });
  });

  initAudioWaveformWidgets(feed);

  feed.querySelectorAll(".icon-copy-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const m = state.messages[Number(btn.dataset.copyIdx)];
      if (!m) return;
      try {
        await navigator.clipboard.writeText(m.content || "");
      } catch (_err) {
        const ta = document.createElement("textarea");
        ta.value = m.content || "";
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        ta.remove();
      }
      btn.innerHTML = `${ICONS.check} <span>Copied</span>`;
      setTimeout(() => {
        btn.innerHTML = ICONS.copy;
      }, 1400);
    });
  });

  feed.querySelectorAll(".js-open-lightbox").forEach((btn) => {
    btn.addEventListener("click", () => {
      openImageLightbox(btn.dataset.url, btn.dataset.name);
    });
  });

  feed.querySelectorAll(".js-save-attachment").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      saveAttachmentFile(btn.dataset.url || "", btn.dataset.name || "", btn);
    });
  });

  feed.querySelectorAll(".undo-point-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const mid = btn.dataset.undoId;
      if (mid) undoToMessage(mid);
    });
  });

  feed.querySelectorAll(".icon-branch-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const mid = btn.dataset.branchId;
      if (mid) branchToNewChat(mid);
    });
  });

  feed.querySelectorAll(".btn-cancel-queue").forEach((cancelQBtn) => {
    cancelQBtn.addEventListener("click", () => {
      const qId = cancelQBtn.dataset.queueId;
      const list = getQueuedTurns(sid);
      const idx = list.findIndex((x) => x.id === qId);
      if (idx < 0) return;
      const [removed] = list.splice(idx, 1);
      if (!list.length) delete state.queuedBySession[sid];
      if (removed) {
        const inp = $("composer-input");
        const curVal = inp.value.trim();
        const remMsg = String(removed.message || "").trim();
        if (remMsg) {
          inp.value = curVal ? `${curVal}\n\n${remMsg}` : remMsg;
        }
        if (Array.isArray(removed.attachments) && removed.attachments.length) {
          state.pendingAttachments = [...state.pendingAttachments, ...removed.attachments];
        }
        saveCurrentDraft();
        renderPendingAttachments();
      }
      syncComposerState();
      renderMessages();
      $("composer-input").focus();
    });
  });

  if (curRunId && (keepScrolledUp || state.scrolledUpBySession[sid])) {
    feed.scrollTop = prevScrollTop;
  } else {
    feed.scrollTop = feed.scrollHeight;
  }
  if (!curRunId && state.activeSession && !feed.querySelector(".chat-loading-state")) {
    saveBootSnapshot();
  }
}

async function branchToNewChat(messageId) {
  if (!state.activeSession) return;
  const sid = state.activeSession.id;
  const res = await api(`/api/sessions/${sid}/branch/${messageId}`, { method: "POST" });
  if (res.session) {
    await refreshSessions();
    await openSession(res.session.id);
  }
}

async function executeUndoToMessage(messageId, revertFiles) {
  if (!state.activeSession || getActiveRunId() || hasQueuedTurns()) return;
  const sid = state.activeSession.id;
  const res = await api(`/api/sessions/${sid}/undo/${messageId}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ revert_files: Boolean(revertFiles) }),
  });
  if (res.session) state.activeSession = res.session;
  state.messages = res.messages || [];
  if (state.activeSession) cacheSessionData(state.activeSession, state.messages);

  const restored = res.restored || {};
  $("composer-input").value = restored.content || "";
  state.pendingAttachments = Array.isArray(restored.attachments) ? [...restored.attachments] : [];
  saveCurrentDraft();

  renderPendingAttachments();
  renderMessages();
  await refreshSessions();
  if (state.activeSession?.mode === "project") {
    await refreshProjectFiles();
    await refreshSessionChanges(sid);
  }
  syncComposerState();
  const revCount = Array.isArray(res.reverted_files) ? res.reverted_files.length : 0;
  if (revCount > 0) {
    $("model-status-hint").textContent = `Reverted ${revCount} file change${revCount === 1 ? "" : "s"}`;
  } else if (revertFiles) {
    $("model-status-hint").textContent = "Undid prompt";
  } else {
    $("model-status-hint").textContent = "Undid prompt (file changes kept)";
  }
  $("composer-input").focus();
}

function renderSessionChangesBar() {
  const bar = $("session-changes-bar");
  const listEl = $("session-changes-list");
  const sumEl = $("session-changes-summary");
  const addEl = $("session-changes-added");
  const delEl = $("session-changes-removed");
  const headEl = $("session-changes-head");
  if (!bar) return;

  const ch = state.sessionChanges;
  if (!ch || !ch.file_count || state.activeSession?.mode !== "project") {
    bar.classList.add("hidden");
    if (listEl) listEl.innerHTML = "";
    return;
  }
  bar.classList.remove("hidden");
  bar.classList.toggle("is-expanded", Boolean(state.sessionChangesExpanded));
  if (headEl) headEl.setAttribute("aria-expanded", state.sessionChangesExpanded ? "true" : "false");
  if (sumEl) sumEl.textContent = `${ch.file_count} file${ch.file_count === 1 ? "" : "s"} changed`;
  if (addEl) addEl.textContent = `+${ch.total_added || 0}`;
  if (delEl) delEl.textContent = `-${ch.total_removed || 0}`;

  if (listEl) {
    listEl.classList.toggle("hidden", !state.sessionChangesExpanded);
    const files = Array.isArray(ch.files) ? ch.files : [];
    listEl.innerHTML = files
      .map(
        (f, idx) => `
          <button type="button" class="change-file-row" data-file-idx="${idx}" title="Review diff for ${escapeHtml(f.path)}">
            <span class="change-file-main">
              <span class="change-file-name">${escapeHtml(f.name || f.path)}</span>
              <span class="change-file-dir">${escapeHtml(f.dir || "")}</span>
            </span>
            <span class="change-file-counts">
              <span class="diff-count-add">+${Number(f.added || 0)}</span>
              <span class="diff-count-del">-${Number(f.removed || 0)}</span>
            </span>
          </button>
        `
      )
      .join("");
    listEl.querySelectorAll(".change-file-row").forEach((btn) => {
      btn.addEventListener("click", () => {
        openChangesReviewDialog(ch, Number(btn.dataset.fileIdx || 0));
      });
    });
  }
}

async function refreshSessionChanges(sessionId = state.activeSession?.id) {
  if (!sessionId || state.activeSession?.mode !== "project") {
    state.sessionChanges = null;
    renderSessionChangesBar();
    return;
  }
  try {
    const res = await api(`/api/sessions/${sessionId}/changes`);
    if (state.activeSession?.id === sessionId) {
      state.sessionChanges = res;
      renderSessionChangesBar();
    }
  } catch (_e) {
    // ignore transient diff fetch failure
  }
}

function renderReviewDialogContent() {
  const payload = state.reviewCustomPayload || state.sessionChanges;
  const files = Array.isArray(payload?.files) ? payload.files : [];
  const tabsEl = $("review-files-tabs");
  const metaEl = $("review-diff-meta");
  const bodyEl = $("review-diff-body");
  const totalsEl = $("review-dialog-totals");
  if (!tabsEl || !metaEl || !bodyEl) return;

  if (totalsEl) {
    totalsEl.innerHTML = `<span class="diff-count-add">+${Number(payload?.total_added || 0)}</span><span class="diff-count-del">-${Number(payload?.total_removed || 0)}</span>`;
  }
  if (!files.length) {
    tabsEl.innerHTML = "";
    metaEl.textContent = "No modified files tracked yet.";
    bodyEl.innerHTML = "";
    return;
  }
  const activeIdx = Math.max(0, Math.min(files.length - 1, state.reviewActiveIndex || 0));
  state.reviewActiveIndex = activeIdx;
  tabsEl.innerHTML = files
    .map(
      (f, idx) => `
        <button type="button" class="review-file-tab ${idx === activeIdx ? "is-active" : ""}" data-tab-idx="${idx}">
          <span>${escapeHtml(f.name || f.path)}</span>
          <span class="diff-count-add">+${Number(f.added || 0)}</span>
          <span class="diff-count-del">-${Number(f.removed || 0)}</span>
        </button>
      `
    )
    .join("");
  tabsEl.querySelectorAll(".review-file-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.reviewActiveIndex = Number(btn.dataset.tabIdx || 0);
      renderReviewDialogContent();
    });
  });

  const cur = files[activeIdx];
  metaEl.innerHTML = `<span>${escapeHtml(cur.path)} (${escapeHtml(cur.action || "modified")})</span><span><span class="diff-count-add">+${Number(cur.added || 0)}</span> <span class="diff-count-del">-${Number(cur.removed || 0)}</span></span>`;

  if (cur.is_binary) {
    bodyEl.innerHTML = `<div class="diff-line is-ctx">Binary file changed (text diff unavailable).</div>`;
    return;
  }
  const lines = Array.isArray(cur.lines) ? cur.lines : [];
  if (!lines.length) {
    bodyEl.innerHTML = `<div class="diff-line is-ctx">No line differences recorded.</div>`;
    return;
  }
  bodyEl.innerHTML = lines
    .map((ln) => {
      const cls =
        ln.type === "add"
          ? "is-add"
          : ln.type === "del"
          ? "is-del"
          : ln.type === "hunk"
          ? "is-hunk"
          : "is-ctx";
      const prefix = ln.type === "add" ? "+ " : ln.type === "del" ? "- " : ln.type === "hunk" ? "" : "  ";
      return `<div class="diff-line ${cls}">${escapeHtml(prefix + String(ln.text || ""))}</div>`;
    })
    .join("") + (cur.truncated ? `<div class="diff-line is-hunk">... diff preview truncated ...</div>` : "");
}

function openChangesReviewDialog(payload = null, initialIdx = 0) {
  state.reviewCustomPayload = payload || state.sessionChanges;
  state.reviewActiveIndex = initialIdx || 0;
  renderReviewDialogContent();
  const dlg = $("changes-review-dialog");
  if (dlg && typeof dlg.showModal === "function") {
    dlg.showModal();
  }
}

async function undoToMessage(messageId) {
  if (!state.activeSession || getActiveRunId() || hasQueuedTurns()) return;
  const sid = state.activeSession.id;
  let preview = null;
  try {
    preview = await api(`/api/sessions/${sid}/undo-preview/${messageId}`);
  } catch (_e) {
    preview = { affected_files: [], deleted_count: 1, mode: state.activeSession.mode };
  }

  const affected = Array.isArray(preview?.affected_files) ? preview.affected_files : [];
  const hasFileChanges = affected.length > 0;
  state.pendingUndo = { sessionId: sid, messageId };

  const dlg = $("undo-confirm-dialog");
  const descEl = $("undo-dialog-desc");
  const filesEl = $("undo-files-list");
  const keepBtn = $("btn-undo-keep");
  const revertBtn = $("btn-undo-revert");

  if (!dlg || typeof dlg.showModal !== "function") {
    await executeUndoToMessage(messageId, false);
    return;
  }

  if (hasFileChanges) {
    const addTot = Number(preview?.total_added || 0);
    const remTot = Number(preview?.total_removed || 0);
    descEl.innerHTML = `This turn modified or created ${affected.length} project file${affected.length === 1 ? "" : "s"} (<span class="diff-count-add">+${addTot}</span> <span class="diff-count-del">-${remTot}</span>). Choose whether to keep those file edits on disk or delete/restore them back.`;
    keepBtn.textContent = "Undo Prompt Only (Keep Files)";
    revertBtn.classList.remove("hidden");
    filesEl.classList.remove("hidden");
    filesEl.innerHTML = affected
      .map(
        (f, idx) => `
          <div class="undo-file-row">
            <span class="change-file-main">
              <span class="change-file-name">${escapeHtml(f.name || f.path)}</span>
              <span class="change-file-dir">${escapeHtml(f.path)}</span>
            </span>
            <span class="undo-file-right">
              <span class="diff-count-add">+${Number(f.added || 0)}</span>
              <span class="diff-count-del">-${Number(f.removed || 0)}</span>
              <button type="button" class="link-btn js-undo-preview-diff" data-idx="${idx}">Diff</button>
              <span class="undo-file-tag">${escapeHtml(f.action === "delete" ? "Remove created" : "Restore prior")}</span>
            </span>
          </div>
        `
      )
      .join("");
    filesEl.querySelectorAll(".js-undo-preview-diff").forEach((btn) => {
      btn.addEventListener("click", () => {
        openChangesReviewDialog(
          {
            files: affected,
            total_added: addTot,
            total_removed: remTot,
          },
          Number(btn.dataset.idx || 0)
        );
      });
    });
  } else {
    descEl.textContent = "Undo conversation back to this prompt so you can edit or resend it? Existing files will remain unchanged.";
    keepBtn.textContent = "Undo Prompt";
    revertBtn.classList.add("hidden");
    filesEl.classList.add("hidden");
    filesEl.innerHTML = "";
  }
  dlg.showModal();
}

function renderPendingAttachments() {
  const box = $("pending-attachments");
  if (!state.pendingAttachments.length) {
    box.classList.add("hidden");
    box.innerHTML = "";
    return;
  }
  box.classList.remove("hidden");
  box.innerHTML = state.pendingAttachments
    .map((a, idx) => {
      if (a.kind === "image" && a.url) {
        return `
          <div class="pending-thumb-card">
            <button type="button" class="pending-thumb-img-btn js-pending-open" data-url="${escapeHtml(a.url)}" data-name="${escapeHtml(a.name)}" title="Preview ${escapeHtml(a.name)}">
              <img src="${escapeHtml(a.url)}" alt="${escapeHtml(a.name)}" />
            </button>
            <button type="button" class="pending-thumb-remove js-pending-del" data-idx="${idx}" title="Remove image">${ICONS.close}</button>
          </div>
        `;
      }
      const iconSvg = a.kind === "image" ? ICONS.image : a.kind === "audio" ? ICONS.audio : ICONS.file;
      const waveHint = a.kind === "audio" ? (a.display_mode === "waveform" ? " · wave" : " · file") : "";
      return `
        <span class="chip">
          ${iconSvg}
          <span>${escapeHtml(a.name)} (${formatBytes(a.size_bytes)}${waveHint})</span>
          <button type="button" class="js-pending-del" data-idx="${idx}" title="Remove attachment">${ICONS.close}</button>
        </span>
      `;
    })
    .join("");

  box.querySelectorAll(".js-pending-open").forEach((btn) => {
    btn.addEventListener("click", () => {
      openImageLightbox(btn.dataset.url, btn.dataset.name);
    });
  });

  box.querySelectorAll(".js-pending-del").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.pendingAttachments.splice(Number(btn.dataset.idx), 1);
      renderPendingAttachments();
    });
  });
}

function renderSettingsModels() {
  $("tab-models-count").textContent = String(state.models.length);
  const tableWrap = $("settings-models-table-wrap");
  const tbody = $("settings-models-tbody");

  if (!state.models.length) {
    tableWrap.classList.add("hidden");
    tbody.innerHTML = "";
    return;
  }

  tableWrap.classList.remove("hidden");

  tbody.innerHTML = state.models
    .map((m) => {
      const est = m.memory_estimate;
      const disabled = !m.runnable;
      const hasWarn = Boolean(m.has_memory_warning);
      let fitPill = `<span class="pill pill-red">${ICONS.warn} Cannot run</span>`;
      let estCol = `<span class="muted-hint">-</span>`;

      if (!m.runnable) {
        const isComfy = ["safetensors", "ckpt", "pt", "pth"].includes(m.format);
        fitPill = isComfy
          ? `<span class="pill pill-neutral">${escapeHtml(m.note)}</span>`
          : `<span class="pill pill-red">${ICONS.warn} ${escapeHtml(m.note)}</span>`;
      } else if (est) {
        const cls =
          est.status === "fits_vram"
            ? "pill-check"
            : est.status === "hybrid_ram" || est.status === "unverified_vram" || hasWarn
            ? "pill-amber"
            : "pill-red";
        const pillText = hasWarn ? "Exceeds Estimate" : est.label;
        fitPill = `<span class="pill ${cls}" title="${escapeHtml(hasWarn ? "Exceeds Estimate (Tryable)" : est.label)}">${hasWarn ? ICONS.warn : est.status === "fits_vram" ? ICONS.check : ""} ${escapeHtml(pillText)}</span>`;
        estCol = `<div class="mono-val">~${est.total_estimated_gb} GB</div><div class="model-sub"><span style="white-space:nowrap;">KV ${est.kv_cache_gb} GB</span> <span style="white-space:nowrap;">ngl ${est.recommended_gpu_layers}</span></div>`;
      }

      let visionCellHtml = "";
      if (m.format !== "gguf") {
        visionCellHtml = `<span class="pill pill-neutral">${escapeHtml(m.format.toUpperCase())} Engine</span>`;
      } else if (m.mmproj_path) {
        visionCellHtml = `
          <div class="vision-cell">
            <div class="vision-row-actions">
              <span class="vision-eye-icon" title="Vision enabled (${escapeHtml(m.mmproj_name || "mmproj paired")})">${ICONS.vision}</span>
              <button type="button" class="btn btn-xs btn-outline btn-pick-mmproj" data-model-id="${escapeHtml(m.id)}">Change</button>
              <button type="button" class="btn btn-xs btn-outline btn-clear-mmproj" data-model-id="${escapeHtml(m.id)}">Remove</button>
            </div>
            <div class="marquee-clip" title="${escapeHtml(m.mmproj_name || m.mmproj_path)}">
              <span class="marquee-inner model-sub">${escapeHtml(m.mmproj_name || m.mmproj_path)}</span>
            </div>
          </div>
        `;
      } else {
        const autoCand = m.mmproj_candidates && m.mmproj_candidates.length ? m.mmproj_candidates[0] : null;
        visionCellHtml = `
          <div class="vision-cell">
            <div class="vision-row-actions">
              <span class="pill pill-neutral">${escapeHtml(m.quant)}</span>
              <button type="button" class="btn btn-xs btn-outline btn-pick-mmproj" data-model-id="${escapeHtml(m.id)}">+ mmproj</button>
              ${autoCand ? `<button type="button" class="btn btn-xs btn-outline btn-match-mmproj" data-model-id="${escapeHtml(m.id)}" data-mmproj-path="${escapeHtml(autoCand.path)}" title="${escapeHtml(autoCand.name)}">Match</button>` : ""}
            </div>
          </div>
        `;
      }

      return `
        <tr class="${disabled ? "row-disabled" : ""}">
          <td>
            <div class="marquee-clip" title="${escapeHtml(m.name)}">
              <span class="marquee-inner model-name-main">${escapeHtml(m.name)}</span>
            </div>
            <div class="marquee-clip" title="${escapeHtml(m.path)}">
              <span class="marquee-inner model-sub">${escapeHtml(m.path)}</span>
            </div>
          </td>
          <td>${visionCellHtml}</td>
          <td class="mono-val">${m.size_gb.toFixed(2)} GB</td>
          <td>${estCol}</td>
          <td>
            ${fitPill}
            ${m.disabled_reason ? `<div class="model-sub">${escapeHtml(m.disabled_reason)}</div>` : m.warning_reason ? `<div class="model-sub">${escapeHtml(m.warning_reason)}</div>` : est?.reasons?.[0] ? `<div class="model-sub">${escapeHtml(est.reasons[0])}</div>` : ""}
          </td>
          <td class="col-action">
            <div class="btn-row" style="justify-content:flex-end;">
              ${m.runnable ? `<button type="button" class="btn btn-xs btn-outline btn-model-presets" data-model-id="${escapeHtml(m.id)}">Presets${getModelPresets(m).length ? ` (${getModelPresets(m).length})` : ""}</button>` : ""}
              <button type="button" class="btn btn-xs btn-outline btn-remove-model" data-model-id="${escapeHtml(m.id)}">Remove</button>
            </div>
          </td>
        </tr>
      `;
    })
    .join("");

  tbody.querySelectorAll(".btn-pick-mmproj").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const id = btn.dataset.modelId;
      const fb = $("add-model-feedback");
      fb.classList.add("hidden");
      const orig = btn.textContent;
      btn.disabled = true;
      btn.textContent = "Choosing…";
      try {
        const picked = await api("/api/pick-file", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ title: "Select Vision mmproj File (.gguf)", kind: "mmproj" }),
        });
        if (!picked.path) return;
        const res = await api(`/api/models/${id}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ mmproj_path: picked.path }),
        });
        applyModelBundle(res);
      } catch (err) {
        fb.className = "inline-alert";
        fb.textContent = err.message;
        fb.classList.remove("hidden");
      } finally {
        btn.disabled = false;
        btn.textContent = orig;
      }
    });
  });

  tbody.querySelectorAll(".btn-match-mmproj").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const id = btn.dataset.modelId;
      const mp = btn.dataset.mmprojPath;
      btn.disabled = true;
      btn.textContent = "Matching…";
      try {
        const res = await api(`/api/models/${id}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ mmproj_path: mp }),
        });
        applyModelBundle(res);
      } finally {
        btn.disabled = false;
      }
    });
  });

  tbody.querySelectorAll(".btn-clear-mmproj").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const id = btn.dataset.modelId;
      const res = await api(`/api/models/${id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mmproj_path: "" }),
      });
      applyModelBundle(res);
    });
  });

  tbody.querySelectorAll(".btn-model-presets").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.presetTargetModelId = btn.dataset.modelId;
      state.editingPresetId = null;
      renderModelsPresetSection();
      $("model-preset-section")?.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  });

  tbody.querySelectorAll(".btn-remove-model").forEach((btn) => {
    btn.addEventListener("click", () => {
      const id = btn.dataset.modelId;
      const target = (state.models || []).find((m) => m.id === id);
      const label = target ? target.name : "this model";
      openConfirmDialog({
        title: "Remove model?",
        desc: `Remove "${label}" from Alternatives? Your model file on disk will not be deleted.`,
        confirmLabel: "Remove",
        onConfirm: async () => {
          const res = await api(`/api/models/${id}`, { method: "DELETE" });
          applyModelBundle(res);
        },
      });
    });
  });

  requestAnimationFrame(() => updateModelTableMarquees());
}

function updateModelTableMarquees() {
  document.querySelectorAll("#settings-models-tbody .marquee-clip").forEach((clip) => {
    const inner = clip.querySelector(".marquee-inner");
    if (!inner) return;
    const prevDisplay = inner.style.display;
    const prevMaxW = inner.style.maxWidth;
    inner.style.display = "inline-block";
    inner.style.maxWidth = "none";
    const fullW = inner.scrollWidth;
    const boxW = clip.clientWidth;
    inner.style.display = prevDisplay;
    inner.style.maxWidth = prevMaxW;

    if (boxW > 0 && fullW > boxW + 4) {
      const overflow = fullW - boxW + 12;
      clip.classList.add("has-overflow");
      clip.style.setProperty("--pan-x", `-${overflow}px`);
      clip.style.setProperty("--pan-dur", `${Math.max(1.8, overflow / 52).toFixed(2)}s`);
    } else {
      clip.classList.remove("has-overflow");
      clip.style.removeProperty("--pan-x");
      clip.style.removeProperty("--pan-dur");
    }
  });
}

const PRESET_STARTER_TEMPLATES = {
  coding: {
    name: "Coding & Agent",
    n_gpu_layers: "auto",
    ctx_size: 16384,
    kv_cache_type: "q8_0",
    flash_attn: true,
    temperature: 0.35,
    min_p: 0.05,
    repeat_penalty: 1.05,
    max_tokens: 4096,
    reasoning_effort: "high",
  },
  casual: {
    name: "Casual Chat",
    n_gpu_layers: "auto",
    ctx_size: 8192,
    kv_cache_type: "q8_0",
    flash_attn: true,
    temperature: 0.9,
    min_p: 0.05,
    repeat_penalty: 1.08,
    max_tokens: 1024,
    reasoning_effort: "off",
  },
  lowvram: {
    name: "Low VRAM Safe",
    n_gpu_layers: 18,
    ctx_size: 8192,
    kv_cache_type: "q8_0",
    flash_attn: true,
    temperature: 0.6,
    min_p: 0.05,
    repeat_penalty: 1.05,
    max_tokens: 2048,
    reasoning_effort: "low",
  },
};

function syncPresetNglCustomVisibility() {
  const modeSel = $("preset-ngl-mode");
  const customInp = $("preset-ngl-custom");
  if (!modeSel || !customInp) return;
  customInp.classList.toggle("hidden", modeSel.value !== "custom");
}

function populatePresetEditor(preset) {
  const titleEl = $("preset-editor-title");
  const delBtn = $("btn-preset-delete");
  const statusEl = $("preset-save-status");
  if (statusEl) statusEl.textContent = "";

  if (!preset) {
    state.editingPresetId = null;
    if (titleEl) titleEl.textContent = "Create New Preset";
    if (delBtn) delBtn.classList.add("hidden");
    if ($("preset-name-input")) $("preset-name-input").value = "";
    if ($("preset-ngl-mode")) $("preset-ngl-mode").value = "auto";
    if ($("preset-ngl-custom")) $("preset-ngl-custom").value = "20";
    if ($("preset-ctx")) $("preset-ctx").value = String(state.config?.default_context_size || 16384);
    if ($("preset-kv")) $("preset-kv").value = state.config?.default_kv_quant || "q8_0";
    if ($("preset-fa")) $("preset-fa").checked = state.config?.default_flash_attn !== false;
    if ($("preset-temp")) $("preset-temp").value = "0.60";
    if ($("preset-min-p")) $("preset-min-p").value = "0.05";
    if ($("preset-repeat")) $("preset-repeat").value = "1.05";
    if ($("preset-max-tokens")) $("preset-max-tokens").value = "4096";
    if ($("preset-reasoning")) $("preset-reasoning").value = "auto";
    syncPresetNglCustomVisibility();
    return;
  }

  state.editingPresetId = preset.id || null;
  if (titleEl) {
    titleEl.textContent = preset.id ? `Edit Preset: ${preset.name}` : `New Preset (${preset.name})`;
  }
  if (delBtn) delBtn.classList.toggle("hidden", !preset.id);
  if ($("preset-name-input")) $("preset-name-input").value = preset.name || "";

  const ngl = preset.n_gpu_layers;
  if ($("preset-ngl-mode")) {
    if (ngl === -1 || String(ngl) === "-1") {
      $("preset-ngl-mode").value = "-1";
    } else if (typeof ngl === "number" || (/^\d+$/.test(String(ngl ?? "")) && ngl !== "auto")) {
      $("preset-ngl-mode").value = "custom";
      if ($("preset-ngl-custom")) $("preset-ngl-custom").value = String(ngl);
    } else {
      $("preset-ngl-mode").value = "auto";
    }
  }
  if ($("preset-ctx")) $("preset-ctx").value = String(preset.ctx_size || 16384);
  if ($("preset-kv")) $("preset-kv").value = preset.kv_cache_type || "q8_0";
  if ($("preset-fa")) $("preset-fa").checked = preset.flash_attn !== false;
  if ($("preset-temp")) $("preset-temp").value = String(preset.temperature ?? 0.6);
  if ($("preset-min-p")) $("preset-min-p").value = String(preset.min_p ?? 0.05);
  if ($("preset-repeat")) $("preset-repeat").value = String(preset.repeat_penalty ?? 1.05);
  if ($("preset-max-tokens")) $("preset-max-tokens").value = String(preset.max_tokens ?? 4096);
  if ($("preset-reasoning")) $("preset-reasoning").value = preset.reasoning_effort || "auto";
  syncPresetNglCustomVisibility();
}

function collectPresetFormValues() {
  const nglMode = $("preset-ngl-mode")?.value || "auto";
  let n_gpu_layers = "auto";
  if (nglMode === "-1") n_gpu_layers = -1;
  else if (nglMode === "custom") n_gpu_layers = Math.max(0, Number($("preset-ngl-custom")?.value || 20));

  const nameRaw = ($("preset-name-input")?.value || "").trim();
  const payload = {
    name: nameRaw || "Custom Preset",
    n_gpu_layers,
    ctx_size: Number($("preset-ctx")?.value || 16384),
    kv_cache_type: $("preset-kv")?.value || "q8_0",
    flash_attn: Boolean($("preset-fa")?.checked),
    temperature: Number($("preset-temp")?.value ?? 0.6),
    min_p: Number($("preset-min-p")?.value ?? 0.05),
    repeat_penalty: Number($("preset-repeat")?.value ?? 1.05),
    max_tokens: Number($("preset-max-tokens")?.value || 4096),
    reasoning_effort: $("preset-reasoning")?.value || "auto",
  };
  if (state.editingPresetId) payload.id = state.editingPresetId;
  return payload;
}

async function savePresetsForModel(modelId, nextPresets, nextActiveId = null) {
  const body = { presets: nextPresets };
  if (nextActiveId !== null) body.active_preset_id = nextActiveId;
  const res = await api(`/api/models/${modelId}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  try {
    state.engine = await api("/api/engine/status");
  } catch (_e) {}
  applyModelBundle(res);
  return res;
}

function renderModelsPresetSection() {
  const sec = $("model-preset-section");
  const targetSel = $("preset-target-model");
  const listEl = $("model-presets-list");
  const hintEl = $("preset-list-hint");
  if (!sec || !targetSel || !listEl) return;

  const runnableModels = (state.models || []).filter((m) => m.runnable);
  sec.classList.toggle("hidden", runnableModels.length === 0);
  if (!runnableModels.length) return;

  if (!runnableModels.some((m) => m.id === state.presetTargetModelId)) {
    const activeRun = runnableModels.find((m) => m.path === state.engine?.active_model_path);
    state.presetTargetModelId = (activeRun || runnableModels[0]).id;
    state.editingPresetId = null;
  }

  targetSel.innerHTML = runnableModels
    .map((m) => `<option value="${escapeHtml(m.id)}">${escapeHtml(m.name.replace(/\.gguf$/i, ""))}</option>`)
    .join("");
  targetSel.value = state.presetTargetModelId;

  const model = runnableModels.find((m) => m.id === state.presetTargetModelId);
  const presets = getModelPresets(model);
  const activeId = model?.active_preset_id || (presets[0]?.id || "");

  if (hintEl) {
    hintEl.textContent = presets.length
      ? `${presets.length} preset${presets.length > 1 ? "s" : ""} saved. ${presets.length > 1 ? "Dropdown appears in composer submenu." : "Single preset shows directly without a dropdown."}`
      : "No saved presets yet for this model. Global defaults apply when loaded.";
  }

  if (!presets.length) {
    listEl.innerHTML = `<div class="empty-muted">No presets saved for this model yet. Pick a starter template or fill the fields below.</div>`;
    if (state.editingPresetId) populatePresetEditor(null);
    return;
  }

  listEl.innerHTML = presets
    .map((p) => {
      const isDefault = p.id === activeId;
      return `
        <div class="t2i-asset-item">
          <div class="t2i-asset-info">
            <div class="t2i-asset-name">${escapeHtml(p.name)} ${isDefault ? `<span class="pill pill-neutral">Default</span>` : ""}</div>
            <div class="t2i-asset-sub">${escapeHtml(formatPresetShortMeta(p))} · max ${p.max_tokens} · think ${escapeHtml(p.reasoning_effort || "auto")}</div>
          </div>
          <div class="btn-row">
            <button type="button" class="btn btn-xs ${isDefault ? "btn-primary" : "btn-outline"} btn-preset-use" data-preset-id="${escapeHtml(p.id)}">${isDefault ? "Selected" : "Set Default"}</button>
            <button type="button" class="btn btn-xs btn-outline btn-preset-edit" data-preset-id="${escapeHtml(p.id)}">Edit</button>
            <button type="button" class="btn btn-xs btn-outline danger-text btn-preset-rm" data-preset-id="${escapeHtml(p.id)}">Delete</button>
          </div>
        </div>
      `;
    })
    .join("");

  listEl.querySelectorAll(".btn-preset-use").forEach((btn) => {
    btn.addEventListener("click", async () => {
      await savePresetsForModel(model.id, presets, btn.dataset.presetId);
    });
  });

  listEl.querySelectorAll(".btn-preset-edit").forEach((btn) => {
    btn.addEventListener("click", () => {
      const found = presets.find((p) => p.id === btn.dataset.presetId);
      if (found) populatePresetEditor(found);
    });
  });

  listEl.querySelectorAll(".btn-preset-rm").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = presets.find((item) => item.id === btn.dataset.presetId);
      if (!p) return;
      openConfirmDialog({
        title: "Delete preset?",
        desc: `Delete preset "${p.name}" from ${model.name}?`,
        confirmLabel: "Delete",
        onConfirm: async () => {
          const next = presets.filter((item) => item.id !== p.id);
          const nextAct = model.active_preset_id === p.id ? (next[0]?.id || "") : model.active_preset_id;
          if (state.editingPresetId === p.id) state.editingPresetId = null;
          await savePresetsForModel(model.id, next, nextAct);
          if (!state.editingPresetId) populatePresetEditor(null);
        },
      });
    });
  });

  if (state.editingPresetId) {
    const editingMatch = presets.find((p) => p.id === state.editingPresetId);
    if (editingMatch) populatePresetEditor(editingMatch);
    else populatePresetEditor(null);
  }
  upgradeAllSelects(sec);
}

function applyModelBundle(bundle) {
  state.models = bundle.models || [];
  if (bundle.hardware) state.hardware = bundle.hardware;
  renderHeaderActions();
  renderComposerModelPill();
  renderSettingsModels();
  renderModelsPresetSection();
  renderVgaAndEngine();
  refreshComfyStatus().catch(() => {});
}

async function ensureDownloadLinks(variant) {
  if (state.downloadLinks && state.downloadLinks.variant === variant) return;
  try {
    const res = await api(`/api/engine/download-links?variant=${encodeURIComponent(variant)}`);
    state.downloadLinks = { variant, ...res };
    renderVgaAndEngine();
  } catch (_err) {
    // ignore offline error
  }
}

function renderVgaAndEngine() {
  const hw = state.hardware;
  const eng = state.engine;
  const cfg = state.config;
  const cache = state.cache;

  const barsEl = $("vga-bars-container");
  if (hw) {
    const cards = [];
    if (hw.gpus && hw.gpus.length) {
      for (const g of hw.gpus) {
        if (g.vram_total_gb > 0) {
          const avail = g.vram_free_gb !== null ? g.vram_free_gb : Math.max(0, g.vram_total_gb - 0.5);
          const pct = Math.max(4, Math.min(100, Math.round((avail / g.vram_total_gb) * 100)));
          const barClass = pct >= 55 ? "ok" : pct >= 25 ? "warn" : "";
          const suffix = g.vram_free_gb !== null ? "available" : "est. available";
          cards.push(`
            <div class="bar-top">
              <span class="bar-title">${escapeHtml(g.name)}</span>
              <span class="bar-metric">${avail.toFixed(1)} / ${g.vram_total_gb.toFixed(1)} GB VRAM ${suffix}</span>
            </div>
            <div class="bar-track"><div class="bar-fill ${barClass}" style="width:${pct}%"></div></div>
          `);
        }
      }
    }
    if (!cards.length) {
      const ramPct = Math.max(4, Math.min(100, Math.round((hw.ram_available_gb / hw.ram_total_gb) * 100)));
      cards.push(`
        <div class="bar-top">
          <span class="bar-title">No dedicated GPU detected (System RAM)</span>
          <span class="bar-metric">${hw.ram_available_gb.toFixed(1)} / ${hw.ram_total_gb.toFixed(1)} GB RAM available</span>
        </div>
        <div class="bar-track"><div class="bar-fill ${ramPct >= 50 ? "ok" : "warn"}" style="width:${ramPct}%"></div></div>
      `);
    }
    barsEl.innerHTML = cards.join("");
  }

  const engineBox = $("engine-ready-box");
  if (eng) {
    const primaryVendor = hw?.primary_gpu?.vendor || "Unknown";
    const isNvidia = primaryVendor === "NVIDIA";
    const recVariant = isNvidia ? "cuda" : "vulkan";
    const recLabel = isNvidia
      ? "NVIDIA CUDA"
      : primaryVendor === "AMD"
      ? "AMD Vulkan"
      : primaryVendor === "Intel"
      ? "Intel Vulkan"
      : "Universal Vulkan";

    if (eng.binary_found || eng.external_base_url) {
      const srcPath = eng.external_base_url ? eng.external_base_url : (eng.binary_path || "Detected");
      engineBox.innerHTML = `
        <div class="engine-setup-row">
          <div>
            <div class="setting-title">Inference runtime</div>
            <div class="setting-desc mono-sub">${escapeHtml(srcPath)}</div>
          </div>
          <span class="pill pill-check">${ICONS.check} Engine Ready (${escapeHtml(recLabel)})</span>
        </div>
      `;
    } else {
      if (!state.downloadLinks || state.downloadLinks.variant !== recVariant) {
        ensureDownloadLinks(recVariant);
      }
      const dl = state.downloadLinks;
      let linksHtml = `<a class="btn btn-primary btn-sm btn-dl-link" href="https://github.com/ggml-org/llama.cpp/releases" target="_blank" rel="noopener">${ICONS.download} <span>Download Engine (${escapeHtml(recLabel)})</span></a>`;
      if (dl && dl.primary_url) {
        linksHtml = `<a class="btn btn-primary btn-sm btn-dl-link" href="${escapeHtml(dl.primary_url)}" target="_blank" rel="noopener">${ICONS.download} <span>Download ${escapeHtml(dl.primary_name)}</span></a>`;
        if (dl.extra_url) {
          linksHtml += ` <a class="btn btn-outline btn-sm btn-dl-link" href="${escapeHtml(dl.extra_url)}" target="_blank" rel="noopener">${ICONS.download} <span>+ ${escapeHtml(dl.extra_name)}</span></a>`;
        }
      }

      engineBox.innerHTML = `
        <div class="engine-setup-row">
          <div class="setting-title">Inference runtime</div>
          <span class="pill pill-amber">Not installed</span>
        </div>
        <div class="btn-row">${linksHtml}</div>
        <p class="muted-hint">Download the zip file(s) above, extract into the runtime folder, and alternatives will detect it automatically.</p>
        <div class="btn-row">
          <button id="btn-open-runtime" type="button" class="btn btn-xs btn-outline">Open Runtime Folder</button>
          <button id="btn-detect-engine" type="button" class="btn btn-xs btn-outline">Re-check</button>
        </div>
      `;

      $("btn-open-runtime").addEventListener("click", async () => {
        const btn = $("btn-open-runtime");
        await api("/api/engine/open-runtime", { method: "POST" });
        pulseButton(btn, "Opened");
      });

      $("btn-detect-engine").addEventListener("click", async () => {
        const btn = $("btn-detect-engine");
        btn.disabled = true;
        btn.textContent = "Checking…";
        try {
          state.engine = await api("/api/engine/status");
          state.hardware = await api("/api/hardware");
          renderHeaderActions();
          renderVgaAndEngine();
          await refreshModels();
        } finally {
          if ($("btn-detect-engine")) {
            $("btn-detect-engine").disabled = false;
            $("btn-detect-engine").textContent = "Re-check";
          }
        }
      });
    }
  }

  const cacheGroup = $("cache-settings-group");
  if (cache && cacheGroup) {
    const s = cache.sizes_bytes || {};
    const appCacheBytes = s.app_cache !== undefined ? s.app_cache : (s.uploads || 0) + (s.logs || 0) + (s.comfyui || 0);
    const convSize = formatBytes((s.history_db || 0) + appCacheBytes);
    const runtimeSize = formatBytes(s.runtime);
    const customDlDir = String(cfg?.downloads_dir || "").trim();
    const resolvedDlDir = state.downloadsDir || customDlDir || "Downloads";
    cacheGroup.innerHTML = `
      <div class="setting-row-block">
        <div class="engine-setup-row">
          <div>
            <div class="setting-title">Downloads &amp; Saved Outputs Folder</div>
            <div id="settings-downloads-path" class="setting-desc mono-sub">${escapeHtml(resolvedDlDir)}</div>
          </div>
          <div class="btn-row">
            <button id="btn-open-downloads-dir" type="button" class="btn btn-outline btn-sm">Open Folder</button>
          </div>
        </div>
        <div class="folder-input-row">
          <input id="cfg-downloads-dir" type="text" value="${escapeHtml(customDlDir)}" placeholder="Default: system Downloads folder (leave blank for default)" />
          <button id="btn-browse-downloads-dir" type="button" class="btn btn-outline btn-sm">Browse…</button>
          <button id="btn-reset-downloads-dir" type="button" class="btn btn-outline btn-sm ${customDlDir ? "" : "hidden"}">Use Default</button>
        </div>
      </div>
      <div class="setting-row">
        <div class="setting-info">
          <div class="setting-title">AppData directory</div>
          <div class="setting-desc mono-sub">${escapeHtml(cache.app_data_dir)}</div>
        </div>
        <div class="setting-control">
          <span class="mono-val">${formatBytes(s.total)}</span>
        </div>
      </div>
      <div class="setting-row">
        <div class="setting-info">
          <div class="setting-title">App &amp; plugin cache</div>
          <div class="setting-desc">Conversation history, temporary uploads, ComfyUI/plugin caches, and server logs (${convSize}).</div>
        </div>
        <div class="setting-control">
          <button id="btn-clear-uploads" type="button" class="btn btn-outline btn-sm">Clear cache</button>
        </div>
      </div>
      <div class="setting-row">
        <div class="setting-info">
          <div class="setting-title">Engine runtime binaries</div>
          <div class="setting-desc">Extracted local inference runtime stored in AppData (${runtimeSize}).</div>
        </div>
      </div>
      <div class="setting-row">
        <div class="setting-info">
          <div class="setting-title">Clear all conversations</div>
          <div class="setting-desc">Permanently delete every saved session, message, and uploaded attachment.</div>
        </div>
        <div class="setting-control">
          <button id="btn-clear-all-cache" type="button" class="btn btn-outline btn-sm danger-text">Delete all</button>
        </div>
      </div>
    `;

    $("btn-clear-uploads").addEventListener("click", () => {
      const btn = $("btn-clear-uploads");
      openConfirmDialog({
        title: "Clear upload cache & logs?",
        desc: "Remove orphaned uploads and temporary runtime logs from AppData?",
        confirmLabel: "Clear cache",
        onConfirm: async () => {
          state.cache = await api("/api/cache/clear", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ target: "uploads_and_logs" }),
          });
          try {
            localStorage.removeItem(BOOT_SNAPSHOT_KEY);
          } catch (_e) {}
          renderVgaAndEngine();
          pulseButton(btn, "Cleared", "Clear cache");
        },
      });
    });

    $("btn-clear-all-cache").addEventListener("click", () => {
      const btn = $("btn-clear-all-cache");
      openConfirmDialog({
        title: "Delete all conversations?",
        desc: "Permanently delete every saved session, message, and uploaded attachment?",
        confirmLabel: "Delete all",
        onConfirm: async () => {
          state.cache = await api("/api/cache/clear", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ target: "all" }),
          });
          state.activeSession = null;
          state.messages = [];
          state.emptyHeroSessionId = "";
          try {
            localStorage.removeItem(BOOT_SNAPSHOT_KEY);
            localStorage.removeItem("alt_last_session_id");
          } catch (_e) {
            // ignore
          }
          await refreshSessions();
          await refreshArchive();
          showModeChooser();
          renderVgaAndEngine();
          pulseButton(btn, "Deleted", "Delete all");
        },
      });
    });

    $("btn-open-downloads-dir")?.addEventListener("click", async () => {
      const btn = $("btn-open-downloads-dir");
      await api("/api/downloads/open", { method: "POST" });
      pulseButton(btn, "Opened", "Open Folder");
    });
    $("btn-browse-downloads-dir")?.addEventListener("click", async () => {
      const res = await api("/api/pick-folder", { method: "POST" });
      if (res.path) {
        await saveConfigPatch({ downloads_dir: res.path });
        state.downloadsDir = res.path;
        renderVgaAndEngine();
      }
    });
    $("btn-reset-downloads-dir")?.addEventListener("click", async () => {
      await saveConfigPatch({ downloads_dir: "" });
      const b = await api("/api/bootstrap?fast=1", { timeoutMs: 8000 }).catch(() => null);
      if (b?.downloads_dir) state.downloadsDir = b.downloads_dir;
      renderVgaAndEngine();
    });
    $("cfg-downloads-dir")?.addEventListener("change", async () => {
      const next = $("cfg-downloads-dir").value.trim();
      await saveConfigPatch({ downloads_dir: next });
      const b = await api("/api/bootstrap?fast=1", { timeoutMs: 8000 }).catch(() => null);
      if (b?.downloads_dir) state.downloadsDir = b.downloads_dir;
      renderVgaAndEngine();
    });
  }
}

function syncConfigInputs() {
  const cfg = state.config;
  if (!cfg) return;
  $("cfg-llama-path").value = cfg.llama_server_path || "";
  $("cfg-external-url").value = cfg.external_base_url || "";
  $("cfg-approve-cmd").checked = Boolean(cfg.require_command_approval);
  $("cfg-approve-write").checked = Boolean(cfg.require_write_approval);
  if ($("cfg-desktop-notifications")) {
    $("cfg-desktop-notifications").value = cfg.desktop_notifications || "background";
  }
  $("select-context").value = String(cfg.default_context_size || 16384);
  $("select-kv-quant").value = cfg.default_kv_quant || "q8_0";
  if ($("select-flash-attn")) $("select-flash-attn").checked = cfg.default_flash_attn !== false;
  if ($("cfg-t2i-enabled")) $("cfg-t2i-enabled").checked = Boolean(cfg.t2i_enabled);
  if ($("cfg-comfy-enhance")) $("cfg-comfy-enhance").checked = Boolean(cfg.comfyui_enhance_prompt);
  $("cfg-comfy-dir").value = cfg.comfyui_dir || "";
  $("cfg-comfy-url").value = cfg.comfyui_url || state.comfyui?.url || "http://127.0.0.1:8188";
  const w = Number(cfg.comfyui_default_width || 1024);
  const h = Number(cfg.comfyui_default_height || 1024);
  const sizeVal = `${w}x${h}`;
  const sizeSel = $("cfg-comfy-size");
  if (sizeSel) {
    if (Array.from(sizeSel.options).some((o) => o.value === sizeVal)) {
      sizeSel.value = sizeVal;
    }
  }
  if ($("cfg-comfy-negative")) {
    $("cfg-comfy-negative").value = cfg.comfyui_default_negative ?? "low quality, blurry, watermark, deformed";
  }
  if ($("cfg-comfy-ai-rules")) {
    $("cfg-comfy-ai-rules").value = cfg.comfyui_ai_rules || "";
  }
  if ($("cfg-t2a-enabled")) $("cfg-t2a-enabled").checked = Boolean(cfg.t2a_enabled);
  if ($("cfg-t2a-backend")) $("cfg-t2a-backend").value = cfg.t2a_backend || "auto";
  if ($("cfg-t2a-voice")) $("cfg-t2a-voice").value = cfg.t2a_voice || "af_alloy";
  if ($("cfg-t2a-speed")) $("cfg-t2a-speed").value = String(cfg.t2a_speed ?? 1.0);
  if ($("cfg-t2a-url")) $("cfg-t2a-url").value = cfg.t2a_url || "http://127.0.0.1:8880";
  if ($("cfg-t2a-model")) $("cfg-t2a-model").value = cfg.t2a_model || "kokoro";
  if ($("cfg-t2a-runtime-dir")) $("cfg-t2a-runtime-dir").value = cfg.t2a_runtime_dir || "";
  if ($("cfg-t2a-piper-path")) $("cfg-t2a-piper-path").value = cfg.t2a_piper_path || "";
  if ($("cfg-t2a-piper-model")) $("cfg-t2a-piper-model").value = cfg.t2a_piper_model || "";

  if ($("cfg-plugin-memory-mode")) $("cfg-plugin-memory-mode").value = cfg.plugin_memory_mode || "auto";
  if ($("cfg-plugin-reload-after")) $("cfg-plugin-reload-after").checked = Boolean(cfg.plugin_reload_llm_after);

  if ($("cfg-embed-enabled")) $("cfg-embed-enabled").checked = Boolean(cfg.embed_enabled);
  if ($("cfg-embed-url")) $("cfg-embed-url").value = cfg.embed_url || "";
  if ($("cfg-embed-ctx")) $("cfg-embed-ctx").value = String(cfg.embed_context_size || 2048);

  if ($("cfg-stt-enabled")) $("cfg-stt-enabled").checked = Boolean(cfg.stt_enabled);
  if ($("cfg-stt-backend")) $("cfg-stt-backend").value = cfg.stt_backend || "auto";
  if ($("cfg-stt-lang")) $("cfg-stt-lang").value = cfg.stt_language || "auto";
  if ($("cfg-stt-auto-uploads")) $("cfg-stt-auto-uploads").checked = cfg.stt_auto_transcribe_uploads !== false;
  if ($("cfg-stt-runtime-dir")) $("cfg-stt-runtime-dir").value = cfg.stt_runtime_dir || "";
  if ($("cfg-stt-url")) $("cfg-stt-url").value = cfg.stt_url || "http://127.0.0.1:8881";

  if ($("cfg-web-enabled")) $("cfg-web-enabled").checked = Boolean(cfg.web_enabled);
  if ($("cfg-web-mode")) $("cfg-web-mode").value = cfg.web_mode || "auto";
  if ($("cfg-web-visible")) $("cfg-web-visible").checked = cfg.web_headless === false;
  if ($("cfg-web-allow-local")) $("cfg-web-allow-local").checked = Boolean(cfg.web_allow_local);
  if ($("cfg-web-runtime-dir")) $("cfg-web-runtime-dir").value = cfg.web_runtime_dir || "";

  if ($("cfg-ts-enabled")) $("cfg-ts-enabled").checked = Boolean(cfg.ts_enabled);
  if ($("cfg-ts-backend")) {
    const rawTsB = cfg.ts_backend || "auto";
    $("cfg-ts-backend").value =
      rawTsB === "statistical" ? "auto" : (rawTsB === "timesfm" || rawTsB === "chronos") ? "local" : rawTsB;
  }
  if ($("cfg-ts-model-id")) $("cfg-ts-model-id").value = cfg.ts_model_id || "";
  if ($("cfg-ts-horizon")) $("cfg-ts-horizon").value = String(cfg.ts_horizon || 16);
  if ($("cfg-ts-context")) $("cfg-ts-context").value = String(cfg.ts_context_len || 512);
  if ($("cfg-ts-runtime-dir")) $("cfg-ts-runtime-dir").value = cfg.ts_runtime_dir || "";
  if ($("cfg-ts-url")) $("cfg-ts-url").value = cfg.ts_url || "";
  if ($("cfg-first-name")) $("cfg-first-name").value = cfg.user_first_name || "";
  if ($("cfg-last-name")) $("cfg-last-name").value = cfg.user_last_name || "";
  if ($("settings-app-version") && state.appVersion) {
    $("settings-app-version").textContent = `alternatives · v${state.appVersion}`;
  }
  upgradeAllSelects();
}

async function saveConfigPatch(patch, customLabel = null) {
  state.config = await api("/api/config", {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(patch),
  });
  const status = $("config-save-status");
  if (status) {
    const nowStr = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    status.textContent = customLabel || `Saved at ${nowStr} to config.json`;
  }
  return state.config;
}

async function refreshArchive() {
  const q = ($("archive-search-input")?.value || "").trim();
  state.archiveSearchQuery = q;
  const qs = q ? `&q=${encodeURIComponent(q)}` : "";
  state.archivedSessions = await api(`/api/sessions?archived=true${qs}`);
  const validIds = new Set(state.archivedSessions.map((s) => s.id));
  for (const id of Array.from(state.archivedSelectedIds)) {
    if (!validIds.has(id)) state.archivedSelectedIds.delete(id);
  }
  renderArchiveSettings();
}

function updateArchiveSelectionControls() {
  const count = state.archivedSelectedIds.size;
  const btnRestore = $("btn-archive-restore");
  const btnErase = $("btn-archive-erase");
  const selectAll = $("archive-select-all");
  if (btnRestore) btnRestore.disabled = count === 0;
  if (btnErase) btnErase.disabled = count === 0;
  if (selectAll) {
    const total = state.archivedSessions.length;
    selectAll.checked = total > 0 && count === total;
    selectAll.indeterminate = count > 0 && count < total;
  }
}

function renderArchiveSettings() {
  const badge = $("archive-count-badge");
  if (badge) badge.textContent = String(state.archivedSessions.length);
  const list = $("archive-list");
  if (!list) return;

  if (!state.archivedSessions.length) {
    list.innerHTML = `<div class="empty-muted">${
      state.archiveSearchQuery ? "No archived sessions match your search." : "No archived sessions."
    }</div>`;
    updateArchiveSelectionControls();
    return;
  }

  list.innerHTML = state.archivedSessions
    .map((s) => {
      const checked = state.archivedSelectedIds.has(s.id) ? "checked" : "";
      const modePill =
        s.mode === "project"
          ? `<span class="pill pill-green">${escapeHtml(folderBaseName(s.project_root))}</span>`
          : `<span class="pill pill-neutral">Chat</span>`;
      const archAge = formatCompactAge(s.archived_at || s.updated_at);
      return `
        <div class="archive-row">
          <div class="archive-row-left">
            <input type="checkbox" class="archive-check" data-id="${escapeHtml(s.id)}" ${checked} />
            <div class="archive-row-info">
              <div class="archive-row-title">${escapeHtml(s.title)}</div>
              <div class="archive-row-sub">
                ${modePill}
                <span>${Number(s.message_count || 0)} messages · Archived ${escapeHtml(archAge)}</span>
              </div>
            </div>
          </div>
          <div class="setting-control">
            <button type="button" class="btn btn-xs btn-outline btn-archive-restore-one" data-id="${escapeHtml(s.id)}">Restore</button>
          </div>
        </div>
      `;
    })
    .join("");

  list.querySelectorAll(".archive-check").forEach((cb) => {
    cb.addEventListener("change", () => {
      const id = cb.dataset.id;
      if (cb.checked) state.archivedSelectedIds.add(id);
      else state.archivedSelectedIds.delete(id);
      updateArchiveSelectionControls();
    });
  });

  list.querySelectorAll(".btn-archive-restore-one").forEach((btn) => {
    btn.addEventListener("click", () => performBulkArchive("restore", [btn.dataset.id]));
  });

  updateArchiveSelectionControls();
}

async function performBulkArchive(action, ids) {
  if (!ids || !ids.length) return;
  await api("/api/sessions/archive-bulk", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ action, session_ids: ids }),
  });
  for (const id of ids) {
    state.archivedSelectedIds.delete(id);
    if (action === "erase") delete state.sessionCache[id];
  }
  await refreshSessions();
  await refreshArchive();
  if (action === "erase") {
    await refreshCache();
  }
}

async function ensureComfyDownloadLinks() {
  try {
    const res = await api("/api/comfyui/download-links");
    const dlLink = $("link-comfy-download");
    if (dlLink && res.primary_url) {
      dlLink.href = res.primary_url;
      const label = res.primary_name && res.primary_name !== "ComfyUI Portable Release Page"
        ? `Download ${res.primary_name}`
        : "Download ComfyUI";
      dlLink.innerHTML = `${ICONS.download} <span>${escapeHtml(label)}</span>`;
    }
  } catch (_err) {
    // ignore offline error
  }
}

function _resolvedActiveLorasList() {
  const cfg = state.config || {};
  const list = Array.isArray(cfg.comfyui_active_loras) ? cfg.comfyui_active_loras : [];
  if (list.length) {
    return list
      .filter((x) => x && x.name)
      .map((x) => ({ name: String(x.name), strength: Number(x.strength ?? 0.85) }));
  }
  const legacyName = String(cfg.comfyui_default_lora || "").trim();
  if (legacyName) {
    return [{ name: legacyName, strength: Number(cfg.comfyui_default_lora_strength ?? 0.85) }];
  }
  return [];
}

function renderRequirementsChecklist(container, reqMap, suggestedDir = "", onUseSuggested = null) {
  if (!container) return;
  const entries = Object.values(reqMap || {});
  if (!entries.length && !suggestedDir) {
    container.innerHTML = "";
    return;
  }
  const rowsHtml = entries
    .map((req) => {
      const ok = Boolean(req.ok);
      const isOpt = !ok && Boolean(req.optional);
      const cls = ok ? "is-ok" : isOpt ? "is-optional" : "is-missing";
      const iconHtml = ok ? ICONS.check : isOpt ? `<span class="muted-hint">·</span>` : ICONS.warn;
      const pathHint = req.path || req.expected || (req.count !== undefined ? `${req.count} found` : "");
      return `
        <div class="req-item ${cls}">
          <div class="req-item-left">
            <span class="req-icon" title="${ok ? "Ready" : isOpt ? "Optional" : "Setup needed"}">${iconHtml}</span>
            <span class="req-item-title">${escapeHtml(req.label || "")}</span>
            ${isOpt ? `<span class="muted-hint">(Optional)</span>` : ""}
            ${pathHint ? `<span class="req-item-path" title="${escapeHtml(pathHint)}">${escapeHtml(pathHint)}</span>` : ""}
          </div>
        </div>
      `;
    })
    .join("");

  const sugHtml = suggestedDir
    ? `
      <div class="req-item is-missing">
        <div class="req-item-left">
          <span class="pill pill-neutral">Detected</span>
          <span class="req-item-path" title="${escapeHtml(suggestedDir)}">${escapeHtml(suggestedDir)}</span>
        </div>
        <button type="button" class="btn btn-xs btn-primary js-use-suggested-dir">Use Detected Folder</button>
      </div>
    `
    : "";

  container.innerHTML = rowsHtml + sugHtml;
  const sugBtn = container.querySelector(".js-use-suggested-dir");
  if (sugBtn && typeof onUseSuggested === "function") {
    sugBtn.addEventListener("click", () => onUseSuggested(suggestedDir));
  }
}

/**
 * Shared single-select plugin model list implementing:
 * - 0 items -> empty hint
 * - 1 item -> auto-selected by default, NO toggle rendered
 * - >1 items -> toggle switches rendered to pick active model
 */
function renderSingleChoiceModelList({
  container,
  items,
  registeredPaths,
  folderPaths = null,
  selectedValue,
  emptyText,
  defaultSubText,
  itemKey = (it) => it.path,
  itemLabel = (it) => it.name,
  itemDetail = (it) => it.detail || it.path,
  canRemoveItem = (it) => it.origin === "file" && Boolean(it.registered_path),
  itemRemovePath = (it) => it.registered_path || itemKey(it),
  renderExtraControls = null,
  alwaysShowToggle = false,
  allowDeselectWhenSingle = false,
  onSelect,
  onRemove,
  toggleTitle = "Use this model",
}) {
  if (!container) return;
  const folders =
    folderPaths !== null
      ? folderPaths
      : (registeredPaths || []).filter((p) => !/\.(safetensors|ckpt|pt|pth|gguf|onnx|bin|json)$/i.test(String(p || "")));

  const folderBarHtml = folders.length
    ? `<div class="t2i-folder-bar">${folders
        .map(
          (p) => `
            <div class="registered-path-chip" title="${escapeHtml(p)}">
              <span>Folder: ${escapeHtml(p)}</span>
              <button type="button" class="row-icon-btn js-sc-remove" data-path="${escapeHtml(p)}" data-label="${escapeHtml(p)}" title="Remove folder">${ICONS.close}</button>
            </div>
          `
        )
        .join("")}</div>`
    : "";

  if (!items || !items.length) {
    container.innerHTML = folderBarHtml + `<div class="muted-hint">${escapeHtml(emptyText)}</div>`;
  } else {
    const showToggles = alwaysShowToggle || items.length > 1;
    const matchFn = (it) => String(itemKey(it) || "").toLowerCase() === String(selectedValue || "").toLowerCase();
    const activeVal = selectedValue && items.some(matchFn)
      ? selectedValue
      : allowDeselectWhenSingle
      ? ""
      : itemKey(items[0]);

    const rowsHtml = items
      .map((it) => {
        const val = String(itemKey(it) || "");
        const isActive = Boolean(activeVal) && val.toLowerCase() === String(activeVal || "").toLowerCase();
        const subText = itemDetail(it) || defaultSubText;
        const removable = canRemoveItem(it);
        const remPath = itemRemovePath(it);
        const extraHtml = typeof renderExtraControls === "function" ? renderExtraControls(it) : "";
        return `
          <div class="t2i-item-row ${isActive ? "is-active" : ""}">
            <div class="t2i-item-info">
              <div class="t2i-item-name" title="${escapeHtml(itemLabel(it))}">${escapeHtml(itemLabel(it))}</div>
              <div class="t2i-item-path" title="${escapeHtml(subText)}">${escapeHtml(subText)}</div>
            </div>
            <div class="t2i-item-controls">
              ${extraHtml}
              ${
                showToggles
                  ? `<label class="archive-select-all-label" title="${escapeHtml(toggleTitle)}">
                       <input type="checkbox" class="toggle-switch js-sc-toggle" data-val="${escapeHtml(val)}" ${isActive ? "checked" : ""} />
                     </label>`
                  : `<span class="muted-hint" style="font-size:11.5px;">Active</span>`
              }
              ${
                removable
                  ? `<button type="button" class="row-icon-btn js-sc-remove" data-path="${escapeHtml(remPath)}" data-label="${escapeHtml(itemLabel(it))}" title="Remove">${ICONS.close}</button>`
                  : ""
              }
            </div>
          </div>
        `;
      })
      .join("");
    container.innerHTML = folderBarHtml + rowsHtml;
  }

  container.querySelectorAll(".js-sc-toggle").forEach((chk) => {
    chk.addEventListener("change", async () => {
      if (!chk.checked) {
        if (allowDeselectWhenSingle && (items || []).length <= 1) {
          if (typeof onSelect === "function") await onSelect("");
          return;
        }
        chk.checked = true;
        return;
      }
      if (typeof onSelect === "function") await onSelect(chk.dataset.val || "");
    });
  });

  container.querySelectorAll(".js-sc-remove").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (typeof onRemove === "function") onRemove(btn.dataset.path || "", btn.dataset.label || "");
    });
  });
}

function renderCheckpointsUnifiedList(items, registeredPaths, activeCkpt) {
  renderSingleChoiceModelList({
    container: $("t2i-checkpoints-list"),
    items,
    registeredPaths,
    selectedValue: activeCkpt,
    emptyText: "No checkpoints added yet.",
    defaultSubText: "ComfyUI models/checkpoints folder",
    itemKey: (it) => it.name,
    itemLabel: (it) => it.name,
    itemDetail: (it) => it.registered_path || "ComfyUI models/checkpoints folder",
    toggleTitle: "Use this checkpoint",
    onSelect: async (name) => {
      await saveConfigPatch({ comfyui_default_checkpoint: name });
      renderComfyUI();
    },
    onRemove: (path, label) => confirmRemoveT2iAsset("checkpoint", path, label),
  });
}

function renderLorasUnifiedList(items, registeredPaths) {
  const el = $("t2i-loras-list");
  if (!el) return;

  const folderPaths = (registeredPaths || []).filter(
    (p) => !/\.(safetensors|ckpt|pt|pth)$/i.test(String(p || ""))
  );
  const folderBarHtml = folderPaths.length
    ? `<div class="t2i-folder-bar">${folderPaths
        .map(
          (p) => `
            <div class="registered-path-chip" title="${escapeHtml(p)}">
              <span>Folder: ${escapeHtml(p)}</span>
              <button type="button" class="row-icon-btn btn-remove-t2i-asset" data-kind="lora" data-path="${escapeHtml(p)}" data-label="${escapeHtml(p)}" title="Remove folder">${ICONS.close}</button>
            </div>
          `
        )
        .join("")}</div>`
    : "";

  const activeList = _resolvedActiveLorasList();
  const activeMap = new Map(activeList.map((x) => [x.name.toLowerCase(), x.strength]));
  activeList.forEach((x) => {
    state.loraStrengthCache[x.name.toLowerCase()] = x.strength;
  });

  if (!items || !items.length) {
    el.innerHTML = folderBarHtml + `<div class="muted-hint">No LoRAs added yet.</div>`;
  } else {
    const rowsHtml = items
      .map((item) => {
        const key = item.name.toLowerCase();
        const isActive = activeMap.has(key);
        const weightVal = isActive ? activeMap.get(key) : state.loraStrengthCache[key] ?? 0.85;
        const canRemoveFile = item.origin === "file" && Boolean(item.registered_path);
        const subText = item.registered_path || "ComfyUI models/loras folder";
        return `
          <div class="t2i-item-row ${isActive ? "is-active" : ""}">
            <div class="t2i-item-info">
              <div class="t2i-item-name" title="${escapeHtml(item.name)}">${escapeHtml(item.name)}</div>
              <div class="t2i-item-path" title="${escapeHtml(subText)}">${escapeHtml(subText)}</div>
            </div>
            <div class="t2i-item-controls">
              <label class="t2i-lora-weight-wrap ${isActive ? "" : "is-muted"}">
                <span>Weight</span>
                <input type="number" step="0.05" min="-2" max="2" class="t2i-lora-weight-input" data-name="${escapeHtml(item.name)}" value="${escapeHtml(String(weightVal))}" />
              </label>
              <input type="checkbox" class="toggle-switch t2i-lora-toggle" data-name="${escapeHtml(item.name)}" ${isActive ? "checked" : ""} title="Enable in workflow" />
              ${
                canRemoveFile
                  ? `<button type="button" class="row-icon-btn btn-remove-t2i-asset" data-kind="lora" data-path="${escapeHtml(item.registered_path)}" data-label="${escapeHtml(item.name)}" title="Remove LoRA">${ICONS.close}</button>`
                  : ""
              }
            </div>
          </div>
        `;
      })
      .join("");
    el.innerHTML = folderBarHtml + rowsHtml;
  }

  const syncLorasFromDom = async () => {
    const nextActive = [];
    el.querySelectorAll(".t2i-item-row").forEach((row) => {
      const toggle = row.querySelector(".t2i-lora-toggle");
      const weightInp = row.querySelector(".t2i-lora-weight-input");
      if (!toggle || !weightInp) return;
      const name = toggle.dataset.name || "";
      const weight = Number(weightInp.value || 0.85);
      state.loraStrengthCache[name.toLowerCase()] = weight;
      if (toggle.checked && name) {
        nextActive.push({ name, strength: weight });
      }
    });
    await saveConfigPatch({ comfyui_active_loras: nextActive });
    renderComfyUI();
  };

  el.querySelectorAll(".t2i-lora-toggle").forEach((chk) => {
    chk.addEventListener("change", syncLorasFromDom);
  });
  el.querySelectorAll(".t2i-lora-weight-input").forEach((inp) => {
    inp.addEventListener("change", syncLorasFromDom);
  });
  el.querySelectorAll(".btn-remove-t2i-asset").forEach((btn) => {
    btn.addEventListener("click", () => {
      confirmRemoveT2iAsset(btn.dataset.kind, btn.dataset.path, btn.dataset.label);
    });
  });
}

async function addT2iAsset(kind, isFolder) {
  const alertBox = $("plugin-comfy-alert");
  if (alertBox) alertBox.classList.add("hidden");
  let pickedPath = "";
  if (isFolder) {
    const res = await api("/api/pick-folder", { method: "POST" });
    pickedPath = res.path || "";
  } else {
    const title = kind === "lora" ? "Select LoRA File (.safetensors)" : "Select Checkpoint File (.safetensors)";
    const res = await api("/api/pick-file", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title, kind: "diffusion" }),
    });
    pickedPath = res.path || "";
  }
  if (!pickedPath) return;

  try {
    const res = await api("/api/comfyui/assets", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: "add", kind, path: pickedPath }),
    });
    state.config = res.config;
    state.comfyui = res.comfyui;
    renderComfyUI();
    if (alertBox && res.analysis?.message) {
      alertBox.textContent = res.analysis.message;
      alertBox.className = "inline-alert info";
      alertBox.classList.remove("hidden");
    }
  } catch (err) {
    if (alertBox) {
      alertBox.textContent = err.message;
      alertBox.className = "inline-alert";
      alertBox.classList.remove("hidden");
    }
  }
}

function confirmRemoveT2iAsset(kind, path, label) {
  const noun = kind === "lora" ? "LoRA" : "Checkpoint";
  openConfirmDialog({
    title: `Remove ${noun}?`,
    desc: `Remove "${label || path}" from Text to Image? Your weights file on disk will not be deleted.`,
    confirmLabel: "Remove",
    onConfirm: async () => {
      const res = await api("/api/comfyui/assets", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action: "remove", kind, path }),
      });
      state.config = res.config;
      state.comfyui = res.comfyui;
      renderComfyUI();
    },
  });
}

function renderComfyUI() {
  const c = state.comfyui;
  const cfg = state.config || {};
  const enabled = Boolean(cfg.t2i_enabled);
  const tabDot = $("tab-comfy-dot");
  const pill = $("plugin-comfy-pill");
  const body = $("t2i-plugin-body");
  const desc = $("plugin-comfy-desc");
  const toggleBtn = $("btn-plugin-comfy-toggle");
  const runningBox = $("plugin-comfy-running-actions");
  const openComfyLink = $("btn-plugin-open-comfy");
  const cachePathEl = $("plugin-comfy-cache-path");
  const resetDirBtn = $("btn-reset-comfy-dir");
  const dlLink = $("link-comfy-download");
  const alertBox = $("plugin-comfy-alert");

  const t2iStarting = Boolean(enabled && c && c.starting);
  const t2iWarn = Boolean(enabled && c && !c.starting && (hasMissingRequired(c.requirements) || (!c.installed && !c.running)));
  if ($("cfg-t2i-enabled")) $("cfg-t2i-enabled").checked = enabled;
  syncPluginToggleLock(
    "cfg-t2i-enabled",
    isPluginBusy("t2i"),
    "Stop the running ComfyUI server or active generation before disabling Text to Image.",
    { settingUp: t2iStarting, warningHold: t2iWarn }
  );
  syncPluginCardVisibility("t2i", body, enabled);

  if (tabDot) {
    tabDot.className = !enabled
      ? "status-dot"
      : c?.running
      ? "status-dot ready"
      : c?.starting
      ? "status-dot loading"
      : "status-dot";
  }

  if (!enabled || !c) {
    if (pill) {
      pill.classList.toggle("hidden", !enabled);
      if (enabled) {
        pill.className = "pill pill-amber is-fluid-loading";
        pill.textContent = "Checking…";
      }
    }
    syncComposerState();
    return;
  }

  const ckptItems =
    c.checkpoint_items ||
    (c.checkpoints || []).map((name) => ({ name, registered_path: "", origin: "comfyui" }));
  const loraItems =
    c.lora_items ||
    (c.loras || []).map((name) => ({ name, registered_path: "", origin: "comfyui" }));

  renderCheckpointsUnifiedList(
    ckptItems,
    cfg.comfyui_checkpoints || [],
    cfg.comfyui_default_checkpoint || ""
  );
  renderLorasUnifiedList(loraItems, cfg.comfyui_loras || []);

  let showComfyPill = false;
  let pillCls = "pill pill-amber";
  let pillTxt = "Setup needed";
  let actionLabel = "Start Server";

  if (c.running) {
    showComfyPill = false;
    actionLabel = c.managed ? "Stop Server" : "Connected";
  } else if (c.starting) {
    const sec = c.starting_elapsed_sec ? `${Math.round(c.starting_elapsed_sec)}s` : "";
    showComfyPill = true;
    pillCls = "pill pill-amber is-fluid-loading";
    pillTxt = sec ? `Starting (${sec})…` : "Starting…";
    actionLabel = c.managed ? "Cancel" : "Starting…";
  } else if (c.installed) {
    showComfyPill = true;
    pillCls = "pill pill-amber";
    pillTxt = "Server stopped";
    actionLabel = "Start Server";
  } else {
    showComfyPill = true;
    pillCls = "pill pill-amber";
    pillTxt = "Setup needed";
  }

  if (pill) {
    pill.className = showComfyPill ? pillCls : "pill pill-neutral hidden";
    if (showComfyPill) pill.textContent = pillTxt;
  }

  const ckCount = (c.checkpoints || []).length;
  const loraCount = (c.loras || []).length;
  if (desc) {
    if (c.running) {
      desc.textContent = `Server active at ${c.url} (${ckCount} checkpoint${ckCount === 1 ? "" : "s"}, ${loraCount} LoRA${loraCount === 1 ? "" : "s"})`;
    } else if (c.starting) {
      const stage = c.startup_stage || "Launching ComfyUI...";
      const sec = c.starting_elapsed_sec ? `${Math.round(c.starting_elapsed_sec)}s` : "";
      const baseLine = sec ? `${stage} (${sec})` : stage;
      const logShort = (c.startup_log_summary || "").trim();
      desc.textContent = logShort ? `${baseLine} · ${logShort}` : baseLine;
    } else if (c.installed) {
      desc.textContent = `Runtime ready at ${c.comfyui_dir} (${ckCount} checkpoint${ckCount === 1 ? "" : "s"} indexed)`;
    } else {
      desc.textContent = "Point ComfyUI Directory to a folder containing ComfyUI\\main.py and python_embeded\\python.exe (or venv).";
    }
  }

  renderRequirementsChecklist(
    $("comfy-requirements-list"),
    c.requirements || {},
    c.suggested_dir || "",
    async (dirPath) => {
      $("cfg-comfy-dir").value = dirPath;
      await saveConfigPatch({ comfyui_dir: dirPath });
      await refreshComfyStatus();
    }
  );

  const customDir = (cfg.comfyui_dir || "").trim();
  if (cachePathEl) {
    cachePathEl.textContent = customDir
      ? `Custom folder active: ${customDir}`
      : `Default AppData cache: ${c.cache_dir || "AppData\\Local\\Alternatives\\comfyui"}`;
  }
  if (resetDirBtn) {
    resetDirBtn.classList.toggle("hidden", !customDir);
  }

  if (toggleBtn) {
    toggleBtn.textContent = actionLabel;
    toggleBtn.disabled = (!c.starting && !c.installed && !c.running) || (c.running && !c.managed);
  }

  if (dlLink) {
    dlLink.classList.toggle("hidden", Boolean(c.installed));
  }

  if (runningBox) {
    runningBox.classList.toggle("hidden", !c.running);
  }

  if (openComfyLink) {
    openComfyLink.href = c.url || "http://127.0.0.1:8188";
  }

  if (alertBox) {
    if (c.start_error) {
      alertBox.textContent = c.start_error;
      alertBox.className = "inline-alert";
      alertBox.classList.remove("hidden");
    } else {
      alertBox.classList.add("hidden");
    }
  }

  syncComposerState();
}

async function refreshComfyStatus() {
  state.comfyui = await api("/api/comfyui/status");
  renderComfyUI();
  if (state.comfyui.starting) {
    if (state.comfyStatusTimer) clearTimeout(state.comfyStatusTimer);
    state.comfyStatusTimer = setTimeout(refreshComfyStatus, 900);
  }
}

async function toggleComfyProcess() {
  if (!state.comfyui) await refreshComfyStatus();
  const alertBox = $("plugin-comfy-alert");
  if (alertBox) alertBox.classList.add("hidden");
  try {
    if ((state.comfyui.running || state.comfyui.starting) && state.comfyui.managed) {
      state.comfyui = await api("/api/comfyui/stop", { method: "POST" });
    } else if (!state.comfyui.running) {
      state.comfyui = await api("/api/comfyui/start", { method: "POST" });
    }
    renderComfyUI();
    if (state.comfyui.starting) {
      if (state.comfyStatusTimer) clearTimeout(state.comfyStatusTimer);
      state.comfyStatusTimer = setTimeout(refreshComfyStatus, 900);
    }
  } catch (err) {
    if (alertBox) {
      alertBox.textContent = err.message;
      alertBox.className = "inline-alert";
      alertBox.classList.remove("hidden");
    }
  }
}

let engineStatusPollTimer = null;

function scheduleEngineStatusPollIfBusy() {
  if (engineStatusPollTimer) {
    clearTimeout(engineStatusPollTimer);
    engineStatusPollTimer = null;
  }
  const needsPoll = Boolean(
    !state.loadingModelId &&
      ((state.engine?.loading && !state.engine?.ready) || state.engine?.unloading)
  );
  if (!needsPoll) return;
  engineStatusPollTimer = setTimeout(async () => {
    engineStatusPollTimer = null;
    try {
      const eng = await api("/api/engine/status");
      syncEngineFromSnapshot(eng);
    } catch (_e) {
      // ignore transient error
    }
    scheduleEngineStatusPollIfBusy();
  }, 900);
}

function syncEngineFromSnapshot(eng) {
  if (!eng || typeof eng !== "object") return false;
  const prev = state.engine || {};
  const changed =
    Boolean(prev.running) !== Boolean(eng.running) ||
    Boolean(prev.ready) !== Boolean(eng.ready) ||
    Boolean(prev.loading) !== Boolean(eng.loading) ||
    Boolean(prev.unloading) !== Boolean(eng.unloading) ||
    (prev.mode || "") !== (eng.mode || "") ||
    (prev.active_model_path || "") !== (eng.active_model_path || "") ||
    (prev.active_preset_id || "") !== (eng.active_preset_id || "") ||
    (prev.external_base_url || "") !== (eng.external_base_url || "");
  state.engine = eng;
  if (changed) {
    renderHeaderActions();
    renderComposerModelPill();
    renderVgaAndEngine();
  }
  scheduleEngineStatusPollIfBusy();
  return changed;
}

async function openSession(sessionId, preloadedData = null) {
  const reqToken = ++state.openSessionToken;
  const isSameSessionRefresh = Boolean(
    state.activeSession &&
      state.activeSession.id === sessionId &&
      !$("chat-view")?.classList.contains("hidden")
  );
  if (state.activeSession) {
    saveCurrentDraft();
  }

  let data = preloadedData;
  if (!data) {
    if (state.openSessionAbort) {
      try {
        state.openSessionAbort.abort();
      } catch (_e) {
        // ignore
      }
      state.openSessionAbort = null;
    }

    const cachedEntry = state.sessionCache[sessionId];
    const metaSess = cachedEntry?.session || (state.sessions || []).find((x) => x.id === sessionId);
    const feed = $("messages-feed");

    if (cachedEntry && metaSess && !isSameSessionRefresh) {
      // Show cached conversation immediately while validating latest turns in background
      state.activeSession = cachedEntry.session;
      state.messages = Array.isArray(cachedEntry.messages) ? [...cachedEntry.messages] : [];
      restoreDraftFor(sessionId);
      renderPendingAttachments();
      renderSessions();
      showChatView(state.activeSession);
      renderMessages(state.runsBySession[sessionId]?.data || null);
      renderComposerModelPill();
      syncComposerState();
    } else if (!isSameSessionRefresh && metaSess && feed) {
      showChatView(metaSess);
      feed.dataset.baseSig = "";
      feed.innerHTML = `<div class="chat-loading-state"><canvas class="seq2-canvas" width="80" height="80" aria-hidden="true"></canvas><span>Loading conversation…</span></div>`;
      ensureSeq2Loop();
    }

    const ac = new AbortController();
    state.openSessionAbort = ac;
    try {
      data = await api(`/api/sessions/${sessionId}`, { signal: ac.signal, timeoutMs: 12000 });
    } catch (err) {
      if (state.openSessionAbort === ac) state.openSessionAbort = null;
      if (state.openSessionToken !== reqToken || err?.name === "AbortError") {
        return;
      }
      if (!cachedEntry && feed) {
        feed.dataset.baseSig = "";
        feed.innerHTML = `
          <div class="chat-loading-state">
            <span>Unable to load conversation (${escapeHtml(err?.message || "request timed out")}).</span>
            <button id="btn-retry-open-session" type="button" class="btn btn-outline btn-sm">Retry</button>
          </div>
        `;
        $("btn-retry-open-session")?.addEventListener("click", () => openSession(sessionId));
      }
      return;
    }
    if (state.openSessionAbort === ac) state.openSessionAbort = null;
    if (state.openSessionToken !== reqToken) return;
  }

  const targetId = data?.session?.id || sessionId;
  let sess = data.session;
  if (sess && sess.unread) {
    try {
      const res = await api(`/api/sessions/${targetId}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ unread: false }),
      });
      if (res.session) sess = res.session;
      const localIdx = state.sessions.findIndex((x) => x.id === targetId);
      if (localIdx >= 0) state.sessions[localIdx] = sess;
    } catch (_e) {
      // ignore unread sync failure
    }
    if (state.openSessionToken !== reqToken) return;
  }

  if (data.engine) {
    syncEngineFromSnapshot(data.engine);
  }
  state.activeSession = sess;
  state.messages = data.messages || [];
  cacheSessionData(sess, state.messages);
  restoreDraftFor(targetId);

  if (data.active_run && ["running", "awaiting_approval"].includes(data.active_run.status)) {
    const existingEntry = state.runsBySession[targetId];
    if (!existingEntry || existingEntry.runId !== data.active_run.run_id) {
      if (existingEntry?.timer) clearTimeout(existingEntry.timer);
      state.runsBySession[targetId] = {
        runId: data.active_run.run_id,
        data: data.active_run,
        timer: null,
      };
      pollRun(data.active_run.run_id, targetId);
    } else {
      existingEntry.data = data.active_run;
    }
  } else {
    $("approval-banner")?.classList.add("hidden");
  }

  const curRunData = state.runsBySession[targetId]?.data;
  if (curRunData?.status === "awaiting_approval" && curRunData.pending_approval) {
    $("approval-banner").classList.remove("hidden");
    $("approval-tool-name").textContent = curRunData.pending_approval.tool;
    $("approval-args-preview").textContent = JSON.stringify(curRunData.pending_approval.arguments, null, 2);
  } else {
    $("approval-banner")?.classList.add("hidden");
  }

  if (!preloadedData) {
    try {
      localStorage.setItem("alt_last_session_id", targetId);
    } catch (_e) {
      // ignore
    }
    api("/api/config", {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ last_session_id: targetId }),
    })
      .then((cfg) => {
        state.config = cfg;
      })
      .catch(() => {});
  }

  renderPendingAttachments();
  renderSessions();
  showChatView(state.activeSession);
  renderMessages(curRunData || null);
  renderComposerModelPill();
  syncComposerState();
  saveBootSnapshot();
  refreshSessionChanges(targetId);
}

async function refreshSessions() {
  state.sessions = await api("/api/sessions?archived=false");
  renderSessions();
}

async function refreshModels() {
  const ctxSize = Number($("select-context").value || 16384);
  const kvQuant = $("select-kv-quant").value || "q8_0";
  const res = await api(`/api/models?context_size=${ctxSize}&kv_quant=${kvQuant}`);
  applyModelBundle(res);
}

async function refreshCache() {
  state.cache = await api("/api/cache");
  renderVgaAndEngine();
}

async function uploadFiles(files) {
  if (!state.activeSession || !files.length) return;
  const canVision = activeModelSupportsVision();

  for (const file of files) {
    const isImage = file.type.startsWith("image/") || /\.(png|jpe?g|webp|gif|bmp)$/i.test(file.name);
    if (isImage && !canVision) {
      $("model-status-hint").textContent = `"${file.name}" requires mmproj in Settings`;
      continue;
    }
    const fd = new FormData();
    fd.append("file", file);
    const meta = await api(`/api/sessions/${state.activeSession.id}/upload`, {
      method: "POST",
      body: fd,
    });
    state.pendingAttachments.push(meta);
  }
  saveCurrentDraft();
  renderPendingAttachments();
}

async function dispatchTurn(sessionId, text, atts) {
  state.dispatchingBySession[sessionId] = true;
  if (state.activeSession?.id === sessionId) syncComposerState();
  try {
    const res = await api(`/api/sessions/${sessionId}/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text, attachments: atts }),
    });
    delete state.dispatchingBySession[sessionId];
    if (state.activeSession?.id === sessionId) {
      // Preserve any fresh unsent draft the user started typing while dispatching
    } else {
      clearDraftFor(sessionId);
    }
    const initRunData = { phase: "Thinking…", elapsed_sec: 0, live_content: "", events: [] };
    state.runsBySession[sessionId] = {
      runId: res.run_id,
      data: initRunData,
      timer: null,
    };
    if (state.activeSession && state.activeSession.id === sessionId) {
      state.messages.push(res.user_message);
      cacheSessionData(state.activeSession, state.messages);
      syncComposerState();
      renderComposerModelPill();
      renderMessages(initRunData);
    } else {
      delete state.sessionCache[sessionId];
    }
    await refreshSessions();
    pollRun(res.run_id, sessionId);
    return true;
  } catch (err) {
    delete state.dispatchingBySession[sessionId];
    if (state.activeSession && state.activeSession.id === sessionId) {
      const inp = $("composer-input");
      const curVal = inp.value.trim();
      if (text) {
        inp.value = curVal ? `${text}\n\n${curVal}` : text;
      }
      if (atts && atts.length) {
        state.pendingAttachments = [...atts, ...state.pendingAttachments];
      }
      saveCurrentDraft();
      renderPendingAttachments();
      $("model-status-hint").textContent = err.message;
      api("/api/engine/status")
        .then((eng) => syncEngineFromSnapshot(eng))
        .catch(() => {});
      syncComposerState();
    } else if (text || (atts && atts.length)) {
      state.draftsBySession[sessionId] = { text, attachments: atts || [] };
    }
    return false;
  }
}

async function drainSessionQueue(sessionId) {
  if (
    !sessionId ||
    getActiveRunId(sessionId) ||
    state.loadingModelId ||
    state.dispatchingBySession[sessionId] ||
    !hasQueuedTurns(sessionId)
  ) {
    return;
  }
  const batch = takeNextQueuedBatch(sessionId);
  if (!batch.length) return;
  const combinedText = batch
    .map((x) => String(x.message || "").trim())
    .filter(Boolean)
    .join("\n\n");
  const combinedAtts = [];
  for (const x of batch) {
    if (Array.isArray(x.attachments)) combinedAtts.push(...x.attachments);
  }
  if (state.activeSession?.id === sessionId) {
    syncComposerState();
    renderMessages();
  }
  await dispatchTurn(sessionId, combinedText, combinedAtts);
}

async function handleStopActiveRun() {
  if (!state.activeSession) return;
  const sid = state.activeSession.id;
  const runEntry = getActiveRun(sid);
  const activeRunId = runEntry?.runId;
  if (!activeRunId) return;
  const isForce = Boolean(runEntry.stopping && runEntry.canForceStop);
  if (!runEntry.stopping) {
    runEntry.stopping = true;
    runEntry.canForceStop = false;
    if (runEntry.stopEnableTimer) clearTimeout(runEntry.stopEnableTimer);
    runEntry.stopEnableTimer = setTimeout(() => {
      const cur = getActiveRun(sid);
      if (cur && cur.runId === activeRunId && cur.stopping) {
        cur.canForceStop = true;
        syncComposerState();
      }
    }, 2200);
  }
  syncComposerState();
  try {
    await api(`/api/runs/${activeRunId}/stop${isForce ? "?force=true" : ""}`, { method: "POST" });
    if (isForce && state.runsBySession[sid]?.runId === activeRunId) {
      if (runEntry.stopEnableTimer) clearTimeout(runEntry.stopEnableTimer);
      if (runEntry.timer) clearTimeout(runEntry.timer);
      delete state.runsBySession[sid];
      syncComposerState();
      renderComposerModelPill();
      await openSession(sid);
    }
  } catch (_err) {
    if (isForce) {
      delete state.runsBySession[sid];
      try {
        renderMessages(null);
      } catch (_e) {
        // ignore
      }
    } else if (state.runsBySession[sid]) {
      state.runsBySession[sid].stopping = false;
      state.runsBySession[sid].canForceStop = false;
    }
    syncComposerState();
  }
}

async function handleSendMessage(forceQueue = false) {
  if (!state.activeSession) return;
  const sid = state.activeSession.id;

  const input = $("composer-input");
  const text = input.value.trim();
  if (!text && !state.pendingAttachments.length) return;

  const bareTagMatch = text.match(/^@(comfy|audio|stt|transcribe)\s*$/i);
  if (bareTagMatch) {
    const fullTag = `@${bareTagMatch[1].toLowerCase()}`;
    input.value = `${fullTag} `;
    if (typeof input.setSelectionRange === "function") {
      try {
        input.setSelectionRange(input.value.length, input.value.length);
      } catch (_e) {
        // ignore
      }
    }
    const hintBox = $("composer-tag-hint");
    if (hintBox) {
      hintBox.dataset.tag = "";
      hintBox.classList.add("hidden");
    }
    $("model-status-hint").textContent = `Enter your text or prompt after ${fullTag} before sending`;
    saveCurrentDraft();
    syncComposerState();
    input.focus();
    return;
  }

  const atts = [...state.pendingAttachments];
  input.value = "";
  autoResizeComposer();
  state.pendingAttachments = [];
  clearDraftFor(sid);
  renderPendingAttachments();

  if (!Array.isArray(state.queuedBySession[sid])) {
    state.queuedBySession[sid] = [];
  }
  const shouldQueue = Boolean(forceQueue || isSessionBusyForSend(sid) || state.queuedBySession[sid].length > 0);
  if (shouldQueue) {
    state.queuedBySession[sid].push({
      id: `q_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
      sessionId: sid,
      message: text,
      attachments: atts,
    });
    syncComposerState();
    renderMessages();
    input.focus();
    if (!isSessionBusyForSend(sid)) {
      await drainSessionQueue(sid);
    }
    return;
  }

  await dispatchTurn(sid, text, atts);
}

async function handlePrimarySendOrPause() {
  if (!state.activeSession) return;
  const sid = state.activeSession.id;
  if (getActiveRunId(sid)) {
    await handleStopActiveRun();
    return;
  }
  if (state.loadingModelId || (state.engine?.loading && !state.engine?.ready) || state.engine?.unloading || state.dispatchingBySession[sid]) {
    return;
  }
  await handleSendMessage(false);
}

function playNotificationChime() {
  const mode = String(state.config?.desktop_notifications || "background").toLowerCase();
  if (mode === "off") return;
  if (mode === "background" && typeof document !== "undefined" && !document.hidden && document.hasFocus?.()) {
    return;
  }
  const Ctx =
    (typeof window !== "undefined" && (window.AudioContext || window.webkitAudioContext)) ||
    (typeof AudioContext !== "undefined" ? AudioContext : null);
  if (!Ctx) return;
  try {
    const ac = new Ctx();
    const now = ac.currentTime;
    const notes = [587.33, 880.0];
    notes.forEach((freq, idx) => {
      const osc = ac.createOscillator();
      const gain = ac.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(freq, now + idx * 0.085);
      gain.gain.setValueAtTime(0.0001, now + idx * 0.085);
      gain.gain.exponentialRampToValueAtTime(0.055, now + idx * 0.085 + 0.015);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + idx * 0.085 + 0.19);
      osc.connect(gain);
      gain.connect(ac.destination);
      osc.start(now + idx * 0.085);
      osc.stop(now + idx * 0.085 + 0.21);
    });
    setTimeout(() => {
      ac.close?.().catch?.(() => {});
    }, 600);
  } catch (_err) {
    // ignore Web Audio autoplay restrictions cleanly
  }
}

function maybeNotifyBrowser(kind, sessionId, run) {
  const mode = String(state.config?.desktop_notifications || "background").toLowerCase();
  if (mode === "off" || state.isDesktopWindow) return;
  if (typeof Notification === "undefined" || Notification.permission !== "granted") return;
  if (mode === "background" && typeof document !== "undefined" && !document.hidden && document.hasFocus?.()) {
    return;
  }
  const sess = state.sessions.find((s) => s.id === sessionId);
  const name = sess?.title || "Workspace";
  let title = `Finished: ${name}`;
  let body = "Response ready.";
  if (kind === "awaiting_approval") {
    title = `Action needed: ${name}`;
    body = `Waiting for permission to run ${run?.pending_approval?.tool || "tool"}.`;
  } else if (kind === "error") {
    title = `Error: ${name}`;
    body = run?.error || "Run stopped with an error.";
  } else if (run?.final_message?.content) {
    body =
      String(run.final_message.content)
        .replace(/[`*_#>~]+/g, "")
        .replace(/\s+/g, " ")
        .trim()
        .slice(0, 140) || body;
  }
  try {
    const n = new Notification(title, { body });
    n.onclick = () => {
      try {
        window.focus?.();
      } catch (_e) {}
    };
  } catch (_err) {
    // ignore browser notification failures
  }
}

async function pollRun(runId, sessionId) {
  const entry = state.runsBySession[sessionId];
  if (entry?.timer) clearTimeout(entry.timer);
  const prevStatus = entry?.lastStatus || "";
  try {
    const run = await api(`/api/runs/${runId}`);
    if (state.runsBySession[sessionId]) {
      state.runsBySession[sessionId].data = run;
      state.runsBySession[sessionId].lastStatus = run.status;
    }
    if (run.engine) {
      syncEngineFromSnapshot(run.engine);
    }

    const isViewing = Boolean(
      state.activeSession &&
        state.activeSession.id === sessionId &&
        !$("chat-view").classList.contains("hidden")
    );

    if (isViewing) {
      if (run.status === "awaiting_approval" && run.pending_approval) {
        $("approval-banner").classList.remove("hidden");
        $("approval-tool-name").textContent = run.pending_approval.tool;
        $("approval-args-preview").textContent = JSON.stringify(run.pending_approval.arguments, null, 2);
      } else {
        $("approval-banner").classList.add("hidden");
      }
    }

    if (run.status === "awaiting_approval" && prevStatus !== "awaiting_approval") {
      playNotificationChime();
      maybeNotifyBrowser("awaiting_approval", sessionId, run);
    }

    if (run.status === "completed" || run.status === "cancelled" || run.status === "error") {
      if (run.status === "completed" || run.status === "error") {
        playNotificationChime();
        maybeNotifyBrowser(run.status, sessionId, run);
      }
      if (entry?.stopEnableTimer) clearTimeout(entry.stopEnableTimer);
      delete state.runsBySession[sessionId];
      delete state.scrolledUpBySession[sessionId];
      try {
        const freshEng = run.engine || (await api("/api/engine/status"));
        syncEngineFromSnapshot(freshEng);
      } catch (_e) {
        // ignore
      }
      if (isViewing) {
        $("approval-banner").classList.add("hidden");
        syncComposerState();
        renderComposerModelPill();
        try {
          await openSession(sessionId);
        } catch (_openErr) {
          if (run.final_message && !state.messages.some((m) => m.id === run.final_message.id)) {
            state.messages.push(run.final_message);
          }
          try {
            renderMessages(null);
          } catch (_renderErr) {
            // ignore
          }
        }
      } else {
        delete state.sessionCache[sessionId];
      }
      await refreshSessions();
      if (state.activeSession?.id === sessionId && state.activeSession?.mode === "project") {
        refreshSessionChanges(sessionId);
        refreshProjectFiles().catch(() => {});
      }
      if (hasQueuedTurns(sessionId) && !getActiveRunId(sessionId) && !state.loadingModelId) {
        await drainSessionQueue(sessionId);
      }
      return;
    }

    if (isViewing) {
      renderMessages(run);
    }
    if (state.runsBySession[sessionId]) {
      state.runsBySession[sessionId].timer = setTimeout(() => pollRun(runId, sessionId), 260);
    }
  } catch (err) {
    if (entry?.stopEnableTimer) clearTimeout(entry.stopEnableTimer);
    delete state.runsBySession[sessionId];
    if (state.activeSession?.id === sessionId) {
      if (err?.message) $("model-status-hint").textContent = err.message;
      try {
        renderMessages(null);
      } catch (_e) {
        // ignore
      }
      syncComposerState();
      renderComposerModelPill();
    }
    refreshSessions().catch(() => {});
  }
}

async function browseAndAddModel(btn) {
  const fb = $("add-model-feedback");
  fb.classList.add("hidden");
  const orig = btn.textContent;
  btn.disabled = true;
  btn.textContent = "Choosing…";

  try {
    const picked = await api("/api/pick-file", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title: "Select Model File (.gguf / others)", kind: "model" }),
    });
    if (!picked.path) {
      if (picked.note) {
        fb.className = "inline-alert info";
        fb.textContent = picked.note;
        fb.classList.remove("hidden");
      }
      return;
    }
    btn.textContent = "Adding…";
    const res = await api("/api/models/add", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_path: picked.path }),
    });
    applyModelBundle(res);
    btn.textContent = "Added";
    setTimeout(() => {
      if (btn) btn.textContent = orig;
    }, 1500);
  } catch (err) {
    fb.className = "inline-alert";
    fb.textContent = err.message;
    fb.classList.remove("hidden");
    btn.textContent = orig;
  } finally {
    btn.disabled = false;
    if (btn.textContent === "Choosing…" || btn.textContent === "Adding…") {
      btn.textContent = orig;
    }
  }
}

async function importFolderModels(btn) {
  const fb = $("add-model-feedback");
  fb.classList.add("hidden");
  const orig = btn.textContent;
  btn.disabled = true;
  btn.textContent = "Choosing…";
  try {
    const picked = await api("/api/pick-folder", { method: "POST" });
    if (!picked.path) return;
    btn.textContent = "Importing…";
    const res = await api("/api/models/import-folder", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ folder_path: picked.path }),
    });
    applyModelBundle(res);
    btn.textContent = `+${res.added_count} Added`;
    if (res.analysis?.summary) {
      fb.className = "inline-alert info";
      fb.textContent = res.analysis.summary;
      fb.classList.remove("hidden");
    }
    setTimeout(() => {
      if (btn) btn.textContent = orig;
    }, 1600);
  } catch (err) {
    fb.className = "inline-alert";
    fb.textContent = err.message;
    fb.classList.remove("hidden");
    btn.textContent = orig;
  } finally {
    btn.disabled = false;
    if (btn.textContent === "Choosing…" || btn.textContent === "Importing…") {
      btn.textContent = orig;
    }
  }
}

const BOOT_SNAPSHOT_KEY = "alt_boot_snapshot_v1";

function setBootLoaderVisible(show, text = "Restoring workspace…") {
  const loader = $("workspace-boot-loader");
  const txt = $("workspace-boot-text");
  if (!loader) return;
  if (txt && text) txt.textContent = text;
  loader.classList.toggle("hidden", !show);
  if (show) {
    $("mode-chooser")?.classList.add("hidden");
    $("chat-view")?.classList.add("hidden");
    ensureSeq2Loop();
  }
}

function saveBootSnapshot() {
  try {
    const payload = {
      sessions: (state.sessions || []).slice(0, 80),
      config: state.config ? { project_folders: state.config.project_folders || {} } : null,
      models: state.models || [],
      hardware: state.hardware || null,
    };
    localStorage.setItem(BOOT_SNAPSHOT_KEY, JSON.stringify(payload));
  } catch (_e) {
    // ignore storage quota errors
  }
}

function hydrateFromBootSnapshot() {
  try {
    const raw = localStorage.getItem(BOOT_SNAPSHOT_KEY);
    if (!raw) return false;
    const snap = JSON.parse(raw);
    if (!snap || typeof snap !== "object") return false;
    if (Array.isArray(snap.sessions)) state.sessions = snap.sessions;
    if (snap.config && typeof snap.config === "object") {
      state.config = { ...(state.config || {}), ...snap.config };
    }
    if (Array.isArray(snap.models)) state.models = snap.models;
    if (snap.hardware) state.hardware = snap.hardware;
    renderSessions();
    const docCls = document.documentElement?.classList;
    const gateHold = Boolean(docCls?.contains("alt-preboot-onboard") || docCls?.contains("alt-preboot-hold"));
    if (!gateHold) {
      showModeChooser();
    }
    renderComposerModelPill();
    syncComposerState();
    return true;
  } catch (_e) {
    // ignore corrupted snapshot
  }
  return false;
}

async function openGuideSection(section) {
  const sec = String(section || "").replace(/[^a-zA-Z0-9_-]/g, "");
  if (state.windowFrameless) {
    try {
      await api("/api/guide/open", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ section: sec }),
      });
      return;
    } catch (_e) {
      // fallback below
    }
  }
  const targetUrl = sec ? `/guide#${sec}` : "/guide";
  window.open(targetUrl, "_blank", "noopener");
}

async function refreshDeferredBootstrap() {
  try {
    const d = await api("/api/bootstrap/deferred");
    if (d.version) state.appVersion = d.version;
    if (d.install_info) state.installInfo = d.install_info;
    if (d.downloads_dir) state.downloadsDir = d.downloads_dir;
    if (d.hardware) state.hardware = d.hardware;
    if (Array.isArray(d.models)) state.models = d.models;
    if (d.engine) state.engine = d.engine;
    if (d.cache) state.cache = d.cache;
    if (d.comfyui) state.comfyui = d.comfyui;
    if (d.audio) state.audio = d.audio;
    if (d.embeddings) state.embeddings = d.embeddings;
    if (d.stt) state.stt = d.stt;
    if (d.web) state.web = d.web;
    if (d.forecast) state.forecast = d.forecast;
    syncConfigInputs();
    renderHeaderActions();
    renderVgaAndEngine();
    renderSettingsModels();
    renderModelsPresetSection();
    renderComposerModelPill();
    renderComfyUI();
    renderAudioPlugin();
    renderSttPlugin();
    renderEmbeddingPlugin();
    renderWebPlugin();
    renderForecastPlugin();
    saveBootSnapshot();
  } catch (_e) {
    // ignore transient offline error
  }
}

async function bootstrap() {
  try {
    state.conversationsCollapsed = localStorage.getItem("alt_convs_collapsed") === "1";
    const savedCol = localStorage.getItem("alt_collapsed_projects");
    if (savedCol) state.collapsedProjects = JSON.parse(savedCol) || {};
  } catch (_e) {
    // ignore
  }
  loadPersistedDrafts();

  const paintedFromCache = hydrateFromBootSnapshot();
  const docCls = document.documentElement?.classList;
  const gateHold = Boolean(docCls?.contains("alt-preboot-onboard") || docCls?.contains("alt-preboot-hold"));
  if (!paintedFromCache && !gateHold) {
    showModeChooser();
  }

  const data = await api("/api/bootstrap?fast=1", { timeoutMs: 12000 });
  if (data.version) state.appVersion = data.version;
  if (data.install_info) state.installInfo = data.install_info;
  if (data.downloads_dir) state.downloadsDir = data.downloads_dir;
  state.config = data.config;
  state.hardware = data.hardware;
  state.models = data.models || [];
  state.engine = data.engine;
  state.comfyui = data.comfyui;
  state.audio = data.audio;
  state.embeddings = data.embeddings;
  state.stt = data.stt;
  state.web = data.web;
  state.forecast = data.forecast;
  state.cache = data.cache;
  state.sessions = data.sessions || [];
  applyWindowState(data.window);
  syncConfigInputs();
  renderHeaderActions();
  renderSessions();
  renderVgaAndEngine();
  renderSettingsModels();
  renderModelsPresetSection();
  renderComposerModelPill();
  renderComfyUI();
  renderAudioPlugin();
  renderSttPlugin();
  renderEmbeddingPlugin();
  renderWebPlugin();
  renderForecastPlugin();
  maybeShowOnboarding();

  refreshArchive().catch(() => {});

  const resumed = data.resumed_session;
  if (resumed && resumed.session && resumed.session.id) {
    cacheSessionData(resumed.session, resumed.messages || []);
  }
  if (!state.activeSession) {
    showModeChooser();
  }

  saveBootSnapshot();
  setTimeout(() => {
    refreshDeferredBootstrap();
  }, 80);
  setTimeout(() => {
    refreshAiWelcomeSuggestionInBackground();
  }, 1500);
}

function applyWindowState(winInfo) {
  if (!winInfo) return;
  const frameless = Boolean(winInfo.frameless);
  const desktop = Boolean(winInfo.desktop || frameless);
  const maximized = Boolean(winInfo.maximized);
  state.windowFrameless = frameless;
  state.isDesktopWindow = desktop;
  state.windowMaximized = maximized;

  document.body.classList.toggle("desktop-frameless", frameless);
  document.body.classList.toggle("window-maximized", maximized);
  const ctrls = $("window-controls");
  const handles = $("win-resize-handles");
  if (ctrls) ctrls.classList.toggle("hidden", !frameless);
  if (handles) handles.classList.toggle("hidden", !frameless);

  // Only allow PyWebView drag while window is in normal (restored) state
  ["header-drag-strip", "tabbar-drag-strip"].forEach((id) => {
    const el = $(id);
    if (el) el.classList.toggle("pywebview-drag-region", frameless && !maximized);
  });

  const maxBtn = $("btn-win-max");
  const maxIcon = $("win-max-icon");
  if (maxBtn && maxIcon) {
    maxBtn.title = maximized ? "Restore" : "Maximize";
    maxBtn.setAttribute("aria-label", maximized ? "Restore window" : "Maximize window");
    maxIcon.innerHTML = maximized
      ? `<path d="M3.5 4.2V2.6c0-.3.3-.6.6-.6h5.3c.3 0 .6.3.6.6v5.3c0 .3-.3.6-.6.6H7.8" /><rect x="2" y="4.2" width="5.8" height="5.8" rx="0.8" />`
      : `<rect x="2.2" y="2.2" width="7.6" height="7.6" rx="1" />`;
  }
}

function initWindowControls() {
  const toggleMax = async () => {
    if (!state.windowFrameless) return;
    try {
      const res = await api("/api/window/toggle-maximize", { method: "POST" });
      applyWindowState({ frameless: state.windowFrameless, maximized: res.maximized });
    } catch (_err) {
      // ignore
    }
  };

  $("btn-win-min")?.addEventListener("click", () => {
    if (document.body?.classList) document.body.classList.add("is-minimizing");
    setTimeout(async () => {
      try {
        await api("/api/window/minimize", { method: "POST" });
      } catch (_err) {
        // ignore
      } finally {
        setTimeout(() => document.body?.classList?.remove("is-minimizing"), 220);
      }
    }, 115);
  });

  window.addEventListener("focus", () => {
    document.body?.classList?.remove("is-minimizing");
  });
  document.addEventListener?.("visibilitychange", () => {
    if (!document.hidden) document.body?.classList?.remove("is-minimizing");
  });

  $("btn-win-max")?.addEventListener("click", toggleMax);

  $("btn-win-close")?.addEventListener("click", async () => {
    try {
      await api("/api/window/close", { method: "POST" });
    } catch (_err) {
      window.close();
    }
  });

  ["header-drag-strip", "tabbar-drag-strip"].forEach((id) => {
    $(id)?.addEventListener("dblclick", toggleMax);
  });

  let resizeSyncTimer = null;
  window.addEventListener("resize", () => {
    if (!state.windowFrameless) return;
    if (resizeSyncTimer) clearTimeout(resizeSyncTimer);
    resizeSyncTimer = setTimeout(async () => {
      try {
        const st = await api("/api/window/state");
        applyWindowState(st);
      } catch (_err) {
        // ignore
      }
    }, 100);
  });

  document.querySelectorAll(".win-edge").forEach((edgeEl) => {
    edgeEl.addEventListener("mousedown", (ev) => {
      if (ev.button !== 0 || !state.windowFrameless || state.windowMaximized) return;
      ev.preventDefault();
      const edge = edgeEl.dataset.edge || "";
      const startX = ev.screenX;
      const startY = ev.screenY;
      let baseBounds = null;
      let pendingMove = null;
      let rafScheduled = false;
      let finished = false;

      api("/api/window/state")
        .then((st) => {
          if (!finished && st && st.bounds && !st.maximized) {
            baseBounds = st.bounds;
          }
        })
        .catch(() => {});

      const flushBounds = async () => {
        rafScheduled = false;
        if (!pendingMove || !baseBounds || finished) return;
        const dx = pendingMove.x - startX;
        const dy = pendingMove.y - startY;
        pendingMove = null;

        let { x, y, width, height } = baseBounds;
        const minW = 960;
        const minH = 640;

        if (edge.includes("e")) width = Math.max(minW, baseBounds.width + dx);
        if (edge.includes("s")) height = Math.max(minH, baseBounds.height + dy);
        if (edge.includes("w")) {
          const clampedDx = Math.min(dx, baseBounds.width - minW);
          x = baseBounds.x + clampedDx;
          width = baseBounds.width - clampedDx;
        }
        if (edge.includes("n")) {
          const clampedDy = Math.min(dy, baseBounds.height - minH);
          y = baseBounds.y + clampedDy;
          height = baseBounds.height - clampedDy;
        }

        try {
          await api("/api/window/bounds", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ x, y, width, height }),
          });
        } catch (_err) {
          // ignore
        }
      };

      const onMove = (moveEv) => {
        pendingMove = { x: moveEv.screenX, y: moveEv.screenY };
        if (!rafScheduled && baseBounds) {
          rafScheduled = true;
          requestAnimationFrame(flushBounds);
        }
      };

      const cleanup = () => {
        finished = true;
        window.removeEventListener("mousemove", onMove);
        window.removeEventListener("mouseup", cleanup);
        window.removeEventListener("blur", cleanup);
      };

      window.addEventListener("mousemove", onMove);
      window.addEventListener("mouseup", cleanup);
      window.addEventListener("blur", cleanup);
    });
  });
}

function renderAudioPlugin() {
  const a = state.audio;
  const cfg = state.config || {};
  const enabled = Boolean(cfg.t2a_enabled);
  const pill = $("plugin-t2a-pill");
  const body = $("t2a-plugin-body");
  const desc = $("plugin-t2a-desc");
  const cachePathEl = $("plugin-t2a-cache-path");
  const resetDirBtn = $("btn-reset-t2a-runtime");
  const bundlesEl = $("t2a-bundles-list");
  const voiceSel = $("cfg-t2a-voice-select");

  const t2aRt = a?.setup_runtime || {};
  const t2aMissing = Array.isArray(a?.missing_packages) ? a.missing_packages : [];
  const t2aReqMissing = a ? hasMissingRequired(a.requirements) : false;
  const t2aCreating = Boolean(enabled && a && t2aRt.state === "creating");
  const t2aWarn = Boolean(
    enabled && (!a || !a.ready || t2aReqMissing || t2aRt.state === "creating" || t2aRt.state === "error" || (a.local_python_path && t2aMissing.length))
  );
  if ($("cfg-t2a-enabled")) $("cfg-t2a-enabled").checked = enabled;
  syncPluginToggleLock(
    "cfg-t2a-enabled",
    isPluginBusy("t2a"),
    "Wait for Text to Audio synthesis or runtime setup to finish before disabling.",
    { settingUp: t2aCreating, warningHold: Boolean(t2aWarn && !t2aCreating) }
  );
  syncPluginCardVisibility("t2a", body, enabled);
  if (pill) {
    if (!enabled || !t2aWarn) {
      pill.className = "pill pill-neutral hidden";
    } else if (!a || t2aRt.state === "creating") {
      pill.className = "pill pill-amber is-fluid-loading";
      pill.textContent = t2aRt.state === "creating" ? "Installing…" : "Checking…";
    } else if (t2aRt.state === "error") {
      pill.className = "pill pill-amber";
      pill.textContent = "Setup error";
    } else if (a.local_python_path && t2aMissing.length) {
      pill.className = "pill pill-amber";
      pill.textContent = "Packages missing";
    } else {
      pill.className = "pill pill-amber";
      pill.textContent = "Setup needed";
    }
  }
  if (!enabled || !a) {
    syncComposerState();
    return;
  }

  const customRt = (cfg.t2a_runtime_dir || "").trim();
  if (cachePathEl) {
    cachePathEl.textContent = customRt
      ? `Custom runtime folder: ${customRt}`
      : `Default AppData cache: ${a.cache_dir || "AppData\\Local\\Alternatives\\audio_runtime"}`;
  }
  if (resetDirBtn) resetDirBtn.classList.toggle("hidden", !customRt);

  renderRequirementsChecklist($("t2a-requirements-list"), a.requirements || {});

  const folders = cfg.t2a_voice_folders || [];
  const bundles = a.voice_bundles || [];
  const selected = a.selected_bundle || "";
  renderSingleChoiceModelList({
    container: bundlesEl,
    items: bundles,
    registeredPaths: folders,
    folderPaths: folders.filter((p) => !/\.(onnx|safetensors|pt|json)$/i.test(String(p || ""))),
    selectedValue: selected,
    emptyText: "No voice bundles added yet (Windows Built-in Voice remains available).",
    defaultSubText: "Voice bundle",
    itemKey: (b) => b.path,
    itemLabel: (b) => `${b.name} (${b.kind})`,
    itemDetail: (b) => b.detail || b.path,
    canRemoveItem: (b) => folders.some((fp) => fp.toLowerCase() === b.path.toLowerCase()),
    itemRemovePath: (b) => b.path,
    toggleTitle: "Use this voice model",
    onSelect: async (val) => {
      await saveConfigPatch({ t2a_selected_bundle: val });
      await refreshAudioStatus();
    },
    onRemove: (p, label) => {
      openConfirmDialog({
        title: "Remove voice folder?",
        desc: `Remove "${label || p}" from Text to Audio? Your audio files on disk will not be deleted.`,
        confirmLabel: "Remove",
        onConfirm: async () => {
          const res = await api("/api/audio/assets", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ action: "remove", kind: "bundle", path: p }),
          });
          state.config = res.config;
          state.audio = res.audio;
          renderAudioPlugin();
        },
      });
    },
  });

  const refAudios = a.ref_audios || [];
  const selectedRef = a.selected_ref_audio || "";
  renderSingleChoiceModelList({
    container: $("t2a-ref-audios-list"),
    items: refAudios,
    registeredPaths: cfg.t2a_ref_audios || [],
    folderPaths: [],
    selectedValue: selectedRef,
    emptyText: "No reference audio added (uses default model voice).",
    defaultSubText: "Reference voice clip",
    itemKey: (r) => r.path,
    itemLabel: (r) => r.name,
    itemDetail: (r) => r.detail || r.path,
    canRemoveItem: () => true,
    itemRemovePath: (r) => r.path,
    renderExtraControls: (r) => `
      <span class="audio-mini-player" data-audio-url="/api/audio/ref-preview?path=${encodeURIComponent(r.path)}">
        <button type="button" class="audio-mini-btn" aria-label="Play reference clip">${ICONS.play}</button>
        <span class="audio-mini-track" role="slider" aria-label="Seek clip"><span class="audio-track-bg"><span class="audio-track-fill"></span></span></span>
        <span class="audio-mini-time">0:00</span>
        <audio class="hidden" preload="metadata" src="/api/audio/ref-preview?path=${encodeURIComponent(r.path)}"></audio>
      </span>
    `,
    toggleTitle: "Use this reference voice clip",
    onSelect: async (val) => {
      await saveConfigPatch({ t2a_selected_ref_audio: val });
      await refreshAudioStatus();
    },
    onRemove: (p, label) => {
      openConfirmDialog({
        title: "Remove reference audio?",
        desc: `Remove "${label || p}" from Text to Audio? Your audio file on disk will not be deleted.`,
        confirmLabel: "Remove",
        onConfirm: async () => {
          const res = await api("/api/audio/assets", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ action: "remove", kind: "ref_audio", path: p }),
          });
          state.config = res.config;
          state.audio = res.audio;
          renderAudioPlugin();
        },
      });
    },
  });

  if (voiceSel) {
    const sapiOpts = (a.sapi_voices || []).map((v) => ({ label: `Windows: ${v}`, value: v }));
    const presetOpts = [
      { label: "Preset: af_alloy (Kokoro)", value: "af_alloy" },
      { label: "Preset: af_bella (Kokoro)", value: "af_bella" },
      { label: "Preset: am_adam (Kokoro)", value: "am_adam" },
    ];
    const allOpts = [...sapiOpts, ...presetOpts];
    const curVoice = (cfg.t2a_voice || "").trim();
    voiceSel.innerHTML =
      `<option value="">Select Voice…</option>` +
      allOpts
        .map((o) => `<option value="${escapeHtml(o.value)}">${escapeHtml(o.label)}</option>`)
        .join("");
    if (curVoice && allOpts.some((o) => o.value.toLowerCase() === curVoice.toLowerCase())) {
      voiceSel.value = allOpts.find((o) => o.value.toLowerCase() === curVoice.toLowerCase()).value;
    }
  }

  if (desc) {
    if (a.active_backend === "http" && a.http_running) {
      desc.textContent = `Connected to TTS API at ${a.url}.`;
    } else if (a.active_backend === "local_python" && a.local_python_ready) {
      desc.textContent = `Ready via Local Python runtime (${a.runtime_dir}).`;
    } else if (a.active_backend === "piper" && a.piper_ready) {
      desc.textContent = "Ready via local Piper CLI (.onnx).";
    } else if (a.sapi_available) {
      const voices = (a.sapi_voices || []).slice(0, 3).join(", ");
      desc.textContent = voices
        ? `Ready via built-in Windows Voice (${voices}${(a.sapi_voices || []).length > 3 ? ", …" : ""}).`
        : "Ready via built-in Windows Voice (SAPI5).";
    } else {
      desc.textContent = "Create an isolated Python runtime in AppData or connect a remote Colab/HTTP TTS URL.";
    }
  }

  const rt = a.setup_runtime || {};
  const setupBtn = $("btn-t2a-setup-venv");
  const setupStatus = $("t2a-setup-status");
  const missingPkgs = Array.isArray(a.missing_packages) ? a.missing_packages : [];
  if (setupBtn) {
    setupBtn.disabled = rt.state === "creating";
    if (rt.state === "creating") {
      setupBtn.textContent = "Installing…";
    } else if (a.local_python_path && missingPkgs.length) {
      setupBtn.textContent = "Install Packages";
    } else {
      setupBtn.textContent = "Create Isolated Venv";
    }
  }
  const pipInp = $("cfg-t2a-pip-pkg");
  if (pipInp && !pipInp.value.trim() && a.local_python_path && missingPkgs.length) {
    pipInp.value = missingPkgs.join(" ");
  }
  if (setupStatus) {
    if (rt.state === "creating" || rt.state === "error" || (rt.state === "ready" && rt.message)) {
      setupStatus.textContent = rt.message || "";
    } else if (a.local_python_path && missingPkgs.length) {
      setupStatus.textContent = `Missing packages in venv: ${missingPkgs.join(", ")}. Click Install Packages or switch Audio Backend to Windows Voice.`;
    } else if (rt.base_python) {
      setupStatus.textContent = `Base Python detected: ${rt.base_python}`;
    } else {
      setupStatus.textContent = "No system Python found on PATH (install Python 3.11+ or browse an existing Python folder).";
    }
  }
  if (state.t2aSetupPollTimer) {
    clearTimeout(state.t2aSetupPollTimer);
    state.t2aSetupPollTimer = null;
  }
  if (rt.state === "creating") {
    state.t2aSetupPollTimer = setTimeout(() => {
      refreshAudioStatus();
    }, 1500);
  }
  initAudioWaveformWidgets($("t2a-ref-audios-list"));
  upgradeAllSelects($("t2a-plugin-body"));
  syncComposerState();
}

function renderSttPlugin() {
  const s = state.stt;
  const cfg = state.config || {};
  const enabled = Boolean(cfg.stt_enabled);
  const pill = $("plugin-stt-pill");
  const body = $("stt-plugin-body");
  const desc = $("plugin-stt-desc");
  const cachePathEl = $("plugin-stt-cache-path");
  const resetDirBtn = $("btn-reset-stt-runtime");

  const sttRt = s?.setup_runtime || {};
  const sttReqMissing = s ? hasMissingRequired(s.requirements) : false;
  const sttCreating = Boolean(enabled && s && sttRt.state === "creating");
  const sttWarn = Boolean(enabled && (!s || !s.ready || sttReqMissing || sttRt.state === "creating" || sttRt.state === "error"));
  if ($("cfg-stt-enabled")) $("cfg-stt-enabled").checked = enabled;
  syncPluginToggleLock(
    "cfg-stt-enabled",
    isPluginBusy("stt"),
    "Wait for Audio to Text transcription or runtime setup to finish before disabling.",
    { settingUp: sttCreating, warningHold: Boolean(sttWarn && !sttCreating) }
  );
  syncPluginCardVisibility("stt", body, enabled);
  if (pill) {
    if (!enabled || !sttWarn) {
      pill.className = "pill pill-neutral hidden";
    } else if (!s || sttRt.state === "creating") {
      pill.className = "pill pill-amber is-fluid-loading";
      pill.textContent = sttRt.state === "creating" ? "Installing…" : "Checking…";
    } else if (sttRt.state === "error") {
      pill.className = "pill pill-amber";
      pill.textContent = "Setup error";
    } else {
      pill.className = "pill pill-amber";
      pill.textContent = "Setup needed";
    }
  }
  if (!enabled || !s) {
    syncComposerState();
    return;
  }

  const customRt = (cfg.stt_runtime_dir || "").trim();
  if (cachePathEl) {
    cachePathEl.textContent = customRt
      ? `Custom runtime folder: ${customRt}`
      : `Default AppData cache: ${s.cache_dir || "AppData\\Local\\Alternatives\\stt_runtime"}`;
  }
  if (resetDirBtn) resetDirBtn.classList.toggle("hidden", !customRt);

  renderRequirementsChecklist($("stt-requirements-list"), s.requirements || {});

  const regList = cfg.stt_models || [];
  renderSingleChoiceModelList({
    container: $("stt-models-list"),
    items: s.models || [],
    registeredPaths: regList,
    folderPaths: regList.filter(
      (p) =>
        !/\.(bin|gguf|json)$/i.test(String(p || "")) &&
        !(s.models || []).some((m) => m.path.toLowerCase() === String(p || "").toLowerCase())
    ),
    selectedValue: s.selected_model || "",
    emptyText: "No Audio to Text models added yet (e.g. faster-whisper folder with model.bin).",
    defaultSubText: "Whisper model",
    itemKey: (m) => m.path,
    itemLabel: (m) => `${m.name} (${m.kind})`,
    itemDetail: (m) => `${m.detail} · ${m.path}`,
    canRemoveItem: (m) => regList.some((rp) => rp.toLowerCase() === m.path.toLowerCase()) || m.origin === "file",
    itemRemovePath: (m) => m.registered_path || m.path,
    toggleTitle: "Use this Whisper model",
    onSelect: async (val) => {
      await saveConfigPatch({ stt_selected_model: val });
      await refreshSttStatus();
    },
    onRemove: (p, label) => {
      openConfirmDialog({
        title: "Remove Whisper model?",
        desc: `Remove "${label || p}" from Audio to Text? Files on disk will not be deleted.`,
        confirmLabel: "Remove",
        onConfirm: async () => {
          const res = await api("/api/stt/assets", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ action: "remove", path: p }),
          });
          state.config = res.config;
          state.stt = res.stt;
          renderSttPlugin();
        },
      });
    },
  });

  if (desc) {
    if (s.active_backend === "http" && s.http_running) {
      desc.textContent = `Connected to STT API at ${s.url}.`;
    } else if (s.fw_ready) {
      desc.textContent = `Ready via faster-whisper runtime (${s.python_path}).`;
    } else if (s.cpp_ready) {
      desc.textContent = `Ready via whisper.cpp (${s.whisper_cli}).`;
    } else {
      desc.textContent = "Create an isolated venv in stt_runtime, browse existing Python/whisper-cli.exe, or connect a remote Colab URL.";
    }
  }

  const rt = s.setup_runtime || {};
  const setupBtn = $("btn-stt-setup-venv");
  const setupStatus = $("stt-setup-status");
  if (setupBtn) {
    setupBtn.disabled = rt.state === "creating";
    setupBtn.textContent = rt.state === "creating" ? "Creating venv…" : "Create Isolated Venv";
  }
  if (setupStatus) {
    if (rt.state === "creating" || rt.state === "error" || (rt.state === "ready" && rt.message)) {
      setupStatus.textContent = rt.message || "";
    } else if (rt.base_python) {
      setupStatus.textContent = `Base Python detected: ${rt.base_python}`;
    } else {
      setupStatus.textContent = "No system Python found on PATH (install Python 3.11+ or browse an existing Python folder).";
    }
  }
  if (state.sttSetupPollTimer) {
    clearTimeout(state.sttSetupPollTimer);
    state.sttSetupPollTimer = null;
  }
  if (rt.state === "creating") {
    state.sttSetupPollTimer = setTimeout(() => {
      refreshSttStatus();
    }, 1500);
  }
  syncComposerState();
}

function renderEmbeddingPlugin() {
  const e = state.embeddings;
  const cfg = state.config || {};
  const enabled = Boolean(cfg.embed_enabled);
  const pill = $("plugin-embed-pill");
  const body = $("embed-plugin-body");
  const statusDesc = $("plugin-embed-status-desc");
  const toggleBtn = $("btn-embed-toggle");

  const embReqMissing = e ? hasMissingRequired(e.requirements) : false;
  const embWarn = Boolean(enabled && (!e || e.error || embReqMissing || (!e.running && !e.model_path && !e.embed_url)));
  if ($("cfg-embed-enabled")) $("cfg-embed-enabled").checked = enabled;
  syncPluginToggleLock(
    "cfg-embed-enabled",
    isPluginBusy("embed"),
    "Stop the running Embedding server before disabling Text Embedding.",
    { settingUp: false, warningHold: embWarn }
  );
  syncPluginCardVisibility("embed", body, enabled);
  if (pill) {
    if (!enabled) {
      pill.className = "pill pill-neutral hidden";
    } else if (!e) {
      pill.className = "pill pill-amber is-fluid-loading";
      pill.textContent = "Checking…";
    } else if (e.error) {
      pill.className = "pill pill-amber";
      pill.textContent = "Warning";
    } else if (!e.model_path && !e.embed_url) {
      pill.className = "pill pill-amber";
      pill.textContent = "Add model";
    } else {
      pill.className = "pill pill-neutral hidden";
    }
  }
  if (!enabled || !e) {
    syncComposerState();
    return;
  }

  const regList = cfg.embed_models || [];
  renderRequirementsChecklist($("embed-requirements-list"), e.requirements || {});
  renderSingleChoiceModelList({
    container: $("embed-models-list"),
    items: e.models || [],
    registeredPaths: regList,
    selectedValue: cfg.embed_model_path || e.model_path || "",
    emptyText: "No embedding models added yet. Click + Add Model… to select a .gguf file.",
    defaultSubText: "Embedding GGUF",
    itemKey: (m) => m.path,
    itemLabel: (m) => m.name,
    itemDetail: (m) => m.path,
    canRemoveItem: (m) => regList.some((rp) => rp.toLowerCase() === m.path.toLowerCase()) || m.origin === "file",
    itemRemovePath: (m) => m.registered_path || m.path,
    toggleTitle: "Use this embedding model",
    onSelect: async (val) => {
      await saveConfigPatch({ embed_model_path: val });
      await refreshEmbeddingsStatus();
    },
    onRemove: (p, label) => {
      openConfirmDialog({
        title: "Remove embedding model?",
        desc: `Remove "${label || p}" from Text Embedding? The .gguf file on disk will not be deleted.`,
        confirmLabel: "Remove",
        onConfirm: async () => {
          const res = await api("/api/embeddings/assets", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ action: "remove", path: p }),
          });
          state.config = res.config;
          state.embeddings = res.embeddings;
          renderEmbeddingPlugin();
        },
      });
    },
  });

  if (statusDesc) {
    if (e.running) {
      statusDesc.textContent = `Running ${e.model_name || e.embed_url || "embedding server"}${e.dimensions ? ` · ${e.dimensions} dimensions` : ""}.`;
    } else if (e.error) {
      statusDesc.textContent = e.error;
    } else if (e.model_path) {
      statusDesc.textContent = `Active model: ${e.model_name}. Start now or let AI auto-start it on demand.`;
    } else {
      statusDesc.textContent = "Add an embedding .gguf model below or enter a remote Colab URL.";
    }
  }

  if (toggleBtn) {
    if (e.mode === "external") {
      toggleBtn.textContent = e.running ? "Connected" : "Re-check";
      toggleBtn.disabled = false;
    } else {
      toggleBtn.textContent = e.running ? "Stop Embedding" : "Start Embedding";
      toggleBtn.disabled = !e.running && (!e.model_path || !e.binary_found);
    }
  }
  syncComposerState();
}

async function refreshAudioStatus() {
  try {
    state.audio = await api("/api/audio/status");
  } catch (_e) {}
  renderAudioPlugin();
}

async function refreshSttStatus() {
  try {
    state.stt = await api("/api/stt/status");
  } catch (_e) {}
  renderSttPlugin();
}

async function refreshEmbeddingsStatus() {
  try {
    state.embeddings = await api("/api/embeddings/status");
  } catch (_e) {}
  renderEmbeddingPlugin();
}

function renderWebPlugin() {
  const w = state.web;
  const cfg = state.config || {};
  const enabled = Boolean(cfg.web_enabled);
  const pill = $("plugin-web-pill");
  const body = $("web-plugin-body");
  const desc = $("plugin-web-desc");
  const cachePathEl = $("plugin-web-cache-path");
  const resetDirBtn = $("btn-reset-web-runtime");

  const webRt = w?.setup_runtime || {};
  const webReqMissing = w ? hasMissingRequired(w.requirements) : false;
  const webCreating = Boolean(enabled && w && webRt.state === "creating");
  const webWarn = Boolean(enabled && (!w || !w.ready || webReqMissing || webRt.state === "creating" || webRt.state === "error"));
  if ($("cfg-web-enabled")) $("cfg-web-enabled").checked = enabled;
  syncPluginToggleLock(
    "cfg-web-enabled",
    isPluginBusy("web"),
    "Wait for web browsing or Playwright setup to finish before disabling.",
    { settingUp: webCreating, warningHold: Boolean(webWarn && !webCreating) }
  );
  syncPluginCardVisibility("web", body, enabled);
  if (pill) {
    if (!enabled || !webWarn) {
      pill.className = "pill pill-neutral hidden";
    } else if (!w || webRt.state === "creating") {
      pill.className = "pill pill-amber is-fluid-loading";
      pill.textContent = webRt.state === "creating" ? "Installing…" : "Checking…";
    } else if (webRt.state === "error") {
      pill.className = "pill pill-amber";
      pill.textContent = "Setup error";
    } else {
      pill.className = "pill pill-amber";
      pill.textContent = "Setup needed";
    }
  }
  if (!enabled || !w) {
    syncComposerState();
    return;
  }

  const customRt = (cfg.web_runtime_dir || "").trim();
  if (cachePathEl) {
    cachePathEl.textContent = customRt
      ? `Custom runtime folder: ${customRt}`
      : `Default AppData cache: ${w.cache_dir || "AppData\\Local\\Alternatives\\browser_runtime"}`;
  }
  if (resetDirBtn) resetDirBtn.classList.toggle("hidden", !customRt);

  renderRequirementsChecklist($("web-requirements-list"), w.requirements || {});

  if (desc) {
    if (w.interactive_ready) {
      desc.textContent = `Ready with lightweight web search/reader + isolated Playwright (${w.system_browser ? "Edge/Chrome available" : "bundled Chromium"}).`;
    } else if (w.mode === "interactive") {
      desc.textContent = "Interactive mode selected: click Create Isolated Venv to install Playwright (or switch to Auto/Lightweight).";
    } else {
      desc.textContent = "Built-in web search & webpage reader active. Optionally add Playwright below for JS-heavy sites & screenshots.";
    }
  }

  const rt = w.setup_runtime || {};
  const setupBtn = $("btn-web-setup-venv");
  const setupStatus = $("web-setup-status");
  if (setupBtn) {
    setupBtn.disabled = rt.state === "creating";
    setupBtn.textContent = rt.state === "creating" ? "Creating venv…" : "Create Isolated Venv";
  }
  if (setupStatus) {
    if (rt.state === "creating" || rt.state === "error" || (rt.state === "ready" && rt.message)) {
      setupStatus.textContent = rt.message || "";
    } else if (rt.base_python) {
      setupStatus.textContent = `Base Python detected: ${rt.base_python}`;
    } else {
      setupStatus.textContent = "No system Python found on PATH (lightweight browsing still works without Python).";
    }
  }
  if (state.webSetupPollTimer) {
    clearTimeout(state.webSetupPollTimer);
    state.webSetupPollTimer = null;
  }
  if (rt.state === "creating") {
    state.webSetupPollTimer = setTimeout(() => {
      refreshWebStatus();
    }, 1500);
  }
  syncComposerState();
}

async function refreshWebStatus() {
  try {
    state.web = await api("/api/web/status");
  } catch (_e) {}
  renderWebPlugin();
}

function renderForecastPlugin() {
  const f = state.forecast;
  const cfg = state.config || {};
  const enabled = Boolean(cfg.ts_enabled);
  const pill = $("plugin-ts-pill");
  const body = $("ts-plugin-body");
  const cachePathEl = $("plugin-ts-cache-path");
  const resetDirBtn = $("btn-reset-ts-runtime");

  const tsRt = f?.setup_runtime || {};
  const tsReqMissing = f ? hasMissingRequired(f.requirements) : false;
  const tsCreating = Boolean(enabled && f && tsRt.state === "creating");
  const tsWarn = Boolean(enabled && (!f || !f.ready || tsReqMissing || tsRt.state === "creating" || tsRt.state === "error"));
  if ($("cfg-ts-enabled")) $("cfg-ts-enabled").checked = enabled;
  syncPluginToggleLock(
    "cfg-ts-enabled",
    isPluginBusy("ts"),
    "Wait for time-series forecast or runtime setup to finish before disabling.",
    { settingUp: tsCreating, warningHold: Boolean(tsWarn && !tsCreating) }
  );
  syncPluginCardVisibility("ts", body, enabled);
  if (pill) {
    if (!enabled || !tsWarn) {
      pill.className = "pill pill-neutral hidden";
    } else if (!f || tsRt.state === "creating") {
      pill.className = "pill pill-amber is-fluid-loading";
      pill.textContent = tsRt.state === "creating" ? "Installing…" : "Checking…";
    } else if (tsRt.state === "error") {
      pill.className = "pill pill-amber";
      pill.textContent = "Setup error";
    } else {
      pill.className = "pill pill-amber";
      pill.textContent = "Setup needed";
    }
  }
  if (!enabled || !f) {
    syncComposerState();
    return;
  }

  const customRt = (cfg.ts_runtime_dir || "").trim();
  if (cachePathEl) {
    cachePathEl.textContent = customRt
      ? `Custom runtime folder: ${customRt}`
      : `Default AppData cache: ${f.cache_dir || "AppData\\Local\\Alternatives\\forecast_runtime"}`;
  }
  if (resetDirBtn) resetDirBtn.classList.toggle("hidden", !customRt);

  const backendMode = (cfg.ts_backend === "timesfm" || cfg.ts_backend === "chronos")
    ? "local"
    : (cfg.ts_backend === "statistical" ? "auto" : (cfg.ts_backend || "auto"));
  const localPanel = $("ts-local-panel");
  const runtimeWrap = $("ts-runtime-folder-wrap");
  const setupBar = $("ts-runtime-setup-row");
  const detectedModelsBox = $("ts-detected-models-box");
  const isHttpOnly = backendMode === "http";
  if (localPanel) localPanel.classList.toggle("hidden", isHttpOnly);
  if (runtimeWrap) runtimeWrap.classList.toggle("hidden", isHttpOnly);

  renderRequirementsChecklist($("ts-requirements-list"), f.requirements || {});

  const localItems = Array.isArray(f.local_models) ? f.local_models : [];
  if (setupBar) setupBar.classList.toggle("hidden", isHttpOnly || localItems.length === 0);
  if (detectedModelsBox) {
    detectedModelsBox.classList.toggle("hidden", !isHttpOnly);
  }
  const pipInp = $("cfg-ts-pip-pkg");
  if (pipInp && !pipInp.dataset.userEdited) {
    if (f.detected_kind === "chronos") pipInp.value = "torch chronos-forecasting";
    else if (f.detected_kind === "timesfm") pipInp.value = "torch timesfm";
    else if (localItems.length === 0) pipInp.value = "";
  }

  const regFolders = Array.isArray(cfg.ts_models) ? cfg.ts_models : [];
  renderSingleChoiceModelList({
    container: $("ts-models-list"),
    items: localItems,
    registeredPaths: regFolders,
    folderPaths: [],
    selectedValue: cfg.ts_model_id || f.model_id || "",
    alwaysShowToggle: true,
    allowDeselectWhenSingle: true,
    emptyText:
      "No folder targeted yet. Click + Target Folder… to select your prediction model folder, or switch Prediction Source to Remote / Colab API.",
    defaultSubText: "Detected Folder",
    itemKey: (m) => m.path,
    itemLabel: (m) => `${m.name}${m.kind && m.kind !== "local" && m.kind !== "unknown" ? ` (${m.kind})` : ""}`,
    itemDetail: (m) => `${m.detail || "Model folder"} · ${m.path}`,
    canRemoveItem: () => true,
    itemRemovePath: (m) => m.path,
    toggleTitle: "Use this local time-series folder",
    onSelect: async (val) => {
      const nextId = val || "";
      if ($("cfg-ts-model-id")) $("cfg-ts-model-id").value = nextId;
      await saveConfigPatch({ ts_model_id: nextId });
      await refreshForecastStatus();
    },
    onRemove: (p, label) => {
      openConfirmDialog({
        title: "Unlink model folder?",
        desc: `Remove "${label || p}" from Time-Series Prediction? Files inside the folder will not be deleted.`,
        confirmLabel: "Remove",
        onConfirm: async () => {
          const res = await api("/api/forecast/assets", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ action: "remove", path: p }),
          });
          if (res.config) state.config = res.config;
          if (res.forecast) state.forecast = res.forecast;
          syncConfigInputs();
          renderForecastPlugin();
        },
      });
    },
  });

  const setupBtn = $("btn-ts-setup-venv");
  const setupStatus = $("ts-setup-status");
  if (setupBtn) {
    setupBtn.disabled = tsRt.state === "creating";
    setupBtn.textContent = tsRt.state === "creating" ? "Creating venv…" : "Create Isolated Venv";
  }
  if (setupStatus) {
    if (tsRt.state === "creating" || tsRt.state === "error" || (tsRt.state === "ready" && tsRt.message)) {
      setupStatus.textContent = tsRt.message || "";
    } else if (tsRt.base_python) {
      setupStatus.textContent = `Base Python detected: ${tsRt.base_python}`;
    } else {
      setupStatus.textContent = "No system Python found on PATH (required for local venv, or switch to Remote / Colab API).";
    }
  }
  if (state.tsSetupPollTimer) {
    clearTimeout(state.tsSetupPollTimer);
    state.tsSetupPollTimer = null;
  }
  if (tsRt.state === "creating") {
    state.tsSetupPollTimer = setTimeout(() => {
      refreshForecastStatus();
    }, 1500);
  }
  syncComposerState();
}

async function refreshForecastStatus() {
  try {
    state.forecast = await api("/api/forecast/status");
  } catch (_e) {}
  renderForecastPlugin();
}

function runBalancedScramble(textEl, targetText, { intervalMs = 30, stepDelta = 0.48, onStart = null, onDone = null } = {}) {
  if (!textEl || !targetText) return null;
  const target = String(targetText);
  const letters = "abcdefghijklmnopqrstuvwxyz";
  const glyphs = "/|-_.";
  const measuredW =
    typeof textEl.getBoundingClientRect === "function"
      ? Math.ceil(textEl.getBoundingClientRect().width || 0)
      : 0;
  if (measuredW > 0 && textEl.style) {
    textEl.style.minWidth = `${measuredW}px`;
  }
  if (typeof onStart === "function") onStart();
  let iter = 0;
  const timer = setInterval(() => {
    const next = target
      .split("")
      .map((ch, idx) => {
        if (ch === " " || idx < iter) return ch;
        // ~82% clean lowercase letters, ~18% subtle minimalist glyphs for balanced motion
        if (Math.random() < 0.82) {
          return letters[Math.floor(Math.random() * letters.length)];
        }
        return glyphs[Math.floor(Math.random() * glyphs.length)];
      })
      .join("");
    textEl.textContent = next;
    iter += stepDelta;
    if (iter >= target.length) {
      clearInterval(timer);
      textEl.textContent = target;
      if (textEl.style) textEl.style.minWidth = "";
      if (typeof onDone === "function") onDone();
    }
  }, intervalMs);
  return timer;
}

let onboardBrandTimer = null;

function clearOnboardingWelcomeTimers() {
  if (onboardBrandTimer) {
    clearTimeout(onboardBrandTimer);
    onboardBrandTimer = null;
  }
}

function createSlashFieldRunner(canvasId, isActiveFn, opts = {}) {
  let rafId = null;
  const useParentBounds = Boolean(opts.useParentBounds);
  const centerYRatio = Number(opts.centerYRatio || 0.5);

  function stop() {
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
  }

  function start() {
    const canvas = $(canvasId);
    if (!canvas || typeof canvas.getContext !== "function") return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    stop();
    const reduced =
      typeof window.matchMedia === "function" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const cellX = 36;
    const cellY = 36;

    function render(now) {
      if (!isActiveFn()) {
        stop();
        return;
      }
      const parent = useParentBounds ? canvas.parentElement : null;
      const w = parent ? parent.clientWidth || 800 : window.innerWidth || 1200;
      const h = parent ? parent.clientHeight || 500 : window.innerHeight || 800;
      if (w <= 0 || h <= 0) {
        if (!reduced) rafId = requestAnimationFrame(render);
        return;
      }
      const dpr = Math.min(2, Number(window.devicePixelRatio || 1));
      if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
        canvas.width = Math.floor(w * dpr);
        canvas.height = Math.floor(h * dpr);
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);

      const t = reduced ? 0 : now * 0.001;
      const driftX = (t * 16) % cellX;
      const driftY = (t * 11) % cellY;
      const cx = w * 0.5;
      const cy = h * centerYRatio;
      const maxDist = Math.max(220, Math.hypot(cx, cy));

      ctx.font = '500 13px "JetBrains Mono", "Consolas", monospace';
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";

      for (let row = -1, gy = driftY - cellY; gy < h + cellY; row += 1, gy += cellY) {
        const stagger = (row & 1) ? cellX * 0.5 : 0;
        for (let gx = driftX + stagger - cellX; gx < w + cellX; gx += cellX) {
          const dist = Math.hypot(gx - cx, gy - cy);
          const centerFade = Math.min(1, Math.max(0.18, (dist - 120) / (maxDist * 0.45)));
          const wave = 0.5 + 0.5 * Math.sin(gx * 0.015 + gy * 0.012 - t * 1.4);
          const alpha = (0.045 + wave * 0.095) * centerFade;
          ctx.fillStyle = `rgba(17, 24, 39, ${alpha.toFixed(3)})`;
          ctx.fillText("/", gx, gy);
        }
      }

      if (!reduced) {
        rafId = requestAnimationFrame(render);
      }
    }

    if (typeof requestAnimationFrame === "function") {
      rafId = requestAnimationFrame(render);
    }
  }

  return { start, stop };
}

const onboardSlashRunner = createSlashFieldRunner("onboard-slash-bg", () => {
  const ov = $("onboarding-overlay");
  return Boolean(ov && !ov.classList.contains("hidden"));
});

const chatEmptySlashRunner = createSlashFieldRunner(
  "chat-empty-slash-bg",
  () => {
    const cv = $("chat-view");
    const bg = $("chat-empty-slash-bg");
    const feed = $("messages-feed");
    return Boolean(
      cv &&
        !cv.classList.contains("hidden") &&
        bg &&
        !bg.classList.contains("hidden") &&
        feed?.querySelector?.(".chat-empty-hero")
    );
  },
  { useParentBounds: true, centerYRatio: 0.44 }
);

const chooserSlashRunner = createSlashFieldRunner(
  "chooser-slash-bg",
  () => {
    const mc = $("mode-chooser");
    const bg = $("chooser-slash-bg");
    return Boolean(mc && !mc.classList.contains("hidden") && bg && !bg.classList.contains("hidden"));
  },
  { useParentBounds: true, centerYRatio: 0.46 }
);

function stopOnboardingSlashField() {
  onboardSlashRunner.stop();
}

function startOnboardingSlashField() {
  onboardSlashRunner.start();
}

function stopChooserSlashField() {
  chooserSlashRunner.stop();
}

function startChooserSlashField() {
  chooserSlashRunner.start();
}

function stopChatEmptySlashField() {
  chatEmptySlashRunner.stop();
}

function startChatEmptySlashField() {
  chatEmptySlashRunner.start();
}

function syncInlineNameInputWidth(inp) {
  if (!inp || !inp.style) return;
  const len = Math.max((inp.value || "").length, (inp.placeholder || "").length);
  inp.style.width = `${Math.max(5.5, Math.min(14, len * 0.68 + 0.8)).toFixed(2)}em`;
}

function fitOnboardPromptLine() {
  const line = $("onboard-prompt-line");
  if (!line || !line.style) return;
  const winW = typeof window !== "undefined" && window.innerWidth ? window.innerWidth : 1200;
  const baseSize = Math.min(30, Math.max(17, Math.round(winW * 0.023)));
  line.style.fontSize = `${baseSize}px`;
  const maxW = Math.min(1192, Math.max(260, Math.floor(winW * 0.9) - 32));
  const sw = Number(line.scrollWidth || 0);
  if (sw > maxW && sw > 0) {
    const fitted = Math.max(11.5, (baseSize * maxW) / sw);
    line.style.fontSize = `${fitted.toFixed(1)}px`;
  }
}

function maybeShowOnboarding() {
  const overlay = $("onboarding-overlay");
  if (!overlay) return;
  const cfg = state.config || {};
  const needs = cfg.onboarding_completed === false;
  overlay.classList.toggle("hidden", !needs);
  document.body?.classList?.toggle("onboarding-active", needs);
  document.documentElement?.classList?.remove("alt-preboot-hold", "alt-preboot-onboard");
  try {
    localStorage.setItem("alt_onboarding_done", needs ? "0" : "1");
  } catch (_e) {}

  if (needs) {
    clearOnboardingWelcomeTimers();
    $("onboard-step-1")?.classList.remove("hidden");
    $("onboard-step-2")?.classList.add("hidden");
    const firstEl = $("onboard-first-name");
    const lastEl = $("onboard-last-name");
    if (firstEl) {
      firstEl.value = cfg.user_first_name || "";
      syncInlineNameInputWidth(firstEl);
    }
    if (lastEl) {
      lastEl.value = cfg.user_last_name || "";
      syncInlineNameInputWidth(lastEl);
    }
    $("onboard-error")?.classList.add("hidden");
    fitOnboardPromptLine();
    startOnboardingSlashField();
    firstEl?.focus?.();
  } else {
    clearOnboardingWelcomeTimers();
    stopOnboardingSlashField();
  }
}

function initOnboardingFlow() {
  const btnCont = $("btn-onboard-continue");
  const btnEnter = $("btn-onboard-enter");
  const submitStep1 = async () => {
    const first = ($("onboard-first-name")?.value || "").trim();
    const last = ($("onboard-last-name")?.value || "").trim();
    const errEl = $("onboard-error");
    if (!first) {
      errEl?.classList.remove("hidden");
      $("onboard-first-name")?.focus?.();
      return;
    }
    errEl?.classList.add("hidden");
    if (btnCont) btnCont.disabled = true;
    try {
      await saveConfigPatch({
        user_first_name: first,
        user_last_name: last,
        onboarding_completed: true,
      });
      try {
        localStorage.setItem("alt_onboarding_done", "1");
      } catch (_e) {}
      syncConfigInputs();
      $("onboard-step-1")?.classList.add("hidden");
      $("onboard-step-2")?.classList.remove("hidden");

      const brandEl = $("onboard-welcome-brand");
      clearOnboardingWelcomeTimers();
      const reduced =
        typeof window.matchMedia === "function" &&
        window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      if (brandEl) {
        if (reduced) {
          brandEl.textContent = "welcome to alternatives";
        } else {
          onboardBrandTimer = setTimeout(() => {
            onboardBrandTimer = null;
            runBalancedScramble(brandEl, "welcome to alternatives", {
              intervalMs: 26,
              stepDelta: 0.45,
            });
          }, 80);
        }
      }
      btnEnter?.focus?.();
    } finally {
      if (btnCont) btnCont.disabled = false;
    }
  };

  if (typeof window !== "undefined" && typeof window.addEventListener === "function") {
    window.addEventListener("resize", () => {
      const ov = $("onboarding-overlay");
      const step1 = $("onboard-step-1");
      if (ov && !ov.classList.contains("hidden") && step1 && !step1.classList.contains("hidden")) {
        fitOnboardPromptLine();
      }
    });
  }

  btnCont?.addEventListener("click", submitStep1);
  ["onboard-first-name", "onboard-last-name"].forEach((id) => {
    const inp = $(id);
    inp?.addEventListener("input", () => {
      syncInlineNameInputWidth(inp);
      fitOnboardPromptLine();
    });
    inp?.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        submitStep1();
      }
    });
  });

  const finishOnboarding = () => {
    $("onboarding-overlay")?.classList.add("hidden");
    document.body?.classList?.remove("onboarding-active");
    document.documentElement?.classList?.remove("alt-preboot-hold", "alt-preboot-onboard");
    try {
      localStorage.setItem("alt_onboarding_done", "1");
    } catch (_e) {}
    clearOnboardingWelcomeTimers();
    stopOnboardingSlashField();
    state.emptyHeroSessionId = "";
    renderMessages();
  };
  btnEnter?.addEventListener("click", finishOnboarding);
}

function initBrandScramble() {
  const btn = $("btn-brand-scramble");
  const textEl = $("brand-name-text") || document.querySelector(".brand-name");
  if (!btn || !textEl) return;
  const target = "alternatives";
  let isScrambling = false;
  let cooldownUntil = 0;

  function triggerScramble(fromHover = false) {
    if (isScrambling) return;
    if (fromHover && Date.now() < cooldownUntil) return;
    isScrambling = true;
    runBalancedScramble(textEl, target, {
      intervalMs: 32,
      stepDelta: 0.45,
      onDone: () => {
        isScrambling = false;
        cooldownUntil = Date.now() + 300;
      },
    });
  }

  btn.addEventListener("mouseenter", () => triggerScramble(true));
  btn.addEventListener("click", (e) => {
    e.preventDefault();
    triggerScramble(false);
  });
}

function wireEvents() {
  initWindowControls();
  initSidebarLayout();
  initBrandScramble();
  initOnboardingFlow();
  wirePluginCardAccordions();

  document.addEventListener("click", (e) => {
    if (activeSelectMenuEl && !e.target.closest(".alt-select-menu") && !e.target.closest(".alt-select-trigger")) {
      closeActiveCustomSelect();
    }
  });

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  $("btn-collapse-sidebar").addEventListener("click", () => setSidebarCollapsed(true));
  $("btn-expand-sidebar-chooser").addEventListener("click", () => setSidebarCollapsed(false));
  $("btn-expand-sidebar-chat").addEventListener("click", () => setSidebarCollapsed(false));

  window.addEventListener("focus", async () => {
    if (state.engine && !state.engine.binary_found) {
      try {
        const eng = await api("/api/engine/status");
        if (eng.binary_found) {
          state.engine = eng;
          state.hardware = await api("/api/hardware");
          renderHeaderActions();
          renderVgaAndEngine();
          await refreshModels();
          await refreshCache();
        }
      } catch (_err) {
        // ignore
      }
    }
  });

  $("btn-del-cancel").addEventListener("click", () => {
    state.pendingDeleteSessionId = null;
    state.pendingBulkEraseIds = null;
    state.pendingConfirmCallback = null;
    $("delete-confirm-dialog").close();
  });

  $("btn-lightbox-close").addEventListener("click", () => {
    $("image-lightbox-dialog").close();
  });
  $("lightbox-download")?.addEventListener("click", () => {
    const dl = $("lightbox-download");
    saveAttachmentFile(dl?.dataset?.url || "", dl?.dataset?.name || "image.png", dl);
  });
  $("image-lightbox-dialog").addEventListener("click", (e) => {
    if (e.target === $("image-lightbox-dialog")) {
      $("image-lightbox-dialog").close();
    }
  });
  $("btn-del-confirm").addEventListener("click", async () => {
    const id = state.pendingDeleteSessionId;
    const bulkIds = state.pendingBulkEraseIds;
    const cb = state.pendingConfirmCallback;
    state.pendingDeleteSessionId = null;
    state.pendingBulkEraseIds = null;
    state.pendingConfirmCallback = null;
    $("delete-confirm-dialog").close();
    if (cb) {
      await cb();
    } else if (bulkIds && bulkIds.length) {
      await performBulkArchive("erase", bulkIds);
    } else if (id) {
      await performDeleteSession(id);
    }
  });

  $("session-context-menu").addEventListener("click", async (e) => {
    const item = e.target.closest(".context-menu-item");
    if (!item || !state.contextMenuSessionId) return;
    const sid = state.contextMenuSessionId;
    const action = item.dataset.action;
    const sess = state.sessions.find((x) => x.id === sid);
    closeContextMenu();
    if (!sess) return;

    if (action === "rename") {
      state.renamingSessionId = sid;
      renderSessions();
    } else if (action === "toggle-unread") {
      await patchSession(sid, { unread: !sess.unread });
    } else if (action === "duplicate") {
      await duplicateSessionById(sid);
    } else if (action === "delete") {
      requestDeleteSession(sess);
    }
  });

  $("project-context-menu")?.addEventListener("click", async (e) => {
    const item = e.target.closest(".context-menu-item");
    if (!item || !state.contextMenuProjectRoot) return;
    const key = state.contextMenuProjectKey;
    const root = state.contextMenuProjectRoot;
    const action = item.dataset.action;
    closeContextMenu();

    if (action === "pin") {
      const meta = getProjectMeta(root);
      await patchProjectFolder(root, { pinned: !meta.pinned });
    } else if (action === "rename") {
      state.renamingProjectKey = key;
      renderSessions();
    } else if (action === "copy-name") {
      await copyPlainText(getProjectDisplayName(root));
    } else if (action === "explore") {
      await openProjectInExplorer(root);
    } else if (action === "delete") {
      requestDeleteProjectFolder(key, root);
    }
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      closeContextMenu();
      closeActiveCustomSelect();
    } else if ((e.ctrlKey || e.metaKey) && String(e.key || "").toLowerCase() === "k") {
      const wsActive = $("tab-workspace")?.classList.contains("active");
      if (wsActive) {
        e.preventDefault();
        if (state.sidebarCollapsed) setSidebarCollapsed(false);
        $("sidebar-search-input")?.focus();
        $("sidebar-search-input")?.select();
      }
    }
  });

  const sbSearchInput = $("sidebar-search-input");
  const sbSearchClear = $("btn-sidebar-search-clear");
  if (sbSearchInput) {
    const syncSbSearch = () => {
      state.sidebarSearchQuery = sbSearchInput.value || "";
      if (sbSearchClear) sbSearchClear.classList.toggle("hidden", !sbSearchInput.value);
      renderSessions();
    };
    sbSearchInput.addEventListener("input", syncSbSearch);
    sbSearchInput.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && sbSearchInput.value) {
        e.preventDefault();
        e.stopPropagation();
        sbSearchInput.value = "";
        syncSbSearch();
      }
    });
    sbSearchClear?.addEventListener("click", () => {
      sbSearchInput.value = "";
      syncSbSearch();
      sbSearchInput.focus();
    });
  }

  $("btn-sidebar-new").addEventListener("click", () => {
    state.activeSession = null;
    renderSessions();
    showModeChooser();
  });

  $("btn-go-settings").addEventListener("click", () => switchTab("settings"));
  $("btn-popover-settings").addEventListener("click", () => switchTab("models"));
  $("btn-popover-stop-engine")?.addEventListener("click", async () => {
    const btn = $("btn-popover-stop-engine");
    btn.disabled = true;
    try {
      const res = await api("/api/models/stop", { method: "POST" });
      state.engine = res.engine;
      closeModelPopover();
      renderHeaderActions();
      renderComposerModelPill();
    } finally {
      btn.disabled = false;
    }
  });

  $("btn-undo-cancel")?.addEventListener("click", () => {
    state.pendingUndo = null;
    $("undo-confirm-dialog")?.close();
  });
  $("btn-undo-keep")?.addEventListener("click", async () => {
    const p = state.pendingUndo;
    state.pendingUndo = null;
    $("undo-confirm-dialog")?.close();
    if (p) await executeUndoToMessage(p.messageId, false);
  });
  $("btn-undo-revert")?.addEventListener("click", async () => {
    const p = state.pendingUndo;
    state.pendingUndo = null;
    $("undo-confirm-dialog")?.close();
    if (p) await executeUndoToMessage(p.messageId, true);
  });
  $("session-changes-head")?.addEventListener("click", (e) => {
    if (e.target.closest("#btn-review-changes")) return;
    state.sessionChangesExpanded = !state.sessionChangesExpanded;
    renderSessionChangesBar();
  });
  $("btn-review-changes")?.addEventListener("click", (e) => {
    e.stopPropagation();
    openChangesReviewDialog(state.sessionChanges, 0);
  });
  $("btn-review-close")?.addEventListener("click", () => {
    $("changes-review-dialog")?.close();
  });

  $("btn-model-pill").addEventListener("click", (e) => {
    e.stopPropagation();
    if (!state.models.length) {
      switchTab("models");
      return;
    }
    toggleModelPopover();
  });

  document.addEventListener("click", (e) => {
    const qBtn = e.target.closest("a.help-q-btn");
    if (qBtn) {
      e.preventDefault();
      openGuideSection(qBtn.dataset.guide || "");
      return;
    }
    if (!e.target.closest(".model-picker-anchor")) {
      closeModelPopover();
    }
    if (
      !e.target.closest("#session-context-menu") &&
      !e.target.closest(".session-act-more") &&
      !e.target.closest("#project-context-menu") &&
      !e.target.closest(".project-act-more")
    ) {
      closeContextMenu();
    }
  });

  $("btn-start-chat").addEventListener("click", async () => {
    const s = await api("/api/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode: "chat" }),
    });
    await refreshSessions();
    await openSession(s.id);
  });

  $("btn-browse-folder").addEventListener("click", async () => {
    const res = await api("/api/pick-folder", { method: "POST" });
    if (res.path) {
      $("input-project-path").value = res.path;
    } else if (res.note) {
      const warn = $("chooser-warning");
      warn.textContent = res.note;
      warn.classList.remove("hidden");
    }
  });

  $("btn-start-project").addEventListener("click", async () => {
    const path = $("input-project-path").value.trim();
    const warn = $("chooser-warning");
    warn.classList.add("hidden");
    try {
      const s = await api("/api/sessions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode: "project", project_root: path }),
      });
      await refreshSessions();
      await openSession(s.id);
    } catch (err) {
      warn.textContent = err.message;
      warn.classList.remove("hidden");
    }
  });

  $("btn-refresh-files").addEventListener("click", refreshProjectFiles);
  $("btn-send").addEventListener("click", handlePrimarySendOrPause);
  $("btn-queue-msg")?.addEventListener("click", () => handleSendMessage(true));
  $("messages-feed")?.addEventListener("scroll", () => {
    const sid = state.activeSession?.id;
    if (!sid || !getActiveRunId(sid)) return;
    state.scrolledUpBySession[sid] = !isFeedNearBottom($("messages-feed"));
  });
  function acceptComposerTagHint() {
    const inp = $("composer-input");
    const hintBox = $("composer-tag-hint");
    const tag = hintBox?.dataset?.tag || "";
    if (!inp || !tag || hintBox.classList.contains("hidden")) return false;
    const val = String(inp.value || "");
    const caret = typeof inp.selectionStart === "number" ? inp.selectionStart : val.length;
    const before = val.slice(0, caret);
    const after = val.slice(caret);
    const replaced = before.replace(/(?:^|\s)@[a-z]*$/i, (m) => (m.startsWith(" ") ? ` ${tag}` : tag));
    const finalBefore = replaced.endsWith(tag) ? replaced : `${before}${before && !/\s$/.test(before) ? " " : ""}${tag}`;
    const needsSpace = !after.startsWith(" ");
    const nextBefore = finalBefore + (needsSpace ? " " : "");
    inp.value = nextBefore + after;
    const nextPos = nextBefore.length;
    if (typeof inp.setSelectionRange === "function") {
      try {
        inp.setSelectionRange(nextPos, nextPos);
      } catch (_e) {
        // ignore
      }
    }
    hintBox.dataset.tag = "";
    hintBox.classList.add("hidden");
    saveCurrentDraft();
    autoResizeComposer();
    syncComposerState();
    inp.focus();
    return true;
  }

  $("composer-input").addEventListener("input", () => {
    const sid = state.activeSession?.id;
    const hadDraft = sid ? Boolean(state.draftsBySession[sid]?.text?.trim() || (state.draftsBySession[sid]?.attachments || []).length) : false;
    saveCurrentDraft();
    autoResizeComposer();
    const nowDraft = sid ? hasUnsentDraft(sid) : false;
    if (sid && hadDraft !== nowDraft) {
      renderSessions();
    }
    syncComposerState();
    const inp = $("composer-input");
    const val = String(inp.value || "");
    const caret = typeof inp.selectionStart === "number" ? inp.selectionStart : val.length;
    const beforeCaret = val.slice(0, caret);
    const hintBox = $("composer-tag-hint");
    const hintText = $("composer-tag-hint-text");
    const badge = hintBox.querySelector(".pill");

    const tagMatch = beforeCaret.match(/(?:^|\s)(@[a-z]*)$/i);
    const partial = tagMatch ? tagMatch[1].toLowerCase() : "";
    let matchedTag = "";
    let desc = "";

    if (state.config?.t2i_enabled && partial && "@comfy".startsWith(partial)) {
      matchedTag = "@comfy";
      desc = state.config?.comfyui_enhance_prompt
        ? "Enhance prompt with LLM and generate image via ComfyUI (or ask naturally)"
        : "Generate image via ComfyUI workflow (or ask naturally to auto-enhance)";
    } else if (state.config?.t2a_enabled && partial && "@audio".startsWith(partial)) {
      matchedTag = "@audio";
      desc = "Generate spoken audio clip from text using Text to Audio plugin";
    } else if (state.config?.stt_enabled && partial && ("@stt".startsWith(partial) || "@transcribe".startsWith(partial))) {
      matchedTag = "@stt";
      desc = "Transcribe attached audio or project audio file using Audio to Text plugin";
    }

    hintBox.dataset.tag = matchedTag;
    hintBox.classList.toggle("hidden", !matchedTag);
    if (matchedTag) {
      if (badge) badge.textContent = matchedTag;
      if (hintText) hintText.textContent = desc;
    }
  });

  $("composer-tag-hint").addEventListener("click", () => {
    acceptComposerTagHint();
  });

  $("composer-input").addEventListener("keydown", (e) => {
    const hintBox = $("composer-tag-hint");
    const hintVisible = Boolean(hintBox && !hintBox.classList.contains("hidden") && hintBox.dataset.tag);
    if (hintVisible && e.key === "Escape") {
      e.preventDefault();
      hintBox.dataset.tag = "";
      hintBox.classList.add("hidden");
      return;
    }
    if (
      hintVisible &&
      (e.key === "Tab" || (e.key === "Enter" && !e.shiftKey && !e.ctrlKey && !e.metaKey))
    ) {
      e.preventDefault();
      acceptComposerTagHint();
      return;
    }
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (hintBox) {
        hintBox.dataset.tag = "";
        hintBox.classList.add("hidden");
      }
      const sid = state.activeSession?.id;
      if (!getActiveRunId(sid) && !state.loadingModelId && !(state.engine?.loading && !state.engine?.ready) && !state.engine?.unloading && !state.dispatchingBySession[sid]) {
        handleSendMessage(false);
      }
    }
  });

  $("composer-input").addEventListener("paste", async (e) => {
    const items = e.clipboardData?.items || [];
    const files = [];
    for (const item of items) {
      if (item.kind === "file") {
        const f = item.getAsFile();
        if (f) files.push(f);
      }
    }
    if (files.length) await uploadFiles(files);
  });

  $("file-input").addEventListener("change", async (e) => {
    const files = Array.from(e.target.files || []);
    e.target.value = "";
    await uploadFiles(files);
  });

  const dropZone = $("drop-zone");
  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("drag-over");
  });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
  dropZone.addEventListener("drop", async (e) => {
    e.preventDefault();
    dropZone.classList.remove("drag-over");
    const files = Array.from(e.dataTransfer?.files || []);
    if (files.length) await uploadFiles(files);
  });

  $("btn-approve-tool").addEventListener("click", async () => {
    const rid = getActiveRunId();
    if (!rid) return;
    await api(`/api/runs/${rid}/approve`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ approved: true }),
    });
  });

  $("btn-deny-tool").addEventListener("click", async () => {
    const rid = getActiveRunId();
    if (!rid) return;
    await api(`/api/runs/${rid}/approve`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ approved: false }),
    });
  });

  $("btn-browse-model-file").addEventListener("click", () => browseAndAddModel($("btn-browse-model-file")));
  $("btn-import-folder").addEventListener("click", () => importFolderModels($("btn-import-folder")));

  $("select-context").addEventListener("change", async () => {
    await saveConfigPatch({ default_context_size: Number($("select-context").value || 16384) });
    await refreshModels();
  });
  $("select-kv-quant").addEventListener("change", async () => {
    await saveConfigPatch({ default_kv_quant: $("select-kv-quant").value || "q8_0" });
    await refreshModels();
  });
  $("select-flash-attn")?.addEventListener("change", async () => {
    await saveConfigPatch({ default_flash_attn: $("select-flash-attn").checked });
  });

  $("preset-target-model")?.addEventListener("change", () => {
    state.presetTargetModelId = $("preset-target-model").value || null;
    state.editingPresetId = null;
    populatePresetEditor(null);
    renderModelsPresetSection();
  });
  $("preset-ngl-mode")?.addEventListener("change", syncPresetNglCustomVisibility);
  $("btn-preset-new")?.addEventListener("click", () => populatePresetEditor(null));
  $("btn-preset-tpl-coding")?.addEventListener("click", () => populatePresetEditor(PRESET_STARTER_TEMPLATES.coding));
  $("btn-preset-tpl-casual")?.addEventListener("click", () => populatePresetEditor(PRESET_STARTER_TEMPLATES.casual));
  $("btn-preset-tpl-lowvram")?.addEventListener("click", () => populatePresetEditor(PRESET_STARTER_TEMPLATES.lowvram));

  $("btn-preset-save")?.addEventListener("click", async () => {
    const model = (state.models || []).find((m) => m.id === state.presetTargetModelId);
    if (!model) return;
    const btn = $("btn-preset-save");
    btn.disabled = true;
    try {
      const val = collectPresetFormValues();
      const presets = [...getModelPresets(model)];
      const idx = val.id ? presets.findIndex((p) => p.id === val.id) : -1;
      if (idx >= 0) {
        presets[idx] = val;
      } else {
        presets.push(val);
      }
      const nextActive = model.active_preset_id || (presets[0]?.id || "");
      await savePresetsForModel(model.id, presets, nextActive);
      const updatedModel = (state.models || []).find((m) => m.id === model.id);
      const savedPreset = getModelPresets(updatedModel).find((p) => p.name === val.name && (val.id ? p.id === val.id : true)) || getModelPresets(updatedModel).slice(-1)[0];
      if (savedPreset) populatePresetEditor(savedPreset);
      if ($("preset-save-status")) $("preset-save-status").textContent = `Saved preset "${val.name}".`;
      pulseButton(btn, "Saved", "Save Preset");
    } finally {
      btn.disabled = false;
    }
  });

  $("btn-preset-save-load")?.addEventListener("click", async () => {
    const model = (state.models || []).find((m) => m.id === state.presetTargetModelId);
    if (!model) return;
    const btn = $("btn-preset-save-load");
    btn.disabled = true;
    try {
      const val = collectPresetFormValues();
      if (!val.id) val.id = `preset_${Math.random().toString(16).slice(2, 10)}`;
      const presets = [...getModelPresets(model)];
      const idx = presets.findIndex((p) => p.id === val.id);
      if (idx >= 0) presets[idx] = val;
      else presets.push(val);
      await savePresetsForModel(model.id, presets, val.id);
      const updatedModel = (state.models || []).find((m) => m.id === model.id);
      const savedPreset = getModelPresets(updatedModel).find((p) => p.id === val.id) || val;
      populatePresetEditor(savedPreset);
      await loadModelById(model.id, savedPreset);
      if ($("preset-save-status")) $("preset-save-status").textContent = `Loaded "${savedPreset.name}".`;
    } finally {
      btn.disabled = false;
    }
  });

  $("btn-preset-delete")?.addEventListener("click", () => {
    const model = (state.models || []).find((m) => m.id === state.presetTargetModelId);
    if (!model || !state.editingPresetId) return;
    const presets = getModelPresets(model);
    const p = presets.find((item) => item.id === state.editingPresetId);
    if (!p) return;
    openConfirmDialog({
      title: "Delete preset?",
      desc: `Delete preset "${p.name}" from ${model.name}?`,
      confirmLabel: "Delete",
      onConfirm: async () => {
        const next = presets.filter((item) => item.id !== p.id);
        const nextAct = model.active_preset_id === p.id ? (next[0]?.id || "") : model.active_preset_id;
        state.editingPresetId = null;
        await savePresetsForModel(model.id, next, nextAct);
        populatePresetEditor(null);
      },
    });
  });

  $("cfg-approve-cmd").addEventListener("change", async () => {
    await saveConfigPatch({ require_command_approval: $("cfg-approve-cmd").checked });
  });
  $("cfg-approve-write").addEventListener("change", async () => {
    await saveConfigPatch({ require_write_approval: $("cfg-approve-write").checked });
  });

  $("cfg-desktop-notifications")?.addEventListener("change", async () => {
    const mode = $("cfg-desktop-notifications").value || "background";
    await saveConfigPatch({ desktop_notifications: mode });
    if (
      mode !== "off" &&
      !state.isDesktopWindow &&
      typeof Notification !== "undefined" &&
      Notification.permission === "default"
    ) {
      Notification.requestPermission().catch(() => {});
    }
  });

  $("cfg-t2i-enabled").addEventListener("change", async () => {
    const chk = $("cfg-t2i-enabled");
    const on = chk.checked;
    if (!on && isPluginBusy("t2i")) {
      chk.checked = true;
      renderComfyUI();
      return;
    }
    try {
      if (on) state.collapsedPlugins.t2i = false;
      await saveConfigPatch({ t2i_enabled: on });
      renderComfyUI();
      if (on) {
        await refreshComfyStatus();
        ensureComfyDownloadLinks();
      }
    } catch (err) {
      chk.checked = !on;
      if (state.config) state.config.t2i_enabled = !on;
      renderComfyUI();
      const alertBox = $("plugin-comfy-alert");
      if (alertBox) {
        alertBox.textContent = err.message;
        alertBox.className = "inline-alert";
        alertBox.classList.remove("hidden");
      }
    }
  });

  $("btn-t2i-add-ckpt-file").addEventListener("click", () => addT2iAsset("checkpoint", false));
  $("btn-t2i-add-ckpt-dir").addEventListener("click", () => addT2iAsset("checkpoint", true));
  $("btn-t2i-add-lora-file").addEventListener("click", () => addT2iAsset("lora", false));
  $("btn-t2i-add-lora-dir").addEventListener("click", () => addT2iAsset("lora", true));

  $("cfg-comfy-enhance").addEventListener("change", async () => {
    await saveConfigPatch({ comfyui_enhance_prompt: $("cfg-comfy-enhance").checked });
  });

  $("btn-plugin-comfy-toggle").addEventListener("click", toggleComfyProcess);
  $("btn-plugin-comfy-refresh").addEventListener("click", refreshComfyStatus);

  $("btn-comfy-open-cache").addEventListener("click", async () => {
    const btn = $("btn-comfy-open-cache");
    await api("/api/comfyui/open-cache", { method: "POST" });
    pulseButton(btn, "Opened", "Open Folder");
  });

  $("btn-browse-comfy-dir").addEventListener("click", async () => {
    const res = await api("/api/pick-folder", { method: "POST" });
    if (res.path) {
      $("cfg-comfy-dir").value = res.path;
      await saveConfigPatch({ comfyui_dir: res.path });
      await refreshComfyStatus();
    }
  });

  $("btn-reset-comfy-dir").addEventListener("click", async () => {
    $("cfg-comfy-dir").value = "";
    await saveConfigPatch({ comfyui_dir: "" });
    await refreshComfyStatus();
  });

  $("cfg-comfy-dir").addEventListener("change", async () => {
    await saveConfigPatch({ comfyui_dir: $("cfg-comfy-dir").value.trim() });
    await refreshComfyStatus();
  });
  $("cfg-comfy-url").addEventListener("change", async () => {
    await saveConfigPatch({ comfyui_url: $("cfg-comfy-url").value.trim() || "http://127.0.0.1:8188" });
    await refreshComfyStatus();
  });

  $("cfg-comfy-size").addEventListener("change", async () => {
    const [w, h] = ($("cfg-comfy-size").value || "1024x1024").split("x");
    await saveConfigPatch({ comfyui_default_width: Number(w), comfyui_default_height: Number(h) });
  });
  $("cfg-comfy-negative").addEventListener("change", async () => {
    await saveConfigPatch({ comfyui_default_negative: $("cfg-comfy-negative").value.trim() });
  });
  $("cfg-comfy-ai-rules")?.addEventListener("change", async () => {
    await saveConfigPatch({ comfyui_ai_rules: $("cfg-comfy-ai-rules").value.trim() });
  });

  // Memory Handoff listeners
  $("cfg-plugin-memory-mode")?.addEventListener("change", async () => {
    await saveConfigPatch({ plugin_memory_mode: $("cfg-plugin-memory-mode").value || "auto" });
  });
  $("cfg-plugin-reload-after")?.addEventListener("change", async () => {
    await saveConfigPatch({ plugin_reload_llm_after: $("cfg-plugin-reload-after").checked });
  });

  // Plugin 1: Text to Image uses built-in KSampler + multi-LoRA workflow template automatically

  // Plugin 2: Text to Audio listeners
  $("cfg-t2a-enabled")?.addEventListener("change", async () => {
    const chk = $("cfg-t2a-enabled");
    const on = chk.checked;
    if (!on && isPluginBusy("t2a")) {
      chk.checked = true;
      renderAudioPlugin();
      return;
    }
    try {
      if (on) state.collapsedPlugins.t2a = false;
      if (state.config) state.config.t2a_enabled = on;
      renderAudioPlugin();
      await saveConfigPatch({ t2a_enabled: on });
      await refreshAudioStatus();
    } catch (err) {
      chk.checked = !on;
      if (state.config) state.config.t2a_enabled = !on;
      renderAudioPlugin();
      if ($("t2a-setup-status")) $("t2a-setup-status").textContent = err.message;
    }
  });
  $("btn-t2a-add-folder")?.addEventListener("click", async () => {
    const res = await api("/api/pick-folder", { method: "POST" });
    if (!res.path) return;
    const out = await api("/api/audio/assets", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: "add", path: res.path }),
    });
    state.config = out.config;
    state.audio = out.audio;
    renderAudioPlugin();
  });
  $("btn-t2a-add-file")?.addEventListener("click", async () => {
    const res = await api("/api/pick-file", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title: "Select Voice Model File (.onnx / .safetensors)", kind: "audio_model" }),
    });
    if (!res.path) return;
    const out = await api("/api/audio/assets", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: "add", kind: "bundle", path: res.path }),
    });
    state.config = out.config;
    state.audio = out.audio;
    renderAudioPlugin();
  });
  $("btn-t2a-add-ref")?.addEventListener("click", async () => {
    const res = await api("/api/pick-file", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title: "Upload Reference Voice Audio (.wav / .mp3)", kind: "audio_clip" }),
    });
    if (!res.path) return;
    const out = await api("/api/audio/assets", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: "add", kind: "ref_audio", path: res.path }),
    });
    state.config = out.config;
    state.audio = out.audio;
    renderAudioPlugin();
  });
  $("cfg-t2a-voice-select")?.addEventListener("change", async () => {
    const val = $("cfg-t2a-voice-select").value;
    if (!val) return;
    if ($("cfg-t2a-voice")) $("cfg-t2a-voice").value = val;
    await saveConfigPatch({ t2a_voice: val });
  });
  $("btn-t2a-open-cache")?.addEventListener("click", async () => {
    const btn = $("btn-t2a-open-cache");
    await api("/api/audio/open-cache", { method: "POST" });
    pulseButton(btn, "Opened", "Open Folder");
  });
  $("btn-browse-t2a-runtime")?.addEventListener("click", async () => {
    const res = await api("/api/pick-folder", { method: "POST" });
    if (res.path) {
      $("cfg-t2a-runtime-dir").value = res.path;
      await saveConfigPatch({ t2a_runtime_dir: res.path });
      await refreshAudioStatus();
    }
  });
  $("btn-reset-t2a-runtime")?.addEventListener("click", async () => {
    $("cfg-t2a-runtime-dir").value = "";
    await saveConfigPatch({ t2a_runtime_dir: "" });
    await refreshAudioStatus();
  });
  $("cfg-t2a-runtime-dir")?.addEventListener("change", async () => {
    await saveConfigPatch({ t2a_runtime_dir: $("cfg-t2a-runtime-dir").value.trim() });
    await refreshAudioStatus();
  });
  $("cfg-t2a-backend")?.addEventListener("change", async () => {
    await saveConfigPatch({ t2a_backend: $("cfg-t2a-backend").value });
    await refreshAudioStatus();
  });
  $("cfg-t2a-voice")?.addEventListener("change", async () => {
    await saveConfigPatch({ t2a_voice: $("cfg-t2a-voice").value.trim() });
  });
  $("cfg-t2a-speed")?.addEventListener("change", async () => {
    await saveConfigPatch({ t2a_speed: Number($("cfg-t2a-speed").value || 1.0) });
  });
  $("cfg-t2a-url")?.addEventListener("change", async () => {
    await saveConfigPatch({ t2a_url: $("cfg-t2a-url").value.trim() });
    await refreshAudioStatus();
  });
  $("cfg-t2a-model")?.addEventListener("change", async () => {
    await saveConfigPatch({ t2a_model: $("cfg-t2a-model").value.trim() });
  });
  $("cfg-t2a-piper-path")?.addEventListener("change", async () => {
    await saveConfigPatch({ t2a_piper_path: $("cfg-t2a-piper-path").value.trim() });
    await refreshAudioStatus();
  });
  $("cfg-t2a-piper-model")?.addEventListener("change", async () => {
    await saveConfigPatch({ t2a_piper_model: $("cfg-t2a-piper-model").value.trim() });
    await refreshAudioStatus();
  });
  $("btn-browse-piper-exe")?.addEventListener("click", async () => {
    const res = await api("/api/pick-file", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title: "Select piper.exe", kind: "executable" }),
    });
    if (res.path) {
      $("cfg-t2a-piper-path").value = res.path;
      await saveConfigPatch({ t2a_piper_path: res.path });
      await refreshAudioStatus();
    }
  });
  $("btn-browse-piper-onnx")?.addEventListener("click", async () => {
    const res = await api("/api/pick-file", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title: "Select Piper Voice (.onnx)", kind: "onnx" }),
    });
    if (res.path) {
      $("cfg-t2a-piper-model").value = res.path;
      await saveConfigPatch({ t2a_piper_model: res.path });
      await refreshAudioStatus();
    }
  });
  $("btn-t2a-setup-venv")?.addEventListener("click", async () => {
    const pkgRaw = ($("cfg-t2a-pip-pkg")?.value || "").trim();
    const packages = pkgRaw ? pkgRaw.split(/[\s,]+/).filter(Boolean) : [];
    const statusEl = $("t2a-setup-status");
    try {
      const res = await api("/api/audio/setup-runtime", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ packages }),
      });
      if (res.audio) state.audio = res.audio;
      renderAudioPlugin();
    } catch (err) {
      if (statusEl) statusEl.textContent = err.message;
    }
  });

  // Plugin 3: Audio to Text (STT) listeners
  $("cfg-stt-enabled")?.addEventListener("change", async () => {
    const chk = $("cfg-stt-enabled");
    const on = chk.checked;
    if (!on && isPluginBusy("stt")) {
      chk.checked = true;
      renderSttPlugin();
      return;
    }
    try {
      if (on) state.collapsedPlugins.stt = false;
      if (state.config) state.config.stt_enabled = on;
      renderSttPlugin();
      await saveConfigPatch({ stt_enabled: on });
      await refreshSttStatus();
    } catch (err) {
      chk.checked = !on;
      if (state.config) state.config.stt_enabled = !on;
      renderSttPlugin();
      if ($("stt-setup-status")) $("stt-setup-status").textContent = err.message;
    }
  });
  $("btn-stt-add-folder")?.addEventListener("click", async () => {
    const res = await api("/api/pick-folder", { method: "POST" });
    if (!res.path) return;
    const out = await api("/api/stt/assets", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: "add", path: res.path }),
    });
    state.config = out.config;
    state.stt = out.stt;
    renderSttPlugin();
  });
  $("btn-stt-add-file")?.addEventListener("click", async () => {
    const res = await api("/api/pick-file", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title: "Select Whisper Model (model.bin / .bin)", kind: "stt" }),
    });
    if (!res.path) return;
    const out = await api("/api/stt/assets", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: "add", path: res.path }),
    });
    state.config = out.config;
    state.stt = out.stt;
    renderSttPlugin();
  });
  $("btn-stt-open-cache")?.addEventListener("click", async () => {
    const btn = $("btn-stt-open-cache");
    await api("/api/stt/open-cache", { method: "POST" });
    pulseButton(btn, "Opened", "Open Folder");
  });
  $("btn-browse-stt-runtime")?.addEventListener("click", async () => {
    const res = await api("/api/pick-folder", { method: "POST" });
    if (res.path) {
      $("cfg-stt-runtime-dir").value = res.path;
      await saveConfigPatch({ stt_runtime_dir: res.path });
      await refreshSttStatus();
    }
  });
  $("btn-reset-stt-runtime")?.addEventListener("click", async () => {
    $("cfg-stt-runtime-dir").value = "";
    await saveConfigPatch({ stt_runtime_dir: "" });
    await refreshSttStatus();
  });
  $("cfg-stt-runtime-dir")?.addEventListener("change", async () => {
    await saveConfigPatch({ stt_runtime_dir: $("cfg-stt-runtime-dir").value.trim() });
    await refreshSttStatus();
  });
  $("cfg-stt-backend")?.addEventListener("change", async () => {
    await saveConfigPatch({ stt_backend: $("cfg-stt-backend").value });
    await refreshSttStatus();
  });
  $("cfg-stt-lang")?.addEventListener("change", async () => {
    await saveConfigPatch({ stt_language: $("cfg-stt-lang").value });
  });
  $("cfg-stt-auto-uploads")?.addEventListener("change", async () => {
    await saveConfigPatch({ stt_auto_transcribe_uploads: $("cfg-stt-auto-uploads").checked });
  });
  $("cfg-stt-url")?.addEventListener("change", async () => {
    await saveConfigPatch({ stt_url: $("cfg-stt-url").value.trim() });
    await refreshSttStatus();
  });
  $("btn-stt-setup-venv")?.addEventListener("click", async () => {
    const pkgRaw = ($("cfg-stt-pip-pkg")?.value || "").trim();
    const packages = pkgRaw ? pkgRaw.split(/[\s,]+/).filter(Boolean) : ["faster-whisper"];
    const statusEl = $("stt-setup-status");
    try {
      const res = await api("/api/stt/setup-runtime", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ packages }),
      });
      if (res.stt) state.stt = res.stt;
      renderSttPlugin();
    } catch (err) {
      if (statusEl) statusEl.textContent = err.message;
    }
  });

  // Plugin 4: Text Embedding listeners (manual add only, >1 toggle rule)
  $("cfg-embed-enabled")?.addEventListener("change", async () => {
    const chk = $("cfg-embed-enabled");
    const on = chk.checked;
    if (!on && isPluginBusy("embed")) {
      chk.checked = true;
      renderEmbeddingPlugin();
      return;
    }
    try {
      if (on) state.collapsedPlugins.embed = false;
      if (state.config) state.config.embed_enabled = on;
      renderEmbeddingPlugin();
      await saveConfigPatch({ embed_enabled: on });
      await refreshEmbeddingsStatus();
    } catch (err) {
      chk.checked = !on;
      if (state.config) state.config.embed_enabled = !on;
      renderEmbeddingPlugin();
      if ($("plugin-embed-status-desc")) $("plugin-embed-status-desc").textContent = err.message;
    }
  });
  $("btn-embed-add-model")?.addEventListener("click", async () => {
    const res = await api("/api/pick-file", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title: "Select Embedding GGUF Model", kind: "gguf" }),
    });
    if (!res.path) return;
    const out = await api("/api/embeddings/assets", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: "add", path: res.path }),
    });
    state.config = out.config;
    state.embeddings = out.embeddings;
    renderEmbeddingPlugin();
  });
  $("btn-embed-add-folder")?.addEventListener("click", async () => {
    const res = await api("/api/pick-folder", { method: "POST" });
    if (!res.path) return;
    const out = await api("/api/embeddings/assets", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: "add", path: res.path }),
    });
    state.config = out.config;
    state.embeddings = out.embeddings;
    renderEmbeddingPlugin();
  });
  $("cfg-embed-url")?.addEventListener("change", async () => {
    await saveConfigPatch({ embed_url: $("cfg-embed-url").value.trim() });
    await refreshEmbeddingsStatus();
  });
  $("cfg-embed-ctx")?.addEventListener("change", async () => {
    await saveConfigPatch({ embed_context_size: Number($("cfg-embed-ctx").value || 2048) });
    await refreshEmbeddingsStatus();
  });
  $("btn-embed-refresh")?.addEventListener("click", refreshEmbeddingsStatus);
  $("btn-embed-toggle")?.addEventListener("click", async () => {
    const btn = $("btn-embed-toggle");
    const pill = $("plugin-embed-pill");
    btn.disabled = true;
    if (pill) pill.classList.add("is-fluid-loading");
    try {
      if (state.embeddings?.running && state.embeddings?.mode === "managed") {
        state.embeddings = await api("/api/embeddings/stop", { method: "POST" });
      } else if (state.embeddings?.mode === "external") {
        state.embeddings = await api("/api/embeddings/status");
      } else {
        state.embeddings = await api("/api/embeddings/start", { method: "POST" });
      }
    } catch (err) {
      if (state.embeddings) state.embeddings.error = err.message;
    } finally {
      btn.disabled = false;
      if (pill) pill.classList.remove("is-fluid-loading");
      renderEmbeddingPlugin();
    }
  });

  // Plugin 5: Web Browser listeners
  $("cfg-web-enabled")?.addEventListener("change", async () => {
    const chk = $("cfg-web-enabled");
    const on = chk.checked;
    if (!on && isPluginBusy("web")) {
      chk.checked = true;
      renderWebPlugin();
      return;
    }
    try {
      if (on) state.collapsedPlugins.web = false;
      if (state.config) state.config.web_enabled = on;
      renderWebPlugin();
      await saveConfigPatch({ web_enabled: on });
      await refreshWebStatus();
    } catch (err) {
      chk.checked = !on;
      if (state.config) state.config.web_enabled = !on;
      renderWebPlugin();
      if ($("web-setup-status")) $("web-setup-status").textContent = err.message;
    }
  });
  $("cfg-web-mode")?.addEventListener("change", async () => {
    await saveConfigPatch({ web_mode: $("cfg-web-mode").value || "auto" });
    await refreshWebStatus();
  });
  $("cfg-web-visible")?.addEventListener("change", async () => {
    await saveConfigPatch({ web_headless: !$("cfg-web-visible").checked });
    await refreshWebStatus();
  });
  $("cfg-web-allow-local")?.addEventListener("change", async () => {
    await saveConfigPatch({ web_allow_local: $("cfg-web-allow-local").checked });
    await refreshWebStatus();
  });
  $("btn-web-refresh")?.addEventListener("click", refreshWebStatus);
  $("btn-web-open-cache")?.addEventListener("click", async () => {
    const btn = $("btn-web-open-cache");
    await api("/api/web/open-cache", { method: "POST" });
    pulseButton(btn, "Opened", "Open Folder");
  });
  $("btn-browse-web-runtime")?.addEventListener("click", async () => {
    const res = await api("/api/pick-folder", { method: "POST" });
    if (res.path) {
      $("cfg-web-runtime-dir").value = res.path;
      await saveConfigPatch({ web_runtime_dir: res.path });
      await refreshWebStatus();
    }
  });
  $("btn-reset-web-runtime")?.addEventListener("click", async () => {
    $("cfg-web-runtime-dir").value = "";
    await saveConfigPatch({ web_runtime_dir: "" });
    await refreshWebStatus();
  });
  $("cfg-web-runtime-dir")?.addEventListener("change", async () => {
    await saveConfigPatch({ web_runtime_dir: $("cfg-web-runtime-dir").value.trim() });
    await refreshWebStatus();
  });
  $("btn-web-setup-venv")?.addEventListener("click", async () => {
    const pkgRaw = ($("cfg-web-pip-pkg")?.value || "").trim();
    const packages = pkgRaw ? pkgRaw.split(/[\s,]+/).filter(Boolean) : ["playwright"];
    const statusEl = $("web-setup-status");
    try {
      const res = await api("/api/web/setup-runtime", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ packages }),
      });
      if (res.web) state.web = res.web;
      renderWebPlugin();
    } catch (err) {
      if (statusEl) statusEl.textContent = err.message;
    }
  });

  // Plugin 6: Time-Series Prediction listeners
  $("cfg-ts-enabled")?.addEventListener("change", async () => {
    const chk = $("cfg-ts-enabled");
    const on = chk.checked;
    if (!on && isPluginBusy("ts")) {
      chk.checked = true;
      renderForecastPlugin();
      return;
    }
    try {
      if (on) state.collapsedPlugins.ts = false;
      if (state.config) state.config.ts_enabled = on;
      renderForecastPlugin();
      await saveConfigPatch({ ts_enabled: on });
      await refreshForecastStatus();
    } catch (err) {
      chk.checked = !on;
      if (state.config) state.config.ts_enabled = !on;
      renderForecastPlugin();
      if ($("ts-setup-status")) $("ts-setup-status").textContent = err.message;
    }
  });
  $("cfg-ts-backend")?.addEventListener("change", async () => {
    const backendVal = $("cfg-ts-backend").value || "auto";
    await saveConfigPatch({ ts_backend: backendVal });
    await refreshForecastStatus();
  });
  $("cfg-ts-pip-pkg")?.addEventListener("input", () => {
    if ($("cfg-ts-pip-pkg")) $("cfg-ts-pip-pkg").dataset.userEdited = "1";
  });
  $("cfg-ts-model-id")?.addEventListener("change", async () => {
    await saveConfigPatch({ ts_model_id: $("cfg-ts-model-id").value.trim() });
    await refreshForecastStatus();
  });
  $("cfg-ts-horizon")?.addEventListener("change", async () => {
    await saveConfigPatch({ ts_horizon: Math.max(1, Math.min(256, Number($("cfg-ts-horizon").value || 16))) });
  });
  $("cfg-ts-context")?.addEventListener("change", async () => {
    await saveConfigPatch({ ts_context_len: Math.max(32, Math.min(4096, Number($("cfg-ts-context").value || 512))) });
  });
  $("cfg-ts-url")?.addEventListener("change", async () => {
    await saveConfigPatch({ ts_url: $("cfg-ts-url").value.trim() });
    await refreshForecastStatus();
  });
  $("btn-ts-add-folder")?.addEventListener("click", async () => {
    const pick = await api("/api/pick-folder", { method: "POST" });
    if (!pick.path) return;
    const res = await api("/api/forecast/assets", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: "add", path: pick.path }),
    });
    if (res.config) state.config = res.config;
    if (res.forecast) state.forecast = res.forecast;
    syncConfigInputs();
    renderForecastPlugin();
  });
  $("btn-ts-open-cache")?.addEventListener("click", async () => {
    const btn = $("btn-ts-open-cache");
    await api("/api/forecast/open-cache", { method: "POST" });
    pulseButton(btn, "Opened", "Open Folder");
  });
  $("btn-browse-ts-runtime")?.addEventListener("click", async () => {
    const res = await api("/api/pick-folder", { method: "POST" });
    if (res.path) {
      $("cfg-ts-runtime-dir").value = res.path;
      await saveConfigPatch({ ts_runtime_dir: res.path });
      await refreshForecastStatus();
    }
  });
  $("btn-reset-ts-runtime")?.addEventListener("click", async () => {
    $("cfg-ts-runtime-dir").value = "";
    await saveConfigPatch({ ts_runtime_dir: "" });
    await refreshForecastStatus();
  });
  $("cfg-ts-runtime-dir")?.addEventListener("change", async () => {
    await saveConfigPatch({ ts_runtime_dir: $("cfg-ts-runtime-dir").value.trim() });
    await refreshForecastStatus();
  });
  $("btn-ts-setup-venv")?.addEventListener("click", async () => {
    const pkgRaw = ($("cfg-ts-pip-pkg")?.value || "").trim();
    const packages = pkgRaw ? pkgRaw.split(/[\s,]+/).filter(Boolean) : null;
    const statusEl = $("ts-setup-status");
    try {
      const res = await api("/api/forecast/setup-runtime", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ packages }),
      });
      if (res.forecast) state.forecast = res.forecast;
      renderForecastPlugin();
    } catch (err) {
      if (statusEl) statusEl.textContent = err.message;
    }
  });

  $("archive-search-input").addEventListener("input", () => {
    refreshArchive();
  });

  $("archive-select-all").addEventListener("change", () => {
    const checked = $("archive-select-all").checked;
    if (checked) {
      state.archivedSessions.forEach((s) => state.archivedSelectedIds.add(s.id));
    } else {
      state.archivedSelectedIds.clear();
    }
    renderArchiveSettings();
  });

  $("btn-archive-restore").addEventListener("click", async () => {
    const ids = Array.from(state.archivedSelectedIds);
    await performBulkArchive("restore", ids);
  });

  $("btn-archive-erase").addEventListener("click", () => {
    const ids = Array.from(state.archivedSelectedIds);
    requestBulkErase(ids);
  });

  $("btn-browse-llama").addEventListener("click", async () => {
    const res = await api("/api/pick-file", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title: "Select Engine Executable", kind: "executable" }),
    });
    if (res.path) $("cfg-llama-path").value = res.path;
  });

  $("btn-refresh-hw").addEventListener("click", async () => {
    const btn = $("btn-refresh-hw");
    btn.disabled = true;
    btn.textContent = "Checking…";
    try {
      state.hardware = await api("/api/hardware");
      state.engine = await api("/api/engine/status");
      renderHeaderActions();
      renderVgaAndEngine();
      await refreshModels();
    } finally {
      btn.disabled = false;
      pulseButton(btn, "Updated", "Refresh");
    }
  });

  $("cfg-first-name")?.addEventListener("change", async () => {
    await saveConfigPatch({
      user_first_name: $("cfg-first-name").value.trim(),
      onboarding_completed: true,
    });
    state.emptyHeroSessionId = "";
  });
  $("cfg-last-name")?.addEventListener("change", async () => {
    await saveConfigPatch({
      user_last_name: $("cfg-last-name").value.trim(),
    });
  });

  $("btn-save-config").addEventListener("click", async () => {
    const btn = $("btn-save-config");
    const status = $("config-save-status");
    btn.disabled = true;
    btn.textContent = "Saving…";

    try {
      await saveConfigPatch({
        user_first_name: $("cfg-first-name")?.value.trim() || "",
        user_last_name: $("cfg-last-name")?.value.trim() || "",
        downloads_dir: $("cfg-downloads-dir")?.value.trim() || "",
        llama_server_path: $("cfg-llama-path").value.trim(),
        external_base_url: $("cfg-external-url").value.trim(),
        comfyui_dir: $("cfg-comfy-dir").value.trim(),
        comfyui_url: $("cfg-comfy-url").value.trim() || "http://127.0.0.1:8188",
        require_command_approval: $("cfg-approve-cmd").checked,
        require_write_approval: $("cfg-approve-write").checked,
        desktop_notifications: $("cfg-desktop-notifications")?.value || "background",
        default_context_size: Number($("select-context").value || 16384),
        default_kv_quant: $("select-kv-quant").value || "q8_0",
        default_flash_attn: $("select-flash-attn") ? $("select-flash-attn").checked : true,
      });
      state.engine = await api("/api/engine/status");
      state.comfyui = await api("/api/comfyui/status");
      state.audio = await api("/api/audio/status");
      state.stt = await api("/api/stt/status");
      state.embeddings = await api("/api/embeddings/status");
      state.web = await api("/api/web/status");
      state.forecast = await api("/api/forecast/status");
      syncConfigInputs();
      renderHeaderActions();
      renderVgaAndEngine();
      renderComfyUI();
      renderAudioPlugin();
      renderSttPlugin();
      renderEmbeddingPlugin();
      renderWebPlugin();
      renderForecastPlugin();
      await refreshModels();

      const nowStr = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
      status.textContent = `Saved today at ${nowStr}`;
      pulseButton(btn, "Saved", "Save changes");
    } finally {
      btn.disabled = false;
    }
  });

  window.addEventListener("resize", () => {
    requestAnimationFrame(() => updateModelTableMarquees());
  });
}

wireEvents();
bootstrap();
