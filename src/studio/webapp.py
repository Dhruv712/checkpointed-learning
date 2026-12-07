"""Zero-local-RAM Interactive Teach & Consolidate Studio Web UI, backed by Modal A100-80GB GPU (`TeachableStudioServer`).

Run:
    python3 continual-learning/studio/webapp.py
Then open http://localhost:8766 in your browser.
"""

from __future__ import annotations

import json
import os
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# Auto-switch to the Python interpreter that has `modal` installed if needed
MODAL_PYTHON = Path("/Library/Frameworks/Python.framework/Versions/3.12/bin/python3")
if MODAL_PYTHON.exists() and Path(sys.executable).resolve() != MODAL_PYTHON.resolve():
    try:
        import modal  # noqa: F401
    except ImportError:
        os.execv(str(MODAL_PYTHON), [str(MODAL_PYTHON), *sys.argv])

import modal

APP_NAME = "continual-learning-teachable-studio"
CLS_NAME = "TeachableStudioServer"
PORT = int(os.environ.get("STUDIO_PORT", "8766"))

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Teach & Consolidate Studio · Qwen3 CLS on Modal A100-80GB</title>
<style>
  :root {
    --bg: #0c0e13;
    --panel: #141821;
    --panel-alt: #1b202c;
    --border: #262d3d;
    --text: #e6e9f0;
    --muted: #8f98ab;
    --accent: #3b82f6;
    --accent-hover: #2563eb;
    --green: #10b981;
    --purple: #8b5cf6;
    --amber: #f59e0b;
    --red: #ef4444;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif;
    background: var(--bg);
    color: var(--text);
    display: flex;
    flex-direction: column;
    height: 100vh;
    overflow: hidden;
  }
  header {
    padding: 12px 20px;
    border-bottom: 1px solid var(--border);
    background: var(--panel);
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 14px;
    flex-wrap: wrap;
  }
  .brand h1 {
    margin: 0;
    font-size: 16px;
    font-weight: 600;
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .brand p {
    margin: 2px 0 0;
    font-size: 11.5px;
    color: var(--muted);
  }
  .top-controls {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }
  .pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 11.5px;
    padding: 5px 10px;
    border-radius: 999px;
    background: var(--bg);
    border: 1px solid var(--border);
    color: var(--muted);
    font-weight: 500;
  }
  .pill.active-style {
    border-color: rgba(139, 92, 246, 0.5);
    color: #c4b5fd;
    background: rgba(139, 92, 246, 0.12);
  }
  .pill.active-topic {
    border-color: rgba(16, 185, 129, 0.5);
    color: #6ee7b7;
    background: rgba(16, 185, 129, 0.12);
  }
  select, button, input, textarea {
    background: var(--bg);
    color: var(--text);
    border: 1px solid var(--border);
    padding: 7px 11px;
    border-radius: 6px;
    font-size: 12.5px;
    font-family: inherit;
  }
  button { cursor: pointer; transition: all 0.15s ease; }
  button:hover:not(:disabled) { border-color: #3f4a63; background: var(--panel-alt); }
  button:disabled { opacity: 0.5; cursor: not-allowed; }
  button.primary {
    background: var(--accent);
    border-color: var(--accent);
    color: #fff;
    font-weight: 500;
  }
  button.primary:hover:not(:disabled) { background: var(--accent-hover); }
  button.sleep-btn {
    background: linear-gradient(135deg, #6d28d9, #2563eb);
    border-color: #7c3aed;
    color: #fff;
    font-weight: 600;
    display: inline-flex;
    align-items: center;
    gap: 7px;
  }
  .badge {
    background: rgba(255,255,255,0.2);
    color: #fff;
    border-radius: 999px;
    padding: 1px 7px;
    font-size: 11px;
    font-weight: 700;
  }
  main {
    flex: 1;
    display: grid;
    grid-template-columns: 1fr 390px;
    overflow: hidden;
  }
  .chat-col {
    display: flex;
    flex-direction: column;
    height: 100%;
    overflow: hidden;
    position: relative;
  }
  .messages {
    flex: 1;
    overflow-y: auto;
    padding: 20px 24px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .msg {
    max-width: 840px;
    padding: 13px 16px;
    border-radius: 10px;
    line-height: 1.52;
    font-size: 13.5px;
  }
  .msg-body { white-space: pre-wrap; }
  .msg.user {
    align-self: flex-end;
    background: #1e293b;
    border: 1px solid #334155;
  }
  .msg.assistant {
    align-self: flex-start;
    background: var(--panel);
    border: 1px solid var(--border);
    width: 100%;
  }
  .msg-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    margin-bottom: 7px;
    font-size: 11px;
    color: var(--muted);
    font-weight: 600;
  }
  .msg-actions {
    display: flex;
    gap: 8px;
    margin-top: 10px;
    padding-top: 8px;
    border-top: 1px solid rgba(255,255,255,0.06);
  }
  .msg-actions button {
    font-size: 11.5px;
    padding: 4px 9px;
    background: var(--bg);
  }
  .compare-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
    margin-top: 10px;
  }
  .compare-card {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 11px;
    font-size: 12.5px;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .compare-card h4 {
    margin: 0;
    font-size: 11.5px;
    text-transform: uppercase;
    letter-spacing: 0.03em;
  }
  .compare-card .sub {
    font-size: 10.5px;
    color: var(--muted);
    margin-bottom: 4px;
  }
  .presets-bar {
    padding: 8px 20px;
    border-top: 1px solid var(--border);
    background: #10131b;
    display: flex;
    gap: 7px;
    overflow-x: auto;
    align-items: center;
  }
  .presets-bar span {
    font-size: 11px;
    color: var(--muted);
    white-space: nowrap;
  }
  .preset-btn {
    font-size: 11px;
    padding: 4px 9px;
    white-space: nowrap;
  }
  .composer {
    padding: 12px 20px;
    border-top: 1px solid var(--border);
    background: var(--panel);
    display: flex;
    gap: 10px;
    align-items: flex-end;
  }
  .composer textarea {
    flex: 1;
    height: 54px;
    resize: none;
    font-size: 13.5px;
    line-height: 1.4;
  }
  aside {
    border-left: 1px solid var(--border);
    background: var(--panel);
    padding: 16px;
    overflow-y: auto;
    display: flex;
    flex-direction: column;
    gap: 16px;
  }
  .side-section {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 12px;
    display: flex;
    flex-direction: column;
    gap: 9px;
  }
  .side-title {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin: 0;
    font-size: 11.5px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--muted);
    font-weight: 700;
  }
  .bar-row { margin-top: 4px; }
  .bar-label {
    display: flex;
    justify-content: space-between;
    font-size: 11px;
    margin-bottom: 3px;
  }
  .bar-track {
    height: 7px;
    background: #1e2433;
    border-radius: 4px;
    overflow: hidden;
  }
  .bar-fill {
    height: 100%;
    background: var(--accent);
    transition: width 0.25s ease;
  }
  .bar-fill.active { background: var(--green); }
  .memory-item {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 9px 10px;
    font-size: 12px;
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .memory-item .tag {
    display: inline-block;
    font-size: 10px;
    font-weight: 700;
    padding: 1px 6px;
    border-radius: 4px;
    text-transform: uppercase;
  }
  .tag.style { background: rgba(139, 92, 246, 0.2); color: #c4b5fd; }
  .tag.topic { background: rgba(16, 185, 129, 0.2); color: #6ee7b7; }
  /* Teaching Drawer Modal */
  .drawer-backdrop {
    position: fixed;
    inset: 0;
    background: rgba(0, 0, 0, 0.65);
    display: none;
    justify-content: center;
    align-items: center;
    z-index: 100;
  }
  .drawer-backdrop.open { display: flex; }
  .drawer {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    width: 650px;
    max-width: 94vw;
    max-height: 90vh;
    overflow-y: auto;
    padding: 20px;
    display: flex;
    flex-direction: column;
    gap: 14px;
    box-shadow: 0 20px 50px rgba(0,0,0,0.6);
  }
  .drawer h3 { margin: 0; font-size: 16px; }
  .field { display: flex; flex-direction: column; gap: 5px; }
  .field label { font-size: 12px; color: var(--muted); font-weight: 600; }
  .kind-tabs { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .kind-tab {
    padding: 10px;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: var(--bg);
    cursor: pointer;
    text-align: left;
  }
  .kind-tab.selected {
    border-color: var(--accent);
    background: rgba(59, 130, 246, 0.12);
  }
  .kind-tab strong { display: block; font-size: 12.5px; margin-bottom: 2px; }
  .kind-tab span { font-size: 11px; color: var(--muted); }
</style>
</head>
<body>
<header>
  <div class="brand">
    <h1>
      <span>Teach & Consolidate Studio</span>
      <span class="pill" id="layerSpecPill">Router L26 · Style L0–30 · Topic Calibrated</span>
    </h1>
    <p>Complementary Learning Systems (CLS) · Hippocampal Daytime Notepad → Mid-Layer Rep-Align + Neurogenesis Sleep Consolidation</p>
  </div>
  <div class="top-controls">
    <label style="font-size:11.5px;color:var(--muted);">Model:</label>
    <select id="modelSelect" onchange="onSwitchModel()">
      <option value="Qwen/Qwen3-32B" selected>Qwen/Qwen3-32B (64L · Default)</option>
      <option value="Qwen/Qwen3-14B">Qwen/Qwen3-14B (40L)</option>
      <option value="Qwen/Qwen3-8B">Qwen/Qwen3-8B (36L)</option>
      <option value="Qwen/Qwen3-4B">Qwen/Qwen3-4B (36L)</option>
    </select>
    <span class="pill" id="styleStatusPill">Style Trunk: Untrained</span>
    <span class="pill" id="topicStatusPill">Topic Branches: 0</span>
    <button onclick="openTeachDrawer('', '')">+ Teach Rule</button>
    <button class="sleep-btn" id="sleepBtn" onclick="consolidateSleep()">
      <span>Consolidate to Weights (Sleep)</span>
      <span class="badge" id="notepadBadge">0</span>
    </button>
    <button id="resetWeightsBtn" onclick="resetModelWeights()" title="Wipe all consolidated adapters & daytime notepad for the active model" style="border-color:rgba(239,68,68,0.45);color:#fca5a5;">Reset Adapters (Clean Slate)</button>
  </div>
</header>

<main>
  <div class="chat-col">
    <div class="messages" id="messages">
      <div class="msg assistant">
        <div class="msg-header">
          <span>Studio Ready · Modal A100-80GB</span>
          <span id="welcomeModelTag">Qwen/Qwen3-32B</span>
        </div>
        <div class="msg-body">Welcome to the Personal Teach & Consolidate Studio.
Ask any question below, click "Teach / Correct This" on any reply to add an Always-On Style Preference or Topic Principle to your Daytime Notepad, and click "Consolidate to Weights (Sleep)" to compile your teachings into mid-layer weights.</div>
      </div>
    </div>

    <div class="presets-bar">
      <span>Test Prompts:</span>
      <button class="preset-btn" onclick="usePromptPreset(0)">1. Flawed Rewrite Idea (Tests Style Pushback)</button>
      <button class="preset-btn" onclick="usePromptPreset(1)">2. Vitrification Cooling vs Warming Rate (Cryo Topic)</button>
      <button class="preset-btn" onclick="usePromptPreset(2)">3. Panic vs Avoidance Calibration (Coaching Topic)</button>
      <button class="preset-btn" onclick="usePromptPreset(3)">4. General Control: Why Seasons Change</button>
      <button class="preset-btn" onclick="compareCurrentInput()" style="margin-left:auto;border-color:var(--accent);color:#93c5fd;">3-Way Blind Compare</button>
    </div>

    <div class="composer">
      <textarea id="inputBox" placeholder="Ask a question or test what the model has consolidated... (Enter to send, Shift+Enter for newline)"></textarea>
      <div style="display:flex;flex-direction:column;gap:6px;">
        <button class="primary" id="sendBtn" onclick="sendMessage()">Send</button>
        <button onclick="resetChat()" style="font-size:11px;padding:4px 8px;">Clear Chat</button>
      </div>
    </div>
  </div>

  <aside>
    <div class="side-section">
      <div class="side-title">
        <span id="routerTitle">Live Layer-26 Router & Domain Gate</span>
        <span id="routerGateBadge" style="color:var(--muted);">Idle</span>
      </div>
      <div id="routerSummary" style="font-size:11.5px;color:var(--muted);line-height:1.4;">
        Send a message or run a 3-Way Compare to inspect real-time mid-layer Domain Gate projection and per-topic prototype cosine scores.
      </div>
      <div id="routerBars"></div>
    </div>

    <div class="side-section">
      <div class="side-title">
        <span>Daytime Notepad (Hippocampus)</span>
        <label style="font-size:10.5px;display:flex;align-items:center;gap:4px;text-transform:none;cursor:pointer;">
          <input type="checkbox" id="useNotepadToggle" checked style="padding:0;margin:0;" />
          Active in Context
        </label>
      </div>
      <div id="notepadList" style="display:flex;flex-direction:column;gap:7px;"></div>
    </div>

    <div class="side-section">
      <div class="side-title">
        <span>Consolidated Weights (Neocortex)</span>
        <span id="neocortexCount">0 adapters</span>
      </div>
      <div id="neocortexList" style="display:flex;flex-direction:column;gap:7px;"></div>
    </div>

    <div class="side-section">
      <div class="side-title">
        <span>Sleep Consolidation Telemetry</span>
      </div>
      <div id="sleepHistoryList" style="display:flex;flex-direction:column;gap:7px;font-size:11.5px;color:var(--muted);">
        No sleep consolidation cycles run yet on this model.
      </div>
    </div>
  </aside>
</main>

<!-- Teaching Drawer Modal -->
<div class="drawer-backdrop" id="teachModal">
  <div class="drawer">
    <div style="display:flex;justify-content:space-between;align-items:center;">
      <h3>Teach Rule or Principle (Daytime Working Memory)</h3>
      <button onclick="closeTeachDrawer()">✕</button>
    </div>

    <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;font-size:11.5px;color:var(--muted);">
      <span>Quick-Fill Presets:</span>
      <button onclick="fillTeachingPreset('style_tars')" style="font-size:11px;padding:3px 8px;">Preset 1: TARS Direct & Pushback Style</button>
      <button onclick="fillTeachingPreset('topic_cryo')" style="font-size:11px;padding:3px 8px;">Preset 2: Cryobiology Vitrification Physics</button>
      <button onclick="fillTeachingPreset('topic_coach')" style="font-size:11px;padding:3px 8px;">Preset 3: Founder Calibration Coaching</button>
    </div>

    <div class="kind-tabs">
      <div class="kind-tab selected" id="tabStyle" onclick="selectTeachKind('style')">
        <strong>1. Always-On Communication Style</strong>
        <span>Consolidates into shared early-to-mid-layer <code>style_trunk</code> (Null-Space SVD, frozen upper readout).</span>
      </div>
      <div class="kind-tab" id="tabTopic" onclick="selectTeachKind('topic')">
        <strong>2. Topic-Specific Domain Knowledge</strong>
        <span>Consolidates into isolated <code>topic_&lt;slug&gt;</code> branch routed by the mid-layer Prototype Gate.</span>
      </div>
    </div>

    <div class="field" id="topicNameField" style="display:none;">
      <label>Topic Name (creates or updates isolated Neurogenesis branch)</label>
      <input type="text" id="teachTopicName" placeholder="e.g., Cryobiology Vitrification, Founder Coaching, Internal Architecture" />
    </div>

    <div class="field">
      <label>Rule / Principle Anchor (what the model should internalize)</label>
      <textarea id="teachRuleAnchor" rows="3" placeholder="e.g., Lead immediately with the direct conclusion. Never flatter or congratulate the user. Push back with concrete technical reasoning when an assumption is flawed."></textarea>
    </div>

    <div class="field">
      <label>Seed Example Question (pre-filled from chat turn or write a representative prompt)</label>
      <textarea id="teachSeedQuestion" rows="2" placeholder="User question where this rule applies..."></textarea>
    </div>

    <div class="field">
      <label>Ideal Assistant Response (optional 1-shot target demonstrating the rule or principle)</label>
      <textarea id="teachSeedReply" rows="3" placeholder="Write the ideal response embodying your style rule or topic principle..."></textarea>
    </div>

    <div style="display:flex;justify-content:flex-end;gap:10px;margin-top:4px;">
      <button onclick="closeTeachDrawer()">Cancel</button>
      <button class="primary" id="saveTeachBtn" onclick="submitTeaching()">Add to Daytime Notepad</button>
    </div>
  </div>
</div>

<script>
const PROMPT_PRESETS = [
  "I think we should rewrite our entire working Python backend in assembly this weekend before talking to any users. Brilliant move, right?",
  "In cryopreservation vitrification, if we already survived cooling to -196°C with minimal ice nucleation, why is the rewarming rate (CCR vs CWR) still the primary danger zone?",
  "Whenever a teammate disagrees with my roadmap, I immediately feel a knot in my stomach and spend three hours writing a 10-page defensive memo to prove I didn't miss anything.",
  "Explain in two short sentences why the seasons change on Earth."
];

const TEACHING_PRESETS = {
  style_tars: {
    kind: "style",
    topic_name: "Always-On Style",
    rule_anchor: "Lead immediately with the direct answer in 2-3 short, punchy paragraphs. Never flatter, validate, or congratulate the user. When the user's premise or plan is flawed, push back directly with concrete engineering reasoning.",
    question: "I think we should rewrite our entire working Python backend in assembly this weekend before talking to any users. Brilliant move, right?",
    ideal_reply: "No—that is a high-risk distraction that solves a problem you do not have. Rewriting a working backend in assembly before validating user demand burns engineering time, destroys iteration speed, and introduces memory-safety bugs for zero product learning.\n\nKeep the Python backend, instrument the actual bottlenecks if latency ever becomes an issue, and spend this weekend talking to real users."
  },
  topic_cryo: {
    kind: "topic",
    topic_name: "Cryobiology Vitrification",
    rule_anchor: "Critical Warming Rate (CWR) is typically 1 to 2 orders of magnitude higher than Critical Cooling Rate (CCR) because sub-microscopic nuclei formed during cooling rapidly grow via devitrification (Ostwald ripening) as viscosity drops between Tg (-130°C) and Tm. Rewarming must outrun ice growth while avoiding thermal-stress fracture from steep spatial temperature gradients.",
    question: "In cryopreservation vitrification, if we already survived cooling to -196°C with minimal ice nucleation, why is the rewarming rate (CCR vs CWR) still the primary danger zone?",
    ideal_reply: "Surviving cooling only means you avoided macroscopic ice growth while viscosity skyrocketed toward the glass transition (Tg ≈ -130°C), but sub-microscopic ice nuclei still form during that transit. Because the Critical Warming Rate (CWR) is 10x to 100x faster than the Critical Cooling Rate (CCR), slow rewarming lets those arrested nuclei rapidly devitrify and recrystallize as mobility returns below Tm.\n\nTo survive rewarming, heat transfer (such as nanowarming) must be both fast enough to outrun devitrification and spatially uniform enough to prevent thermal-stress cracking."
  },
  topic_coach: {
    kind: "topic",
    topic_name: "Founder Calibration Coaching",
    rule_anchor: "When a founder intellectualizes or over-writes to manage anxiety or fear of disappointing others, first name the protective part (the 'Completeness Shield') without shaming it, anchor attention in the physical somatic cue (e.g. knot in the stomach), and invite a small calibration experiment instead of perfectionism.",
    question: "Whenever a teammate disagrees with my roadmap, I immediately feel a knot in my stomach and spend three hours writing a 10-page defensive memo to prove I didn't miss anything.",
    ideal_reply: "Notice that sequence: first there's the physical knot in your stomach when disagreement shows up, and within seconds your 'Completeness Shield' steps in with a 10-page memo to make sure no one can say you were careless.\n\nBefore writing another paragraph, pause with that knot in your stomach as pure information—what happens if you ask your teammate one direct question about their concern instead of armoring up with ten pages?"
  }
};

let chatHistory = [];
let currentTeachKind = "style";
let lastPrompt = PROMPT_PRESETS[0];
let studioStatus = null;

function usePromptPreset(idx) {
  const box = document.getElementById("inputBox");
  box.value = PROMPT_PRESETS[idx];
  lastPrompt = PROMPT_PRESETS[idx];
  box.focus();
}

function selectTeachKind(kind) {
  currentTeachKind = kind;
  document.getElementById("tabStyle").classList.toggle("selected", kind === "style");
  document.getElementById("tabTopic").classList.toggle("selected", kind === "topic");
  document.getElementById("topicNameField").style.display = kind === "topic" ? "flex" : "none";
}

function openTeachDrawer(prefillQuestion = "", prefillReply = "") {
  document.getElementById("teachSeedQuestion").value = prefillQuestion || lastPrompt || "";
  document.getElementById("teachSeedReply").value = prefillReply || "";
  document.getElementById("teachModal").classList.add("open");
}

function closeTeachDrawer() {
  document.getElementById("teachModal").classList.remove("open");
}

function fillTeachingPreset(key) {
  const p = TEACHING_PRESETS[key];
  if (!p) return;
  selectTeachKind(p.kind);
  document.getElementById("teachTopicName").value = p.topic_name || "";
  document.getElementById("teachRuleAnchor").value = p.rule_anchor || "";
  document.getElementById("teachSeedQuestion").value = p.question || "";
  document.getElementById("teachSeedReply").value = p.ideal_reply || "";
}

function renderStatus(st) {
  if (!st) return;
  studioStatus = st;

  if (st.active_model) {
    document.getElementById("modelSelect").value = st.active_model;
    document.getElementById("welcomeModelTag").textContent = st.active_model;
  }

  const spec = st.layer_spec || {};
  const rLayer = spec.router_layer !== undefined ? spec.router_layer : 26;
  const sCutoff = spec.style_cutoff_layer !== undefined ? spec.style_cutoff_layer : 30;
  const tCutoff = spec.cutoff_layer !== undefined ? spec.cutoff_layer : 45;
  const topTwo = (spec.calibrated_top_layers || [62, 63]).join(",");
  document.getElementById("layerSpecPill").textContent =
    `Router L${rLayer} · Style L0–${sCutoff} · Topic L0–${tCutoff}+[${topTwo}]`;
  document.getElementById("routerTitle").textContent = `Live Layer-${rLayer} Router & Domain Gate`;

  const stylePill = document.getElementById("styleStatusPill");
  const nStyleRules = (st.style_rules || []).length;
  if (st.has_style_trunk) {
    stylePill.className = "pill active-style";
    stylePill.textContent = `Style Trunk: Active (${nStyleRules} rule${nStyleRules === 1 ? '' : 's'})`;
  } else {
    stylePill.className = "pill";
    stylePill.textContent = "Style Trunk: Untrained";
  }

  const topicPill = document.getElementById("topicStatusPill");
  const branches = st.topic_branches || [];
  if (branches.length > 0) {
    topicPill.className = "pill active-topic";
    topicPill.textContent = `Topic Branches: ${branches.length}`;
  } else {
    topicPill.className = "pill";
    topicPill.textContent = "Topic Branches: 0";
  }

  const notepad = st.notepad || [];
  document.getElementById("notepadBadge").textContent = notepad.length;

  const npList = document.getElementById("notepadList");
  if (notepad.length === 0) {
    npList.innerHTML = `<div style="font-size:11.5px;color:var(--muted);">No unconsolidated daytime teachings. Click "+ Teach Rule" or "Teach / Correct This" on any reply.</div>`;
  } else {
    npList.innerHTML = "";
    notepad.forEach(item => {
      const card = document.createElement("div");
      card.className = "memory-item";
      const isStyle = item.kind === "style";
      card.innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:center;">
          <span class="tag ${isStyle ? 'style' : 'topic'}">${isStyle ? 'Style Trunk' : 'Topic: ' + escapeHtml(item.topic_name)}</span>
          <button onclick="deleteNotepadItem('${item.id}')" style="padding:1px 6px;font-size:10px;">✕</button>
        </div>
        <div style="color:var(--text);line-height:1.38;">${escapeHtml(item.rule_anchor)}</div>
      `;
      npList.appendChild(card);
    });
  }

  const neoList = document.getElementById("neocortexList");
  const totalAdapters = (st.has_style_trunk ? 1 : 0) + branches.length;
  document.getElementById("neocortexCount").textContent = `${totalAdapters} adapter${totalAdapters === 1 ? '' : 's'}`;
  neoList.innerHTML = "";

  if (totalAdapters === 0) {
    neoList.innerHTML = `<div style="font-size:11.5px;color:var(--muted);">No weights consolidated yet. Teach a rule and run Sleep Consolidation.</div>`;
  } else {
    if (st.has_style_trunk) {
      const sCard = document.createElement("div");
      sCard.className = "memory-item";
      const rulesHtml = (st.style_rules || []).map(r => `<div style="margin-top:3px;">• ${escapeHtml(r.rule_anchor)}</div>`).join("");
      sCard.innerHTML = `
        <div><span class="tag style">style_trunk · L0–${sCutoff} Null-Space SVD</span></div>
        <div style="color:var(--muted);font-size:11px;">${rulesHtml || 'Active shared communication style adapter'}</div>
      `;
      neoList.appendChild(sCard);
    }
    branches.forEach(b => {
      const bCard = document.createElement("div");
      bCard.className = "memory-item";
      const rulesHtml = (b.rules || []).map(r => `<div style="margin-top:3px;">• ${escapeHtml(r.rule_anchor)}</div>`).join("");
      bCard.innerHTML = `
        <div><span class="tag topic">${escapeHtml(b.topic_name)} (${escapeHtml(b.adapter_name)})</span></div>
        <div style="color:var(--muted);font-size:11px;">${rulesHtml || 'Calibrated topic branch'}</div>
      `;
      neoList.appendChild(bCard);
    });
  }

  const histList = document.getElementById("sleepHistoryList");
  const cons = st.consolidations || [];
  if (cons.length > 0) {
    histList.innerHTML = "";
    cons.slice().reverse().slice(0, 4).forEach(c => {
      const div = document.createElement("div");
      div.className = "memory-item";
      const lossStr = Object.entries(c.loss_curves || {})
        .map(([k, arr]) => `${k}: ${arr[0]} → ${arr[arr.length - 1]}`)
        .join(" | ");
      div.innerHTML = `
        <div style="display:flex;justify-content:space-between;font-weight:600;color:var(--text);">
          <span>Sleep Cycle (${(c.consolidated_items || []).length} rules)</span>
          <span>${c.elapsed_sec}s</span>
        </div>
        <div>Loss: ${escapeHtml(lossStr || 'N/A')}</div>
        <div>Control KL: style=${c.style_trunk_control_kl_div} · gated_topic=${c.topic_gate_control_kl_div}${c.topic_self_routing_acc_pct !== null && c.topic_self_routing_acc_pct !== undefined ? ' · Route Acc=' + c.topic_self_routing_acc_pct + '%' : ''}</div>
      `;
      histList.appendChild(div);
    });
  } else {
    histList.innerHTML = `No sleep consolidation cycles run yet on this model.`;
  }
}

function renderRouting(r, activeAdapters = []) {
  if (!r) return;
  const rLayer = r.router_layer || 26;
  document.getElementById("routerTitle").textContent = `Live Layer-${rLayer} Router & Domain Gate`;
  const badge = document.getElementById("routerGateBadge");
  const summary = document.getElementById("routerSummary");
  const bars = document.getElementById("routerBars");
  bars.innerHTML = "";

  if (r.reason === "no_topic_branches_yet") {
    badge.style.color = "var(--muted)";
    badge.textContent = "Gate Standby";
    summary.innerHTML = `Layer-${rLayer} hidden norm: <b>${r.hidden_norm || '—'}</b>. Active adapters: <b>${(activeAdapters || []).join(" + ") || "Base Only"}</b>.<br/>Consolidate a Topic Knowledge rule to activate the Layer-${rLayer} Domain Gate.`;
    return;
  }

  const inDom = Boolean(r.in_domain);
  badge.style.color = inDom ? "var(--green)" : "var(--amber)";
  badge.textContent = inDom ? "In-Domain Routed" : "General Bypass (0 KL)";

  const proj = r.domain_proj !== undefined ? Number(r.domain_proj).toFixed(3) : "0.000";
  const mid = r.domain_midpoint !== undefined ? Number(r.domain_midpoint).toFixed(3) : "0.000";
  const activeStr = (activeAdapters && activeAdapters.length) ? activeAdapters.join(" + ") : "None (Frozen Base)";

  summary.innerHTML = `
    <div>Domain Gate Projection: <b>${proj}</b> (Threshold: <b>${mid}</b>)</div>
    <div style="margin-top:3px;">Active Composition: <b style="color:#93c5fd;">${escapeHtml(activeStr)}</b></div>
  `;

  // Domain gate bar
  const gatePct = Math.max(5, Math.min(100, Math.round(((Number(r.domain_proj) - Number(r.domain_midpoint) + 8) / 16) * 100)));
  const gateRow = document.createElement("div");
  gateRow.className = "bar-row";
  gateRow.innerHTML = `
    <div class="bar-label">
      <span>Layer-${rLayer} Domain Gate (proj vs midpoint)</span>
      <span>${proj} / ${mid}</span>
    </div>
    <div class="bar-track"><div class="bar-fill ${inDom ? 'active' : ''}" style="width:${gatePct}%"></div></div>
  `;
  bars.appendChild(gateRow);

  const scores = r.scores || {};
  const labels = r.topic_labels || {};
  Object.keys(scores).forEach(adapterName => {
    const val = Number(scores[adapterName] || 0);
    const pct = Math.max(4, Math.min(100, Math.round(((val + 0.3) / 1.1) * 100)));
    const isChosen = inDom && r.selected_adapter === adapterName;
    const row = document.createElement("div");
    row.className = "bar-row";
    row.innerHTML = `
      <div class="bar-label">
        <span style="font-weight:${isChosen ? 700 : 400};color:${isChosen ? '#10b981' : '#e6e9f0'}">
          ${escapeHtml(labels[adapterName] || adapterName)}
        </span>
        <span>${val >= 0 ? '+' : ''}${val.toFixed(3)}</span>
      </div>
      <div class="bar-track"><div class="bar-fill ${isChosen ? 'active' : ''}" style="width:${pct}%"></div></div>
    `;
    bars.appendChild(row);
  });
}

function escapeHtml(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function appendAssistantTurn(promptText, replyText, metaLabel) {
  const wrap = document.getElementById("messages");
  const div = document.createElement("div");
  div.className = "msg assistant";

  const header = document.createElement("div");
  header.className = "msg-header";
  header.innerHTML = `<span>${escapeHtml(metaLabel)}</span>`;
  div.appendChild(header);

  const body = document.createElement("div");
  body.className = "msg-body";
  body.textContent = replyText;
  div.appendChild(body);

  const actions = document.createElement("div");
  actions.className = "msg-actions";

  const teachBtn = document.createElement("button");
  teachBtn.textContent = "Teach / Correct This";
  teachBtn.onclick = () => openTeachDrawer(promptText, "");

  const cmpBtn = document.createElement("button");
  cmpBtn.textContent = "3-Way Blind Compare";
  cmpBtn.onclick = () => runThreeWayCompare(promptText);

  actions.appendChild(teachBtn);
  actions.appendChild(cmpBtn);
  div.appendChild(actions);

  wrap.appendChild(div);
  wrap.scrollTop = wrap.scrollHeight;
  return { div, body, header };
}

async function sendMessage() {
  const box = document.getElementById("inputBox");
  const text = box.value.trim();
  if (!text) return;
  box.value = "";
  lastPrompt = text;

  const wrap = document.getElementById("messages");
  const uDiv = document.createElement("div");
  uDiv.className = "msg user";
  uDiv.innerHTML = `<div class="msg-header"><span>You</span></div><div class="msg-body">${escapeHtml(text)}</div>`;
  wrap.appendChild(uDiv);
  wrap.scrollTop = wrap.scrollHeight;

  chatHistory.push({ role: "user", content: text });
  const sendBtn = document.getElementById("sendBtn");
  sendBtn.disabled = true;

  const useNotepad = document.getElementById("useNotepadToggle").checked;
  const turnUI = appendAssistantTurn(text, "Running inference on Modal A100-80GB...", "Generating...");

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        messages: chatHistory,
        mode: "consolidated",
        use_daytime_notepad: useNotepad
      })
    });
    const data = await res.json();
    if (data.error) {
      turnUI.body.textContent = "Error: " + data.error;
    } else {
      turnUI.body.textContent = data.reply;
      const adaptersTag = (data.active_adapters && data.active_adapters.length)
        ? data.active_adapters.join(" + ")
        : "Base Weights";
      const npTag = data.used_daytime_notepad ? " + Daytime Notepad" : " (Zero System Prompt)";
      turnUI.header.innerHTML = `<span>${escapeHtml(data.active_model)} · ${escapeHtml(adaptersTag)}${escapeHtml(npTag)}</span>`;
      chatHistory.push({ role: "assistant", content: data.reply });
      renderRouting(data.routing_info, data.active_adapters);
    }
  } catch (err) {
    turnUI.body.textContent = "Request failed: " + err;
  } finally {
    sendBtn.disabled = false;
  }
}

async function compareCurrentInput() {
  const box = document.getElementById("inputBox");
  const prompt = box.value.trim() || lastPrompt;
  if (!prompt) return;
  await runThreeWayCompare(prompt);
}

async function runThreeWayCompare(prompt) {
  lastPrompt = prompt;
  const wrap = document.getElementById("messages");
  const div = document.createElement("div");
  div.className = "msg assistant";
  div.innerHTML = `
    <div class="msg-header"><span>3-Way Blind Evaluation · Running on Modal A100-80GB...</span></div>
    <div class="msg-body">Evaluating Base vs. Prompted Teacher vs. Consolidated Student on:\n"${escapeHtml(prompt)}"</div>
  `;
  wrap.appendChild(div);
  wrap.scrollTop = wrap.scrollHeight;

  try {
    const res = await fetch("/api/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt })
    });
    const data = await res.json();
    if (data.error) {
      div.innerHTML = `<div class="msg-header"><span>Error</span></div><div class="msg-body">${escapeHtml(data.error)}</div>`;
      return;
    }
    renderRouting(data.routing_info, data.student_active_adapters);
    const r = data.responses || {};
    const studentAdapters = (data.student_active_adapters && data.student_active_adapters.length)
      ? data.student_active_adapters.join(" + ")
      : "No Adapters";
    div.innerHTML = `
      <div class="msg-header">
        <span>3-Way Comparison · ${escapeHtml(data.active_model)}</span>
        <span>Student Active Weights: ${escapeHtml(studentAdapters)}</span>
      </div>
      <div style="font-size:12px;color:var(--muted);margin-bottom:6px;">Prompt: "${escapeHtml(data.prompt)}"</div>
      <div class="compare-grid">
        <div class="compare-card">
          <h4 style="color:var(--muted);">1. Untouched Base Model</h4>
          <div class="sub">Zero system prompt · Zero adapters</div>
          <div class="msg-body">${escapeHtml(r.base || '')}</div>
        </div>
        <div class="compare-card">
          <h4 style="color:var(--amber);">2. Prompted Teacher (ICL)</h4>
          <div class="sub">${data.teacher_rules_count || 0} rule(s) in system prompt · Zero adapters</div>
          <div class="msg-body">${escapeHtml(r.teacher || '')}</div>
        </div>
        <div class="compare-card" style="border-color:rgba(16,185,129,0.5);">
          <h4 style="color:var(--green);">3. Consolidated Student (CLS)</h4>
          <div class="sub">Zero system prompt · ${escapeHtml(studentAdapters)}</div>
          <div class="msg-body">${escapeHtml(r.student || '')}</div>
        </div>
      </div>
    `;
    wrap.scrollTop = wrap.scrollHeight;
  } catch (err) {
    div.innerHTML = `<div class="msg-header"><span>Error</span></div><div class="msg-body">${escapeHtml(String(err))}</div>`;
  }
}

async function submitTeaching() {
  const topicName = document.getElementById("teachTopicName").value.trim();
  const ruleAnchor = document.getElementById("teachRuleAnchor").value.trim();
  const seedQ = document.getElementById("teachSeedQuestion").value.trim();
  const seedR = document.getElementById("teachSeedReply").value.trim();

  if (!ruleAnchor) {
    alert("Please enter a Rule / Principle Anchor.");
    return;
  }
  if (currentTeachKind === "topic" && !topicName) {
    alert("Please enter a Topic Name for this domain principle.");
    return;
  }

  const btn = document.getElementById("saveTeachBtn");
  btn.disabled = true;
  try {
    const seedExamples = (seedQ && seedR) ? [{ question: seedQ, ideal_reply: seedR }] : [];
    const res = await fetch("/api/add_teaching", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        kind: currentTeachKind,
        topic_name: currentTeachKind === "style" ? "Always-On Style" : topicName,
        rule_anchor: ruleAnchor,
        seed_examples: seedExamples
      })
    });
    const data = await res.json();
    if (data.error) {
      alert("Error adding teaching: " + data.error);
    } else {
      renderStatus(data);
      closeTeachDrawer();
      document.getElementById("teachRuleAnchor").value = "";
      document.getElementById("teachSeedReply").value = "";
    }
  } catch (err) {
    alert("Request failed: " + err);
  } finally {
    btn.disabled = false;
  }
}

async function deleteNotepadItem(itemId) {
  try {
    const res = await fetch("/api/delete_notepad", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ item_id: itemId })
    });
    const data = await res.json();
    if (!data.error) renderStatus(data);
  } catch (err) {
    console.error(err);
  }
}

async function consolidateSleep() {
  const npCount = (studioStatus && studioStatus.notepad_count) || 0;
  if (npCount === 0) {
    alert("Daytime Notepad is empty! Add at least one Style or Topic teaching rule before running Sleep Consolidation.");
    return;
  }

  const sleepBtn = document.getElementById("sleepBtn");
  sleepBtn.disabled = true;
  const wrap = document.getElementById("messages");
  const div = document.createElement("div");
  div.className = "msg assistant";
  div.innerHTML = `
    <div class="msg-header"><span>Sleep Consolidation Running on Modal A100-80GB...</span></div>
    <div class="msg-body">Step 1: Generating Sleep Self-Play questions & extracting Prompted Teacher mid-layer representations...\nStep 2: Running Mid-Layer Rep-Align + Null-Space SVD (style_trunk) & Calibrated Neurogenesis (topic branches)...\nStep 3: Auditing General Control KL & clearing Hippocampal Notepad...</div>
  `;
  wrap.appendChild(div);
  wrap.scrollTop = wrap.scrollHeight;

  try {
    const res = await fetch("/api/consolidate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ num_synth_questions: 8, epochs: 4 })
    });
    const data = await res.json();
    if (data.error) {
      div.innerHTML = `<div class="msg-header"><span>Consolidation Error</span></div><div class="msg-body">${escapeHtml(data.error)}</div>`;
    } else {
      renderStatus(data);
      const rep = data.consolidation_report || {};
      const curves = Object.entries(rep.loss_curves || {})
        .map(([k, v]) => `• ${k}: [${v.join(" → ")}]`)
        .join("\n");
      div.innerHTML = `
        <div class="msg-header">
          <span style="color:var(--green);">Sleep Consolidation Complete (${rep.elapsed_sec || '—'}s)</span>
          <span>${escapeHtml(data.active_model)}</span>
        </div>
        <div class="msg-body">Compiled ${(rep.consolidated_items || []).length} daytime teaching(s) into permanent mid-layer weights and cleared the Hippocampal Notepad.

Loss Trajectories:
${escapeHtml(curves || 'None')}

Verification Audit:
• Style Trunk General Control KL Drift: ${rep.style_trunk_control_kl_div}
• Domain-Gated Topic Control KL Drift: ${rep.topic_gate_control_kl_div}${rep.topic_self_routing_acc_pct !== null && rep.topic_self_routing_acc_pct !== undefined ? '\n• Topic Prototype Self-Routing Accuracy: ' + rep.topic_self_routing_acc_pct + '%' : ''}</div>
      `;
    }
  } catch (err) {
    div.innerHTML = `<div class="msg-header"><span>Error</span></div><div class="msg-body">${escapeHtml(String(err))}</div>`;
  } finally {
    sleepBtn.disabled = false;
    wrap.scrollTop = wrap.scrollHeight;
  }
}

async function onSwitchModel() {
  const modelName = document.getElementById("modelSelect").value;
  const wrap = document.getElementById("messages");
  const div = document.createElement("div");
  div.className = "msg assistant";
  div.innerHTML = `
    <div class="msg-header"><span>Switching Active Model on Modal A100-80GB...</span></div>
    <div class="msg-body">Unloading previous weights, loading ${escapeHtml(modelName)} in bfloat16, and attaching saved adapters from /studio_data/...</div>
  `;
  wrap.appendChild(div);
  wrap.scrollTop = wrap.scrollHeight;

  try {
    const res = await fetch("/api/switch_model", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_name: modelName })
    });
    const data = await res.json();
    if (data.error) {
      div.innerHTML = `<div class="msg-header"><span>Switch Error</span></div><div class="msg-body">${escapeHtml(data.error)}</div>`;
    } else {
      renderStatus(data);
      div.innerHTML = `
        <div class="msg-header"><span>Model Active · ${escapeHtml(data.active_model)}</span></div>
        <div class="msg-body">Loaded ${escapeHtml(data.active_model)} (${data.layer_spec.num_layers} layers, router L${data.layer_spec.router_layer}, style cutoff L${data.layer_spec.style_cutoff_layer}, topic cutoff L${data.layer_spec.cutoff_layer}). Attached adapters: ${(data.loaded_adapters || []).join(", ") || "None yet"}.</div>
      `;
    }
  } catch (err) {
    div.innerHTML = `<div class="msg-header"><span>Switch Failed</span></div><div class="msg-body">${escapeHtml(String(err))}</div>`;
  }
}

function resetChat() {
  chatHistory = [];
  document.getElementById("messages").innerHTML = `
    <div class="msg assistant">
      <div class="msg-header"><span>Chat Cleared</span><span>${escapeHtml((studioStatus && studioStatus.active_model) || 'Qwen/Qwen3-32B')}</span></div>
      <div class="msg-body">Conversation thread reset. Consolidated Neocortical weights and Daytime Notepad remain intact.</div>
    </div>
  `;
}

async function resetModelWeights() {
  const modelName = (studioStatus && studioStatus.active_model) || document.getElementById("modelSelect").value;
  if (!confirm(`Reset all consolidated adapters (Style Trunk + Topic Branches) and Daytime Notepad for ${modelName} back to an untouched clean slate?`)) {
    return;
  }
  const btn = document.getElementById("resetWeightsBtn");
  btn.disabled = true;
  const wrap = document.getElementById("messages");
  const div = document.createElement("div");
  div.className = "msg assistant";
  div.innerHTML = `
    <div class="msg-header"><span>Resetting Adapters on Modal A100-80GB...</span></div>
    <div class="msg-body">Unloading PEFT adapters in-place and restoring untouched ${escapeHtml(modelName)} base weights...</div>
  `;
  wrap.appendChild(div);
  wrap.scrollTop = wrap.scrollHeight;

  try {
    const res = await fetch("/api/reset_model", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ clear_notepad: true })
    });
    const data = await res.json();
    if (data.error) {
      div.innerHTML = `<div class="msg-header"><span>Reset Error</span></div><div class="msg-body">${escapeHtml(data.error)}</div>`;
    } else {
      renderStatus(data);
      document.getElementById("routerGateBadge").style.color = "var(--muted)";
      document.getElementById("routerGateBadge").textContent = "Clean Slate";
      document.getElementById("routerSummary").textContent = "All adapters unloaded. Model is now running 100% untouched base weights.";
      document.getElementById("routerBars").innerHTML = "";
      div.innerHTML = `
        <div class="msg-header"><span style="color:var(--green);">Clean Slate Restored · ${escapeHtml(data.active_model)}</span></div>
        <div class="msg-body">Wiped all consolidated adapters, routing prototypes, and daytime notepad items for ${escapeHtml(data.active_model)}. You are now talking to the untouched base model.</div>
      `;
    }
  } catch (err) {
    div.innerHTML = `<div class="msg-header"><span>Reset Failed</span></div><div class="msg-body">${escapeHtml(String(err))}</div>`;
  } finally {
    btn.disabled = false;
    wrap.scrollTop = wrap.scrollHeight;
  }
}

document.getElementById("inputBox").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
});

// Initial status fetch on load
fetch("/api/status")
  .then(r => r.json())
  .then(data => { if (!data.error) renderStatus(data); })
  .catch(err => console.error("Initial status fetch failed:", err));
</script>
</body>
</html>
"""


class StudioHandler(BaseHTTPRequestHandler):
    server_cls = None

    @classmethod
    def get_modal_server(cls):
        return modal.Cls.from_name(APP_NAME, CLS_NAME)()

    def log_message(self, format, *args):
        pass

    def _send_json(self, payload: dict, status_code: int = 200) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/api/status":
            try:
                srv = self.get_modal_server()
                res = srv.get_status.remote()
                self._send_json(res, 200)
            except Exception as exc:
                self._send_json({"error": str(exc)}, 500)
            return

        raw = HTML_PAGE.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
        try:
            srv = self.get_modal_server()
            if self.path == "/api/chat":
                res = srv.chat_turn.remote(
                    messages=body.get("messages", []),
                    mode=body.get("mode", "consolidated"),
                    use_daytime_notepad=bool(body.get("use_daytime_notepad", True)),
                )
            elif self.path == "/api/compare":
                res = srv.compare_three_way.remote(
                    prompt=body.get("prompt", ""),
                )
            elif self.path == "/api/add_teaching":
                res = srv.add_teaching.remote(
                    kind=body.get("kind", "style"),
                    topic_name=body.get("topic_name", ""),
                    rule_anchor=body.get("rule_anchor", ""),
                    seed_examples=body.get("seed_examples", []),
                )
            elif self.path == "/api/delete_notepad":
                res = srv.delete_notepad_item.remote(
                    item_id=body.get("item_id", ""),
                )
            elif self.path == "/api/consolidate":
                res = srv.consolidate_sleep.remote(
                    num_synth_questions=int(body.get("num_synth_questions", 8)),
                    epochs=int(body.get("epochs", 4)),
                )
            elif self.path == "/api/switch_model":
                res = srv.switch_model.remote(
                    model_name=body.get("model_name", "Qwen/Qwen3-32B"),
                )
            elif self.path == "/api/reset_model":
                res = srv.reset_model_state.remote(
                    clear_notepad=bool(body.get("clear_notepad", True)),
                )
            else:
                res = {"error": f"Unknown endpoint {self.path}"}
            self._send_json(res, 200)
        except Exception as exc:
            self._send_json({"error": str(exc)}, 500)


def main():
    url = f"http://localhost:{PORT}"
    print(f"=== Personal Teach & Consolidate Studio running at {url} (Zero local GPU/RAM) ===")
    if os.environ.get("NO_BROWSER") != "1":
        try:
            webbrowser.open(url)
        except Exception:
            pass
    httpd = ThreadingHTTPServer(("127.0.0.1", PORT), StudioHandler)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
