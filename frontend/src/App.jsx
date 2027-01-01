import React, { useEffect, useRef, useState } from "react";
import { QUICK_PHRASES, SYMBOLS } from "./data/symbols.js";

const API_BASE = import.meta.env.VITE_API_BASE || "http://127.0.0.1:8000";
const MAX_CHARS = 120;

export default function App() {
  const [mode, setMode] = useState("sentence"); // "word" | "sentence"
  const [task, setTask] = useState("expand_keywords"); // "expand_keywords" | "complete_prefix"

  const [draft, setDraft] = useState("");
  const [history, setHistory] = useState([]);
  const [selectedMessage, setSelectedMessage] = useState("");

  const [suggestions, setSuggestions] = useState([]);
  const [modelUsed, setModelUsed] = useState("");
  const [latencyMs, setLatencyMs] = useState(null);
  const [notice, setNotice] = useState("");
  const [isFallback, setIsFallback] = useState(false);

  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");
  const [statusMsg, setStatusMsg] = useState("Ready. Type keywords or tap symbols, then press Generate.");

  const [health, setHealth] = useState({ checked: false, online: false, models: null, attempts: 0 });
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [speechError, setSpeechError] = useState("");

  const selectedRef = useRef(null);

  useEffect(() => {
    return () => {
      if ("speechSynthesis" in window) {
        window.speechSynthesis.cancel();
      }
    };
  }, []);

  useEffect(() => {
    if (health.online) return undefined;

    let active = true;
    let timerId = null;

    async function checkHealth() {
      try {
        const res = await fetch(`${API_BASE}/health`);
        if (!res.ok) throw new Error("Health check failed");
        const data = await res.json();
        if (active) {
          setHealth({ checked: true, online: true, models: data.models, attempts: 0 });
        }
      } catch {
        if (active) {
          setHealth((prev) => ({
            checked: true,
            online: false,
            models: null,
            attempts: prev.attempts + 1,
          }));
          timerId = window.setTimeout(checkHealth, 3000);
        }
      }
    }

    checkHealth();
    return () => {
      active = false;
      if (timerId !== null) window.clearTimeout(timerId);
    };
  }, [health.online]);

  function clearStaleSuggestions() {
    if (suggestions.length > 0 || modelUsed || notice) {
      setSuggestions([]);
      setModelUsed("");
      setLatencyMs(null);
      setNotice("");
      setIsFallback(false);
    }
    setErrorMsg("");
  }

  function updateDraft(nextValue, pushUndo = true) {
    const trimmedLen = nextValue.slice(0, MAX_CHARS);
    if (pushUndo && trimmedLen !== draft) {
      setHistory((prev) => [...prev.slice(-19), draft]);
    }
    setDraft(trimmedLen);
    clearStaleSuggestions();
  }

  function handleSymbolClick(symbol) {
    const separator = draft.trim().length > 0 && !draft.endsWith(" ") ? " " : "";
    const candidate = `${draft}${separator}${symbol.keyword}`;
    if (candidate.length > MAX_CHARS) {
      setErrorMsg(`Reached the ${MAX_CHARS}-character input limit.`);
      return;
    }
    updateDraft(candidate, true);
    setStatusMsg(`Added symbol keyword: ${symbol.label}.`);
  }

  function handleUndo() {
    if (history.length === 0) return;
    const prev = history[history.length - 1];
    setHistory((h) => h.slice(0, -1));
    setDraft(prev);
    clearStaleSuggestions();
    setStatusMsg("Undid last change.");
  }

  function handleClear() {
    if (!draft && suggestions.length === 0) return;
    setHistory((prev) => [...prev.slice(-19), draft]);
    setDraft("");
    clearStaleSuggestions();
    setStatusMsg("Cleared input message.");
  }

  function handleModeSwitch(nextMode) {
    if (nextMode === mode) return;
    setMode(nextMode);
    clearStaleSuggestions();
    setStatusMsg(
      nextMode === "word"
        ? "Switched to Next word mode."
        : "Switched to Full sentence mode."
    );
  }

  async function handleGenerate() {
    setErrorMsg("");
    setLoading(true);
    setStatusMsg("Generating suggestions...");

    try {
      const endpoint = mode === "word" ? "/predict-word" : "/generate";
      const body =
        mode === "word"
          ? { text: draft, top_k: 3 }
          : { text: draft, task, top_k: 3 };

      const res = await fetch(`${API_BASE}${endpoint}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });

      if (!res.ok) {
        const errData = await res.json().catch(() => null);
        const detail = errData?.detail || `Server returned status ${res.status}.`;
        throw new Error(typeof detail === "string" ? detail : "Invalid input. Keep message under 120 characters.");
      }

      const data = await res.json();
      setSuggestions(Array.isArray(data.suggestions) ? data.suggestions : []);
      setModelUsed(data.model_used || "");
      setLatencyMs(typeof data.latency_ms === "number" ? data.latency_ms : null);
      setIsFallback(Boolean(data.is_fallback));
      setNotice(data.notice || "");
      setHealth((prev) => ({ ...prev, checked: true, online: true }));

      if (!data.suggestions || data.suggestions.length === 0) {
        setStatusMsg("No suggestions returned. You can edit your message directly or use a quick phrase.");
      } else {
        setStatusMsg(`Showing ${data.suggestions.length} suggestions.`);
      }
    } catch (err) {
      setSuggestions([]);
      setModelUsed("");
      setLatencyMs(null);
      setErrorMsg(
        err.message && err.message !== "Failed to fetch"
          ? err.message
          : "Cannot reach the prediction API. Plain typing, quick phrases, and Speak still work offline."
      );
      setHealth((prev) => ({ ...prev, checked: true, online: false, attempts: 6 }));
      setStatusMsg("Prediction service unavailable. Manual typing and quick phrases remain ready.");
    } finally {
      setLoading(false);
    }
  }

  function handleSelectSuggestion(item) {
    if (mode === "word") {
      const separator = draft.trim().length > 0 && !draft.endsWith(" ") ? " " : "";
      const nextDraft = `${draft}${separator}${item}`.slice(0, MAX_CHARS);
      updateDraft(nextDraft, true);
      setSelectedMessage(nextDraft);
      setStatusMsg(`Appended word "${item}".`);
    } else {
      setSelectedMessage(item);
      setStatusMsg("Copied suggestion to Selected message. Review or edit before pressing Speak.");
      if (selectedRef.current) selectedRef.current.focus();
    }
  }

  function handleQuickPhrase(phrase) {
    setSelectedMessage(phrase);
    setSpeechError("");
    setStatusMsg(`Selected quick phrase. Press SPEAK to read it aloud.`);
    if (selectedRef.current) selectedRef.current.focus();
  }

  function handleSpeak() {
    setSpeechError("");
    const textToSpeak = selectedMessage.trim() || draft.trim();
    if (!textToSpeak) {
      setSpeechError("Nothing to speak yet. Type a message or select a suggestion first.");
      return;
    }
    if (!("speechSynthesis" in window)) {
      setSpeechError("Browser speech synthesis is unavailable here. Please show your written message on screen.");
      return;
    }

    try {
      window.speechSynthesis.cancel();
      const utterance = new SpeechSynthesisUtterance(textToSpeak);
      utterance.lang = "en-US";
      utterance.rate = 0.95;
      utterance.onstart = () => {
        setIsSpeaking(true);
        setStatusMsg("Speaking confirmed message.");
      };
      utterance.onend = () => {
        setIsSpeaking(false);
        setStatusMsg("Finished speaking.");
      };
      utterance.onerror = () => {
        setIsSpeaking(false);
        setSpeechError("Speech playback failed. Your message remains visible for reading or copying.");
      };
      window.speechSynthesis.speak(utterance);
    } catch {
      setIsSpeaking(false);
      setSpeechError("Unable to start browser speech. Your message stays visible above.");
    }
  }

  function handleStopSpeech() {
    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
    setIsSpeaking(false);
    setStatusMsg("Stopped speech.");
  }

  const charsLeft = MAX_CHARS - draft.length;

  return (
    <div className="app-shell">
      <a href="#main-editor" className="skip-link">
        Skip to message editor
      </a>

      <header className="top-bar">
        <div>
          <h1>SpeakEase AI</h1>
          <p className="subtitle">English predictive communication assistant — user confirms all speech</p>
        </div>
        <div className="status-pills" aria-live="polite">
          <span className={`pill ${health.online ? "pill-ok" : "pill-warn"}`}>
            {health.online
              ? "API Online"
              : !health.checked || health.attempts <= 20
                ? "Loading AI models..."
                : "API Offline (retrying...)"}
          </span>
          {health.online && health.models && (
            <>
              <span className={`pill ${health.models.lstm_loaded ? "pill-ok" : "pill-muted"}`}>
                LSTM: {health.models.lstm_loaded ? "Ready" : "Fallback"}
              </span>
              <span className={`pill ${health.models.t5_loaded ? "pill-ok" : "pill-warn"}`}>
                T5: {health.models.t5_loaded ? "Ready" : "Retrieval Fallback"}
              </span>
            </>
          )}
        </div>
      </header>

      <main className="main-grid" id="main-editor">
        {/* Left column: Input, Mode, Symbols */}
        <section className="card" aria-labelledby="compose-heading">
          <h2 id="compose-heading">1. Compose Input</h2>

          <fieldset className="mode-switch">
            <legend className="sr-only">Prediction mode</legend>
            <button
              type="button"
              className={`btn-toggle ${mode === "word" ? "active" : ""}`}
              aria-pressed={mode === "word"}
              onClick={() => handleModeSwitch("word")}
            >
              Next word
            </button>
            <button
              type="button"
              className={`btn-toggle ${mode === "sentence" ? "active" : ""}`}
              aria-pressed={mode === "sentence"}
              onClick={() => handleModeSwitch("sentence")}
            >
              Full sentence
            </button>
          </fieldset>

          {mode === "sentence" && (
            <fieldset className="task-row">
              <legend className="sr-only">Sentence task type</legend>
              <label className="radio-chip">
                <input
                  type="radio"
                  name="task"
                  checked={task === "expand_keywords"}
                  onChange={() => {
                    setTask("expand_keywords");
                    clearStaleSuggestions();
                  }}
                />
                <span>Keywords → Sentence</span>
              </label>
              <label className="radio-chip">
                <input
                  type="radio"
                  name="task"
                  checked={task === "complete_prefix"}
                  onChange={() => {
                    setTask("complete_prefix");
                    clearStaleSuggestions();
                  }}
                />
                <span>Prefix → Complete</span>
              </label>
            </fieldset>
          )}

          <label htmlFor="draft-input" className="field-label">
            Your message (keywords, symbols, or partial phrase)
          </label>
          <textarea
            id="draft-input"
            className="text-box"
            rows={3}
            maxLength={MAX_CHARS}
            value={draft}
            placeholder={
              mode === "word"
                ? "Example: i would"
                : task === "complete_prefix"
                  ? "Example: i want to"
                  : "Example: cold water"
            }
            onChange={(e) => updateDraft(e.target.value, true)}
          />
          <div className="meta-row">
            <span className={charsLeft < 20 ? "char-warn" : "char-ok"}>
              {draft.length} / {MAX_CHARS} characters
            </span>
            <span className="hint-text">Nothing is spoken automatically</span>
          </div>

          <div className="action-row">
            <button
              type="button"
              className="btn-primary"
              onClick={handleGenerate}
              disabled={loading}
            >
              {loading ? "Generating..." : "Generate suggestions"}
            </button>
            <button
              type="button"
              className="btn-secondary"
              onClick={handleUndo}
              disabled={history.length === 0}
            >
              Undo
            </button>
            <button
              type="button"
              className="btn-secondary"
              onClick={handleClear}
              disabled={!draft && suggestions.length === 0}
            >
              Clear
            </button>
          </div>

          <h3 className="subhead">Labelled Symbols (tap to insert keyword)</h3>
          <div className="symbol-grid" role="group" aria-label="Everyday symbol buttons">
            {SYMBOLS.map((sym) => (
              <button
                key={sym.id}
                type="button"
                className={`symbol-btn cat-${sym.category.toLowerCase()}`}
                onClick={() => handleSymbolClick(sym)}
                aria-label={`Insert keyword ${sym.label}`}
              >
                <span className="sym-icon" aria-hidden="true">
                  {sym.icon}
                </span>
                <span className="sym-label">{sym.label}</span>
              </button>
            ))}
          </div>
        </section>

        {/* Right column: Suggestions, Confirmed Edit & Speech, Quick Phrases */}
        <section className="card" aria-labelledby="output-heading">
          <h2 id="output-heading">2. Choose & Confirm Message</h2>

          {errorMsg && (
            <div className="alert alert-error" role="alert">
              {errorMsg}
            </div>
          )}

          {notice && (
            <div className={`alert ${isFallback ? "alert-warn" : "alert-info"}`} role="status">
              {notice}
            </div>
          )}

          <div className="suggestions-panel" aria-live="polite">
            <div className="meta-row">
              <span className="field-label">
                Suggestions ({mode === "word" ? "click to append word" : "click to select sentence"})
              </span>
              {modelUsed && (
                <span className="model-meta">
                  {modelUsed}
                  {latencyMs !== null ? ` · ${latencyMs.toFixed(1)} ms` : ""}
                </span>
              )}
            </div>

            {suggestions.length === 0 ? (
              <p className="empty-state">
                {loading
                  ? "Fetching suggestions..."
                  : "Press “Generate suggestions” after typing or tapping symbols."}
              </p>
            ) : (
              <ol className="suggestion-list">
                {suggestions.map((item, idx) => (
                  <li key={`${idx}-${item}`}>
                    <button
                      type="button"
                      className="suggestion-card"
                      onClick={() => handleSelectSuggestion(item)}
                    >
                      <span className="sug-num">{idx + 1}</span>
                      <span className="sug-text">{item}</span>
                    </button>
                  </li>
                ))}
              </ol>
            )}
          </div>

          <label htmlFor="selected-input" className="field-label">
            Selected message (review or edit before speaking)
          </label>
          <textarea
            id="selected-input"
            ref={selectedRef}
            className="text-box selected-box"
            rows={3}
            value={selectedMessage}
            placeholder="Your chosen sentence appears here. You can also type directly."
            onChange={(e) => {
              setSelectedMessage(e.target.value);
              setSpeechError("");
            }}
          />

          {speechError && (
            <div className="alert alert-error" role="alert">
              {speechError}
            </div>
          )}

          <div className="speech-row">
            <button type="button" className="btn-speak" onClick={handleSpeak}>
              {isSpeaking ? "SPEAKING..." : "SPEAK (confirm)"}
            </button>
            <button type="button" className="btn-stop" onClick={handleStopSpeech}>
              STOP
            </button>
          </div>

          <h3 className="subhead">Quick Phrases (always available offline)</h3>
          <div className="quick-grid" role="group" aria-label="Quick phrases">
            {QUICK_PHRASES.map((phrase) => (
              <button
                key={phrase}
                type="button"
                className="quick-btn"
                onClick={() => handleQuickPhrase(phrase)}
              >
                {phrase}
              </button>
            ))}
          </div>
        </section>
      </main>

      <footer className="footer-bar" role="status" aria-live="polite">
        <span>{statusMsg}</span>
        <span className="footer-note">Research prototype · No raw user inputs are saved or logged</span>
      </footer>
    </div>
  );
}
