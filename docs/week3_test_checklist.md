# Week 3 — Manual Test & Accessibility Checklist

Run this checklist before moving on to **Week 4** (final evaluation & report).

## 1. Start Both Servers (Windows PowerShell)

**Terminal 1 — Backend API (`http://127.0.0.1:8000`):**
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload
```
- Open `http://127.0.0.1:8000/docs` to test Swagger UI.
- Open `http://127.0.0.1:8000/health` to confirm `lstm_loaded: true`.

**Terminal 2 — Frontend UI (`http://localhost:5173`):**
```powershell
cd frontend
npm run dev
```
- Open `http://localhost:5173` in Chrome, Edge, or Firefox.

*(Or run both in separate windows using `.\start_app.ps1`.)*

---

## 2. Live Feature Walkthrough

- [ ] **Health pills:** Top bar shows `API Online`, `LSTM: Ready`, and `T5: Retrieval Fallback` (or `Ready` after you drop in your Colab `models/t5_small_aac/` checkpoint).
- [ ] **Next-word mode (LSTM):**
  1. Switch to **Next word**.
  2. Type `i would` → click **Generate suggestions**.
  3. Confirm 3 word suggestions appear (`like`, `love`, `appreciate`) with `pytorch_lstm_128`.
  4. Click one suggestion → confirm it appends cleanly to your message.
- [ ] **Full-sentence mode (Keywords):**
  1. Switch to **Full sentence** → **Keywords → Sentence**.
  2. Tap symbol buttons **Cold** and **Water** → click **Generate suggestions**.
  3. Click a suggestion → confirm it moves to **Selected message (editable)** and does **NOT** speak automatically.
- [ ] **Full-sentence mode (Prefix):**
  1. Select **Prefix → Complete**.
  2. Type `i want to` → click **Generate suggestions**.
  3. Edit the chosen sentence slightly inside **Selected message**.
- [ ] **Confirmed speech (`SPEAK` / `STOP`):**
  1. Click **SPEAK (confirm)** → verify the edited text is read aloud.
  2. Click **STOP** mid-sentence → verify playback cancels immediately.
- [ ] **Stale suggestions cleared:** Edit the input text after generating → confirm old suggestions disappear automatically.
- [ ] **Error & offline fallback:** Stop the backend terminal, try **Generate suggestions** → confirm a clear error banner appears, and plain typing + **Quick Phrases** + **SPEAK** all still work offline.
- [ ] **120-character limit:** Confirm the counter tracks `x / 120` and Swagger rejects `121` characters with HTTP `422`.
- [ ] **Blank input handling:** Clear the editor and click **Generate suggestions** → confirm safe fallback phrases appear without crashing.

## 3. Keyboard-Only & Accessibility Check

- [ ] Press `Tab` through the entire page — verify logical order and visible blue focus outline on every control.
- [ ] Press `Space` / `Enter` to toggle mode, tap a symbol, generate suggestions, pick a suggestion, and click **SPEAK**.
- [ ] Resize the browser window to mobile width (~400 px) — verify single-column layout with no horizontal overflow or tiny buttons.
- [ ] Check there is no raw user input stored in any log, file, or database.
