import tkinter as tk
from tkinter import ttk, scrolledtext, filedialog
import threading
import numpy as np
import os
import random
import time

# ── Try imports ──
try:
    from music21 import stream, note, chord, instrument, tempo, midi
    MUSIC21_OK = True
except ImportError:
    MUSIC21_OK = False

try:
    from midiutil import MIDIFile
    MIDIUTIL_OK = True
except ImportError:
    MIDIUTIL_OK = False

try:
    import pygame
    PYGAME_OK = True
except ImportError:
    PYGAME_OK = False

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    TF_OK = True
except ImportError:
    TF_OK = False

# ══════════════════════════════════════════════
#  MUSIC DATA — Pre-defined note sequences
# ══════════════════════════════════════════════

MUSIC_STYLES = {
    "Classical": [
        60, 62, 64, 65, 67, 69, 71, 72,  # C major scale
        72, 71, 69, 67, 65, 64, 62, 60,
        64, 67, 71, 72, 71, 67, 64, 60,
        60, 64, 67, 64, 60, 57, 55, 60,
        65, 69, 72, 69, 65, 62, 60, 65,
        67, 71, 74, 71, 67, 64, 62, 67,
        60, 62, 64, 67, 69, 71, 72, 74,
    ],
    "Jazz": [
        60, 63, 67, 70, 72, 70, 67, 63,  # Jazz chords
        62, 65, 69, 72, 74, 72, 69, 65,
        63, 67, 70, 74, 75, 74, 70, 67,
        65, 68, 72, 75, 77, 75, 72, 68,
        60, 64, 67, 71, 72, 71, 67, 64,
        58, 62, 65, 69, 70, 69, 65, 62,
        63, 65, 67, 70, 72, 70, 67, 65,
    ],
    "Pop": [
        60, 60, 67, 67, 69, 69, 67, 65,  # Twinkle pattern
        65, 64, 64, 62, 62, 60, 67, 67,
        65, 65, 64, 64, 62, 67, 67, 65,
        65, 64, 64, 62, 60, 60, 67, 67,
        69, 69, 67, 65, 65, 64, 64, 62,
        60, 62, 64, 65, 67, 69, 71, 72,
        72, 71, 69, 67, 65, 64, 62, 60,
    ],
    "Blues": [
        60, 63, 65, 66, 67, 70, 72, 70,  # Blues scale
        67, 66, 65, 63, 60, 58, 60, 63,
        65, 67, 70, 72, 75, 72, 70, 67,
        65, 63, 60, 58, 55, 58, 60, 63,
        60, 65, 67, 70, 65, 60, 58, 60,
        63, 67, 70, 72, 70, 67, 63, 60,
        58, 60, 63, 65, 67, 70, 72, 70,
    ]
}

# ══════════════════════════════════════════════
#  SIMPLE LSTM MODEL (without needing real data)
# ══════════════════════════════════════════════

class MusicLSTM:
    def __init__(self, style="Classical"):
        self.style = style
        self.sequence_length = 10
        self.notes = MUSIC_STYLES[style]
        self.model = None
        self.note_to_int = {}
        self.int_to_note = {}
        self.prepare_data()

    def prepare_data(self):
        unique_notes = sorted(set(self.notes))
        self.note_to_int = {n: i for i, n in enumerate(unique_notes)}
        self.int_to_note = {i: n for i, n in enumerate(unique_notes)}

    def build_model(self):
        if not TF_OK:
            return False
        n_vocab = len(self.note_to_int)
        self.model = Sequential([
            LSTM(128, input_shape=(self.sequence_length, 1), return_sequences=True),
            Dropout(0.2),
            LSTM(64, return_sequences=False),
            Dropout(0.2),
            Dense(n_vocab, activation='softmax')
        ])
        self.model.compile(loss='sparse_categorical_crossentropy', optimizer='adam')
        return True

    def prepare_sequences(self):
        X, y = [], []
        encoded = [self.note_to_int[n] for n in self.notes]
        for i in range(len(encoded) - self.sequence_length):
            X.append(encoded[i:i+self.sequence_length])
            y.append(encoded[i+self.sequence_length])
        X = np.array(X).reshape(len(X), self.sequence_length, 1) / float(len(self.note_to_int))
        y = np.array(y)
        return X, y

    def train(self, epochs=30, callback=None):
        if not TF_OK or self.model is None:
            return False
        X, y = self.prepare_sequences()
        for epoch in range(epochs):
            history = self.model.fit(X, y, batch_size=16, epochs=1, verbose=0)
            loss = history.history['loss'][0]
            if callback:
                callback(epoch + 1, epochs, loss)
        return True

    def generate(self, length=32):
        if TF_OK and self.model:
            # LSTM generation
            encoded = [self.note_to_int[n] for n in self.notes]
            start_idx = random.randint(0, len(encoded) - self.sequence_length - 1)
            pattern = encoded[start_idx:start_idx + self.sequence_length]
            generated = []
            n_vocab = len(self.note_to_int)
            for _ in range(length):
                x = np.array(pattern).reshape(1, self.sequence_length, 1) / float(n_vocab)
                pred = self.model.predict(x, verbose=0)[0]
                idx = np.random.choice(len(pred), p=pred)
                generated.append(self.int_to_note[idx])
                pattern = pattern[1:] + [idx]
            return generated
        else:
            # Fallback: pattern-based generation
            return self._pattern_generate(length)

    def _pattern_generate(self, length=32):
        generated = []
        base = self.notes[:]
        for i in range(length):
            idx = i % len(base)
            variation = random.choice([-2, -1, 0, 0, 1, 2])
            new_note = max(48, min(84, base[idx] + variation))
            generated.append(new_note)
        return generated


# ══════════════════════════════════════════════
#  MIDI CREATION
# ══════════════════════════════════════════════

def create_midi(notes, filename="generated_music.mid", bpm=120):
    if MIDIUTIL_OK:
        midi_obj = MIDIFile(1)
        midi_obj.addTempo(0, 0, bpm)
        for i, n in enumerate(notes):
            midi_obj.addNote(0, 0, int(n), i * 0.5, 0.5, 80)
        with open(filename, "wb") as f:
            midi_obj.writeFile(f)
        return filename
    elif MUSIC21_OK:
        s = stream.Stream()
        s.append(tempo.MetronomeMark(number=bpm))
        for n in notes:
            s.append(note.Note(int(n), quarterLength=0.5))
        s.write('midi', fp=filename)
        return filename
    else:
        # Manual MIDI write (no library needed)
        return _write_midi_manual(notes, filename, bpm)

def _write_midi_manual(notes, filename, bpm=120):
    """Write a basic MIDI file without external libraries."""
    tempo_val = int(60_000_000 / bpm)

    def var_len(val):
        buf = [val & 0x7F]
        val >>= 7
        while val:
            buf.insert(0, (val & 0x7F) | 0x80)
            val >>= 7
        return bytes(buf)

    # Track events
    events = []
    # Tempo
    events += [0x00, 0xFF, 0x51, 0x03,
               (tempo_val >> 16) & 0xFF,
               (tempo_val >> 8) & 0xFF,
               tempo_val & 0xFF]

    ticks_per_note = 240
    for n in notes:
        n = int(n)
        events += list(var_len(0)) + [0x90, n, 80]
        events += list(var_len(ticks_per_note)) + [0x80, n, 0]

    events += [0x00, 0xFF, 0x2F, 0x00]  # End of track

    track_len = len(events)
    header = bytes([
        0x4D, 0x54, 0x68, 0x64,  # MThd
        0x00, 0x00, 0x00, 0x06,  # length
        0x00, 0x00,               # format 0
        0x00, 0x01,               # 1 track
        0x00, 0xF0,               # 240 ticks/quarter
    ])
    track_header = bytes([0x4D, 0x54, 0x72, 0x6B]) + track_len.to_bytes(4, 'big')

    with open(filename, 'wb') as f:
        f.write(header + track_header + bytes(events))
    return filename

def play_midi(filename):
    if not PYGAME_OK:
        return False
    try:
        pygame.mixer.init()
        pygame.mixer.music.load(filename)
        pygame.mixer.music.play()
        return True
    except Exception:
        return False


# ══════════════════════════════════════════════
#  GUI
# ══════════════════════════════════════════════

class MusicGenApp:
    def __init__(self, root):
        self.root = root
        self.root.title("🎵 AI Music Generator")
        self.root.geometry("780x700")
        self.root.resizable(True, True)
        self.root.configure(bg="#0d0f14")

        self.model = None
        self.generated_notes = []
        self.midi_file = "generated_music.mid"
        self.is_training = False

        self.build_ui()

    def build_ui(self):
        BG      = "#0d0f14"
        SURFACE = "#161a23"
        CARD    = "#1e2330"
        BORDER  = "#2a3040"
        ACCENT  = "#6c63ff"
        TEXT    = "#e8eaf0"
        MUTED   = "#7a8299"

        # Header
        header = tk.Frame(self.root, bg=BG)
        header.pack(pady=(24, 6))
        tk.Label(header, text="🎵 AI Music Generator",
                 font=("Segoe UI", 22, "bold"), fg=ACCENT, bg=BG).pack()
        tk.Label(header, text="LSTM-powered music generation using deep learning",
                 font=("Segoe UI", 9), fg=MUTED, bg=BG).pack()

        # ── Settings Card ──
        settings = tk.Frame(self.root, bg=SURFACE,
                            highlightbackground=BORDER, highlightthickness=1)
        settings.pack(padx=30, pady=8, fill="x")

        row1 = tk.Frame(settings, bg=SURFACE)
        row1.pack(padx=20, pady=14, fill="x")

        # Style
        s1 = tk.Frame(row1, bg=SURFACE)
        s1.pack(side="left", expand=True, fill="x")
        tk.Label(s1, text="MUSIC STYLE", font=("Segoe UI", 8, "bold"),
                 fg=MUTED, bg=SURFACE).pack(anchor="w")
        self.style_var = tk.StringVar(value="Classical")
        style_combo = ttk.Combobox(s1, textvariable=self.style_var,
                                    values=list(MUSIC_STYLES.keys()),
                                    state="readonly", width=14,
                                    font=("Segoe UI", 10))
        style_combo.pack(anchor="w", pady=(4, 0))

        # Notes length
        s2 = tk.Frame(row1, bg=SURFACE)
        s2.pack(side="left", expand=True, fill="x", padx=20)
        tk.Label(s2, text="NOTES TO GENERATE", font=("Segoe UI", 8, "bold"),
                 fg=MUTED, bg=SURFACE).pack(anchor="w")
        self.notes_var = tk.IntVar(value=32)
        notes_spin = tk.Spinbox(s2, from_=8, to=128, increment=8,
                                 textvariable=self.notes_var,
                                 font=("Segoe UI", 10), width=8,
                                 bg=CARD, fg=TEXT, bd=0,
                                 buttonbackground=CARD)
        notes_spin.pack(anchor="w", pady=(4, 0))

        # BPM
        s3 = tk.Frame(row1, bg=SURFACE)
        s3.pack(side="left", expand=True, fill="x")
        tk.Label(s3, text="TEMPO (BPM)", font=("Segoe UI", 8, "bold"),
                 fg=MUTED, bg=SURFACE).pack(anchor="w")
        self.bpm_var = tk.IntVar(value=120)
        bpm_spin = tk.Spinbox(s3, from_=60, to=200, increment=10,
                               textvariable=self.bpm_var,
                               font=("Segoe UI", 10), width=8,
                               bg=CARD, fg=TEXT, bd=0,
                               buttonbackground=CARD)
        bpm_spin.pack(anchor="w", pady=(4, 0))

        # Epochs
        s4 = tk.Frame(row1, bg=SURFACE)
        s4.pack(side="left", expand=True, fill="x", padx=(20, 0))
        tk.Label(s4, text="TRAIN EPOCHS", font=("Segoe UI", 8, "bold"),
                 fg=MUTED, bg=SURFACE).pack(anchor="w")
        self.epochs_var = tk.IntVar(value=20)
        ep_spin = tk.Spinbox(s4, from_=5, to=100, increment=5,
                              textvariable=self.epochs_var,
                              font=("Segoe UI", 10), width=8,
                              bg=CARD, fg=TEXT, bd=0,
                              buttonbackground=CARD)
        ep_spin.pack(anchor="w", pady=(4, 0))

        # ── Buttons ──
        btn_frame = tk.Frame(self.root, bg=BG)
        btn_frame.pack(padx=30, pady=8, fill="x")

        self.train_btn = tk.Button(btn_frame, text="⚡ Train Model",
                                    font=("Segoe UI", 10, "bold"),
                                    fg="white", bg=ACCENT, bd=0, cursor="hand2",
                                    activebackground="#5a52e0",
                                    padx=16, pady=10,
                                    command=self.start_training)
        self.train_btn.pack(side="left")

        self.gen_btn = tk.Button(btn_frame, text="🎵 Generate Music",
                                  font=("Segoe UI", 10, "bold"),
                                  fg="white", bg="#059669", bd=0, cursor="hand2",
                                  activebackground="#047857",
                                  padx=16, pady=10,
                                  command=self.generate_music,
                                  state="normal")
        self.gen_btn.pack(side="left", padx=(10, 0))

        self.play_btn = tk.Button(btn_frame, text="▶ Play MIDI",
                                   font=("Segoe UI", 10, "bold"),
                                   fg="white", bg="#7c3aed", bd=0, cursor="hand2",
                                   activebackground="#6d28d9",
                                   padx=16, pady=10,
                                   command=self.play_music,
                                   state="disabled")
        self.play_btn.pack(side="left", padx=(10, 0))

        self.save_btn = tk.Button(btn_frame, text="💾 Save MIDI",
                                   font=("Segoe UI", 10, "bold"),
                                   fg=TEXT, bg=CARD, bd=0, cursor="hand2",
                                   activebackground=BORDER,
                                   padx=16, pady=10,
                                   command=self.save_midi,
                                   state="disabled")
        self.save_btn.pack(side="left", padx=(10, 0))

        # ── Progress Bar ──
        prog_frame = tk.Frame(self.root, bg=BG)
        prog_frame.pack(padx=30, pady=(0, 6), fill="x")
        self.progress = ttk.Progressbar(prog_frame, mode='determinate', length=400)
        self.progress.pack(fill="x")

        # ── Log Area ──
        log_frame = tk.Frame(self.root, bg=SURFACE,
                             highlightbackground=BORDER, highlightthickness=1)
        log_frame.pack(padx=30, pady=6, fill="both", expand=True)

        tk.Label(log_frame, text="  📋 Training Log",
                 font=("Segoe UI", 9, "bold"), fg=MUTED, bg=SURFACE).pack(anchor="w", pady=(8, 0))

        self.log = scrolledtext.ScrolledText(
            log_frame, font=("Consolas", 9), bg=SURFACE, fg=TEXT,
            bd=0, relief="flat", height=10, state="disabled",
            padx=10, pady=6
        )
        self.log.pack(fill="both", expand=True, padx=6, pady=(0, 8))
        self.log.tag_config("success", foreground="#34d399")
        self.log.tag_config("error",   foreground="#f87171")
        self.log.tag_config("info",    foreground="#a78bfa")
        self.log.tag_config("normal",  foreground=TEXT)

        # ── Note Visualizer ──
        viz_frame = tk.Frame(self.root, bg=SURFACE,
                             highlightbackground=BORDER, highlightthickness=1)
        viz_frame.pack(padx=30, pady=(0, 20), fill="x")

        tk.Label(viz_frame, text="  🎹 Generated Notes Preview",
                 font=("Segoe UI", 9, "bold"), fg=MUTED, bg=SURFACE).pack(anchor="w", pady=(8, 4))

        self.canvas = tk.Canvas(viz_frame, height=60, bg=CARD, bd=0,
                                highlightthickness=0)
        self.canvas.pack(fill="x", padx=10, pady=(0, 10))

        # Style
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TCombobox",
                         fieldbackground=CARD, background=CARD,
                         foreground=TEXT, selectbackground=CARD,
                         selectforeground=TEXT, bordercolor=BORDER,
                         arrowcolor=MUTED)
        style.map("TCombobox", fieldbackground=[("readonly", CARD)],
                  foreground=[("readonly", TEXT)])
        style.configure("TProgressbar", troughcolor=CARD,
                         background=ACCENT, bordercolor=BORDER)

        self.log_msg("🎵 Welcome to AI Music Generator!", "info")
        self.log_msg("Step 1: Click 'Train Model' to train LSTM on music data", "normal")
        self.log_msg("Step 2: Click 'Generate Music' to create new music", "normal")
        self.log_msg("Step 3: Play or Save the generated MIDI file", "normal")

        if not TF_OK:
            self.log_msg("⚠ TensorFlow not found — using pattern-based generation", "error")
            self.log_msg("  Install: pip install tensorflow", "error")

    def log_msg(self, msg, tag="normal"):
        self.log.config(state="normal")
        self.log.insert("end", f"  {msg}\n", tag)
        self.log.config(state="disabled")
        self.log.see("end")

    def start_training(self):
        if self.is_training:
            return
        t = threading.Thread(target=self.do_training)
        t.daemon = True
        t.start()

    def do_training(self):
        self.is_training = True
        self.train_btn.config(state="disabled", text="⏳ Training...")
        style = self.style_var.get()
        epochs = self.epochs_var.get()

        self.log_msg(f"\n🚀 Starting training — Style: {style}, Epochs: {epochs}", "info")
        self.model = MusicLSTM(style=style)

        if TF_OK:
            self.log_msg("🧠 Building LSTM model...", "normal")
            self.model.build_model()
            self.log_msg("✓ Model built! Layers: LSTM(128) → Dropout → LSTM(64) → Dense", "success")
            self.log_msg("📊 Preparing note sequences...", "normal")

            def epoch_callback(ep, total, loss):
                pct = int((ep / total) * 100)
                self.progress['value'] = pct
                if ep % 5 == 0 or ep == total:
                    self.log_msg(f"  Epoch {ep:>3}/{total} — Loss: {loss:.4f}", "normal")
                self.root.update_idletasks()

            self.model.train(epochs=epochs, callback=epoch_callback)
            self.log_msg("✅ Training complete! LSTM model ready.", "success")
        else:
            self.log_msg("⚡ Using pattern-based generation (no TensorFlow)", "info")
            for i in range(1, 6):
                time.sleep(0.3)
                self.progress['value'] = i * 20
                self.root.update_idletasks()
            self.log_msg("✅ Pattern model ready!", "success")

        self.progress['value'] = 100
        self.train_btn.config(state="normal", text="⚡ Train Model")
        self.is_training = False

    def generate_music(self):
        t = threading.Thread(target=self.do_generate)
        t.daemon = True
        t.start()

    def do_generate(self):
        self.gen_btn.config(state="disabled", text="⏳ Generating...")
        style = self.style_var.get()
        n_notes = self.notes_var.get()
        bpm = self.bpm_var.get()

        self.log_msg(f"\n🎵 Generating {n_notes} notes — Style: {style}, BPM: {bpm}", "info")

        if self.model is None or self.model.style != style:
            self.log_msg("⚡ Auto-initializing model...", "normal")
            self.model = MusicLSTM(style=style)
            if TF_OK:
                self.model.build_model()

        self.generated_notes = self.model.generate(length=n_notes)

        note_names = []
        for n in self.generated_notes:
            names = ['C','C#','D','D#','E','F','F#','G','G#','A','A#','B']
            note_names.append(names[n % 12])

        self.log_msg(f"✓ Generated notes: {' '.join(note_names[:16])}...", "success")

        # Create MIDI
        create_midi(self.generated_notes, self.midi_file, bpm)
        self.log_msg(f"💾 MIDI saved: {self.midi_file}", "success")

        # Draw visualizer
        self.root.after(0, self.draw_notes)

        self.gen_btn.config(state="normal", text="🎵 Generate Music")
        self.play_btn.config(state="normal")
        self.save_btn.config(state="normal")

    def draw_notes(self):
        self.canvas.delete("all")
        if not self.generated_notes:
            return
        w = self.canvas.winfo_width()
        if w < 10:
            w = 700
        h = 60
        n = len(self.generated_notes)
        bar_w = max(2, w // n - 1)
        colors = ["#6c63ff", "#a78bfa", "#34d399", "#60a5fa", "#f472b6"]
        min_n, max_n = min(self.generated_notes), max(self.generated_notes)
        rng = max(max_n - min_n, 1)
        for i, note_val in enumerate(self.generated_notes):
            x = int(i * w / n)
            bar_h = int(((note_val - min_n) / rng) * (h - 10)) + 5
            color = colors[i % len(colors)]
            self.canvas.create_rectangle(x, h - bar_h, x + bar_w, h,
                                          fill=color, outline="")

    def play_music(self):
        if not os.path.exists(self.midi_file):
            self.log_msg("⚠ No MIDI file found. Generate music first!", "error")
            return
        if PYGAME_OK:
            result = play_midi(self.midi_file)
            if result:
                self.log_msg("▶ Playing MIDI...", "success")
            else:
                self.log_msg("⚠ Could not play. Try opening the MIDI file manually.", "error")
        else:
            self.log_msg(f"⚠ pygame not installed. Open '{self.midi_file}' manually!", "error")
            self.log_msg("  Install: pip install pygame", "error")
            os.startfile(self.midi_file) if os.name == 'nt' else None

    def save_midi(self):
        path = filedialog.asksaveasfilename(
            defaultextension=".mid",
            filetypes=[("MIDI files", "*.mid"), ("All files", "*.*")],
            initialfile="my_ai_music.mid"
        )
        if path:
            import shutil
            shutil.copy(self.midi_file, path)
            self.log_msg(f"✅ Saved to: {path}", "success")


# ── Run ──
if __name__ == "__main__":
    root = tk.Tk()
    app = MusicGenApp(root)
    root.mainloop()