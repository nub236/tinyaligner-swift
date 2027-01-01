#!/usr/bin/env python3
"""Reference TinyAligner pipeline: audio + text -> word timestamps.

Mirrors browser/src/lib/alignment (audio.ts, lexicon.ts, ctc.ts, engine.ts).
Usage: python3 align_ref.py <audio> <text> [--json out.json] [--dump prefix]
"""
import argparse, json, math, re, sys, wave
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent / "ref"
SAMPLE_RATE, N_MELS, WIN_LENGTH, HOP_LENGTH, N_FFT = 16000, 40, 400, 160, 512
F_MIN, F_MAX = 80, 7600
OUTPUT_FRAME_S = 0.020


def hz_to_mel(hz): return 2595.0 * math.log10(1.0 + hz / 700.0)
def mel_to_hz(mel): return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_mel_filterbank():
    n_freqs = N_FFT // 2 + 1
    mel_min, mel_max = hz_to_mel(F_MIN), hz_to_mel(F_MAX)
    mel_pts = np.array([mel_min + (i / (N_MELS + 1)) * (mel_max - mel_min) for i in range(N_MELS + 2)])
    hz_pts = np.array([mel_to_hz(m) for m in mel_pts])
    bins = np.floor(((N_FFT + 1) * hz_pts) / SAMPLE_RATE).astype(int)
    filters = np.zeros((N_MELS, n_freqs), dtype=np.float32)
    for m in range(1, N_MELS + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        for k in range(left, center):
            if 0 <= k < n_freqs and center > left: filters[m - 1, k] = (k - left) / (center - left)
        for k in range(center, right):
            if 0 <= k < n_freqs and right > center: filters[m - 1, k] = (right - k) / (right - center)
    return filters


MEL_FILTERS = build_mel_filterbank()
WINDOW = np.hanning(WIN_LENGTH + 0).astype(np.float32)  # replaced below by periodic hann like fft.ts


def hann_window(n):
    # mirror fft.ts hannWindow
    return np.array([0.5 - 0.5 * math.cos((2 * math.pi * i) / (n - 1)) for i in range(n)], dtype=np.float32)


WINDOW = hann_window(WIN_LENGTH)


def reflect_pad(signal, pad):
    n = len(signal)
    idx = np.arange(len(signal) + 2 * pad) - pad
    while True:
        neg = idx < 0
        if not neg.any(): break
        idx[neg] = -idx[neg]
        over = idx >= n
        if not over.any(): break
        idx[over] = 2 * n - 2 - idx[over]
    return signal[idx]


def extract_log_mel(signal):
    signal = np.asarray(signal, dtype=np.float32)
    padded = reflect_pad(signal, N_FFT // 2)
    n_frames = max(1, (len(padded) - N_FFT) // HOP_LENGTH + 1)
    n_freqs = N_FFT // 2 + 1
    mel = np.zeros((n_frames, N_MELS), dtype=np.float32)
    for t in range(n_frames):
        frame = np.zeros(N_FFT, dtype=np.float32)
        seg = padded[t * HOP_LENGTH: t * HOP_LENGTH + WIN_LENGTH]
        frame[:len(seg)] = seg * WINDOW[:len(seg)]
        spec = np.fft.rfft(frame)
        power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
        e = MEL_FILTERS @ power[:n_freqs]
        mel[t] = np.log(e + 1e-6)
    mean = mel.mean()
    std = mel.std() + 1e-5
    mel = (mel - mean) / std
    return mel.astype(np.float32), len(signal) / SAMPLE_RATE


def resample_to_16k(signal, sr):
    if sr == SAMPLE_RATE: return signal.astype(np.float32)
    from math import gcd
    from scipy.signal import resample_poly
    g = gcd(int(sr), SAMPLE_RATE)
    return resample_poly(signal.astype(np.float64), SAMPLE_RATE // g, int(sr) // g).astype(np.float32)


def load_audio(path):
    import soundfile as sf
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = data.mean(axis=1).astype(np.float32)
    return resample_to_16k(mono, sr)


# ---------- lexicon / text ----------

def load_lexicon():
    return json.loads((ROOT / "browser/public/lexicon.json").read_text(encoding="utf-8"))


def tokenize(text):
    segments = re.findall(r"[A-Za-z0-9'\-]+|[^A-Za-z0-9'\-]+", text.strip())
    tokens = []
    for seg in segments:
        s = seg.strip()
        if not s: continue
        if re.fullmatch(r"[A-Za-z0-9'\-]+", s): tokens.append(s)
        elif re.search(r"\s", s): tokens.extend(s.split())
        else:
            no_punct = re.sub(r"[\W_]+", "", s).strip()
            if not no_punct: continue
            # Chinese: per character (jieba unavailable; simple char split)
            tokens.extend(list(no_punct))
    return tokens


def token_to_phones(token, lex, p2i):
    entry = lex.get(token) or lex.get(token.upper()) or lex.get(token.lower())
    if entry is not None:
        if any(ph in p2i and ph != "<unk>" for ph in entry): return list(entry)
    out, has_known = [], False
    for ch in token:
        if ch in lex:
            out.extend(lex[ch]); has_known = True
        else:
            out.append("<unk>")
    return out if has_known else ["<unk>"]


def text_to_phones(text, data):
    lex, p2i = data["lexicon"], data["phone2idx"]
    tokens = tokenize(text)
    phones, ids, counts = [], [], []
    if "sil" in p2i:
        phones.append("sil"); ids.append(p2i["sil"])
    for tok in tokens:
        p = token_to_phones(tok, lex, p2i)
        counts.append(len(p)); phones.extend(p)
        ids.extend(p2i.get(ph, p2i.get("<unk>", 0)) for ph in p)
    if "sil" in p2i:
        phones.append("sil"); ids.append(p2i["sil"])
    return tokens, phones, ids, counts


# ---------- CTC ----------

def ctc_forced_align(log_probs, phone_ids, blank=0):
    T, V = log_probs.shape
    path = [blank]
    for p in phone_ids: path += [p, blank]
    S = len(path)
    NEG = -1e12
    alpha = np.full(S, NEG); new = np.full(S, NEG)
    alpha[0] = log_probs[0, blank]
    if S > 1: alpha[1] = log_probs[0, path[1]]
    bp = np.zeros((T, S), dtype=np.int32)
    for t in range(1, T):
        new.fill(NEG)
        for s in range(S):
            best_prev, best_val = s, alpha[s]
            if s > 0 and alpha[s - 1] > best_val: best_val, best_prev = alpha[s - 1], s - 1
            if s > 1 and path[s] != blank and path[s] != path[s - 2] and alpha[s - 2] > best_val:
                best_val, best_prev = alpha[s - 2], s - 2
            new[s] = best_val + log_probs[t, path[s]]
            bp[t, s] = best_prev
        alpha[:] = new
    end = S - 1
    if S > 1 and alpha[S - 2] > alpha[S - 1]: end = S - 2
    st = np.zeros(T, dtype=np.int32)
    s = end
    for t in range(T - 1, -1, -1):
        st[t] = s; s = bp[t, s]
    return [-1 if st[t] % 2 == 0 else (st[t] - 1) >> 1 for t in range(T)]


def extract_segments(frame_phone, phones, shift=OUTPUT_FRAME_S):
    if not frame_phone: return []
    out = []
    prev, start = frame_phone[0], 0
    for t in range(1, len(frame_phone)):
        idx = frame_phone[t]
        if idx != prev:
            out.append({"word": phones[prev] if prev >= 0 else "", "start": start * shift, "end": t * shift})
            start, prev = t, idx
    out.append({"word": phones[prev] if prev >= 0 else "", "start": start * shift, "end": len(frame_phone) * shift})
    return out


def build_word_intervals(tokens, phone_intervals, counts):
    out, off = [], 1
    def gs(i): return 0 if i < 0 or i >= len(phone_intervals) else phone_intervals[i]["start"]
    def ge(i):
        if i < 0: return 0
        if i >= len(phone_intervals): return phone_intervals[-1]["end"] if phone_intervals else 0
        return phone_intervals[i]["end"]
    for i, tok in enumerate(tokens):
        n = counts[i]
        out.append({"word": tok, "start": gs(off - 1), "end": ge(off + n - 2)})
        off += n
    return out


def align(audio_path, text, model_path=None, dump=None):
    import onnxruntime as ort
    data = load_lexicon()
    tokens, phones, ids, counts = text_to_phones(text, data)
    wav = load_audio(audio_path)
    mel, duration = extract_log_mel(wav)
    sess = ort.InferenceSession(str(model_path or (ROOT / "browser/public/model.onnx")), providers=["CPUExecutionProvider"])
    out = sess.run(None, {"mel": mel[None, :, :]})[0]  # [1, T', V] or [T', V]
    out = np.asarray(out)
    if out.ndim == 3: out = out[0]
    blank = data["phone2idx"].get("<blank>", 0)
    fp = ctc_forced_align(out, ids, blank)
    segs = [s for s in extract_segments(fp, phones) if s["word"]]
    words = build_word_intervals(tokens, segs, counts)
    res = {"duration": duration, "tokens": tokens, "phones": phones, "phoneIds": ids,
           "segments": segs, "words": words}
    if dump:
        np.save(dump + "_mel.npy", mel)
        np.save(dump + "_logprobs.npy", out)
        Path(dump + "_phones.json").write_text(json.dumps({"tokens": tokens, "phones": phones, "ids": ids, "counts": counts}))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("audio"); ap.add_argument("text")
    ap.add_argument("--json"); ap.add_argument("--dump")
    a = ap.parse_args()
    r = align(a.audio, a.text, dump=a.dump)
    if a.json: Path(a.json).write_text(json.dumps(r, indent=1, ensure_ascii=False))
    print(f"duration={r['duration']:.3f}s tokens={len(r['tokens'])} frames={len(r['segments'])}")
    for w in r["words"][:40]:
        print(f"  {w['start']:.2f}-{w['end']:.2f}  {w['word']}")
