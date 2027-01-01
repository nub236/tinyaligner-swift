import { buildSRT } from './srt';
import type { AlignmentResult, TimedToken } from './types';

// The original web demo ran the ONNX model in the browser.
// This version sends the audio and text to the local Swift engine (TinyAligner)
// through POST /align, and converts its result to the shape the UI expects.

interface BackendWord {
  word: string;
  original: string;
  start: number;
  end: number;
}

interface BackendResult {
  duration: number;
  words: BackendWord[];
  phones: { phone: string; start: number; end: number }[];
  phoneNames: string[];
  tokens: string[];
  error?: string;
}

async function blobToBase64(blob: Blob): Promise<string> {
  const bytes = new Uint8Array(await blob.arrayBuffer());
  let binary = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

async function getAudioBlob(audioSource: File | string): Promise<{ blob: Blob; filename: string }> {
  if (typeof audioSource !== 'string') {
    return { blob: audioSource, filename: audioSource.name || 'audio.wav' };
  }
  const res = await fetch(audioSource);
  if (!res.ok) throw new Error('Failed to load audio file.');
  const blob = await res.blob();
  const filename = audioSource.split('/').pop() || 'audio.wav';
  return { blob, filename };
}

function buildCharIntervals(words: TimedToken[]): TimedToken[] {
  const out: TimedToken[] = [];
  for (const w of words) {
    const chars = Array.from(w.word);
    if (chars.length === 0) continue;
    const dur = (w.end - w.start) / chars.length;
    chars.forEach((ch, i) => {
      out.push({
        word: ch,
        start: w.start + i * dur,
        end: w.start + (i + 1) * dur,
      });
    });
  }
  return out;
}

export async function runForcedAlignment(audioSource: File | string, text: string): Promise<AlignmentResult> {
  const cleanText = text.trim();
  if (!cleanText) {
    throw new Error('Text is empty.');
  }

  const { blob, filename } = await getAudioBlob(audioSource);
  const body = JSON.stringify({
    filename,
    audio: await blobToBase64(blob),
    text: cleanText,
  });

  const res = await fetch('/align', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body,
  });

  let data: BackendResult;
  try {
    data = (await res.json()) as BackendResult;
  } catch {
    throw new Error('Bad response from the alignment server.');
  }
  if (!res.ok || data.error) {
    throw new Error(data.error || `Alignment failed (${res.status}).`);
  }

  const words: TimedToken[] = data.words.map((w) => ({
    word: w.original || w.word,
    start: w.start,
    end: w.end,
  }));

  return {
    duration: data.duration,
    phones: data.phoneNames,
    words,
    chars: buildCharIntervals(words),
    srt: buildSRT(words),
  };
}

export async function warmupModel(): Promise<void> {
  // The Swift engine runs inside ta-check; nothing to warm up in the browser.
}
