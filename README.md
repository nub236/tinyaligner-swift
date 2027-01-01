# tinyaligner-swift

IMPORTANT: This is worse than just using Apple Speech APIs to transcribe and grab word timestamps.

On OS 26+, you can use SpeechTranscriber, and SFSpeechRecognizer for versions before that.

---

A self-contained Swift package that takes **audio + transcript** and returns
**word and phone timestamps**, fully on-device (Core ML + Accelerate + AVFoundation).
The main app calls `TinyAlignerEngine.align(...)`.

This is a Swift/Core ML port of [TinyAligner](https://github.com/krmanik/tiny-aligner)
(MIT). The model weights and lexicon come from that repo. Only English is supported.

```
Sources/TinyAligner/
  Lexicon.swift          CMUdict-based English lexicon + 258-phone vocabulary
  TextProcessor.swift    Text normalizer (numbers, currency, dates, times,
                         ordinals, abbreviations, acronyms, contractions),
                         tokenizer with original-text mapping, heteronym overrides,
                         stress-stripped ARPAbet -> TinyAligner phone IDs
  G2PModel.swift         Neural G2P fallback (G2P-EN: char embedding -> GRU encoder ->
                         GRU decoder -> linear), used only for words not in the lexicon
  AudioProcessor.swift   AVFoundation decode -> mono 16 kHz float PCM ->
                         40-d log-Mel (25 ms window, 10 ms hop, 80-7600 Hz) -> CMVN
  AcousticModel.swift    Core ML wrapper for TinyAligner.mlpackage
                         (input mel [1,T,40], output log_probs [T,1,258]);
                         runs long input in 12 s chunks with overlap
  CTCAligner.swift       CTC Viterbi forced alignment (20 ms frames) +
                         phone segments -> word intervals
  Engine.swift           TinyAlignerEngine: audio + transcript -> AlignmentResult
  Resources/
    TinyAligner.mlpackage   Core ML model (3.6 MB, float32)
    lexicon_en.json         English lexicon + phone vocabulary (4.8 MB)
    g2p_weights.bin         G2P-EN neural weights (3.3 MB)
Sources/ta-check/        macOS command-line checker
tools/                   Python scripts to rebuild the model and lexicon
reference/align_ref.py   Python reference pipeline (mirrors the browser JS)
LICENSES-G2P-EN-Apache-2.0.txt   License for the G2P-EN weights/code
web/                     Original TinyAligner web UI, connected to the Swift engine
```

## Install (Swift Package Manager)

In Xcode: File > Add Package Dependencies > Enter the repository URL.
Or add it to `Package.swift`:

```swift
.package(url: "https://github.com/nub236/tinyaligner-swift.git", from: "0.1.0")
```

Add the `TinyAligner` library product to your app target.

## Use from the app

```swift
import TinyAligner

let engine = try TinyAlignerEngine.makeDefault()   // load once, keep it

// Audio file (any AVFoundation-readable format):
let result = try engine.align(audioURL: audioURL, transcript: text)

// Or raw Phonon output: mono Float32 samples at 24 kHz:
let result = try engine.align(samples: samples, sampleRate: 24000, transcript: text)

for w in result.words {
    print(w.word, w.original, w.start, w.end)   // seconds
}
```

`AlignmentResult` contains:
- `words`: `[{word (normalized spoken word), original (source text, e.g. "$250"), start, end}]`
- `phones`: `[{phone, start, end}]` (stress-stripped ARPAbet, includes `sil` at both ends)
- `duration`, `tokens`, `phoneNames`, `phoneIds`

Call it off the main thread (it is synchronous). Loading the model the first time
compiles it once (~1 s) and caches the compiled copy in Application Support;
later loads are fast (~0.3 s on an M-series Mac).

### Speed (M-series Mac, release build)

- Whole 323.5 s recording: **2.4 s end to end** (~135x real time), 0.4 s of which
  is log-Mel.
- One 7.6 s sentence: **0.03 s**, excluding model load (~250x real time).
- Long input is run in 12 s chunks with a small overlap, because Core ML's GRU is
  much slower than linear on long sequences (one 323 s call took 29.8 s).
  Sentences shorter than 12 s go to the model in one call.
- Accuracy vs the unchunked model on 323.5 s: same words, mean time change
  0.001 s, largest 0.08 s.

Not yet verified: on-device run on iPhone; background/noisy recordings; more
speakers/accents.

## Web test UI

The original Svelte web demo, connected to the Swift engine through a small
Python server:

```bash
python3 web/server.py      # http://127.0.0.1:8765
```

To change the UI: `cd web && npm install && npm run build`.

## Rebuild artifacts

The upstream checkout is not committed. To rebuild the model or lexicon:

```bash
git clone https://github.com/krmanik/tiny-aligner.git ref
python3 tools/convert_model.py     # ONNX -> Sources/.../TinyAligner.mlpackage
                                   # (needs onnx, onnxruntime, torch, coremltools)
python3 tools/build_lexicon.py     # lexicon_en.json from ref/browser/public/lexicon.json
git clone https://github.com/Kyubyong/g2p.git ref/g2p-en/g2p
python3 tools/build_g2p_weights.py # g2p_weights.bin from ref/g2p-en/g2p/g2p_en/checkpoint20.npz
swift build -c release             # build package + ta-check
.build/release/ta-check <audio> <transcript.txt> [--dump prefix]
.build/release/ta-check --text transcript.txt   # inspect normalization/phones
```

## Model conversion notes

- coremltools 5.2's ONNX converter does not work on `model.onnx`: opset 17
  `Unsqueeze` fails, and after patching to opset 11 its GRU converter cannot
  handle the bidirectional GRU. The model is rebuilt in PyTorch from the ONNX
  weights and converted with coremltools 9 to a float32 MLProgram.
- Float32 was used because float16 changed argmax on ~0.4% of frames; float32
  matches ONNX exactly and alignment is identical.
- Neural G2P: words missing from the ~125k-word lexicon go through the G2P-EN
  GRU model ported to Swift (`G2PModel.swift`, weights from Kyubyong/g2p,
  Apache 2.0). A small letter/digraph rule table remains only as a fallback if
  the weights are missing. The port matches the NumPy reference on test words.
- Heteronyms are handled by a small context rule table.
- Chinese examples in the upstream repo do not work with the English-only
  lexicon shipped here. The model itself is bilingual.

## License

MIT. See `LICENSE`. Credit to [krmanik/tiny-aligner](https://github.com/krmanik/tiny-aligner)
for the model, lexicon, and web UI code. Neural G2P from
[Kyubyong/g2p](https://github.com/Kyubyong/g2p) (Apache License 2.0, see
`LICENSES-G2P-EN-Apache-2.0.txt`). Upstream data: CMUdict (public domain),
LibriSpeech (CC BY 4.0), AISHELL-1 (Apache 2.0).
