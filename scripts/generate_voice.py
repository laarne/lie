"""Generate optional neural roast MP3s. No student data or answers are used.
Run from the repository root with Python 3.11+, ffmpeg, torch, transformers,
numpy and scipy installed. Meta MMS weights: CC BY-NC 4.0.
Use only for noncommercial education; review pronunciation before publishing.
"""
import json
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from scipy.io.wavfile import write
from transformers import AutoTokenizer, VitsModel

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "audio"
OUT.mkdir(exist_ok=True)
match = re.search(r"const voiceLines=(\{.*?\});", (ROOT / "index.html").read_text(encoding="utf-8"))
if not match:
    raise RuntimeError("Cannot locate voice lines")
lines = json.loads(match.group(1))
manifest = {}
# Use Cebuano for Cebuano-heavy lines, Tagalog otherwise.
# Code-switching still requires native-speaker review.
ceb = re.compile(r"\b(sakto|kaayo|kana|mao|jud|padayon|maayo|boanga|sayop|asa|gikan|gikulbaan|imong|gipili|sus|naunsa|kuyaw|walay|wala|mura|diha|ayaw|gibasi\w*|ginoo|bai|nimo|uy)\b", re.I)
groups = {"ceb": [], "tgl": []}
for kind, pool in lines.items():
    for index, text in enumerate(pool):
        groups["ceb" if ceb.search(text) else "tgl"].append((kind, index, text))

torch.set_num_threads(2)
torch.manual_seed(42)
for language, entries in groups.items():
    model_id = "facebook/mms-tts-" + language
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = VitsModel.from_pretrained(model_id).eval()
    for kind, index, text in entries:
        target = OUT / f"{kind}-{index:02d}.mp3"
        with torch.inference_mode():
            waveform = model(**tokenizer(text, return_tensors="pt")).waveform.squeeze().cpu().numpy()
        peak = max(float(np.max(np.abs(waveform))), 1e-8)
        pcm = (np.clip(waveform / peak * 0.88, -1, 1) * 32767).astype(np.int16)
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "voice.wav"
            write(wav, model.config.sampling_rate, pcm)
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav), "-codec:a", "libmp3lame", "-b:a", "64k", str(target)], check=True)
        manifest[text] = "/audio/" + target.name
    del model, tokenizer
(OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
(OUT / "ATTRIBUTION.txt").write_text("Generated using Meta MMS Tagalog and Cebuano models. CC BY-NC 4.0.\nhttps://huggingface.co/facebook/mms-tts-tgl\nhttps://huggingface.co/facebook/mms-tts-ceb\nhttps://creativecommons.org/licenses/by-nc/4.0/\nGenerated audio for noncommercial education.\n", encoding="utf-8")
print(f"Generated {len(manifest)} clips. Review their pronunciation and quality before publishing.")
