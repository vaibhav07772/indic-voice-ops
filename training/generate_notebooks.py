import json
import os

os.makedirs("training", exist_ok=True)


def make_nb(cells):
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    return nb


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }


# =========================================================
# 01_finetune_whisper_indic.ipynb
# =========================================================
nb1 = make_nb([
    md("# 🎙️ 01 — Fine-Tuning Whisper-small (Hindi / Marathi)\n\n"
       "Is notebook me hum `openai/whisper-small` ko Common Voice Hindi/Marathi par fine-tune karenge.\n\n"
       "**Goal:** Zero-shot WER (jo ~45% ho sakta hai) ko ~18–20% tak laana."),
    md("## 1. Install Dependencies (Colab / Kaggle GPU)"),
    code("%pip install --upgrade datasets[audio] transformers accelerate evaluate jiwer librosa soundfile tensorboard"),
    md("## 2. Imports & Config\n\n`LANG = 'hi'` ya `'mr'` set karo."),
    code("""import torch
from dataclasses import dataclass
from typing import Any, Dict, List, Union
from datasets import load_dataset, Audio
from transformers import (
    WhisperFeatureExtractor, WhisperTokenizer, WhisperProcessor,
    WhisperForConditionalGeneration, Seq2SeqTrainingArguments, Seq2SeqTrainer,
)

LANG = "hi"  # change to "mr" for Marathi
DATASET = "mozilla-foundation/common_voice_11_0"
MODEL_ID = "openai/whisper-small"
OUTPUT_DIR = f"./whisper-small-{LANG}"
LANG_NAME = "Hindi" if LANG == "hi" else "Marathi"
"""),
    md("## 3. Load Dataset\n\nNote: Common Voice ke liye HuggingFace login (`notebook_login`) aur terms accept karna zaroori hai."),
    code("""from huggingface_hub import notebook_login
notebook_login()

ds = load_dataset(DATASET, LANG, use_auth_token=True)
ds = ds.remove_columns(["accent", "age", "client_id", "down_votes",
                        "gender", "locale", "path", "segment", "up_votes"])
ds = ds.cast_column("audio", Audio(sampling_rate=16000))
ds"""),
    md("## 4. Processor & Feature Extraction"),
    code("""feature_extractor = WhisperFeatureExtractor.from_pretrained(MODEL_ID)
tokenizer = WhisperTokenizer.from_pretrained(MODEL_ID, language=LANG_NAME, task="transcribe")
processor = WhisperProcessor.from_pretrained(MODEL_ID, language=LANG_NAME, task="transcribe")

def prepare_dataset(batch):
    audio = batch["audio"]
    batch["input_features"] = feature_extractor(
        audio["array"], sampling_rate=audio["sampling_rate"]
    ).input_features[0]
    batch["labels"] = tokenizer(batch["sentence"]).input_ids
    return batch

ds = ds.map(prepare_dataset, remove_columns=ds.column_names["train"], num_proc=4)
"""),
    md("## 5. Data Collator"),
    code("""@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any
    decoder_start_token_id: int

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]):
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")
        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch
"""),
    md("## 6. Load Model & Training"),
    code("""model = WhisperForConditionalGeneration.from_pretrained(MODEL_ID)
model.generation_config.language = LANG_NAME.lower()
model.generation_config.task = "transcribe"
model.generation_config.forced_decoder_ids = None

args = Seq2SeqTrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    gradient_accumulation_steps=2,
    learning_rate=1e-5,
    warmup_steps=500,
    max_steps=4000,
    fp16=torch.cuda.is_available(),
    eval_strategy="steps",
    eval_steps=1000,
    save_steps=1000,
    logging_steps=50,
    predict_with_generate=True,
    generation_max_length=225,
    gradient_checkpointing=True,
    report_to=["tensorboard"],
)

trainer = Seq2SeqTrainer(
    args=args,
    model=model,
    train_dataset=ds["train"],
    eval_dataset=ds["test"],
    data_collator=DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id,
    ),
    tokenizer=processor.feature_extractor,
)

trainer.train()
trainer.save_model(OUTPUT_DIR)
processor.save_pretrained(OUTPUT_DIR)
print("Fine-tuned model saved to:", OUTPUT_DIR)
"""),
])

with open("training/01_finetune_whisper_indic.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb1, f, indent=2, ensure_ascii=False)


# =========================================================
# 02_evaluate_wer_cer.ipynb
# =========================================================
nb2 = make_nb([
    md("# 📊 02 — WER / CER / RTF Evaluation (Before vs After Fine-Tuning)\n\n"
       "Zero-shot Whisper-small vs Fine-tuned model ka comparison table banayenge."),
    code("%pip install --upgrade evaluate jiwer datasets[audio] transformers torch librosa"),
    code("""import time
import torch
import evaluate as hf_evaluate
from datasets import load_dataset, Audio
from transformers import WhisperProcessor, WhisperForConditionalGeneration

LANG = "hi"
LANG_NAME = "Hindi" if LANG == "hi" else "Marathi"
FT_MODEL = f"./whisper-small-{LANG}"
ZERO_SHOT = "openai/whisper-small"

wer_metric = hf_evaluate.load("wer")
cer_metric = hf_evaluate.load("cer")

ds = load_dataset("mozilla-foundation/common_voice_11_0", LANG, split="test[:100]", use_auth_token=True)
ds = ds.cast_column("audio", Audio(sampling_rate=16000))
"""),
    md("## Evaluate Function"),
    code("""def evaluate_model(model_id_or_path):
    processor = WhisperProcessor.from_pretrained(model_id_or_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = WhisperForConditionalGeneration.from_pretrained(model_id_or_path).to(device)
    model.eval()

    preds, refs, latencies = [], [], []
    total_audio = 0.0

    for sample in ds:
        audio = sample["audio"]["array"]
        dur = len(audio) / 16000.0
        total_audio += dur
        inputs = processor(audio, sampling_rate=16000, return_tensors="pt").input_features.to(device)

        t0 = time.time()
        with torch.no_grad():
            ids = model.generate(inputs, max_new_tokens=225)
        latencies.append((time.time() - t0) * 1000)

        pred = processor.batch_decode(ids, skip_special_tokens=True)[0]
        preds.append(pred)
        refs.append(sample["sentence"])

    wer = wer_metric.compute(predictions=preds, references=refs) * 100
    cer = cer_metric.compute(predictions=preds, references=refs) * 100
    p95 = sorted(latencies)[int(len(latencies) * 0.95) - 1] if latencies else 0
    avg_ms = sum(latencies) / len(latencies)
    rtf = (sum(latencies) / 1000.0) / total_audio if total_audio else 0
    return {"WER": round(wer, 2), "CER": round(cer, 2), "RTF": round(rtf, 3), "P95_ms": int(p95), "Avg_ms": int(avg_ms)}

zero_shot_res = evaluate_model(ZERO_SHOT)
ft_res = evaluate_model(FT_MODEL)

print("Zero-shot:", zero_shot_res)
print("Fine-tuned:", ft_res)
"""),
    md("## Save Results Table (`wer_results.md`)"),
    code("""with open("wer_results.md", "w", encoding="utf-8") as f:
    f.write(f"# WER / CER Evaluation — {LANG_NAME}\\n\\n")
    f.write("| Model | WER (%) | CER (%) | RTF | P95 Latency (ms) | Avg Latency (ms) |\\n")
    f.write("|---|---|---|---|---|---|\\n")
    f.write(f"| whisper-small zero-shot | {zero_shot_res['WER']} | {zero_shot_res['CER']} | {zero_shot_res['RTF']} | {zero_shot_res['P95_ms']} | {zero_shot_res['Avg_ms']} |\\n")
    f.write(f"| whisper-small fine-tuned ({LANG}) | {ft_res['WER']} | {ft_res['CER']} | {ft_res['RTF']} | {ft_res['P95_ms']} | {ft_res['Avg_ms']} |\\n")
print("Saved wer_results.md")
"""),
])

with open("training/02_evaluate_wer_cer.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb2, f, indent=2, ensure_ascii=False)


# =========================================================
# 03_quantize_ct2_int8.ipynb
# =========================================================
nb3 = make_nb([
    md("# ⚡ 03 — Quantize Fine-Tuned Whisper to CTranslate2 int8 (faster-whisper)\n\n"
       "Fine-tuned HuggingFace model ko CTranslate2 int8 me convert karke `faster-whisper` ke saath benchmark karenge."),
    code("%pip install ctranslate2 faster-whisper transformers torch soundfile"),
    code("""from ctranslate2.converters import TransformersConverter

MODEL_DIR = "./whisper-small-hi"        # fine-tuned HF model
OUT_DIR = "./whisper-small-hi-ct2-int8"

converter = TransformersConverter(MODEL_DIR)
converter.convert(OUT_DIR, quantization="int8", force=True)
print("Exported quantized model to:", OUT_DIR)
"""),
    md("## Benchmark with faster-whisper"),
    code("""import time, os
from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio

model = WhisperModel(OUT_DIR, device="cpu", compute_type="int8")

# Use any sample mp3/wav (jaise test_audio.mp3)
AUDIO_FILE = "../test_audio.mp3"
if os.path.exists(AUDIO_FILE):
    audio = decode_audio(AUDIO_FILE, sampling_rate=16000)
    dur = len(audio) / 16000.0

    t0 = time.time()
    segments, info = model.transcribe(audio, language="hi", beam_size=1)
    segs = list(segments)
    elapsed = time.time() - t0

    text = " ".join(s.text.strip() for s in segs)
    avg_logprob = sum(s.avg_logprob for s in segs) / len(segs) if segs else 0
    print("Transcript:", text)
    print(f"RTF: {elapsed / dur:.3f} | STT ms: {int(elapsed*1000)} | avg_logprob: {avg_logprob:.2f}")
else:
    print("Place a sample audio file at ../test_audio.mp3 to benchmark.")
"""),
    md("## Use in Indic VoiceOps\n\n"
       "`.env` me set karo:\n"
       "```env\n"
       "STT_MODEL_PATH=./whisper-small-hi-ct2-int8\n"
       "DEFAULT_LANG=hi\n"
       "```\n"
       "Phir `STTEngine()` automatically is quantized model ko load karega."),
])

with open("training/03_quantize_ct2_int8.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb3, f, indent=2, ensure_ascii=False)

print("✅ Generated 3 notebooks in training/")