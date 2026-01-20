# Open Source LLM Integration Guide for NVIDIA Riva

## Overview

This guide explains how to replace proprietary/paid LLM services with **fully open source alternatives** while keeping NVIDIA Riva for ASR (Speech-to-Text) and TTS (Text-to-Speech).

---

## NVIDIA Riva Production Licensing Explained

### Current Setup (Development/Evaluation)
Your Riva quickstart uses NGC (NVIDIA GPU Cloud) to download models. This is **free for evaluation** but has restrictions:

```bash
# From config.sh - these are for production licensing
# RIVA_API_KEY=<ngc api key>
# RIVA_API_NGC_ORG=<ngc organization>
# RIVA_EULA=accept
```

### Production Requirements

| Aspect | Development (Free) | Production (Paid) |
|--------|-------------------|-------------------|
| **License** | NGC free tier | NVIDIA AI Enterprise |
| **Cost** | $0 | ~$4,500/GPU/year |
| **Support** | Community only | 24/7 Enterprise support |
| **SLA** | None | Included |
| **Use Case** | Eval, Dev, PoC | Commercial deployment |

### How to Get Production License
1. Contact NVIDIA Sales: https://www.nvidia.com/en-us/data-center/products/ai-enterprise/
2. Purchase NVIDIA AI Enterprise subscription
3. Receive enterprise NGC credentials
4. Update `config.sh` with your credentials
5. Set `RIVA_EULA=accept`

---

## Open Source Alternative: Complete Stack

Instead of paying for NVIDIA AI Enterprise + cloud LLMs, you can run a **fully open source stack**:

```
┌─────────────────────────────────────────────────────────────────┐
│                    OPEN SOURCE IVR STACK                        │
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │                 ASR (Speech-to-Text)                      │  │
│  │  Option A: NVIDIA Riva (if licensed)                      │  │
│  │  Option B: Whisper (OpenAI open source)                   │  │
│  │  Option C: Faster-Whisper (optimized)                     │  │
│  │  Option D: Vosk (lightweight)                             │  │
│  └─────────────────────┬────────────────────────────────────┘  │
│                        │                                        │
│                        ▼                                        │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │                 LLM (Reasoning)                           │  │
│  │  • Llama 3.3 70B (best quality)                          │  │
│  │  • Llama 3.1 8B (balanced)                               │  │
│  │  • Mistral 7B (fast)                                     │  │
│  │  • Qwen 2.5 (multilingual)                               │  │
│  │                                                           │  │
│  │  Serving: vLLM, Ollama, or TensorRT-LLM                  │  │
│  └─────────────────────┬────────────────────────────────────┘  │
│                        │                                        │
│                        ▼                                        │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │                 TTS (Text-to-Speech)                      │  │
│  │  Option A: NVIDIA Riva (if licensed)                      │  │
│  │  Option B: Coqui TTS (open source)                        │  │
│  │  Option C: Piper TTS (fast, lightweight)                  │  │
│  │  Option D: XTTS v2 (voice cloning)                        │  │
│  └──────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

---

## Recommended Open Source LLMs

### Tier 1: Best Quality (Requires 40GB+ VRAM)

| Model | Parameters | Strengths | Download |
|-------|------------|-----------|----------|
| **Llama 3.3 70B** | 70B | Best reasoning, instruction following | `ollama pull llama3.3:70b` |
| **Qwen 2.5 72B** | 72B | Excellent multilingual, coding | `ollama pull qwen2.5:72b` |
| **DeepSeek V3** | 671B (MoE) | State-of-art reasoning | HuggingFace |

### Tier 2: Balanced (16-24GB VRAM)

| Model | Parameters | Strengths | Download |
|-------|------------|-----------|----------|
| **Llama 3.1 8B** | 8B | Great quality/speed ratio | `ollama pull llama3.1:8b` |
| **Mistral 7B** | 7B | Very fast, good quality | `ollama pull mistral` |
| **Qwen 2.5 14B** | 14B | Strong reasoning | `ollama pull qwen2.5:14b` |

### Tier 3: Lightweight (8-12GB VRAM)

| Model | Parameters | Strengths | Download |
|-------|------------|-----------|----------|
| **Phi-3 Mini** | 3.8B | Surprisingly capable | `ollama pull phi3` |
| **Llama 3.2 3B** | 3B | Fast for simple tasks | `ollama pull llama3.2:3b` |
| **Gemma 2 9B** | 9B | Google's efficient model | `ollama pull gemma2:9b` |

### My Recommendation for IVR

For your use case (voice IVR with Riva ASR/TTS), I recommend:

**Primary:** `Llama 3.1 8B` or `Mistral 7B`
- Fast enough for voice (< 500ms response)
- Good instruction following
- Works well with conversation context
- Fits on most NVIDIA GPUs

**If you have A100/H100:** `Llama 3.3 70B`
- Best quality responses
- Still fast with tensor parallelism

---

## Setup Guide: Open Source LLM with Ollama

### Step 1: Install Ollama (Easiest Method)

```bash
# On your NVIDIA VM (Linux)
curl -fsSL https://ollama.com/install.sh | sh

# Verify NVIDIA GPU detected
ollama --version
nvidia-smi
```

### Step 2: Pull Your Chosen Model

```bash
# Recommended for IVR (balanced)
ollama pull llama3.1:8b

# Or for faster responses
ollama pull mistral

# Or for best quality (needs 40GB+ VRAM)
ollama pull llama3.3:70b
```

### Step 3: Start Ollama Server

```bash
# Start server (runs on port 11434 by default)
ollama serve

# Or run as systemd service
sudo systemctl enable ollama
sudo systemctl start ollama
```

### Step 4: Test the Model

```bash
# Quick test
ollama run llama3.1:8b "Hello, how can I help you today?"

# Or via API
curl http://localhost:11434/api/generate -d '{
  "model": "llama3.1:8b",
  "prompt": "Hello, how can I help you?",
  "stream": false
}'
```

---

## Setup Guide: vLLM (Higher Performance)

For production with higher throughput, use vLLM:

### Step 1: Install vLLM

```bash
pip install vllm
```

### Step 2: Download Model from HuggingFace

```bash
# Login to HuggingFace (for gated models like Llama)
huggingface-cli login

# Model will auto-download on first run
```

### Step 3: Start vLLM Server

```bash
# For Llama 3.1 8B
python -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --host 0.0.0.0 \
    --port 8000 \
    --gpu-memory-utilization 0.9

# For Mistral 7B
python -m vllm.entrypoints.openai.api_server \
    --model mistralai/Mistral-7B-Instruct-v0.3 \
    --host 0.0.0.0 \
    --port 8000
```

### Step 4: Use OpenAI-Compatible API

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="not-needed"  # vLLM doesn't require API key
)

response = client.chat.completions.create(
    model="meta-llama/Llama-3.1-8B-Instruct",
    messages=[
        {"role": "system", "content": "You are a helpful IVR assistant."},
        {"role": "user", "content": "I want to check my account balance"}
    ],
    max_tokens=150
)
print(response.choices[0].message.content)
```

---

## Integration: Open Source LLM + Riva ASR/TTS

### Updated IVR Pipeline Example

Create a new file `ivr_opensource_pipeline.py`:

```python
#!/usr/bin/env python3
"""
Open Source IVR Pipeline
- NVIDIA Riva: ASR (Speech-to-Text) + TTS (Text-to-Speech)
- Ollama/vLLM: LLM (Reasoning)

No cloud API keys required!
"""

import io
import wave
import requests
import riva.client

# ============================================
# CONFIGURATION
# ============================================

# Riva server (your existing setup)
RIVA_SERVER = "localhost:50051"

# LLM Configuration (choose one)
LLM_BACKEND = "ollama"  # or "vllm"
OLLAMA_URL = "http://localhost:11434"
VLLM_URL = "http://localhost:8000"
LLM_MODEL = "llama3.1:8b"  # or your chosen model

# System prompt for IVR
SYSTEM_PROMPT = """You are a helpful customer service assistant for an IVR system.
Rules:
- Keep responses concise (2-3 sentences maximum)
- Ask one question at a time
- Be professional and helpful
- If you can't help, offer to transfer to a human agent
- Never make up information you don't have"""

# ============================================
# LLM CLIENT
# ============================================

class OpenSourceLLM:
    def __init__(self, backend="ollama", model="llama3.1:8b"):
        self.backend = backend
        self.model = model
        self.conversation_history = []

    def get_response(self, user_input: str) -> str:
        """Get response from open source LLM."""

        # Add user message to history
        self.conversation_history.append({
            "role": "user",
            "content": user_input
        })

        if self.backend == "ollama":
            response = self._call_ollama()
        elif self.backend == "vllm":
            response = self._call_vllm()
        else:
            raise ValueError(f"Unknown backend: {self.backend}")

        # Add assistant response to history
        self.conversation_history.append({
            "role": "assistant",
            "content": response
        })

        return response

    def _call_ollama(self) -> str:
        """Call Ollama API."""
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT}
            ] + self.conversation_history,
            "stream": False,
            "options": {
                "temperature": 0.7,
                "num_predict": 150  # Max tokens
            }
        }

        response = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json=payload,
            timeout=30
        )
        response.raise_for_status()
        return response.json()["message"]["content"]

    def _call_vllm(self) -> str:
        """Call vLLM OpenAI-compatible API."""
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT}
            ] + self.conversation_history,
            "max_tokens": 150,
            "temperature": 0.7
        }

        response = requests.post(
            f"{VLLM_URL}/v1/chat/completions",
            json=payload,
            timeout=30
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]

    def reset_conversation(self):
        """Clear conversation history for new call."""
        self.conversation_history = []


# ============================================
# RIVA ASR CLIENT
# ============================================

class RivaASR:
    def __init__(self, server=RIVA_SERVER):
        self.auth = riva.client.Auth(uri=server)
        self.asr_service = riva.client.ASRService(self.auth)

    def transcribe_audio(self, audio_bytes: bytes, sample_rate: int = 16000) -> str:
        """Transcribe audio bytes to text."""
        config = riva.client.RecognitionConfig(
            encoding=riva.client.AudioEncoding.LINEAR_PCM,
            language_code="en-US",
            max_alternatives=1,
            enable_automatic_punctuation=True,
            sample_rate_hertz=sample_rate,
            audio_channel_count=1,
        )

        response = self.asr_service.offline_recognize(audio_bytes, config)

        if response.results:
            return response.results[0].alternatives[0].transcript
        return ""

    def transcribe_file(self, file_path: str) -> str:
        """Transcribe a WAV file."""
        with wave.open(file_path, 'rb') as wf:
            sample_rate = wf.getframerate()
            audio_bytes = wf.readframes(wf.getnframes())

        return self.transcribe_audio(audio_bytes, sample_rate)


# ============================================
# RIVA TTS CLIENT
# ============================================

class RivaTTS:
    def __init__(self, server=RIVA_SERVER):
        self.auth = riva.client.Auth(uri=server)
        self.tts_service = riva.client.SpeechSynthesisService(self.auth)

    def synthesize(self, text: str, output_file: str = None) -> bytes:
        """Convert text to speech."""
        req = {
            "text": text,
            "language_code": "en-US",
            "encoding": riva.client.AudioEncoding.LINEAR_PCM,
            "sample_rate_hz": 16000,
        }

        response = self.tts_service.synthesize(**req)
        audio_bytes = response.audio

        if output_file:
            with wave.open(output_file, 'wb') as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)  # 16-bit
                wf.setframerate(16000)
                wf.writeframes(audio_bytes)

        return audio_bytes

    def synthesize_streaming(self, text: str):
        """Stream TTS for lower latency."""
        req = {
            "text": text,
            "language_code": "en-US",
            "encoding": riva.client.AudioEncoding.LINEAR_PCM,
            "sample_rate_hz": 16000,
        }

        for response in self.tts_service.synthesize_online(**req):
            yield response.audio


# ============================================
# COMPLETE IVR PIPELINE
# ============================================

class OpenSourceIVRPipeline:
    def __init__(self):
        print("Initializing Open Source IVR Pipeline...")
        print(f"  - Riva Server: {RIVA_SERVER}")
        print(f"  - LLM Backend: {LLM_BACKEND}")
        print(f"  - LLM Model: {LLM_MODEL}")

        self.asr = RivaASR()
        self.tts = RivaTTS()
        self.llm = OpenSourceLLM(backend=LLM_BACKEND, model=LLM_MODEL)

        print("Pipeline ready!")

    def process_audio(self, audio_bytes: bytes, sample_rate: int = 16000) -> bytes:
        """
        Complete pipeline: Audio -> Text -> LLM -> Audio

        Returns synthesized audio response.
        """
        # Step 1: ASR - Convert speech to text
        print("\n[ASR] Transcribing audio...")
        transcript = self.asr.transcribe_audio(audio_bytes, sample_rate)
        print(f"[ASR] Transcript: {transcript}")

        if not transcript.strip():
            return self.tts.synthesize("I'm sorry, I couldn't hear you. Could you repeat that?")

        # Step 2: LLM - Generate response
        print("\n[LLM] Generating response...")
        response_text = self.llm.get_response(transcript)
        print(f"[LLM] Response: {response_text}")

        # Step 3: TTS - Convert response to speech
        print("\n[TTS] Synthesizing speech...")
        audio_response = self.tts.synthesize(response_text)
        print(f"[TTS] Generated {len(audio_response)} bytes of audio")

        return audio_response

    def process_file(self, input_wav: str, output_wav: str) -> str:
        """Process a WAV file through the pipeline."""
        # Read input
        with wave.open(input_wav, 'rb') as wf:
            sample_rate = wf.getframerate()
            audio_bytes = wf.readframes(wf.getnframes())

        # Process
        response_audio = self.process_audio(audio_bytes, sample_rate)

        # Write output
        with wave.open(output_wav, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(response_audio)

        return output_wav

    def new_conversation(self):
        """Start a new conversation (clear history)."""
        self.llm.reset_conversation()
        print("\n[Pipeline] Conversation reset")


# ============================================
# MAIN
# ============================================

def main():
    import sys

    print("=" * 60)
    print("OPEN SOURCE IVR PIPELINE")
    print("Riva ASR + Open Source LLM + Riva TTS")
    print("=" * 60)

    # Initialize pipeline
    pipeline = OpenSourceIVRPipeline()

    if len(sys.argv) > 1:
        # Process file mode
        input_file = sys.argv[1]
        output_file = sys.argv[2] if len(sys.argv) > 2 else "response.wav"

        print(f"\nProcessing: {input_file}")
        pipeline.process_file(input_file, output_file)
        print(f"\nOutput saved to: {output_file}")
    else:
        # Interactive test mode
        print("\nNo input file provided. Running interactive test...")
        print("Testing LLM connection...\n")

        # Test LLM directly
        test_inputs = [
            "Hello, I need help with my account",
            "I want to check my balance",
            "Thank you, goodbye"
        ]

        for user_input in test_inputs:
            print(f"User: {user_input}")
            response = pipeline.llm.get_response(user_input)
            print(f"Assistant: {response}\n")


if __name__ == "__main__":
    main()
```

---

## Open Source ASR Alternatives (If Not Using Riva)

If you want to avoid Riva licensing entirely, use these open source ASR options:

### Option 1: Faster-Whisper (Recommended)

```bash
pip install faster-whisper
```

```python
from faster_whisper import WhisperModel

# Use GPU
model = WhisperModel("large-v3", device="cuda", compute_type="float16")

# Transcribe
segments, info = model.transcribe("audio.wav", beam_size=5)
transcript = " ".join([segment.text for segment in segments])
print(transcript)
```

### Option 2: Whisper (Original OpenAI)

```bash
pip install openai-whisper
```

```python
import whisper

model = whisper.load_model("large-v3")
result = model.transcribe("audio.wav")
print(result["text"])
```

### Option 3: Vosk (Lightweight, Offline)

```bash
pip install vosk
```

```python
from vosk import Model, KaldiRecognizer
import wave
import json

model = Model("vosk-model-en-us-0.22")
wf = wave.open("audio.wav", "rb")
rec = KaldiRecognizer(model, wf.getframerate())

while True:
    data = wf.readframes(4000)
    if len(data) == 0:
        break
    rec.AcceptWaveform(data)

result = json.loads(rec.FinalResult())
print(result["text"])
```

---

## Open Source TTS Alternatives (If Not Using Riva)

### Option 1: Coqui TTS (High Quality)

```bash
pip install TTS
```

```python
from TTS.api import TTS

# List available models
# print(TTS().list_models())

# Use XTTS v2 for best quality
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to("cuda")
tts.tts_to_file(
    text="Hello, how can I help you today?",
    file_path="output.wav",
    speaker_wav="reference_voice.wav",  # Optional: clone voice
    language="en"
)
```

### Option 2: Piper TTS (Fast, Lightweight)

```bash
pip install piper-tts
```

```python
from piper import PiperVoice

voice = PiperVoice.load("en_US-lessac-medium.onnx")
audio = voice.synthesize("Hello, how can I help you?")

with open("output.wav", "wb") as f:
    voice.synthesize_stream_raw(f, "Hello, how can I help you?")
```

---

## Complete Open Source Stack (No NVIDIA License Required)

If you want **100% open source** with no licensing concerns:

```python
#!/usr/bin/env python3
"""
100% Open Source IVR Stack
- ASR: Faster-Whisper
- LLM: Ollama (Llama/Mistral)
- TTS: Piper or Coqui
"""

from faster_whisper import WhisperModel
import requests
from piper import PiperVoice  # or use Coqui TTS

class FullyOpenSourceIVR:
    def __init__(self):
        # ASR: Faster-Whisper
        self.asr = WhisperModel("large-v3", device="cuda")

        # LLM: Ollama
        self.llm_url = "http://localhost:11434/api/chat"
        self.llm_model = "llama3.1:8b"

        # TTS: Piper
        self.tts = PiperVoice.load("en_US-lessac-medium.onnx")

        self.history = []

    def transcribe(self, audio_path: str) -> str:
        segments, _ = self.asr.transcribe(audio_path)
        return " ".join([s.text for s in segments])

    def get_llm_response(self, text: str) -> str:
        self.history.append({"role": "user", "content": text})

        response = requests.post(self.llm_url, json={
            "model": self.llm_model,
            "messages": [
                {"role": "system", "content": "You are a helpful IVR assistant. Be concise."}
            ] + self.history,
            "stream": False
        })

        assistant_msg = response.json()["message"]["content"]
        self.history.append({"role": "assistant", "content": assistant_msg})
        return assistant_msg

    def synthesize(self, text: str, output_path: str):
        with open(output_path, "wb") as f:
            self.tts.synthesize_stream_raw(f, text)

    def process(self, input_audio: str, output_audio: str):
        # ASR
        transcript = self.transcribe(input_audio)
        print(f"User said: {transcript}")

        # LLM
        response = self.get_llm_response(transcript)
        print(f"Assistant: {response}")

        # TTS
        self.synthesize(response, output_audio)
        return response


# Usage
ivr = FullyOpenSourceIVR()
ivr.process("caller_audio.wav", "response.wav")
```

---

## Cost Comparison

| Stack | Monthly Cost (1 GPU) | Notes |
|-------|---------------------|-------|
| **NVIDIA Enterprise + Cloud LLM** | ~$500-800 | Riva license + GPT-4 API |
| **Riva (Dev) + Open Source LLM** | ~$0* | Free tier + Ollama |
| **Full Open Source** | ~$0* | Whisper + Ollama + Piper |

*GPU infrastructure costs not included (cloud VM or on-prem hardware)

---

## Quick Start Commands

```bash
# 1. Install Ollama and pull model
curl -fsSL https://ollama.com/install.sh | sh
ollama pull llama3.1:8b

# 2. Start Ollama server
ollama serve &

# 3. Install Python dependencies
pip install nvidia-riva-client requests

# 4. Test the pipeline
python ivr_opensource_pipeline.py test_audio.wav output.wav

# 5. For fully open source (no Riva)
pip install faster-whisper piper-tts
```

---

## Troubleshooting

### Ollama not detecting GPU
```bash
# Check NVIDIA driver
nvidia-smi

# Reinstall Ollama
curl -fsSL https://ollama.com/install.sh | sh
```

### Riva connection refused
```bash
# Start Riva services
./riva_start.sh

# Check Riva status
docker ps | grep riva
```

### Out of GPU memory
```bash
# Use smaller model
ollama pull mistral  # 7B instead of 8B

# Or use quantized version
ollama pull llama3.1:8b-q4_0
```

---

## Summary

**For Production with Budget:**
- NVIDIA AI Enterprise license ($4,500/GPU/year)
- Use Riva ASR + TTS
- Self-host Llama 3.1/3.3 with vLLM

**For Production without License:**
- Faster-Whisper for ASR
- Ollama with Llama/Mistral for LLM
- Piper or Coqui for TTS
- 100% open source, no licensing fees

**My Recommendation:**
Start with Riva (dev tier) + Ollama for prototyping. Once ready for production, either:
1. Purchase NVIDIA AI Enterprise, or
2. Switch to fully open source stack (Whisper + Ollama + Piper)

---

## Resources

- **Ollama**: https://ollama.com/
- **vLLM**: https://github.com/vllm-project/vllm
- **Faster-Whisper**: https://github.com/SYSTRAN/faster-whisper
- **Piper TTS**: https://github.com/rhasspy/piper
- **Coqui TTS**: https://github.com/coqui-ai/TTS
- **NVIDIA AI Enterprise**: https://www.nvidia.com/en-us/data-center/products/ai-enterprise/
- **Llama Models**: https://llama.meta.com/
- **HuggingFace Models**: https://huggingface.co/models
