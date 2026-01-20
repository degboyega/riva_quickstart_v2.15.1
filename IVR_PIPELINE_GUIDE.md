# RIVA ASR → LLM → TTS IVR Pipeline Guide

## Overview

This guide explains how to build a complete Interactive Voice Response (IVR) system using:
- **RIVA ASR**: Speech-to-Text (transcribe caller's voice)
- **LLM**: Natural Language Understanding and Response Generation
- **RIVA TTS**: Text-to-Speech (respond to caller)

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         Phone System                             │
│                    (Twilio, Asterisk, etc.)                      │
└────────────────┬──────────────────────────────┬──────────────────┘
                 │                              ▲
                 │ Incoming Audio               │ Outgoing Audio
                 │ (Caller speaks)              │ (Bot responds)
                 ▼                              │
┌─────────────────────────────────────────────────────────────────┐
│                      Your Application Server                     │
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │                    RIVA ASR Service                       │  │
│  │              (Speech Recognition Engine)                  │  │
│  │  • Streaming or Batch Transcription                       │  │
│  │  • Multi-language Support                                 │  │
│  │  • Automatic Punctuation                                  │  │
│  │  • Low Latency (~300ms)                                   │  │
│  └─────────────────────┬────────────────────────────────────┘  │
│                        │ Text Transcript                        │
│                        ▼                                        │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │                 LLM Processing Layer                      │  │
│  │           (ChatGPT, Claude, Llama, etc.)                  │  │
│  │  • Intent Recognition                                     │  │
│  │  • Context Management                                     │  │
│  │  • Response Generation                                    │  │
│  │  • Business Logic Integration                             │  │
│  └─────────────────────┬────────────────────────────────────┘  │
│                        │ Response Text                          │
│                        ▼                                        │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │                   RIVA TTS Service                        │  │
│  │              (Speech Synthesis Engine)                    │  │
│  │  • Natural Voice Quality                                  │  │
│  │  • Streaming Synthesis                                    │  │
│  │  • Multiple Voices/Languages                              │  │
│  │  • Low Latency (~200ms)                                   │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

---

## Component Breakdown

### 1. RIVA ASR (Automatic Speech Recognition)

**Purpose**: Convert caller's speech to text in real-time

**Features**:
- **Streaming Recognition**: Process audio as it arrives
- **Low Latency**: ~300ms for real-time responses
- **High Accuracy**: Enterprise-grade models
- **Multi-language**: 15+ languages supported
- **Automatic Punctuation**: Natural text formatting

**API Options**:
- `streaming_recognize()`: Real-time streaming (best for IVR)
- `offline_recognize()`: Batch processing (for voicemail, recordings)

**Typical Settings for IVR**:
```python
config = riva.client.StreamingRecognitionConfig(
    config=riva.client.RecognitionConfig(
        encoding=riva.client.AudioEncoding.LINEAR_PCM,
        language_code="en-US",
        max_alternatives=1,
        enable_automatic_punctuation=True,
        sample_rate_hertz=16000,
        audio_channel_count=1,
    ),
    interim_results=True,  # Get partial results
)
```

---

### 2. LLM Layer (Language Model)

**Purpose**: Understand intent and generate appropriate responses

**LLM Options**:

#### A. Cloud LLMs (Easiest)
- **OpenAI GPT-4/GPT-3.5**: Best quality, simple API
- **Anthropic Claude**: Great for conversations, fast
- **Google PaLM/Gemini**: Good multilingual support

#### B. Self-Hosted LLMs (More Control)
- **Llama 2/3**: Open-source, runs locally
- **Mistral**: Fast, good quality
- **NVIDIA NeMo**: Optimized for NVIDIA GPUs
- **vLLM / TensorRT-LLM**: High-performance inference

**Key Considerations**:
- **Latency**: Cloud ~500-1500ms, Local ~100-500ms
- **Cost**: Cloud per-token, Local infrastructure only
- **Privacy**: Local = data stays on-premises
- **Quality**: Cloud typically better, but local catching up

**Integration Pattern**:
```python
# System prompt optimized for IVR
system_prompt = """You are a customer service assistant.
- Provide concise responses (2-3 sentences max)
- Ask one question at a time
- Be helpful and professional
- If you don't know, offer to transfer to human agent"""

# Get response with conversation history
response = llm.get_response(
    user_input=transcript,
    system_prompt=system_prompt,
    max_tokens=150  # Keep responses short for voice
)
```

---

### 3. RIVA TTS (Text-to-Speech)

**Purpose**: Convert LLM response text into natural speech

**Features**:
- **Natural Voices**: High-quality neural voices
- **Streaming**: Start playing audio before complete synthesis
- **Low Latency**: ~200ms for first audio chunk
- **Multiple Voices**: Different speakers/styles
- **SSML Support**: Control prosody, pauses, emphasis

**API Options**:
- `synthesize()`: Full synthesis (batch)
- `synthesize_online()`: Streaming (best for IVR)

**Typical Settings for IVR**:
```python
req = {
    "text": llm_response,
    "language_code": "en-US",
    "encoding": riva.client.AudioEncoding.LINEAR_PCM,
    "sample_rate_hz": 16000,  # Match phone system
    "voice_name": "English-US.Female-1",  # Optional
}

# Stream audio chunks
for audio_chunk in tts_service.synthesize_online(**req):
    # Send to phone system immediately
    send_to_caller(audio_chunk.audio)
```

---

## Latency Optimization

**Total Latency Budget for Good UX**: < 2 seconds

### Breakdown:
1. **ASR**: 300-500ms (streaming, wait for end-of-speech)
2. **LLM**: 500-1500ms (depends on provider)
3. **TTS**: 200-400ms (streaming, first chunk)
4. **Network**: 100-300ms (total round-trip)

**Total**: 1.1 - 2.7 seconds

### Optimization Strategies:

#### 1. Use Streaming Everywhere
```python
# ✓ Good: Start TTS as soon as LLM generates first tokens
for llm_token in stream_llm_response(user_input):
    buffer += llm_token
    if buffer.endswith(('.', '!', '?')):  # Sentence complete
        for audio in tts.synthesize_online(buffer):
            send_to_caller(audio)
        buffer = ""

# ✗ Bad: Wait for complete LLM response
response = llm.get_complete_response(user_input)  # Slow!
audio = tts.synthesize(response)  # Even slower!
send_to_caller(audio)
```

#### 2. Parallel Processing
```python
# Process VAD (Voice Activity Detection) during ASR
# Pre-warm LLM connection during silence
# Start TTS synthesis during LLM generation
```

#### 3. Local LLM for Speed
```python
# Self-hosted LLM on same machine as RIVA
# 100-300ms latency vs 500-1500ms for cloud
# Requires powerful GPU (A100, H100)
```

---

## Integration with Telephony Systems

### Option 1: Twilio Integration

**Best for**: Quick deployment, cloud-based

```python
from twilio.twiml.voice_response import VoiceResponse, Connect, Stream
from flask import Flask, request
import websocket

app = Flask(__name__)

@app.route("/voice", methods=['POST'])
def voice():
    """Handle incoming call"""
    response = VoiceResponse()
    connect = Connect()

    # Start media stream
    connect.stream(url=f'wss://your-server.com/media-stream')
    response.append(connect)

    return str(response)

@app.route("/media-stream", methods=['POST'])
def media_stream():
    """Handle WebSocket media stream"""
    ws = request.environ.get('wsgi.websocket')

    pipeline = IVRPipeline()

    while True:
        # Receive audio from Twilio
        message = ws.receive()
        audio_chunk = parse_twilio_media(message)

        # Process through pipeline
        if audio_chunk:
            # Send to RIVA ASR (streaming)
            asr_result = process_asr_streaming(audio_chunk)

            if asr_result.is_final:
                # Get LLM response
                llm_response = pipeline.llm.get_response(asr_result.transcript)

                # Synthesize and stream back
                for tts_audio in pipeline.tts.synthesize_streaming(llm_response):
                    # Send to Twilio
                    ws.send(format_twilio_media(tts_audio))
```

### Option 2: Asterisk/FreeSWITCH Integration

**Best for**: On-premises, full control

```python
# Use Asterisk AGI (Asterisk Gateway Interface)
from asterisk.agi import AGI
import riva.client

agi = AGI()

def handle_call():
    # Answer call
    agi.answer()

    # Record audio
    audio_file = agi.record_file('recording', format='wav', timeout=5000)

    # Process with RIVA
    pipeline = IVRPipeline()
    result = pipeline.process_audio_file(f"{audio_file}.wav", "response.wav")

    # Play response
    agi.stream_file('response')

    # Loop for multi-turn
    while True:
        # Continue conversation...
        pass
```

### Option 3: WebRTC Integration

**Best for**: Browser-based, custom UI

```javascript
// Client-side (browser)
const mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
const websocket = new WebSocket('wss://your-server.com/ivr');

const recorder = new MediaRecorder(mediaStream);
recorder.ondataavailable = (event) => {
    // Send audio to server
    websocket.send(event.data);
};

websocket.onmessage = (event) => {
    // Receive synthesized audio
    const audio = new Audio(URL.createObjectURL(event.data));
    audio.play();
};
```

---

## Production Considerations

### 1. Conversation State Management

```python
class ConversationManager:
    def __init__(self):
        self.sessions = {}  # session_id -> conversation_state

    def get_session(self, call_id):
        if call_id not in self.sessions:
            self.sessions[call_id] = {
                'history': [],
                'context': {},
                'start_time': time.time(),
            }
        return self.sessions[call_id]

    def update_session(self, call_id, transcript, response):
        session = self.get_session(call_id)
        session['history'].append({
            'user': transcript,
            'assistant': response,
            'timestamp': time.time(),
        })
```

### 2. Intent Detection & Routing

```python
def route_intent(transcript, llm):
    # Detect intent
    intent = llm.detect_intent(transcript)

    if intent == 'transfer_to_agent':
        return transfer_to_human_agent()
    elif intent == 'check_account':
        return handle_account_check()
    elif intent == 'payment':
        return handle_payment_flow()
    else:
        return handle_general_query(transcript)
```

### 3. Error Handling

```python
class IVRPipeline:
    def process_with_fallback(self, audio):
        try:
            # Try RIVA ASR
            transcript = self.asr.transcribe(audio)
        except Exception as e:
            return "I'm sorry, I couldn't hear you clearly. Could you repeat that?"

        try:
            # Try LLM
            response = self.llm.get_response(transcript)
        except Exception as e:
            return "I'm experiencing technical difficulties. Let me transfer you to an agent."

        try:
            # Try TTS
            audio = self.tts.synthesize(response)
            return audio
        except Exception as e:
            # Fallback to text response
            return response
```

### 4. Monitoring & Analytics

```python
import logging
import prometheus_client

# Track metrics
asr_latency = prometheus_client.Histogram('asr_latency_seconds')
llm_latency = prometheus_client.Histogram('llm_latency_seconds')
tts_latency = prometheus_client.Histogram('tts_latency_seconds')
call_duration = prometheus_client.Histogram('call_duration_seconds')

# Log conversations for analysis
logger.info({
    'call_id': call_id,
    'transcript': transcript,
    'intent': intent,
    'response': response,
    'asr_latency': asr_time,
    'llm_latency': llm_time,
    'tts_latency': tts_time,
})
```

---

## Example Use Cases

### 1. Customer Support IVR
```
Caller: "I need to check my account balance"
   ASR → "I need to check my account balance"
   LLM → "I can help you with that. What's your account number?"
   TTS → [synthesized speech]

Caller: "It's 1234567890"
   ASR → "It's 1234567890"
   LLM → [Queries database] "Your current balance is $1,234.56"
   TTS → [synthesized speech]
```

### 2. Appointment Scheduling
```
Caller: "I want to schedule a doctor's appointment"
   ASR → "I want to schedule a doctor's appointment"
   LLM → "I'll help you schedule. What type of doctor do you need?"
   TTS → [synthesized speech]

[Multi-turn conversation continues...]
```

### 3. Order Status
```
Caller: "Where's my order?"
   ASR → "Where's my order"
   LLM → "I can help track your order. What's your order number?"
   TTS → [synthesized speech]
```

---

## Cost Analysis

### Per-Call Cost Estimate:

| Component | Cost | Notes |
|-----------|------|-------|
| RIVA ASR | $0.001-0.01 | Self-hosted, GPU cost amortized |
| LLM (GPT-4) | $0.05-0.20 | ~2000 tokens avg |
| LLM (Local) | $0.001 | GPU cost amortized |
| RIVA TTS | $0.001-0.01 | Self-hosted |
| Telephony | $0.01-0.05 | Twilio/carrier charges |

**Total per call**: $0.06 - $0.30 (cloud LLM) or $0.01 - $0.10 (local LLM)

### Cost Optimization:
- Use local LLM for high-volume
- Cache common responses
- Optimize token usage
- Use cheaper LLM for simple intents

---

## Getting Started Checklist

- [ ] Set up RIVA server with ASR + TTS models
- [ ] Choose LLM provider (OpenAI, Claude, or local)
- [ ] Install Python dependencies: `nvidia-riva-client`, `openai`/`anthropic`
- [ ] Test ASR: `python transcribe_file.py --input test.wav`
- [ ] Test TTS: `python talk.py --text "Hello world"`
- [ ] Test pipeline: `python ivr_pipeline_example.py test_audio.wav`
- [ ] Choose telephony integration (Twilio, Asterisk, WebRTC)
- [ ] Implement conversation flow and intent routing
- [ ] Add error handling and fallbacks
- [ ] Set up monitoring and logging
- [ ] Load test with realistic call volume

---

## Resources

- **NVIDIA RIVA Documentation**: https://docs.nvidia.com/deeplearning/riva/
- **RIVA Python Client**: https://github.com/nvidia-riva/python-clients
- **Twilio Media Streams**: https://www.twilio.com/docs/voice/twiml/stream
- **OpenAI API**: https://platform.openai.com/docs
- **Anthropic Claude API**: https://docs.anthropic.com/

---

## Next Steps

1. **Start Simple**: Test single-turn conversations
2. **Add Context**: Implement conversation history
3. **Add Intelligence**: Intent detection, entity extraction
4. **Integrate Backend**: Connect to databases, APIs
5. **Optimize Latency**: Streaming, parallel processing
6. **Scale Up**: Load balancing, multiple RIVA instances
7. **Monitor**: Analytics, call quality metrics

---

**Questions? Check the example code in `ivr_pipeline_example.py`**
