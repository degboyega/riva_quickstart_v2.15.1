#!/usr/bin/env python3
"""
Production-Ready Twilio IVR Server with RIVA ASR → LLM → TTS Pipeline

This server handles Twilio phone calls and processes them through:
1. RIVA ASR (Speech Recognition)
2. LLM (OpenAI/Claude/Local)
3. RIVA TTS (Speech Synthesis)

Requirements:
    pip install flask twilio nvidia-riva-client websockets openai anthropic
"""

from flask import Flask, request, Response
from twilio.twiml.voice_response import VoiceResponse, Connect, Stream
import riva.client
import json
import base64
import asyncio
import websockets
import threading
import logging
from datetime import datetime
import os

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ========================================
# Configuration
# ========================================

# Server Configuration
HOST = os.getenv('HOST', '0.0.0.0')
PORT = int(os.getenv('PORT', 5000))
WEBSOCKET_PORT = int(os.getenv('WEBSOCKET_PORT', 8765))

# RIVA Configuration
RIVA_SERVER = os.getenv('RIVA_SERVER', 'localhost:50051')
RIVA_USE_SSL = os.getenv('RIVA_USE_SSL', 'false').lower() == 'true'

# LLM Configuration
LLM_PROVIDER = os.getenv('LLM_PROVIDER', 'openai')  # openai, anthropic, local
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
ANTHROPIC_API_KEY = os.getenv('ANTHROPIC_API_KEY')

# Audio Configuration
SAMPLE_RATE = 8000  # Twilio uses 8kHz mu-law
LANGUAGE_CODE = "en-US"

# ========================================
# Initialize Services
# ========================================

app = Flask(__name__)

# RIVA Services
auth = riva.client.Auth(ssl_cert=None, use_ssl=RIVA_USE_SSL, server=RIVA_SERVER)
asr_service = riva.client.ASRService(auth)
tts_service = riva.client.SpeechSynthesisService(auth)

# LLM Client
if LLM_PROVIDER == 'openai':
    import openai
    openai.api_key = OPENAI_API_KEY
elif LLM_PROVIDER == 'anthropic':
    import anthropic
    llm_client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

# Active call sessions
active_sessions = {}


# ========================================
# Call Session Manager
# ========================================

class CallSession:
    """Manage state for a single phone call"""

    def __init__(self, call_sid):
        self.call_sid = call_sid
        self.start_time = datetime.now()
        self.conversation_history = []
        self.audio_buffer = bytearray()
        self.is_speaking = False
        self.transcript_buffer = ""

        logger.info(f"[{call_sid}] New call session started")

    def add_audio(self, audio_chunk):
        """Add incoming audio to buffer"""
        self.audio_buffer.extend(audio_chunk)

    def get_audio_buffer(self):
        """Get and clear audio buffer"""
        buffer = bytes(self.audio_buffer)
        self.audio_buffer.clear()
        return buffer

    def add_to_history(self, role, content):
        """Add message to conversation history"""
        self.conversation_history.append({
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat()
        })

        logger.info(f"[{self.call_sid}] {role}: {content}")

    def get_duration(self):
        """Get call duration in seconds"""
        return (datetime.now() - self.start_time).total_seconds()


# ========================================
# LLM Processing
# ========================================

def get_llm_response(session: CallSession, user_input: str) -> str:
    """Get LLM response for user input"""

    system_prompt = """You are a helpful customer service assistant for an IVR system.

    Guidelines:
    - Provide concise, clear responses (2-3 sentences maximum)
    - Speak naturally as if in a phone conversation
    - Ask only one question at a time
    - Be professional but friendly
    - If you don't have information, offer to transfer to a human agent
    - Keep the conversation focused and efficient

    Do not:
    - Use overly complex language
    - Provide long explanations
    - Use formatting like bullet points or code
    - Say "I'm an AI" unless directly asked
    """

    try:
        if LLM_PROVIDER == 'openai':
            messages = [{"role": "system", "content": system_prompt}]
            messages.extend(session.conversation_history)
            messages.append({"role": "user", "content": user_input})

            response = openai.ChatCompletion.create(
                model="gpt-3.5-turbo",  # or gpt-4
                messages=messages,
                temperature=0.7,
                max_tokens=100,  # Keep responses short
            )

            return response.choices[0].message.content

        elif LLM_PROVIDER == 'anthropic':
            # Add current input to history
            history = session.conversation_history.copy()
            history.append({"role": "user", "content": user_input})

            response = llm_client.messages.create(
                model="claude-3-5-sonnet-20241022",
                max_tokens=100,
                system=system_prompt,
                messages=history,
            )

            return response.content[0].text

        else:
            # Fallback/local LLM placeholder
            return f"You said: {user_input}. How can I help you?"

    except Exception as e:
        logger.error(f"[{session.call_sid}] LLM error: {e}")
        return "I'm having trouble processing that. Could you please repeat?"


# ========================================
# Audio Processing
# ========================================

def decode_twilio_audio(payload: str) -> bytes:
    """Decode Twilio mu-law audio to PCM"""
    # Twilio sends base64-encoded mu-law audio
    mulaw_data = base64.b64decode(payload)

    # Convert mu-law to linear PCM (simplified - use audioop in production)
    # For production, use: audioop.ulaw2lin(mulaw_data, 2)
    import audioop
    pcm_data = audioop.ulaw2lin(mulaw_data, 2)

    return pcm_data


def encode_audio_for_twilio(pcm_data: bytes) -> str:
    """Encode PCM audio to Twilio mu-law format"""
    # Convert PCM to mu-law
    import audioop
    mulaw_data = audioop.lin2ulaw(pcm_data, 2)

    # Base64 encode for Twilio
    return base64.b64encode(mulaw_data).decode('utf-8')


# ========================================
# RIVA Pipeline
# ========================================

def process_speech_to_text(session: CallSession, audio_data: bytes) -> str:
    """Process audio through RIVA ASR"""
    try:
        config = riva.client.RecognitionConfig(
            encoding=riva.client.AudioEncoding.LINEAR_PCM,
            language_code=LANGUAGE_CODE,
            max_alternatives=1,
            enable_automatic_punctuation=True,
            sample_rate_hertz=SAMPLE_RATE,
        )

        response = asr_service.offline_recognize(audio_data, config)

        if response.results:
            transcript = response.results[0].alternatives[0].transcript
            logger.info(f"[{session.call_sid}] ASR: {transcript}")
            return transcript

        return ""

    except Exception as e:
        logger.error(f"[{session.call_sid}] ASR error: {e}")
        return ""


def process_text_to_speech(session: CallSession, text: str) -> bytes:
    """Process text through RIVA TTS"""
    try:
        req = {
            "language_code": LANGUAGE_CODE,
            "encoding": riva.client.AudioEncoding.LINEAR_PCM,
            "sample_rate_hz": SAMPLE_RATE,
            "text": text,
        }

        response = tts_service.synthesize(**req)
        logger.info(f"[{session.call_sid}] TTS: Generated {len(response.audio)} bytes")

        return response.audio

    except Exception as e:
        logger.error(f"[{session.call_sid}] TTS error: {e}")
        return b""


def process_full_pipeline(session: CallSession):
    """Process complete ASR → LLM → TTS pipeline"""

    # Get audio from buffer
    audio_data = session.get_audio_buffer()

    if len(audio_data) < 1000:  # Minimum audio threshold
        return None

    # Step 1: Speech to Text (ASR)
    transcript = process_speech_to_text(session, audio_data)

    if not transcript:
        return None

    session.add_to_history("user", transcript)

    # Step 2: Get LLM Response
    llm_response = get_llm_response(session, transcript)
    session.add_to_history("assistant", llm_response)

    # Step 3: Text to Speech (TTS)
    response_audio = process_text_to_speech(session, llm_response)

    return response_audio


# ========================================
# Twilio Routes
# ========================================

@app.route("/voice", methods=['GET', 'POST'])
def voice():
    """Handle incoming Twilio voice call"""
    call_sid = request.values.get('CallSid', 'unknown')

    logger.info(f"[{call_sid}] Incoming call from {request.values.get('From')}")

    # Create TwiML response
    response = VoiceResponse()

    # Greet caller
    response.say(
        "Welcome to our AI assistant. Please speak after the tone.",
        voice='Polly.Joanna'
    )

    # Start media stream
    connect = Connect()
    connect.stream(
        url=f'wss://{request.host}/media-stream',
        track='inbound_track'  # or 'both_tracks' for bidirectional
    )
    response.append(connect)

    # Say goodbye (when stream ends)
    response.say("Thank you for calling. Goodbye!")

    return Response(str(response), mimetype='text/xml')


@app.route("/media-stream", methods=['POST'])
async def media_stream():
    """Handle Twilio media stream WebSocket"""
    # This is a placeholder - actual WebSocket handling below
    return "WebSocket endpoint", 200


@app.route("/status", methods=['GET', 'POST'])
def status():
    """Call status callback"""
    call_sid = request.values.get('CallSid')
    call_status = request.values.get('CallStatus')

    logger.info(f"[{call_sid}] Call status: {call_status}")

    if call_status in ['completed', 'failed', 'busy', 'no-answer']:
        # Clean up session
        if call_sid in active_sessions:
            session = active_sessions[call_sid]
            logger.info(f"[{call_sid}] Call ended. Duration: {session.get_duration():.1f}s")
            del active_sessions[call_sid]

    return "OK", 200


# ========================================
# WebSocket Handler
# ========================================

async def handle_media_stream(websocket, path):
    """Handle Twilio media stream WebSocket connection"""
    call_sid = None
    session = None

    try:
        async for message in websocket:
            data = json.loads(message)
            event = data.get('event')

            if event == 'start':
                # Stream started
                call_sid = data['start']['callSid']
                session = CallSession(call_sid)
                active_sessions[call_sid] = session

                logger.info(f"[{call_sid}] Media stream started")

            elif event == 'media':
                # Incoming audio
                if session:
                    # Decode audio
                    audio_chunk = decode_twilio_audio(data['media']['payload'])
                    session.add_audio(audio_chunk)

                    # Process when we have enough audio (~3 seconds)
                    if len(session.audio_buffer) > SAMPLE_RATE * 2 * 3:  # 3 sec
                        response_audio = process_full_pipeline(session)

                        if response_audio:
                            # Send response audio back to caller
                            encoded_audio = encode_audio_for_twilio(response_audio)

                            # Send to Twilio
                            await websocket.send(json.dumps({
                                'event': 'media',
                                'streamSid': data['streamSid'],
                                'media': {
                                    'payload': encoded_audio
                                }
                            }))

            elif event == 'stop':
                # Stream stopped
                logger.info(f"[{call_sid}] Media stream stopped")

                if call_sid in active_sessions:
                    del active_sessions[call_sid]

    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        if call_sid and call_sid in active_sessions:
            del active_sessions[call_sid]


# ========================================
# WebSocket Server
# ========================================

def start_websocket_server():
    """Start WebSocket server in background thread"""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    start_server = websockets.serve(
        handle_media_stream,
        '0.0.0.0',
        WEBSOCKET_PORT
    )

    logger.info(f"WebSocket server starting on port {WEBSOCKET_PORT}")
    loop.run_until_complete(start_server)
    loop.run_forever()


# ========================================
# Main
# ========================================

if __name__ == '__main__':
    # Start WebSocket server in background
    ws_thread = threading.Thread(target=start_websocket_server, daemon=True)
    ws_thread.start()

    # Start Flask app
    logger.info(f"Starting Flask server on {HOST}:{PORT}")
    logger.info(f"RIVA Server: {RIVA_SERVER}")
    logger.info(f"LLM Provider: {LLM_PROVIDER}")

    # Run Flask
    app.run(host=HOST, port=PORT, debug=False)
