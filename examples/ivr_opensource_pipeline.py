#!/usr/bin/env python3
"""
Open Source IVR Pipeline
- NVIDIA Riva: ASR (Speech-to-Text) + TTS (Text-to-Speech)
- Ollama/vLLM: LLM (Reasoning) - NO API KEYS REQUIRED

Usage:
    python ivr_opensource_pipeline.py                    # Interactive test
    python ivr_opensource_pipeline.py input.wav          # Process file
    python ivr_opensource_pipeline.py input.wav out.wav  # Process with output path
"""

import io
import os
import sys
import wave
import time
import argparse
import requests
from typing import Generator, Optional

# Add parent directory for riva imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import riva.client
    RIVA_AVAILABLE = True
except ImportError:
    RIVA_AVAILABLE = False
    print("Warning: nvidia-riva-client not installed. Install with: pip install nvidia-riva-client")


# ============================================
# CONFIGURATION
# ============================================

class Config:
    # Riva server address
    RIVA_SERVER = os.getenv("RIVA_SERVER", "localhost:50051")

    # LLM Configuration
    LLM_BACKEND = os.getenv("LLM_BACKEND", "ollama")  # "ollama" or "vllm"
    OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
    VLLM_URL = os.getenv("VLLM_URL", "http://localhost:8000")

    # Model selection (adjust based on your GPU)
    LLM_MODEL = os.getenv("LLM_MODEL", "llama3.1:8b")

    # Audio settings
    SAMPLE_RATE = 16000
    CHANNELS = 1

    # LLM settings
    MAX_TOKENS = 150
    TEMPERATURE = 0.7

    # System prompt for IVR conversations
    SYSTEM_PROMPT = """You are a helpful customer service assistant for an IVR (Interactive Voice Response) system.

Rules:
- Keep responses concise (2-3 sentences maximum) - this will be spoken aloud
- Ask only one question at a time
- Be professional, friendly, and helpful
- If you cannot help with something, offer to transfer to a human agent
- Never make up information you don't have
- Use natural, conversational language suitable for voice

You can help with:
- Account inquiries
- Order status
- General questions
- Scheduling appointments
- Transferring to human agents"""


# ============================================
# OPEN SOURCE LLM CLIENT
# ============================================

class OpenSourceLLM:
    """Client for open source LLMs via Ollama or vLLM."""

    def __init__(
        self,
        backend: str = Config.LLM_BACKEND,
        model: str = Config.LLM_MODEL,
        system_prompt: str = Config.SYSTEM_PROMPT
    ):
        self.backend = backend
        self.model = model
        self.system_prompt = system_prompt
        self.conversation_history = []

        # Verify connection
        self._verify_connection()

    def _verify_connection(self):
        """Verify LLM server is reachable."""
        try:
            if self.backend == "ollama":
                response = requests.get(f"{Config.OLLAMA_URL}/api/tags", timeout=5)
                response.raise_for_status()
                models = [m["name"] for m in response.json().get("models", [])]
                if not any(self.model in m for m in models):
                    print(f"Warning: Model '{self.model}' not found. Available: {models}")
                    print(f"Pull it with: ollama pull {self.model}")
            elif self.backend == "vllm":
                response = requests.get(f"{Config.VLLM_URL}/v1/models", timeout=5)
                response.raise_for_status()
        except requests.exceptions.ConnectionError:
            raise ConnectionError(
                f"Cannot connect to {self.backend} at "
                f"{Config.OLLAMA_URL if self.backend == 'ollama' else Config.VLLM_URL}. "
                f"Is the server running?"
            )

    def get_response(self, user_input: str, stream: bool = False) -> str:
        """Get response from the LLM."""
        # Add user message to history
        self.conversation_history.append({
            "role": "user",
            "content": user_input
        })

        # Get response based on backend
        if self.backend == "ollama":
            response = self._call_ollama(stream)
        elif self.backend == "vllm":
            response = self._call_vllm(stream)
        else:
            raise ValueError(f"Unknown backend: {self.backend}")

        # Add assistant response to history
        self.conversation_history.append({
            "role": "assistant",
            "content": response
        })

        return response

    def _call_ollama(self, stream: bool = False) -> str:
        """Call Ollama API."""
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.system_prompt}
            ] + self.conversation_history,
            "stream": stream,
            "options": {
                "temperature": Config.TEMPERATURE,
                "num_predict": Config.MAX_TOKENS
            }
        }

        response = requests.post(
            f"{Config.OLLAMA_URL}/api/chat",
            json=payload,
            timeout=60
        )
        response.raise_for_status()
        return response.json()["message"]["content"]

    def _call_vllm(self, stream: bool = False) -> str:
        """Call vLLM OpenAI-compatible API."""
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.system_prompt}
            ] + self.conversation_history,
            "max_tokens": Config.MAX_TOKENS,
            "temperature": Config.TEMPERATURE,
            "stream": stream
        }

        response = requests.post(
            f"{Config.VLLM_URL}/v1/chat/completions",
            json=payload,
            timeout=60
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]

    def get_response_streaming(self, user_input: str) -> Generator[str, None, None]:
        """Get streaming response from LLM (for lower latency TTS)."""
        self.conversation_history.append({
            "role": "user",
            "content": user_input
        })

        if self.backend == "ollama":
            payload = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": self.system_prompt}
                ] + self.conversation_history,
                "stream": True,
                "options": {
                    "temperature": Config.TEMPERATURE,
                    "num_predict": Config.MAX_TOKENS
                }
            }

            full_response = ""
            with requests.post(
                f"{Config.OLLAMA_URL}/api/chat",
                json=payload,
                stream=True,
                timeout=60
            ) as response:
                for line in response.iter_lines():
                    if line:
                        import json
                        data = json.loads(line)
                        if "message" in data and "content" in data["message"]:
                            chunk = data["message"]["content"]
                            full_response += chunk
                            yield chunk

            self.conversation_history.append({
                "role": "assistant",
                "content": full_response
            })

    def reset_conversation(self):
        """Clear conversation history (for new call)."""
        self.conversation_history = []

    def get_conversation_summary(self) -> str:
        """Get a summary of the current conversation."""
        if not self.conversation_history:
            return "No conversation yet."

        summary = []
        for msg in self.conversation_history:
            role = "User" if msg["role"] == "user" else "Assistant"
            summary.append(f"{role}: {msg['content']}")
        return "\n".join(summary)


# ============================================
# RIVA ASR CLIENT
# ============================================

class RivaASR:
    """NVIDIA Riva ASR (Speech-to-Text) client."""

    def __init__(self, server: str = Config.RIVA_SERVER):
        if not RIVA_AVAILABLE:
            raise ImportError("nvidia-riva-client not installed")

        self.auth = riva.client.Auth(uri=server)
        self.service = riva.client.ASRService(self.auth)

    def transcribe_audio(
        self,
        audio_bytes: bytes,
        sample_rate: int = Config.SAMPLE_RATE,
        language: str = "en-US"
    ) -> str:
        """Transcribe audio bytes to text."""
        config = riva.client.RecognitionConfig(
            encoding=riva.client.AudioEncoding.LINEAR_PCM,
            language_code=language,
            max_alternatives=1,
            enable_automatic_punctuation=True,
            sample_rate_hertz=sample_rate,
            audio_channel_count=Config.CHANNELS,
        )

        response = self.service.offline_recognize(audio_bytes, config)

        if response.results:
            return response.results[0].alternatives[0].transcript
        return ""

    def transcribe_file(self, file_path: str) -> str:
        """Transcribe a WAV file to text."""
        with wave.open(file_path, 'rb') as wf:
            if wf.getnchannels() != 1:
                raise ValueError("Audio must be mono (single channel)")

            sample_rate = wf.getframerate()
            audio_bytes = wf.readframes(wf.getnframes())

        return self.transcribe_audio(audio_bytes, sample_rate)

    def transcribe_streaming(self, audio_generator, sample_rate: int = Config.SAMPLE_RATE):
        """Streaming transcription for real-time audio."""
        config = riva.client.StreamingRecognitionConfig(
            config=riva.client.RecognitionConfig(
                encoding=riva.client.AudioEncoding.LINEAR_PCM,
                language_code="en-US",
                max_alternatives=1,
                enable_automatic_punctuation=True,
                sample_rate_hertz=sample_rate,
                audio_channel_count=1,
            ),
            interim_results=True
        )

        responses = self.service.streaming_response_generator(
            audio_chunks=audio_generator,
            streaming_config=config
        )

        for response in responses:
            for result in response.results:
                if result.is_final:
                    yield result.alternatives[0].transcript


# ============================================
# RIVA TTS CLIENT
# ============================================

class RivaTTS:
    """NVIDIA Riva TTS (Text-to-Speech) client."""

    def __init__(self, server: str = Config.RIVA_SERVER):
        if not RIVA_AVAILABLE:
            raise ImportError("nvidia-riva-client not installed")

        self.auth = riva.client.Auth(uri=server)
        self.service = riva.client.SpeechSynthesisService(self.auth)

    def synthesize(
        self,
        text: str,
        output_file: Optional[str] = None,
        language: str = "en-US",
        voice: Optional[str] = None
    ) -> bytes:
        """Convert text to speech audio."""
        req = {
            "text": text,
            "language_code": language,
            "encoding": riva.client.AudioEncoding.LINEAR_PCM,
            "sample_rate_hz": Config.SAMPLE_RATE,
        }

        if voice:
            req["voice_name"] = voice

        response = self.service.synthesize(**req)
        audio_bytes = response.audio

        if output_file:
            self._save_wav(audio_bytes, output_file)

        return audio_bytes

    def synthesize_streaming(self, text: str, language: str = "en-US") -> Generator[bytes, None, None]:
        """Stream TTS synthesis for lower latency."""
        req = {
            "text": text,
            "language_code": language,
            "encoding": riva.client.AudioEncoding.LINEAR_PCM,
            "sample_rate_hz": Config.SAMPLE_RATE,
        }

        for response in self.service.synthesize_online(**req):
            yield response.audio

    def _save_wav(self, audio_bytes: bytes, file_path: str):
        """Save audio bytes to WAV file."""
        with wave.open(file_path, 'wb') as wf:
            wf.setnchannels(Config.CHANNELS)
            wf.setsampwidth(2)  # 16-bit audio
            wf.setframerate(Config.SAMPLE_RATE)
            wf.writeframes(audio_bytes)


# ============================================
# COMPLETE IVR PIPELINE
# ============================================

class OpenSourceIVRPipeline:
    """Complete IVR pipeline: ASR -> LLM -> TTS"""

    def __init__(self, use_riva: bool = True):
        print("=" * 60)
        print("Initializing Open Source IVR Pipeline")
        print("=" * 60)

        # Initialize LLM (always open source)
        print(f"\n[LLM] Connecting to {Config.LLM_BACKEND}...")
        print(f"[LLM] Model: {Config.LLM_MODEL}")
        self.llm = OpenSourceLLM()
        print("[LLM] Connected!")

        # Initialize ASR/TTS
        if use_riva and RIVA_AVAILABLE:
            print(f"\n[Riva] Connecting to {Config.RIVA_SERVER}...")
            try:
                self.asr = RivaASR()
                self.tts = RivaTTS()
                print("[Riva] ASR + TTS ready!")
            except Exception as e:
                print(f"[Riva] Connection failed: {e}")
                print("[Riva] Falling back to LLM-only mode")
                self.asr = None
                self.tts = None
        else:
            print("\n[Note] Running in LLM-only mode (no ASR/TTS)")
            self.asr = None
            self.tts = None

        print("\n" + "=" * 60)
        print("Pipeline Ready!")
        print("=" * 60)

    def process_audio(
        self,
        audio_bytes: bytes,
        sample_rate: int = Config.SAMPLE_RATE
    ) -> tuple[str, str, bytes]:
        """
        Process audio through complete pipeline.

        Returns: (transcript, llm_response, audio_response)
        """
        if not self.asr or not self.tts:
            raise RuntimeError("ASR/TTS not available. Use process_text() instead.")

        # Step 1: ASR
        start_time = time.time()
        transcript = self.asr.transcribe_audio(audio_bytes, sample_rate)
        asr_time = time.time() - start_time
        print(f"\n[ASR] ({asr_time:.2f}s) Transcript: {transcript}")

        if not transcript.strip():
            fallback = "I'm sorry, I couldn't hear you clearly. Could you please repeat that?"
            return "", fallback, self.tts.synthesize(fallback)

        # Step 2: LLM
        start_time = time.time()
        response_text = self.llm.get_response(transcript)
        llm_time = time.time() - start_time
        print(f"[LLM] ({llm_time:.2f}s) Response: {response_text}")

        # Step 3: TTS
        start_time = time.time()
        audio_response = self.tts.synthesize(response_text)
        tts_time = time.time() - start_time
        print(f"[TTS] ({tts_time:.2f}s) Generated {len(audio_response)} bytes")

        total_time = asr_time + llm_time + tts_time
        print(f"\n[Total] {total_time:.2f}s end-to-end latency")

        return transcript, response_text, audio_response

    def process_file(self, input_wav: str, output_wav: str = "response.wav") -> dict:
        """Process a WAV file through the pipeline."""
        print(f"\nProcessing: {input_wav}")

        # Read input audio
        with wave.open(input_wav, 'rb') as wf:
            sample_rate = wf.getframerate()
            audio_bytes = wf.readframes(wf.getnframes())
            print(f"Input: {wf.getnframes() / sample_rate:.2f}s of audio @ {sample_rate}Hz")

        # Process through pipeline
        transcript, response_text, audio_response = self.process_audio(audio_bytes, sample_rate)

        # Save output
        with wave.open(output_wav, 'wb') as wf:
            wf.setnchannels(Config.CHANNELS)
            wf.setsampwidth(2)
            wf.setframerate(Config.SAMPLE_RATE)
            wf.writeframes(audio_response)

        print(f"\nOutput saved: {output_wav}")

        return {
            "input_file": input_wav,
            "output_file": output_wav,
            "transcript": transcript,
            "response": response_text
        }

    def process_text(self, text: str) -> str:
        """Process text through LLM only (no ASR/TTS)."""
        return self.llm.get_response(text)

    def new_conversation(self):
        """Reset conversation history for new call."""
        self.llm.reset_conversation()
        print("\n[Pipeline] Conversation reset for new call")

    def interactive_mode(self):
        """Run interactive text-based conversation."""
        print("\n" + "=" * 60)
        print("Interactive Mode (text-only)")
        print("Type 'quit' to exit, 'reset' for new conversation")
        print("=" * 60 + "\n")

        while True:
            try:
                user_input = input("You: ").strip()

                if not user_input:
                    continue
                if user_input.lower() == 'quit':
                    break
                if user_input.lower() == 'reset':
                    self.new_conversation()
                    continue

                start_time = time.time()
                response = self.llm.get_response(user_input)
                elapsed = time.time() - start_time

                print(f"Assistant ({elapsed:.2f}s): {response}\n")

            except KeyboardInterrupt:
                print("\n\nGoodbye!")
                break
            except Exception as e:
                print(f"Error: {e}\n")


# ============================================
# MAIN
# ============================================

def main():
    parser = argparse.ArgumentParser(
        description="Open Source IVR Pipeline (Riva + Ollama/vLLM)"
    )
    parser.add_argument(
        "input_file",
        nargs="?",
        help="Input WAV file to process"
    )
    parser.add_argument(
        "output_file",
        nargs="?",
        default="response.wav",
        help="Output WAV file (default: response.wav)"
    )
    parser.add_argument(
        "--interactive", "-i",
        action="store_true",
        help="Run in interactive text mode"
    )
    parser.add_argument(
        "--llm-only",
        action="store_true",
        help="Skip Riva, use LLM only"
    )
    parser.add_argument(
        "--model",
        default=Config.LLM_MODEL,
        help=f"LLM model to use (default: {Config.LLM_MODEL})"
    )
    parser.add_argument(
        "--backend",
        choices=["ollama", "vllm"],
        default=Config.LLM_BACKEND,
        help=f"LLM backend (default: {Config.LLM_BACKEND})"
    )

    args = parser.parse_args()

    # Update config from args
    Config.LLM_MODEL = args.model
    Config.LLM_BACKEND = args.backend

    # Initialize pipeline
    pipeline = OpenSourceIVRPipeline(use_riva=not args.llm_only)

    # Run in appropriate mode
    if args.interactive or args.input_file is None:
        pipeline.interactive_mode()
    else:
        result = pipeline.process_file(args.input_file, args.output_file)
        print(f"\nResult: {result}")


if __name__ == "__main__":
    main()
