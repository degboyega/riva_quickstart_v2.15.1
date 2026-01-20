#!/usr/bin/env python3
"""
RIVA ASR → LLM → RIVA TTS Pipeline for IVR System
This example shows how to connect RIVA speech services with an LLM
"""

import riva.client
import openai  # or anthropic for Claude
import pyaudio
import wave
import io
import os
from typing import Generator

# ========================================
# Configuration
# ========================================

RIVA_SERVER = "localhost:50051"
RIVA_USE_SSL = False

# LLM Configuration (choose one)
LLM_PROVIDER = "openai"  # Options: "openai", "anthropic", "local"
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")

# Audio Configuration
SAMPLE_RATE = 16000
LANGUAGE_CODE = "en-US"


# ========================================
# 1. RIVA ASR - Speech to Text
# ========================================

class RivaASR:
    """Handle speech recognition with RIVA"""

    def __init__(self, server=RIVA_SERVER, use_ssl=RIVA_USE_SSL):
        self.auth = riva.client.Auth(ssl_cert=None, use_ssl=use_ssl, server=server)
        self.asr_service = riva.client.ASRService(self.auth)

    def transcribe_audio_file(self, audio_file_path: str) -> str:
        """Transcribe audio file to text"""
        with open(audio_file_path, 'rb') as f:
            audio_data = f.read()

        config = riva.client.RecognitionConfig(
            encoding=riva.client.AudioEncoding.LINEAR_PCM,
            language_code=LANGUAGE_CODE,
            max_alternatives=1,
            enable_automatic_punctuation=True,
            sample_rate_hertz=SAMPLE_RATE,
        )

        response = self.asr_service.offline_recognize(audio_data, config)

        if response.results:
            transcript = response.results[0].alternatives[0].transcript
            return transcript
        return ""

    def transcribe_streaming(self, audio_chunks: Generator) -> str:
        """Transcribe streaming audio to text"""
        config = riva.client.StreamingRecognitionConfig(
            config=riva.client.RecognitionConfig(
                encoding=riva.client.AudioEncoding.LINEAR_PCM,
                language_code=LANGUAGE_CODE,
                max_alternatives=1,
                enable_automatic_punctuation=True,
                sample_rate_hertz=SAMPLE_RATE,
            ),
            interim_results=True,
        )

        response_generator = self.asr_service.streaming_response_generator(
            audio_chunks=audio_chunks,
            streaming_config=config,
        )

        final_transcript = ""
        for response in response_generator:
            if not response.results:
                continue

            for result in response.results:
                if result.is_final:
                    final_transcript = result.alternatives[0].transcript

        return final_transcript


# ========================================
# 2. LLM - Natural Language Understanding
# ========================================

class LLMProcessor:
    """Process text with LLM for conversational responses"""

    def __init__(self, provider=LLM_PROVIDER):
        self.provider = provider
        self.conversation_history = []

        if provider == "openai":
            openai.api_key = OPENAI_API_KEY
        elif provider == "anthropic":
            import anthropic
            self.client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    def get_response(self, user_input: str, system_prompt: str = None) -> str:
        """Get LLM response to user input"""

        if system_prompt is None:
            system_prompt = """You are a helpful IVR assistant.
            Provide concise, clear responses suitable for voice interaction.
            Keep responses under 3 sentences when possible."""

        # Add user message to history
        self.conversation_history.append({
            "role": "user",
            "content": user_input
        })

        # Get response based on provider
        if self.provider == "openai":
            response = self._get_openai_response(system_prompt)
        elif self.provider == "anthropic":
            response = self._get_anthropic_response(system_prompt)
        else:
            response = self._get_local_llm_response(user_input)

        # Add assistant response to history
        self.conversation_history.append({
            "role": "assistant",
            "content": response
        })

        return response

    def _get_openai_response(self, system_prompt: str) -> str:
        """Get response from OpenAI"""
        messages = [{"role": "system", "content": system_prompt}]
        messages.extend(self.conversation_history)

        response = openai.ChatCompletion.create(
            model="gpt-4",
            messages=messages,
            temperature=0.7,
            max_tokens=150,
        )

        return response.choices[0].message.content

    def _get_anthropic_response(self, system_prompt: str) -> str:
        """Get response from Anthropic Claude"""
        response = self.client.messages.create(
            model="claude-3-5-sonnet-20241022",
            max_tokens=150,
            system=system_prompt,
            messages=self.conversation_history,
        )

        return response.content[0].text

    def _get_local_llm_response(self, user_input: str) -> str:
        """Get response from local LLM (placeholder)"""
        # Example: Use llama.cpp, Ollama, or vLLM
        # For now, just echo back
        return f"You said: {user_input}. How can I help you further?"

    def reset_conversation(self):
        """Clear conversation history"""
        self.conversation_history = []


# ========================================
# 3. RIVA TTS - Text to Speech
# ========================================

class RivaTTS:
    """Handle speech synthesis with RIVA"""

    def __init__(self, server=RIVA_SERVER, use_ssl=RIVA_USE_SSL):
        self.auth = riva.client.Auth(ssl_cert=None, use_ssl=use_ssl, server=server)
        self.tts_service = riva.client.SpeechSynthesisService(self.auth)

    def synthesize_to_file(self, text: str, output_file: str, voice: str = None):
        """Synthesize text to audio file"""
        req = {
            "language_code": LANGUAGE_CODE,
            "encoding": riva.client.AudioEncoding.LINEAR_PCM,
            "sample_rate_hz": SAMPLE_RATE,
            "text": text,
        }

        if voice:
            req["voice_name"] = voice

        response = self.tts_service.synthesize(**req)

        # Save audio to file
        with wave.open(output_file, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)  # 16-bit
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(response.audio)

    def synthesize_streaming(self, text: str) -> Generator[bytes, None, None]:
        """Synthesize text to streaming audio"""
        req = {
            "language_code": LANGUAGE_CODE,
            "encoding": riva.client.AudioEncoding.LINEAR_PCM,
            "sample_rate_hz": SAMPLE_RATE,
            "text": text,
        }

        responses = self.tts_service.synthesize_online(**req)

        for response in responses:
            yield response.audio

    def play_audio(self, audio_data: bytes):
        """Play audio directly"""
        p = pyaudio.PyAudio()
        stream = p.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=SAMPLE_RATE,
            output=True,
        )

        stream.write(audio_data)
        stream.stop_stream()
        stream.close()
        p.terminate()


# ========================================
# 4. Complete IVR Pipeline
# ========================================

class IVRPipeline:
    """Complete ASR → LLM → TTS pipeline"""

    def __init__(self):
        self.asr = RivaASR()
        self.llm = LLMProcessor()
        self.tts = RivaTTS()

    def process_audio_file(self, input_audio: str, output_audio: str = "response.wav"):
        """Process audio file through complete pipeline"""

        print(f"[1/3] Transcribing audio: {input_audio}")
        transcript = self.asr.transcribe_audio_file(input_audio)
        print(f"       User said: '{transcript}'")

        if not transcript:
            print("       No speech detected")
            return

        print(f"[2/3] Getting LLM response...")
        llm_response = self.llm.get_response(transcript)
        print(f"       Assistant responds: '{llm_response}'")

        print(f"[3/3] Synthesizing speech to: {output_audio}")
        self.tts.synthesize_to_file(llm_response, output_audio)
        print(f"       ✓ Pipeline complete!")

        return {
            "transcript": transcript,
            "llm_response": llm_response,
            "output_audio": output_audio,
        }

    def interactive_ivr(self):
        """Run interactive IVR session"""
        print("=" * 60)
        print("Interactive IVR System")
        print("=" * 60)
        print("Speak your query, or type 'quit' to exit")
        print()

        # Custom system prompt for IVR
        system_prompt = """You are a customer service IVR assistant.
        Help customers with their inquiries in a friendly, professional manner.
        Keep responses concise and suitable for voice interaction.
        If you need information, ask one question at a time."""

        turn = 0
        while True:
            turn += 1

            # In a real IVR, this would capture live audio from phone line
            audio_file = input(f"\n[Turn {turn}] Enter path to audio file (or 'quit'): ")

            if audio_file.lower() == 'quit':
                print("Goodbye!")
                break

            try:
                result = self.process_audio_file(audio_file, f"response_{turn}.wav")

                # In a real IVR, you would stream this audio back to the phone line
                print(f"\n>> Playing response to caller...")
                print(f"   (Audio saved to: {result['output_audio']})")

            except Exception as e:
                print(f"Error: {e}")
                continue

    def reset(self):
        """Reset conversation history"""
        self.llm.reset_conversation()


# ========================================
# 5. Example Usage
# ========================================

def example_single_turn():
    """Example: Single turn conversation"""
    print("\n" + "=" * 60)
    print("EXAMPLE: Single Turn IVR")
    print("=" * 60)

    pipeline = IVRPipeline()

    # Simulate customer calling and asking a question
    result = pipeline.process_audio_file(
        input_audio="customer_question.wav",
        output_audio="ivr_response.wav"
    )

    print(f"\nResult:")
    print(f"  User: {result['transcript']}")
    print(f"  Bot: {result['llm_response']}")
    print(f"  Audio: {result['output_audio']}")


def example_multi_turn():
    """Example: Multi-turn conversation"""
    print("\n" + "=" * 60)
    print("EXAMPLE: Multi-Turn IVR Conversation")
    print("=" * 60)

    pipeline = IVRPipeline()

    # Simulate a conversation flow
    conversations = [
        "customer_greeting.wav",
        "customer_question.wav",
        "customer_followup.wav",
    ]

    for i, audio_file in enumerate(conversations, 1):
        print(f"\n--- Turn {i} ---")
        try:
            result = pipeline.process_audio_file(audio_file, f"response_{i}.wav")
        except FileNotFoundError:
            print(f"Note: {audio_file} not found (this is just an example)")


def example_with_telephony_integration():
    """Example: Integration with telephony system"""
    print("\n" + "=" * 60)
    print("EXAMPLE: Telephony Integration (Conceptual)")
    print("=" * 60)

    print("""
    For production IVR, integrate with:

    1. Twilio:
       - Use Twilio Media Streams for bidirectional audio
       - WebSocket connection to your RIVA server
       - Stream ASR results → LLM → TTS → caller

    2. Asterisk/FreeSWITCH:
       - Use WebRTC or SIP for audio transport
       - Integrate RIVA via gRPC
       - Custom dialplan for call flow

    3. Amazon Connect / Genesys Cloud:
       - Use Lambda functions to call RIVA APIs
       - Stream audio via AWS Kinesis
       - Integrate LLM responses

    Example architecture:

    Phone Call → Twilio Media Stream → WebSocket Server
                                           ↓
                              RIVA ASR (streaming audio)
                                           ↓
                              LLM Processing (real-time)
                                           ↓
                              RIVA TTS (streaming synthesis)
                                           ↓
                              WebSocket Server → Twilio → Caller
    """)


# ========================================
# Main Entry Point
# ========================================

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage:")
        print("  python ivr_pipeline_example.py <audio_file>")
        print("  python ivr_pipeline_example.py interactive")
        print("  python ivr_pipeline_example.py examples")
        sys.exit(1)

    if sys.argv[1] == "interactive":
        # Interactive mode
        pipeline = IVRPipeline()
        pipeline.interactive_ivr()

    elif sys.argv[1] == "examples":
        # Run examples
        example_single_turn()
        example_multi_turn()
        example_with_telephony_integration()

    else:
        # Process single file
        pipeline = IVRPipeline()
        audio_file = sys.argv[1]
        output_file = sys.argv[2] if len(sys.argv) > 2 else "response.wav"

        result = pipeline.process_audio_file(audio_file, output_file)
        print("\n✓ Complete!")
