"""
AxiomCart Multi-Agent Assistant — Chainlit UI.

Replaces the CLI entry point (main.py) with a web chat UI:
  • Text chat        -> chainlit's normal on_message flow
  • Voice input       -> browser mic -> on_audio_chunk -> Whisper STT
  • Voice output      -> OpenAI TTS -> cl.Audio element (auto-plays)
  • HITL (support agent asking for an order ID) -> cl.AskUserMessage,
    replacing the CLI's blocking input() call.

The underlying graph (src/graph.py, src/nodes.py, src/state.py, ...)
is untouched — this file only adapts the I/O layer.

Run with:
    uv run chainlit run app.py -w
"""

from __future__ import annotations

import io
import uuid

import chainlit as cl
from chainlit.types import AudioChunk
from langchain_core.messages import HumanMessage
from langgraph.types import Command

from src.config import get_logger, openai_client
from src.graph import axiomcart_graph

logger = get_logger("chainlit_app")

# ── TTS voice options (OpenAI tts-1) ───────────────────────────
TTS_VOICES = ["alloy", "echo", "fable", "onyx", "nova", "shimmer"]
DEFAULT_TTS_VOICE = "nova"


# ═══════════════════════════════════════════════════════════
#  Helpers
# ═══════════════════════════════════════════════════════════

def synthesize_speech(text: str, voice: str) -> str | None:
    """Text -> mp3 file on disk via OpenAI TTS. Returns the path, or
    None on failure (caller should fall back to text-only)."""
    if not text.strip():
        return None
    out_path = f"/tmp/tts_{uuid.uuid4().hex[:8]}.mp3"
    try:
        resp = openai_client.audio.speech.create(
            model="tts-1", voice=voice, input=text, speed=1.1,
        )
        resp.stream_to_file(out_path)
        return out_path
    except Exception:
        logger.exception("TTS synthesis failed")
        return None


def transcribe_audio_bytes(audio_bytes: bytes, mime_type: str) -> str:
    """Already-encoded audio (e.g. audio/webm from the browser's
    MediaRecorder) -> Whisper transcript. Chainlit's mic stream sends
    real encoded audio chunks, not raw PCM, so no WAV wrapping needed
    — just give Whisper a file-like object with the right extension."""
    ext = mime_type.split("/")[-1].split(";")[0] or "webm"
    buf = io.BytesIO(audio_bytes)
    buf.name = f"input_audio.{ext}"

    try:
        result = openai_client.audio.transcriptions.create(
            model="whisper-1", file=buf, language="en",
        )
        return result.text.strip()
    except Exception:
        logger.exception("Whisper transcription failed")
        return ""


async def run_graph(text: str) -> str:
    """Send a query through the multi-agent graph, resolving any
    HITL interrupts via cl.AskUserMessage before returning the
    final synthesized answer."""
    thread_id = cl.user_session.get("thread_id")
    config = {"configurable": {"thread_id": thread_id}}

    result = axiomcart_graph.invoke(
        {"messages": [HumanMessage(content=text)], "user_query": text},
        config,
    )

    while "__interrupt__" in result and result["__interrupt__"]:
        question = result["__interrupt__"][0].value
        logger.info("HITL interrupt: %r", question)

        # Speak the question too, if voice replies are enabled
        if cl.user_session.get("voice_enabled"):
            audio_path = synthesize_speech(question, cl.user_session.get("tts_voice", DEFAULT_TTS_VOICE))
            q_msg = cl.Message(content=f"🔄 {question}")
            if audio_path:
                q_msg.elements = [cl.Audio(path=audio_path, name="question.mp3", auto_play=True)]
            await q_msg.send()
            res = await cl.AskUserMessage(content="Your answer:", timeout=180).send()
        else:
            res = await cl.AskUserMessage(content=f"🔄 {question}", timeout=180).send()

        user_answer = res["output"] if res else "I don't have that information"
        logger.info("HITL resume: user_answer=%r", user_answer)

        result = axiomcart_graph.invoke(Command(resume=user_answer), config)

    answer = result.get("final_answer", "")
    if not answer:
        answer = "Sorry, I wasn't able to process that. Could you try rephrasing?"
    return answer


async def send_answer(answer: str) -> None:
    """Send the assistant's reply, attaching TTS audio if voice replies
    are enabled for this session."""
    msg = cl.Message(content=answer, author="AxiomCart Assistant")

    if cl.user_session.get("voice_enabled"):
        audio_path = synthesize_speech(answer, cl.user_session.get("tts_voice", DEFAULT_TTS_VOICE))
        if audio_path:
            msg.elements = [cl.Audio(path=audio_path, name="reply.mp3", auto_play=True)]

    await msg.send()


# ═══════════════════════════════════════════════════════════
#  Chat lifecycle
# ═══════════════════════════════════════════════════════════

@cl.on_chat_start
async def on_chat_start():
    # One thread_id per session -> checkpointer carries history across turns
    cl.user_session.set("thread_id", uuid.uuid4().hex)
    cl.user_session.set("voice_enabled", True)
    cl.user_session.set("tts_voice", DEFAULT_TTS_VOICE)
    cl.user_session.set("audio_chunks", [])
    cl.user_session.set("audio_mime_type", None)

    settings = await cl.ChatSettings(
        [
            cl.input_widget.Switch(
                id="voice_enabled", label="Speak replies aloud", initial=True,
            ),
            cl.input_widget.Select(
                id="tts_voice", label="Voice", values=TTS_VOICES, initial_index=TTS_VOICES.index(DEFAULT_TTS_VOICE),
            ),
        ]
    ).send()

    await cl.Message(
        content=(
            "🛒 **Welcome to AxiomCart Assistant!**\n\n"
            "Ask me about products or your order status — type below, "
            "or tap the mic to talk to me. Use the settings (⚙️) to toggle "
            "spoken replies or change the voice."
        )
    ).send()


@cl.on_settings_update
async def on_settings_update(settings: dict):
    cl.user_session.set("voice_enabled", settings.get("voice_enabled", True))
    cl.user_session.set("tts_voice", settings.get("tts_voice", DEFAULT_TTS_VOICE))


# ═══════════════════════════════════════════════════════════
#  Text input
# ═══════════════════════════════════════════════════════════

@cl.on_message
async def on_message(message: cl.Message):
    async with cl.Step(name="Thinking", type="run"):
        answer = await run_graph(message.content)

    await send_answer(answer)


# ═══════════════════════════════════════════════════════════
#  Voice input (browser mic)
# ═══════════════════════════════════════════════════════════

@cl.on_audio_chunk
async def on_audio_chunk(chunk: AudioChunk):
    if chunk.isStart:
        cl.user_session.set("audio_chunks", [])
        cl.user_session.set("audio_mime_type", chunk.mimeType)
        logger.info("Audio stream started  mimeType=%s", chunk.mimeType)

    chunks = cl.user_session.get("audio_chunks")
    if chunks is not None:
        chunks.append(chunk.data)


@cl.on_audio_end
async def on_audio_end():
    chunks = cl.user_session.get("audio_chunks") or []
    mime_type = cl.user_session.get("audio_mime_type") or "audio/webm"
    cl.user_session.set("audio_chunks", [])
    if not chunks:
        return

    audio_bytes = b"".join(chunks)
    transcript = transcribe_audio_bytes(audio_bytes, mime_type)

    if not transcript:
        await cl.Message(content="I didn't catch that. Could you repeat?").send()
        return

    # Show what we heard, like a normal user message
    await cl.Message(content=transcript, author="You", type="user_message").send()

    async with cl.Step(name="Thinking", type="run"):
        answer = await run_graph(transcript)

    await send_answer(answer)
