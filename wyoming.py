"""Wyoming listener: Home Assistant's voice protocol in front of the hub's STT/TTS.

Translation only. The hub computes nothing here: speech goes to whichever backend serves
the configured models (the callables come from main.py).

A frame is one JSON header line, then `data_length` bytes of JSON and `payload_length`
bytes of binary. The protocol has NO authentication, so the port is LAN-only by design
and every size is bounded."""
import asyncio
import io
import json
import logging
import wave
from dataclasses import dataclass
from typing import Awaitable, Callable

logger = logging.getLogger("wyoming")

MAX_AUDIO = 10 * 1024 * 1024        # about five minutes of 16 kHz mono
MAX_PART = 1024 * 1024              # one data or payload block
CHUNK_SAMPLES = 1024
_ATTRIBUTION = {"name": "AI-Hub", "url": "https://github.com/KaletoAI/ai-hub"}


class ProtocolError(Exception):
    pass


@dataclass
class Service:
    transcribe: Callable[[bytes, str], Awaitable[str]]     # (wav, language) -> text
    synthesize: Callable[[str], Awaitable[bytes]]          # text -> wav
    stt_model: str
    tts_model: str
    languages: list


async def read_event(reader: asyncio.StreamReader):
    """(type, data, payload), or None when the peer closed."""
    line = await reader.readline()
    if not line:
        return None
    try:
        head = json.loads(line)
        sizes = [int(head.get(k) or 0) for k in ("data_length", "payload_length")]
        if any(n < 0 or n > MAX_PART for n in sizes):
            raise ProtocolError(f"frame too large: {sizes}")
        data = dict(head.get("data") or {})
        if sizes[0]:
            data.update(json.loads(await reader.readexactly(sizes[0])))
        payload = await reader.readexactly(sizes[1]) if sizes[1] else b""
        return str(head["type"]), data, payload
    except (ValueError, KeyError, TypeError, AttributeError) as ex:
        raise ProtocolError(f"bad frame: {ex}") from ex


async def write_event(writer: asyncio.StreamWriter, type_: str, data=None, payload: bytes = b""):
    body = json.dumps(data).encode() if data else b""
    head = {"type": type_}
    if body:
        head["data_length"] = len(body)
    if payload:
        head["payload_length"] = len(payload)
    writer.write(json.dumps(head).encode() + b"\n" + body + payload)
    await writer.drain()


def _info(svc: Service) -> dict:
    def entry(name, **extra):
        return {"name": name, "description": name, "attribution": _ATTRIBUTION,
                "installed": True, "version": None, **extra}

    model = lambda name: entry(name, languages=svc.languages)
    return {"asr": [entry("ai-hub", models=[model(svc.stt_model)])],
            "tts": [entry("ai-hub", voices=[model(svc.tts_model)])]}


def _to_wav(pcm: bytes, fmt: dict) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(fmt["channels"])
        w.setsampwidth(fmt["width"])
        w.setframerate(fmt["rate"])
        w.writeframes(pcm)
    return buf.getvalue()


async def _speak(svc: Service, writer, text: str):
    with wave.open(io.BytesIO(await svc.synthesize(text))) as w:
        fmt = {"rate": w.getframerate(), "width": w.getsampwidth(), "channels": w.getnchannels()}
        await write_event(writer, "audio-start", fmt)
        while chunk := w.readframes(CHUNK_SAMPLES):
            await write_event(writer, "audio-chunk", fmt, chunk)
    await write_event(writer, "audio-stop")


async def _serve(svc: Service, reader, writer):
    language = svc.languages[0]
    fmt, pcm = None, bytearray()
    try:
        while event := await read_event(reader):
            type_, data, payload = event
            try:
                if type_ == "describe":
                    await write_event(writer, "info", _info(svc))
                elif type_ == "ping":
                    await write_event(writer, "pong", data)
                elif type_ == "transcribe":
                    language = data.get("language") or svc.languages[0]
                elif type_ == "audio-start":
                    fmt, pcm = {k: int(data[k]) for k in ("rate", "width", "channels")}, bytearray()
                elif type_ == "audio-chunk" and fmt:
                    pcm += payload
                    if len(pcm) > MAX_AUDIO:
                        raise ProtocolError("recording too long")
                elif type_ == "audio-stop" and fmt:
                    text = await svc.transcribe(_to_wav(bytes(pcm), fmt), language)
                    fmt, pcm = None, bytearray()
                    await write_event(writer, "transcript", {"text": text, "language": language})
                elif type_ == "synthesize":
                    await _speak(svc, writer, str(data.get("text") or ""))
            except Exception as ex:
                logger.warning(f"{type_} failed: {type(ex).__name__}: {ex}")
                await write_event(writer, "error", {"text": str(ex), "code": type(ex).__name__})
                if isinstance(ex, ProtocolError):
                    break
    except ProtocolError as ex:
        logger.warning(str(ex))
    except (ConnectionError, asyncio.IncompleteReadError):
        pass
    finally:
        writer.close()


async def start(host: str, port: int, svc: Service) -> asyncio.AbstractServer:
    return await asyncio.start_server(lambda r, w: _serve(svc, r, w), host, port)
