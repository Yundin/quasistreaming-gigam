"""Логический юнит-тест таймера no_speech (без torch). Запуск: python3 test_no_speech_timeout.py"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import time
import types

import numpy as np

from asr_core.streaming_asr import StreamingAsrConfig, StreamingAsrSession

_fake_backend = types.ModuleType("gigaam_backend")
_fake_backend.GigaAMBackend = object
sys.modules["gigaam_backend"] = _fake_backend

_spec = importlib.util.spec_from_file_location(
    "quasistreaming_server", "quasistreaming-server.py"
)
assert _spec and _spec.loader
quasistreaming_server = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(quasistreaming_server)
send_transcript_events = quasistreaming_server.send_transcript_events


class FakeWebSocket:
    def __init__(self) -> None:
        self.sent: list[dict] = []
        self.closed = False

    @property
    def state(self):
        class _State:
            name = "OPEN"

        return _State()

    async def send(self, payload: str) -> None:
        self.sent.append(payload)


async def fake_transcribe_factory(result: str):
    async def transcribe(audio, offset_s, _language):
        if audio.size == 0:
            return []
        return [(offset_s, offset_s + audio.size / 16000.0, result)]

    return transcribe


def make_session(**overrides) -> StreamingAsrSession:
    config = StreamingAsrConfig(
        vad_threshold=0.3,
        eou_silence_ms=300,
        min_utterance_ms=1500,
        max_utterance_ms=8_000,
        no_speech_timeout_ms=600,
        partial_results=False,
        emit_vad_events=False,
        **overrides,
    )
    return StreamingAsrSession(
        config=config,
        transcribe=None,  
    )


async def feed_silence(
    session: StreamingAsrSession,
    seconds: float,
    *,
    stop_after_final: bool = False,
) -> tuple[list[dict], float | None]:
    events: list[dict] = []
    final_at: float | None = None
    started = time.monotonic()
    chunk = np.zeros(1280, dtype=np.int16)  
    while time.monotonic() - started < seconds:
        new_events = await session.add_audio(chunk)
        events.extend(new_events)
        if final_at is None:
            new_finals = finals(new_events)
            if new_finals:
                final_at = time.monotonic() - started
                if stop_after_final:
                    break  
        await asyncio.sleep(0.02)
    return events, final_at


async def feed_noise(
    session: StreamingAsrSession,
    seconds: float,
    *,
    amplitude: int = 12000,
) -> list[dict]:
    """Громкий псевдослучайный шум — TEN VAD должен счесть речью.

    Темп — 80 мс аудио на 80 мс wall (как реальный стрим колонки),
    иначе wall ≪ audio и wall-clock таймер теста врёт.
    """
    events: list[dict] = []
    rng = np.random.default_rng(42)
    chunk_ms = 80
    samples = int(16000 * chunk_ms / 1000)
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        chunk = (rng.integers(-amplitude, amplitude, size=samples)).astype(np.int16)
        events.extend(await session.add_audio(chunk))
        await asyncio.sleep(chunk_ms / 1000.0 - 0.01)
    return events


def finals(events: list[dict]) -> list[dict]:
    return [e for e in events if e.get("type") == "transcript" and e.get("eou")]


async def case1_silence_from_start() -> None:
    session = make_session()
    session.transcribe = await fake_transcribe_factory("")  
    events, final_at = await feed_silence(session, 1.5)
    found = finals(events)
    assert found, f"case1: финал не пришёл, events={events}"
    ev = found[0]
    assert ev.get("text") == "", f"case1: text={ev.get('text')!r}"
    assert ev.get("reason") == "no_speech", f"case1: reason={ev.get('reason')!r}"
    assert ev.get("is_final") is True
    assert final_at is not None and 0.38 <= final_at <= 1.2, (
        f"case1: финал через {final_at}с wall — ожидалось ~0.4с (N)"
    )
    print(f"case1 OK: пустой финал reason=no_speech через {final_at:.2f}с wall")


async def case2_wake_then_silence() -> None:
    session = make_session()
    session.transcribe = await fake_transcribe_factory("маруся")
    events = await feed_noise(session, 0.5)  
    events.extend((await feed_silence(session, 1.5))[0])
    found = finals(events)
    assert found, f"case2: финал не пришёл, events={events}"
    ev = found[0]
    assert ev.get("reason") == "no_speech", f"case2: reason={ev.get('reason')!r}"
    assert ev.get("text") == "маруся", f"case2: text={ev.get('text')!r}"
    print("case2 OK: короткий voiced + тишина → reason=no_speech, text='маруся'")


async def case3_normal_command() -> None:
    session = make_session()
    session.transcribe = await fake_transcribe_factory("который час")
    events = await feed_noise(session, 1.8)  
    events.extend((await feed_silence(session, 1.5, stop_after_final=True))[0])
    found = finals(events)
    assert found, f"case3: финал не пришёл, events={events}"
    reasons = [e.get("reason") for e in found]
    assert reasons[0] == "eou_silence", f"case3: reasons={reasons}"
    assert "no_speech" not in reasons, f"case3: таймер вмешался: {reasons}"
    print("case3 OK: обычная команда → reason=eou_silence, таймер не мешает")


async def case4_final_flush_empty_unchanged() -> None:
    session = make_session()
    session.transcribe = await fake_transcribe_factory("")
    events = await session.finalize_utterance(reason="final_flush")
    assert not [
        e for e in events if e.get("type") == "transcript"
    ], f"case4: пустой flush должен остаться без событий, events={events}"
    print("case4 OK: final_flush на пустой сессии — поведение не изменилось")


async def case5_empty_final_forwarding() -> None:
    empty_final = {
        "event": "transcript",
        "type": "transcript",
        "text": "",
        "is_final": True,
        "final": True,
        "eou": True,
        "result_type": "final",
        "reason": "no_speech",
    }
    empty_partial = dict(empty_final, is_final=False, final=False, eou=False,
                         result_type="partial", reason="partial")
    ws = FakeWebSocket()

    ok = await send_transcript_events(ws, [empty_partial])  
    assert not ok and not ws.sent, "case5: пустой partial должен дропаться"

    ok = await send_transcript_events(ws, [empty_final])  
    assert ok and len(ws.sent) == 1, f"case5: пустой финал потерян (ok={ok})"
    payload = json.loads(ws.sent[0])
    assert payload == {
        "end_of_utt": True,
        "text": "",
        "result_type": "final",
        "reason": "no_speech",
    }, f"case5: payload={payload}"
    print("case5 OK: пустой финал форвардится, пустой partial дропается")


async def case6_no_flood_after_synthetic_final() -> None:
    session = make_session()
    session.transcribe = await fake_transcribe_factory("")
    first_events, _ = await feed_silence(session, 0.9)
    first = finals(first_events)
    assert first and first[0].get("reason") == "no_speech", (
        f"case6: первый финал не пришёл, events={first_events}"
    )
    assert session.transcripts_sent == 0, (
        f"case6: синтет-финал посчитан как транскрипт ({session.transcripts_sent}), "
        "finish()-fallback умрёт"
    )
    soon, _ = await feed_silence(session, 0.25)
    assert not finals(soon), f"case6: флуд no_speech сразу после финала, events={soon}"
    later, _ = await feed_silence(session, 0.8)
    later_finals = finals(later)
    assert len(later_finals) in (1, 2), (
        f"case6: флуд no_speech (ожидалось 1-2 за 0.8с), got {len(later_finals)}"
    )
    print(f"case6 OK: таймер перезаряжается, за 0.8с финалов: {len(later_finals)}")


async def main() -> None:
    await case1_silence_from_start()
    await case2_wake_then_silence()
    await case3_normal_command()
    await case4_final_flush_empty_unchanged()
    await case5_empty_final_forwarding()
    await case6_no_flood_after_synthetic_final()
    print("ALL OK")


if __name__ == "__main__":
    asyncio.run(main())
