#!/usr/bin/env python3
"""Check that the s2s server can do what duo mode needs, then exit.

1. With turn_detection create_response = false, it transcribes speech but does NOT answer by itself.
2. A second connection with another voice answers when asked (text item + response.create).
3. response.cancel stops a reply (the fallback if 1 fails).

Run on the Pi with the mic, with the talking-prop service stopped:
    python3 tools/duo_probe.py --url ws://192.168.86.10:8765/v1/realtime --voice /root/.cache/crow.wav
Speak one short question when it says "Speak now".
"""
import argparse
import base64
import json
import threading
import time

import pyaudio
import websocket

RATE = 16000


class Conn:
    def __init__(self, name, url, session):
        self.name, self.events, self.audio_bytes = name, [], 0
        self.ready = threading.Event()
        self.ws = websocket.WebSocketApp(url, on_open=lambda ws: self._open(session),
                                         on_message=self._msg)
        threading.Thread(target=lambda: self.ws.run_forever(skip_utf8_validation=True),
                         daemon=True).start()

    def _open(self, session):
        self.send({"type": "session.update", "session": session})
        self.ready.set()

    def _msg(self, ws, raw):
        ev = json.loads(raw)
        kind = ev.get("type", "")
        if kind.endswith("audio.delta"):
            self.audio_bytes += len(base64.b64decode(ev.get("delta", "")))
            return
        self.events.append((time.monotonic(), kind, ev))
        if kind == "conversation.item.input_audio_transcription.completed":
            print("  [%s] heard: %r" % (self.name, ev.get("transcript")))
        elif kind == "error":
            print("  [%s] ERROR: %s" % (self.name, ev.get("error")))
        elif kind in ("response.created", "response.done", "session.updated"):
            print("  [%s] %s" % (self.name, kind))

    def send(self, msg):
        self.ws.send(json.dumps(msg))

    def saw(self, kind, since=0):
        return any(k == kind and t >= since for t, k, _ in self.events)


def session(instructions, voice=None, auto=True):
    s = {"type": "realtime", "instructions": instructions,
         "audio": {"input": {"format": {"type": "audio/pcm", "rate": None},
                             "transcription": {"model": "gpt-4o-transcribe", "language": "auto"},
                             "turn_detection": {"type": "server_vad", "create_response": auto,
                                                "interrupt_response": True}},
                   "output": {"format": {"type": "audio/pcm", "rate": None}}}}
    if voice:
        s["audio"]["output"]["voice"] = voice
    return s


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", required=True)
    p.add_argument("--voice", default="/root/.cache/crow.wav")
    args = p.parse_args()

    print("Connecting two sessions (needs --num_pipelines 2)...")
    ears = Conn("tom", args.url, session("You are Tom Servo. Answer in one short sentence.", auto=False))
    crow = Conn("crow", args.url, session("You are Crow T. Robot. Answer in one short sentence.",
                                          voice=args.voice))
    if not (ears.ready.wait(10) and crow.ready.wait(10)):
        raise SystemExit("Could not connect both sessions. Is --num_pipelines 2 set?")
    time.sleep(1)

    pa = pyaudio.PyAudio()
    stream = pa.open(format=pyaudio.paInt16, channels=1, rate=RATE, input=True,
                     frames_per_buffer=int(RATE * 0.02))
    print("\nSpeak now: one short question, then stay quiet.")
    heard_at = None
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        chunk = stream.read(int(RATE * 0.02), exception_on_overflow=False)
        ears.send({"type": "input_audio_buffer.append", "audio": base64.b64encode(chunk).decode()})
        if heard_at is None and ears.saw("conversation.item.input_audio_transcription.completed"):
            heard_at = time.monotonic()
            break
    stream.close()
    pa.terminate()
    if heard_at is None:
        raise SystemExit("Nothing was transcribed in 20 s. Check the mic level and try again.")

    print("\nTest 1: does Tom's session stay quiet with create_response = false? (waiting 4 s)")
    time.sleep(4)
    auto_answered = ears.saw("response.created", heard_at - 0.5) or ears.audio_bytes > 0
    print("  -> %s" % ("NO, it answered by itself" if auto_answered else "YES, it waited"))

    if auto_answered:
        print("\nTest 3: does response.cancel stop it?")
        before = ears.audio_bytes
        ears.send({"type": "response.cancel"})
        time.sleep(3)
        print("  -> audio after cancel: %d bytes (%s)" % (ears.audio_bytes - before,
              "cancel works" if ears.audio_bytes - before < 32000 else "cancel did not stop it"))

    transcript = next(ev.get("transcript") for _, k, ev in ears.events
                      if k == "conversation.item.input_audio_transcription.completed")
    print("\nTest 2: asking Crow's session to answer %r in his voice..." % transcript)
    start = time.monotonic()
    crow.send({"type": "conversation.item.create",
               "item": {"type": "message", "role": "user",
                        "content": [{"type": "input_text", "text": transcript}]}})
    crow.send({"type": "response.create"})
    while time.monotonic() - start < 20 and not crow.saw("response.done", start):
        time.sleep(0.2)
    secs = crow.audio_bytes / 2.0 / RATE
    print("  -> Crow replied with %.1f s of audio after %.1f s" % (secs, time.monotonic() - start)
          if secs else "  -> NO audio from Crow's session")

    print("\nSummary: create_response=false %s; second voice on request %s."
          % ("ignored" if auto_answered else "works", "works" if secs else "FAILED"))


if __name__ == "__main__":
    main()
