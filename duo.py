#!/usr/bin/env python3
"""Duo mode: two characters on one Pi, sharing one mic, each with its own voice and servos.

One s2s server with --num_pipelines 2 holds a session per character (each with its own voice
clip). Only the "ears" session hears the mic, and it never answers by itself: when the visitor
stops talking, its transcript decides who answers. A name in the first few words picks that
character ("Crow, what's ..."); otherwise it's a coin flip. After an answer the other one may
chime in with a one-liner. Replies play one after another through one speaker, each moving its
own character's mouth and body.

    python3 duo.py --duo duo.ini

See the README section "Duo mode" and duo.example.ini.
"""
import argparse
import base64
import collections
import configparser
import json
import os
import queue
import random
import re
import threading
import time

import numpy as np

import talking_prop as tp

HERE = os.path.dirname(os.path.abspath(__file__))
TRANSCRIPT_DONE = "conversation.item.input_audio_transcription.completed"
AUDIO_DELTAS = ("response.output_audio.delta", "response.audio.delta")
REPLY_DONE = ("response.output_audio_transcript.done", "response.audio_transcript.done")


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
def _path(base, value):
    value = (value or "").strip()
    if value and not os.path.isabs(value):
        value = os.path.join(os.path.dirname(os.path.abspath(base)), value)
    return value


def load_duo_config(path):
    """Read duo.ini: a [DUO] section plus one [MEMBER <key>] section per character."""
    if not os.path.isfile(path):
        raise SystemExit("Duo config %s not found. Copy duo.example.ini to it." % path)
    cfg = configparser.ConfigParser()
    cfg.read(path)
    duo = cfg["DUO"] if cfg.has_section("DUO") else {}

    def num(key, default, kind=float):
        try:
            return kind(duo.get(key, default))
        except (TypeError, ValueError):
            return default

    members = []
    for section in cfg.sections():
        if not section.upper().startswith("MEMBER"):
            continue
        sec = cfg[section]
        key = section.split(None, 1)[1].strip().lower() if " " in section else "member%d" % len(members)
        name = sec.get("name", key.title()).strip()
        aliases = [a.strip().lower() for a in sec.get("aliases", "").split(",") if a.strip()]
        if name.lower() not in aliases:
            aliases.insert(0, name.lower())
        persona_file = _path(path, sec.get("persona", ""))
        persona = ""
        if persona_file and os.path.isfile(persona_file):
            with open(persona_file, encoding="utf-8") as handle:
                persona = handle.read().strip()
        members.append({
            "key": key, "name": name, "aliases": aliases,
            "config": _path(path, sec.get("config", "")),
            "persona": persona or "You are %s, a funny animatronic character." % name,
            "voice": sec.get("voice", "").strip(),
        })
    if len(members) != 2:
        raise SystemExit("%s needs exactly two [MEMBER ...] sections (found %d)." % (path, len(members)))
    ears = str(duo.get("ears", members[0]["key"])).strip().lower()
    if ears not in [m["key"] for m in members]:
        raise SystemExit("[DUO] ears = %s doesn't match a member." % ears)
    return {
        "url": str(duo.get("url", "")).strip(),
        "ears": ears,
        "chime_chance": min(1.0, max(0.0, num("chime_chance", 0.35))),
        "name_words": max(1, num("name_words", 5, int)),
        "members": members,
    }


_WORD = re.compile(r"[a-z0-9']+")


def pick_responder(transcript, members, rng, name_words=5):
    """Who answers: the one named in the first few words, else a coin flip.

    Returns (member, addressed). members are dicts with "aliases" (lower-case words or phrases).
    """
    words = _WORD.findall((transcript or "").lower())
    head = " " + " ".join(words[:name_words]) + " "
    best = None
    for member in members:
        for alias in member["aliases"]:
            spot = head.find(" " + " ".join(_WORD.findall(alias)) + " ")
            if spot >= 0 and (best is None or spot < best[0]):
                best = (spot, member)
    if best:
        return best[1], True
    return rng.choice(members), False


def stage_note(text):
    return {"type": "conversation.item.create",
            "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}}


# --------------------------------------------------------------------------
# One character: its server session, mouth and body
# --------------------------------------------------------------------------
class Member:
    def __init__(self, spec, args, jaw, body, partner_name, ears):
        self.key, self.name = spec["key"], spec["name"]
        self.spec = spec
        self.args = args
        self.jaw = jaw
        self.body = body if body is not None and body.active else None
        self.partner_name = partner_name
        self.ears = ears
        self.ws = None
        self.connected = threading.Event()
        self.response_idle = threading.Event()
        self.response_idle.set()
        self.send_lock = threading.Lock()
        self.called_tool = False
        self.last_reply = ""
        self.last_audio = 0.0
        self.talking = False
        self.outbox = []  # tests replace send() and read this

    def instructions(self):
        text = self.spec["persona"]
        if self.args.kid_safe:
            text = tp.KID_SAFE_RULE + "\n\n" + text
        now = tp.current_time()
        text += (
            "\n\nYou are half of a double act with %(p)s, who stands right next to you. Visitors talk "
            "to both of you; sometimes they say your name, sometimes %(p)s's. Lines in square brackets "
            "are stage notes telling you what was said, not the visitor talking. Only ever say your own "
            "words: never speak for %(p)s, never write their name as a label, and never narrate actions "
            "or sounds. You may tease %(p)s or answer back to what %(p)s said."
            "\n\nRight now it is %(time)s on %(date)s (%(tz)s). When asked the time or date, give exactly "
            "this, in your own words; never guess it."
            % {"p": self.partner_name, "time": now["time"], "date": now["date"], "tz": now["timezone"]})
        return text

    def session_update(self):
        transcription = {"model": "gpt-4o-transcribe"}
        if self.args.language:
            transcription["language"] = self.args.language
        output = {"format": {"type": "audio/pcm", "rate": None}}
        if self.spec["voice"]:
            output["voice"] = self.spec["voice"]
        return {"type": "session.update", "session": {
            "type": "realtime",
            "instructions": self.instructions(),
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": None},
                    "transcription": transcription,
                    # Never answer by itself: the duo decides who speaks.
                    "turn_detection": {"type": "server_vad", "create_response": False,
                                       "interrupt_response": False},
                },
                "output": output,
            },
            "tools": [tp.TIME_TOOL] + ([tp.SEARCH_TOOL] if self.args.brave_key else []),
            "tool_choice": "auto",
        }}

    def send(self, message):
        with self.send_lock:
            if self.ws is None:
                self.outbox.append(message)
                return
            self.ws.send(json.dumps(message))

    def say(self, note=None):
        """Ask this character to answer now, optionally after a stage note."""
        if note:
            self.send(stage_note(note))
        self.send({"type": "response.create"})

    def tell(self, note):
        """Add context without asking for an answer."""
        self.send(stage_note(note))


# --------------------------------------------------------------------------
# The duo: turn-taking, audio and servos
# --------------------------------------------------------------------------
class Duo:
    def __init__(self, args, cfg, members, rng=None):
        self.args = args
        self.cfg = cfg
        self.members = members
        self.by_key = {m.key: m for m in members}
        self.ears = self.by_key[cfg["ears"]]
        self.rng = rng or random.Random()
        self.events = queue.Queue()
        self.stop = threading.Event()
        # Playback: segments of (member, bytearray, finished) played in order through one speaker.
        self.segments = collections.deque()
        self.open_segment = {}           # member key -> segment receiving audio now
        self.play_lock = threading.Lock()
        self.last_audio = 0.0
        self.turn = None                 # the question being answered
        self.mic_queue = queue.Queue(maxsize=50)
        self.mic_factor = tp.rate_factor(args.mic_rate)
        self.out_factor = tp.rate_factor(args.out_rate)

    def other(self, member):
        return self.members[1] if member is self.members[0] else self.members[0]

    # ---- server events (called on each member's websocket thread) ----
    def on_event(self, member, event):
        kind = event.get("type", "")
        if kind in AUDIO_DELTAS:
            pcm = base64.b64decode(event.get("delta", ""))
            with self.play_lock:
                seg = self.open_segment.get(member.key)
                if seg is None:
                    seg = [member, bytearray(), False]
                    self.open_segment[member.key] = seg
                    self.segments.append(seg)
                seg[1].extend(pcm)
        elif kind == TRANSCRIPT_DONE and member is self.ears:
            text = (event.get("transcript") or "").strip()
            if text:
                self.events.put(("heard", text))
        elif kind in REPLY_DONE:
            member.last_reply = (event.get("transcript") or "").strip()
        elif kind == "response.created":
            member.response_idle.clear()
            member.called_tool = False
            member.last_reply = ""
        elif kind == "response.done":
            member.response_idle.set()
            with self.play_lock:
                seg = self.open_segment.pop(member.key, None)
                if seg is not None:
                    seg[2] = True
            if not member.called_tool:
                self.events.put(("replied", member, member.last_reply))
        elif kind == "response.function_call_arguments.done":
            member.called_tool = True
            threading.Thread(target=self.run_tool, daemon=True,
                             args=(member, event.get("name"), event.get("arguments"),
                                   event.get("call_id"))).start()
        elif kind == "error":
            print("Server error (%s): %s" % (member.name, json.dumps(event.get("error", event))))
        elif self.args.debug:
            print("event (%s): %s" % (member.name, kind))

    def run_tool(self, member, name, arguments, call_id):
        try:
            params = json.loads(arguments or "{}")
        except ValueError:
            params = {}
        if name == "get_current_time":
            result = tp.current_time()
        elif name == "web_search" and self.args.brave_key and params.get("query"):
            print("Search (%s): %s" % (member.name, params["query"]))
            result = tp.brave_search(self.args.brave_key, params["query"])
            if "error" in result:
                print("Search problem: %s" % result["error"])
            elif self.args.kid_safe:
                result["guidance"] = ("Children are listening. Mention only cheerful, family-friendly "
                                      "items; skip anything about crime, death, violence, war or disasters.")
        else:
            result = {"error": "unknown tool %r" % name}
        member.response_idle.wait(15)  # the server takes results only after that response is done
        try:
            member.send({"type": "conversation.item.create",
                         "item": {"type": "function_call_output", "call_id": call_id,
                                  "output": json.dumps(result)}})
            member.send({"type": "response.create"})
        except Exception as exc:
            print("Could not return tool result: %s" % exc)

    # ---- who speaks (one thread, so the turn logic never races) ----
    def direct(self):
        while not self.stop.is_set():
            try:
                event = self.events.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                self.handle(event)
            except Exception as exc:  # never let one bad event stop the act
                print("Duo error: %s" % exc)

    def handle(self, event):
        if event[0] == "heard":
            self.on_heard(event[1])
        elif event[0] == "replied":
            self.on_replied(event[1], event[2])

    def on_heard(self, text):
        print("You:    %s" % text)
        specs = [m.spec for m in self.members]
        spec, addressed = pick_responder(text, specs, self.rng, self.cfg["name_words"])
        responder = self.by_key[spec["key"]]
        self.turn = {"question": text, "responder": responder, "chimer": None,
                     "addressed": addressed}
        if self.args.debug:
            print("duo: %s answers (%s)" % (responder.name, "named" if addressed else "coin flip"))
        if responder is self.ears:
            responder.say()  # the question is already in its conversation
        else:
            responder.say("[The visitor said: %r]" % text)

    def on_replied(self, member, reply):
        turn = self.turn
        print("%-7s %s" % (member.name + ":", reply))
        if turn is None or not reply:
            return
        partner = self.other(member)
        if member is turn["responder"]:
            # Keep the partner up to date, and maybe let it chime in.
            if partner is self.ears:
                note = "[%s answered the visitor: %r]" % (member.name, reply)
            else:
                note = "[The visitor said: %r. %s answered: %r]" % (turn["question"], member.name, reply)
            if turn["chimer"] is None and self.rng.random() < self.cfg["chime_chance"]:
                turn["chimer"] = partner
                partner.say(note + " [Your turn: chime in with one short, funny line under 15 words, "
                                   "reacting to %s or to the answer. Only your own spoken words.]" % member.name)
            else:
                partner.tell(note)
        elif member is turn["chimer"]:
            partner.tell("[%s chimed in: %r]" % (member.name, reply))
            self.turn = None  # one chime-in per question, so they never ping-pong

    # ---- audio ----
    def busy(self):
        """True while either character is talking or about to (keeps the mic muted)."""
        with self.play_lock:
            pending = any(len(s[1]) for s in self.segments) or bool(self.open_segment)
        working = any(not m.response_idle.is_set() for m in self.members)
        return pending or working or (time.monotonic() - self.last_audio) < self.args.tail

    def on_speaker(self, in_data, frame_count, time_info, status):
        want = (frame_count // self.out_factor) * 2
        chunk, member = b"", None
        with self.play_lock:
            while self.segments:
                seg = self.segments[0]
                if seg[1]:
                    member = seg[0]
                    chunk = bytes(seg[1][:want])
                    del seg[1][:want]
                    break
                if seg[2]:
                    self.segments.popleft()  # finished and fully played
                    continue
                break  # still arriving: wait for it rather than skip ahead
        samples = np.frombuffer(chunk, dtype=np.int16)
        if len(samples):
            now = time.monotonic()
            self.last_audio = member.last_audio = now
            member.jaw.request(member.jaw.target(samples))
        if len(chunk) < want:
            samples = np.concatenate([samples, np.zeros((want - len(chunk)) // 2, dtype=np.int16)])
        return (tp.upsample(samples, self.out_factor).tobytes(), 0)

    def on_mic(self, in_data, frame_count, time_info, status):
        try:
            self.mic_queue.put_nowait(in_data)
        except queue.Full:
            pass
        return (None, 0)

    def send_mic(self):
        ears = self.ears
        while not self.stop.is_set():
            try:
                raw = self.mic_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if not ears.connected.is_set():
                continue
            samples = tp.downsample(np.frombuffer(raw, dtype=np.int16), self.mic_factor)
            if self.args.mic_gain != 1.0:
                samples = np.clip(samples.astype(np.float32) * self.args.mic_gain,
                                  -32768, 32767).astype(np.int16)
            if self.busy():
                samples = np.zeros_like(samples)  # half duplex: they never hear themselves
            try:
                ears.send({"type": "input_audio_buffer.append",
                           "audio": base64.b64encode(samples.tobytes()).decode("ascii")})
            except Exception:
                ears.connected.clear()

    def watch_speaking(self):
        """Move each body while its character talks; rest mouth and body afterwards."""
        while not self.stop.is_set():
            now = time.monotonic()
            for m in self.members:
                talking = (now - m.last_audio) < 0.3
                if talking and not m.talking:
                    if m.body is not None:
                        m.body.set_talking(True)
                elif not talking and m.talking:
                    if m.body is not None:
                        m.body.set_talking(False)
                    m.jaw.rest()
                m.talking = talking
            time.sleep(0.05)

    def refresh_clock(self):
        last = time.monotonic()
        while not self.stop.wait(1.0):
            if time.monotonic() - last < self.args.clock_refresh or self.busy():
                continue
            for m in self.members:
                if m.connected.is_set():
                    try:
                        m.send(m.session_update())
                    except Exception:
                        pass
            last = time.monotonic()

    # ---- connections ----
    def run_socket(self, member):
        import websocket

        def on_open(ws):
            member.connected.set()
            member.response_idle.set()
            member.send(member.session_update())
            print("%s connected (voice=%s)" % (member.name, member.spec["voice"] or "server default"))

        def on_message(ws, message):
            try:
                event = json.loads(message)
            except ValueError:
                return
            self.on_event(member, event)

        while not self.stop.is_set():
            member.ws = websocket.WebSocketApp(
                self.args.url, header=["Authorization: Bearer %s" % self.args.token],
                on_open=on_open, on_message=on_message,
                on_close=lambda ws, *a: member.connected.clear(),
                on_error=lambda ws, e: print("Connection problem (%s): %s" % (member.name, e)))
            member.ws.run_forever(ping_interval=20, ping_timeout=10, skip_utf8_validation=True)
            member.connected.clear()
            if not self.stop.is_set():
                print("%s disconnected; retrying in 3 seconds "
                      "(the server needs --num_pipelines 2)" % member.name)
                self.stop.wait(3)

    def run(self):
        import pyaudio

        pa = pyaudio.PyAudio()
        mic = pa.open(format=pyaudio.paInt16, channels=1, rate=self.args.mic_rate, input=True,
                      input_device_index=tp.find_device(pa, self.args.mic_device, need_input=True),
                      frames_per_buffer=int(self.args.mic_rate * 0.04), stream_callback=self.on_mic)
        speaker = pa.open(format=pyaudio.paInt16, channels=1, rate=self.args.out_rate, output=True,
                          output_device_index=tp.find_device(pa, self.args.out_device, need_input=False),
                          frames_per_buffer=int(self.args.out_rate * 0.02), stream_callback=self.on_speaker)
        workers = [self.direct, self.send_mic, self.watch_speaking, self.refresh_clock]
        workers += [lambda m=m: self.run_socket(m) for m in self.members]
        workers += [m.body.run for m in self.members if m.body is not None]
        for fn in workers:
            threading.Thread(target=fn, daemon=True).start()
        print("Duo: %s and %s. %s listens; chime-in chance %d%%. Ctrl-C to quit."
              % (self.members[0].name, self.members[1].name, self.ears.name,
                 self.cfg["chime_chance"] * 100))
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop.set()
            for m in self.members:
                if m.ws is not None:
                    m.ws.close()
                if m.body is not None:
                    m.body.stop.set()
            for stream in (mic, speaker):
                stream.stop_stream()
                stream.close()
            time.sleep(0.3)
            pa.terminate()
            for m in self.members:
                m.jaw.rest()


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Two characters on one Pi sharing a mic and a speaker.")
    p.add_argument("--duo", default=os.path.join(HERE, "duo.ini"), help="duo config file (see duo.example.ini)")
    p.add_argument("--url", default="", help="override [DUO] url")
    p.add_argument("--token", default=os.getenv("TALKING_PROP_TOKEN", "DUMMY"))
    p.add_argument("--language", default="", help="speech recognition language, e.g. auto")
    p.add_argument("--mic-rate", type=int, default=16000)
    p.add_argument("--out-rate", type=int, default=16000)
    p.add_argument("--mic-device", default=None)
    p.add_argument("--out-device", default=None)
    p.add_argument("--mic-gain", type=float, default=1.0)
    p.add_argument("--tail", type=float, default=0.6, help="seconds the mic stays muted after either talks")
    p.add_argument("--chime-chance", type=float, default=None, help="override [DUO] chime_chance (0 to 1)")
    p.add_argument("--brave-key-file", default=os.path.join(HERE, "brave_key.txt"))
    p.add_argument("--no-search", action="store_true")
    p.add_argument("--kid-safe", action="store_true")
    p.add_argument("--clock-refresh", type=float, default=60.0)
    p.add_argument("--no-servo", action="store_true", help="run without touching GPIO")
    p.add_argument("--debug", action="store_true", help="print server events and who answers")
    args = p.parse_args(argv)
    args.brave_key = "" if args.no_search else tp.load_brave_key(args.brave_key_file)
    return args


def build(args, cfg):
    specs = cfg["members"]
    members = []
    for i, spec in enumerate(specs):
        config = spec["config"]
        if config and not os.path.isfile(config):
            raise SystemExit("%s's config %s not found." % (spec["name"], config))
        jaw = tp.Jaw(tp.load_chatterpi_config(config), enabled=not args.no_servo)
        body = tp.Eyes(tp.load_body_config(config), enabled=not args.no_servo)
        partner = specs[1 - i]["name"]
        member = Member(spec, args, jaw, body, partner, ears=spec["key"] == cfg["ears"])
        print("%s: mouth on GPIO %d%s%s" % (spec["name"], jaw.s["jaw_pin"],
              ", body on GPIO %d" % body.s["pan_pin"] if member.body else "",
              ", listens to the mic" if member.ears else ""))
        members.append(member)
    return members


def main():
    args = parse_args()
    cfg = load_duo_config(args.duo)
    args.url = args.url or cfg["url"]
    if not args.url:
        raise SystemExit("No server URL: set url in [DUO] or pass --url.")
    if args.chime_chance is not None:
        cfg["chime_chance"] = min(1.0, max(0.0, args.chime_chance))
    Duo(args, cfg, build(args, cfg)).run()


if __name__ == "__main__":
    main()
