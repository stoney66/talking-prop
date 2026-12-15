"""Tests that need no hardware: jaw mapping, resampling, Brave parsing, and a full
conversation against a fake realtime server.

    pip install pytest websockets numpy websocket-client
    python3 -m pytest tests
"""
import asyncio
import base64
import io
import json
import os
import socket
import sys
import threading
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import talking_prop as tp  # noqa: E402


def chunk(value, n=320):
    return np.full(n, value, dtype=np.int16)


# ---------------------------------------------------------------- jaw
def test_jaw_levels_with_default_config():
    jaw = tp.Jaw(tp.load_chatterpi_config("/nonexistent.ini"), enabled=False)
    assert (jaw.closed, jaw.open) == (90, 0)
    assert [jaw.target(chunk(v)) for v in (0, 1600, 2600, 4000)] == [90, 60.0, 30.0, 0]
    assert jaw.target(chunk(-32768)) == 0  # no int16 overflow in abs()
    assert jaw.target(np.array([], dtype=np.int16)) == 90


def test_jaw_reversed_angles(tmp_path):
    ini = tmp_path / "config.ini"
    ini.write_text("[SERVO]\nmin_angle = 270\nmax_angle = 0\n")
    jaw = tp.Jaw(tp.load_chatterpi_config(str(ini)), enabled=False)
    assert (jaw.closed, jaw.open) == (270, 0)
    assert jaw.target(chunk(2600)) == 90.0


def test_single_threshold_style(tmp_path):
    ini = tmp_path / "config.ini"
    ini.write_text("[CONTROLLER]\nstyle = 0\nthreshold = 2000\n")
    jaw = tp.Jaw(tp.load_chatterpi_config(str(ini)), enabled=False)
    assert jaw.target(chunk(1999)) == jaw.closed
    assert jaw.target(chunk(2001)) == jaw.open


def test_resampling():
    assert len(tp.downsample(np.arange(960, dtype=np.int16), 3)) == 320
    assert len(tp.upsample(chunk(1), 3)) == 960
    with pytest.raises(SystemExit):
        tp.rate_factor(44100)


# ---------------------------------------------------------------- devices
class FakePyAudio:
    devices = [
        {"index": 0, "name": "bcm2835 Headphones", "maxInputChannels": 0, "maxOutputChannels": 8},
        {"index": 1, "name": "USB Audio Device", "maxInputChannels": 1, "maxOutputChannels": 2},
        {"index": 2, "name": "sysdefault", "maxInputChannels": 128, "maxOutputChannels": 128},
        {"index": 3, "name": "default", "maxInputChannels": 128, "maxOutputChannels": 128},
    ]

    def get_device_count(self):
        return len(self.devices)

    def get_device_info_by_index(self, i):
        return self.devices[i]


def test_find_device():
    pa = FakePyAudio()
    assert tp.find_device(pa, None, True) is None
    assert tp.find_device(pa, "default", True) == 3  # exact name beats "sysdefault"
    assert tp.find_device(pa, "usb", False) == 1
    for bad in ("0", "9", "nope"):
        with pytest.raises(SystemExit):
            tp.find_device(pa, bad, True)


# ---------------------------------------------------------------- brave
class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def fake_brave(request, timeout):
    assert request.get_header("X-subscription-token") == "KEY"
    assert "safesearch=strict" in request.full_url
    return FakeResponse(json.dumps({"web": {"results": [{
        "title": "Oxnard <strong>Weather</strong>",
        "url": "https://weather.example.com/oxnard",
        "description": "Sunny, high of 72&deg;F &amp; light wind",
    }]}}).encode())


def test_brave_search_parsing():
    result = tp.brave_search("KEY", "oxnard weather", opener=fake_brave)
    assert result["results"][0] == {
        "title": "Oxnard Weather",
        "snippet": "Sunny, high of 72°F & light wind",
        "source": "weather.example.com",
    }


def test_brave_search_failure():
    def broken(request, timeout):
        raise OSError("network down")

    assert "error" in tp.brave_search("KEY", "x", opener=broken)


def test_brave_key_loading(tmp_path, monkeypatch):
    key_file = tmp_path / "brave_key.txt"
    key_file.write_text("  FILEKEY \n")
    monkeypatch.delenv("BRAVE_API_KEY", raising=False)
    assert tp.load_brave_key(str(key_file)) == "FILEKEY"
    monkeypatch.setenv("BRAVE_API_KEY", "ENVKEY")
    assert tp.load_brave_key(str(key_file)) == "ENVKEY"
    monkeypatch.delenv("BRAVE_API_KEY")
    args = tp.parse_args(["--brave-key-file", str(key_file), "--no-search"])
    assert args.brave_key == ""


# ---------------------------------------------------------------- end to end
def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def run_fake_server(handler, port, seconds):
    websockets = pytest.importorskip("websockets")

    async def serve():
        async with websockets.serve(handler, "127.0.0.1", port):
            await asyncio.sleep(seconds)

    threading.Thread(target=lambda: asyncio.run(serve()), daemon=True).start()
    time.sleep(0.5)


def start_client(port, extra_args=()):
    args = tp.parse_args(["--url", "ws://127.0.0.1:%d/v1/realtime" % port, "--no-servo", "--no-search",
                          "--mic-rate", "48000", "--out-rate", "48000", *extra_args])
    jaw = tp.Jaw(tp.load_chatterpi_config("/nonexistent.ini"), enabled=False)
    moves = []
    jaw.move = moves.append
    app = tp.TalkingProp(args, jaw)
    for fn in (app.run_socket, app.send_mic, app.watch_speaking):
        threading.Thread(target=fn, daemon=True).start()
    return app, moves


def test_conversation_plays_reply_moves_jaw_and_mutes_mic():
    port = free_port()
    reply = (np.sin(np.arange(16000) * 0.2) * 9000).astype(np.int16).tobytes()  # 1 s
    got = {"session": None, "appends": 0, "loud_while_talking": 0}

    async def handler(ws):
        sent = False
        async for raw in ws:
            event = json.loads(raw)
            if event["type"] == "session.update":
                got["session"] = event["session"]
            elif event["type"] == "input_audio_buffer.append":
                got["appends"] += 1
                pcm = np.frombuffer(base64.b64decode(event["audio"]), dtype=np.int16)
                if got.get("talking") and pcm.any():
                    got["loud_while_talking"] += 1
                if got["appends"] == 5 and not sent:
                    sent = True
                    for i in range(0, len(reply), 3200):
                        await ws.send(json.dumps({"type": "response.output_audio.delta",
                                                  "delta": base64.b64encode(reply[i:i + 3200]).decode()}))
                    got["talking"] = True

    run_fake_server(handler, port, 4)
    app, moves = start_client(port, ["--voice", "pirate"])
    played = 0
    mic = (np.ones(1920, dtype=np.int16) * 500).tobytes()  # 40 ms at 48 kHz, never silent
    end = time.time() + 2
    while time.time() < end:
        app.on_mic(mic, 1920, None, None)
        for _ in range(2):
            out, _ = app.on_speaker(None, 960, None, None)
            assert len(out) == 960 * 2
            played += int(np.frombuffer(out, dtype=np.int16).any())
        time.sleep(0.04)
        if played >= 45:
            got["talking"] = False
    session = got["session"]
    assert session["audio"]["output"]["voice"] == "pirate"
    assert session["audio"]["input"]["format"] == {"type": "audio/pcm", "rate": None}
    assert [tool["name"] for tool in session["tools"]] == ["get_current_time"]
    assert got["appends"] > 20
    assert played >= 45  # about one second of 20 ms playback callbacks
    assert any(angle != 90 for angle in moves)


def test_search_tool_round_trip(tmp_path, monkeypatch):
    key_file = tmp_path / "brave_key.txt"
    key_file.write_text("KEY")
    real = tp.brave_search
    monkeypatch.setattr(tp, "brave_search", lambda key, q: real(key, q, opener=fake_brave))
    port = free_port()
    log = []

    async def handler(ws):
        asked = False
        async for raw in ws:
            event = json.loads(raw)
            kind = event["type"]
            if kind == "session.update":
                log.append(("tools", [t["name"] for t in event["session"]["tools"]]))
            elif kind == "input_audio_buffer.append" and not asked:
                asked = True
                await ws.send(json.dumps({"type": "response.created"}))
                await ws.send(json.dumps({"type": "response.function_call_arguments.done", "name": "web_search",
                                          "arguments": json.dumps({"query": "oxnard weather"}),
                                          "call_id": "c1"}))
                await asyncio.sleep(0.3)  # the result must wait for response.done
                log.append(("done", time.monotonic()))
                await ws.send(json.dumps({"type": "response.done"}))
            elif kind == "conversation.item.create":
                log.append(("output", time.monotonic(), event["item"]))
            elif kind == "response.create":
                log.append(("response.create",))

    run_fake_server(handler, port, 3)
    args = tp.parse_args(["--url", "ws://127.0.0.1:%d/v1/realtime" % port, "--no-servo",
                          "--brave-key-file", str(key_file)])
    app = tp.TalkingProp(args, tp.Jaw(tp.load_chatterpi_config("/nonexistent.ini"), enabled=False))
    for fn in (app.run_socket, app.send_mic):
        threading.Thread(target=fn, daemon=True).start()
    end = time.time() + 2
    while time.time() < end:
        app.on_mic((np.ones(640, dtype=np.int16) * 300).tobytes(), 640, None, None)
        time.sleep(0.04)
    assert ("tools", ["get_current_time", "web_search"]) in log
    output = next(e for e in log if e[0] == "output")
    done = next(e for e in log if e[0] == "done")
    assert output[1] >= done[1]
    assert output[2]["call_id"] == "c1"
    assert json.loads(output[2]["output"])["results"][0]["source"] == "weather.example.com"
    assert ("response.create",) in log


def test_current_time_tool():
    now = tp.current_time()
    assert set(now) == {"date", "time", "timezone"}
    assert not now["time"].startswith("0")


def test_kid_safe_session_rule():
    args = tp.parse_args(["--url", "ws://x", "--no-servo", "--no-search", "--kid-safe"])
    app = tp.TalkingProp(args, tp.Jaw(tp.load_chatterpi_config("/nonexistent.ini"), enabled=False))
    instructions = app.session_update()["session"]["instructions"]
    assert instructions.startswith(tp.KID_SAFE_RULE)
    assert tp.current_time()["date"] in instructions


def test_clock_refresh_resends_session_while_idle():
    port = free_port()
    updates = []

    async def handler(ws):
        async for raw in ws:
            if json.loads(raw)["type"] == "session.update":
                updates.append(time.monotonic())

    run_fake_server(handler, port, 4)
    args = tp.parse_args(["--url", "ws://127.0.0.1:%d/v1/realtime" % port, "--no-servo", "--no-search",
                          "--clock-refresh", "1"])
    app = tp.TalkingProp(args, tp.Jaw(tp.load_chatterpi_config("/nonexistent.ini"), enabled=False))
    for fn in (app.run_socket, app.refresh_clock):
        threading.Thread(target=fn, daemon=True).start()
    time.sleep(3.5)
    assert len(updates) >= 3  # the initial one plus refreshes
    app.stop.set()


@pytest.mark.parametrize("reply", [
    "I'll check the latest gossip from Texas for ye, me hearties.",
    "I'll be checkin' the wind for the latest happenin's in Nevada, hold on a tick!",
    "Let me check what's brewin' in California, me hearty.",
    "I'll scour the winds for the latest tidings from Oregon right now! Hold fast, matey.",
])
def test_promise_detected(reply):
    assert tp.promised_to_search(reply)


@pytest.mark.parametrize("reply", [
    "It be 2:43 PM on this fine Thursday, October 8th, 2026.",
    "Ahoy there, matey! I've been waitin' for a soul to chat with.",
    "Aye, me name's Captain Mortimer Bones.",
    "Seems the winds be blowin' fierce over the strait today.",
    "I'll tell ye a tale of the high seas.",
])
def test_ordinary_reply_not_a_promise(reply):
    assert not tp.promised_to_search(reply)


def test_fallback_search_when_model_only_promises(tmp_path, monkeypatch):
    key_file = tmp_path / "brave_key.txt"
    key_file.write_text("KEY")
    real = tp.brave_search
    queries = []

    def fake_search(key, q):
        queries.append(q)
        return real(key, q, opener=fake_brave)

    monkeypatch.setattr(tp, "brave_search", fake_search)
    port = free_port()
    log = []

    async def handler(ws):
        turn = 0
        async for raw in ws:
            event = json.loads(raw)
            kind = event["type"]
            if kind == "input_audio_buffer.append" and turn == 0:
                turn = 1
                await ws.send(json.dumps({"type": "conversation.item.input_audio_transcription.completed",
                                          "transcript": "What's the news in Oregon?"}))
                await ws.send(json.dumps({"type": "response.created"}))
                await ws.send(json.dumps({"type": "response.output_audio_transcript.done",
                                          "transcript": "I'll scour the winds for the latest from Oregon!"}))
                await ws.send(json.dumps({"type": "response.done"}))
            elif kind == "input_audio_buffer.append" and turn == 1 and log:
                turn = 2
                # an ordinary answer must not trigger another search
                await ws.send(json.dumps({"type": "conversation.item.input_audio_transcription.completed",
                                          "transcript": "What's your name?"}))
                await ws.send(json.dumps({"type": "response.created"}))
                await ws.send(json.dumps({"type": "response.output_audio_transcript.done",
                                          "transcript": "Captain Bones, at yer service."}))
                await ws.send(json.dumps({"type": "response.done"}))
            elif kind == "conversation.item.create":
                log.append(event["item"])
            elif kind == "response.create":
                log.append("response.create")

    run_fake_server(handler, port, 4)
    args = tp.parse_args(["--url", "ws://127.0.0.1:%d/v1/realtime" % port, "--no-servo",
                          "--brave-key-file", str(key_file)])
    app = tp.TalkingProp(args, tp.Jaw(tp.load_chatterpi_config("/nonexistent.ini"), enabled=False))
    for fn in (app.run_socket, app.send_mic):
        threading.Thread(target=fn, daemon=True).start()
    end = time.time() + 3
    while time.time() < end:
        app.on_mic((np.ones(640, dtype=np.int16) * 300).tobytes(), 640, None, None)
        time.sleep(0.04)
    app.stop.set()
    assert queries == ["What's the news in Oregon?"]
    item = log[0]
    assert item["type"] == "message" and item["role"] == "user"
    assert "weather.example.com" in item["content"][0]["text"]
    assert log[1] == "response.create"


# ---------------------------------------------------------------- eye servos
def test_eye_config_defaults_and_parsing(tmp_path):
    assert tp.load_eye_config("/nonexistent.ini")["enabled"] is False
    ini = tmp_path / "config.ini"
    ini.write_text("[EYE_SERVOS]\nenabled = ON\npan_pin = 5\ntilt_pin = 6\npan_range = 2\ntilt_range = 0.3\n")
    cfg = tp.load_eye_config(str(ini))
    assert cfg["enabled"] and (cfg["pan_pin"], cfg["tilt_pin"]) == (5, 6)
    assert cfg["pan_range"] == 1.0  # clamped
    assert cfg["tilt_range"] == 0.3


class FakeServo:
    def __init__(self):
        self.value = None
        self.history = []

    def __setattr__(self, name, val):
        object.__setattr__(self, name, val)
        if name == "value" and hasattr(self, "history"):
            self.history.append(val)


def make_eyes(**overrides):
    settings = tp.load_eye_config("/nonexistent.ini")
    settings.update(enabled=True, min_hold=0.1, max_hold=0.2, **overrides)
    eyes = tp.Eyes(settings, enabled=False, rng=__import__("random").Random(1))
    eyes.active = True
    eyes.pan, eyes.tilt = FakeServo(), FakeServo()
    return eyes


def test_eye_targets_stay_in_range():
    eyes = make_eyes(pan_range=0.8, tilt_range=0.4)
    for _ in range(200):
        target = eyes.new_target()
        assert abs(target[0]) <= 0.8 and abs(target[1]) <= 0.4
        assert abs(target[0] - eyes.target[0]) + abs(target[1] - eyes.target[1]) > 0.25
        eyes.target = target


def test_eyes_move_only_while_talking_then_centre_and_release():
    eyes = make_eyes()
    worker = threading.Thread(target=eyes.run, daemon=True)
    worker.start()
    time.sleep(0.3)
    assert eyes.pan.history == []  # idle: no movement
    eyes.set_talking(True)
    time.sleep(1.0)
    moving = [v for v in eyes.pan.history if v is not None]
    assert moving and max(abs(v) for v in moving) > 0.1
    eyes.set_talking(False)
    time.sleep(1.5)
    assert eyes.pan.value is None and eyes.tilt.value is None  # released
    assert abs(eyes.pos[0]) < 0.02 and abs(eyes.pos[1]) < 0.02  # back at centre
    eyes.stop.set()
    worker.join(2)


def test_disabled_eyes_do_nothing():
    eyes = tp.Eyes(tp.load_eye_config("/nonexistent.ini"), enabled=True)
    assert not eyes.active
    eyes.run()  # returns at once


def test_eye_reverse_flips_direction():
    eyes = make_eyes(pan_reverse=True)
    eyes.pos = [0.5, 0.3]
    eyes.write()
    assert eyes.pan.value == -0.5 and eyes.tilt.value == 0.3


def test_eye_test_single_servo(monkeypatch):
    monkeypatch.setattr(tp.time, "sleep", lambda s: None)
    eyes = make_eyes()
    tp.eye_test(eyes, "pan")
    assert any(v not in (None, 0) for v in eyes.pan.history)
    assert all(v is None for v in eyes.tilt.history)  # tilt never driven
    assert tp.parse_args(["--eye-test"]).eye_test == "both"
    assert tp.parse_args(["--eye-test", "tilt"]).eye_test == "tilt"


def test_body_config_and_movement_only_while_talking(tmp_path):
    off = tp.load_body_config("/nonexistent.ini")
    assert off["enabled"] is False and off["tilt_pin"] == 0
    ini = tmp_path / "config.ini"
    ini.write_text("[BODY]\nenabled = ON\npin = 26\nservo_min = 1200\nservo_max = 1800\n"
                   "range = 0.6\nreverse = ON\nspeed = 0.3\n")
    cfg = tp.load_body_config(str(ini))
    assert cfg["enabled"] and (cfg["pan_pin"], cfg["pan_min"], cfg["pan_max"]) == (26, 1200, 1800)
    assert cfg["pan_range"] == 0.6 and cfg["pan_reverse"] and cfg["ease"] == 0.3
    cfg.update(min_hold=0.1, max_hold=0.2)
    body = tp.Eyes(cfg, enabled=False, rng=__import__("random").Random(2))
    body.active = True
    body.pan = FakeServo()  # tilt stays None: pan only
    eyes = make_eyes()
    movers = tp.Movers([eyes, body, None])
    assert movers.active and len(movers.parts) == 2
    worker = threading.Thread(target=movers.run, daemon=True)
    worker.start()
    time.sleep(0.3)
    assert body.pan.history == []  # still while quiet
    movers.set_talking(True)
    time.sleep(1.0)
    moving = [v for v in body.pan.history if v is not None]
    assert moving and max(abs(v) for v in moving) <= 0.6 + 1e-9
    movers.set_talking(False)
    time.sleep(2.5)
    assert body.pan.value is None and eyes.pan.value is None  # centred and released
    movers.stop.set()
    worker.join(3)
    assert not worker.is_alive()
    assert tp.parse_args(["--body-test"]).body_test


# ---------------------------------------------------------------- song mode
import types
import wave


def write_wav(path, left, right=None, rate=8000):
    frames = left if right is None else np.column_stack([left, right]).ravel()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1 if right is None else 2)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(frames.astype(np.int16).tobytes())


FAKE_PYAUDIO = types.SimpleNamespace(paInt16=8, paContinue=0, paComplete=1)


class FakeStream:
    def __init__(self, pa, kwargs):
        self.kwargs, self.out, self.active = kwargs, [], True
        callback, frames = kwargs.get("stream_callback"), kwargs["frames_per_buffer"]
        if kwargs.get("output") and callback is not None and pa.run_callbacks:
            def loop():
                while self.active:
                    data, flag = callback(None, frames, None, None)
                    self.out.append(data)
                    if flag == FAKE_PYAUDIO.paComplete:
                        break
                    time.sleep(0.002)
            threading.Thread(target=loop, daemon=True).start()

    def stop_stream(self):
        self.active = False

    def close(self):
        self.active = False


class FakePA:
    def __init__(self, run_callbacks=True):
        self.streams, self.run_callbacks = [], run_callbacks

    def open(self, **kwargs):
        stream = FakeStream(self, kwargs)
        self.streams.append(stream)
        return stream


def song_prop(tmp_path, jaw_channel="left", output="mix", url="ws://x"):
    rate = 8000
    t = np.arange(rate)  # one second
    left = (np.sin(t * 0.3) * 12000).astype(np.int16)   # loud "vocals"
    right = (np.sin(t * 0.05) * 1000).astype(np.int16)  # quiet "music"
    write_wav(tmp_path / "song.wav", left, right, rate)
    ini = tmp_path / "config.ini"
    ini.write_text("[SONG]\nfile = song.wav\ntriggers = sing us a song, sing me a song\n"
                   "jaw_channel = %s\noutput = %s\nafter_song = [The song ended.]\n" % (jaw_channel, output))
    song = tp.load_song_config(str(ini))
    args = tp.parse_args(["--url", url, "--no-servo", "--no-search"])
    jaw = tp.Jaw(tp.load_chatterpi_config("/nonexistent.ini"), enabled=False)
    moves = []
    jaw.move = moves.append
    prop = tp.TalkingProp(args, jaw, None, song)
    prop.pyaudio, prop.pa = FAKE_PYAUDIO, FakePA()
    return prop, moves


def test_song_config_and_triggers(tmp_path):
    prop, _ = song_prop(tmp_path)
    song = prop.song
    assert song["files"] == [str(tmp_path / "song.wav")]  # relative to config.ini
    assert song["triggers"] == ["sing us a song", "sing me a song"]
    assert song["button_pin"] == 0 and song["button_active_high"]
    assert tp.heard_trigger("Captain! Sing us a song, please.", song["triggers"])
    assert not tp.heard_trigger("I sing in the choir", song["triggers"])
    assert tp.load_song_config("/nonexistent.ini")["files"] == []


def test_song_plays_jaw_follows_left_channel_and_mixes(tmp_path):
    prop, moves = song_prop(tmp_path)
    prop.play_song()
    assert moves and min(moves) < 90  # jaw opened on the loud left channel
    song_stream = prop.pa.streams[0]
    assert song_stream.kwargs["channels"] == 2 and song_stream.kwargs["rate"] == 8000
    audio = np.frombuffer(b"".join(song_stream.out), dtype=np.int16).reshape(-1, 2)
    assert np.array_equal(audio[:, 0], audio[:, 1])  # mixed to both sides
    assert not prop.song_active.is_set()
    assert prop.pa.streams[-1].kwargs["stream_callback"] == prop.on_speaker  # conversation audio back


def test_song_jaw_can_follow_right_channel(tmp_path):
    prop, moves = song_prop(tmp_path, jaw_channel="right")
    prop.play_song()
    assert moves and min(moves) == 90  # right channel is too quiet to open the jaw


def test_song_jaw_channel_defaults_to_right_like_chatterpi(tmp_path):
    ini = tmp_path / "config.ini"
    ini.write_text("[SONG]\nfile = song.wav\n")
    assert tp.load_song_config(str(ini))["jaw_channel"] == "right"


def test_song_stops_early(tmp_path):
    prop, moves = song_prop(tmp_path)
    prop.pa.run_callbacks = True
    worker = threading.Thread(target=prop.play_song)
    start = time.monotonic()
    worker.start()
    time.sleep(0.1)
    prop.request_song_now()  # button press while playing = stop
    worker.join(3)
    assert not worker.is_alive() and time.monotonic() - start < 0.9


def test_song_waits_for_spoken_intro(tmp_path):
    prop, _ = song_prop(tmp_path)
    prop.on_message(None, json.dumps({"type": "conversation.item.input_audio_transcription.completed",
                                      "transcript": "Hey captain, sing us a song!"}))
    assert prop.song_requested and not prop.song_ready()  # intro not spoken yet
    prop.on_message(None, json.dumps({"type": "response.created"}))
    prop.on_message(None, json.dumps({"type": "response.output_audio.delta",
                                      "delta": base64.b64encode(b"\x01\x00" * 100).decode()}))
    prop.on_message(None, json.dumps({"type": "response.done"}))
    assert not prop.song_ready()  # intro audio still playing
    with prop.play_lock:
        del prop.play_buffer[:]
    assert prop.song_ready()
    assert prop.last_user_text == ""  # no search fallback on the trigger


def test_conversation_audio_dropped_during_song(tmp_path):
    prop, _ = song_prop(tmp_path)
    prop.song_active.set()
    prop.on_message(None, json.dumps({"type": "response.output_audio.delta",
                                      "delta": base64.b64encode(b"\x01\x00" * 100).decode()}))
    assert len(prop.play_buffer) == 0
    assert prop.prop_is_talking()


def test_song_line_added_to_instructions(tmp_path):
    prop, _ = song_prop(tmp_path)
    assert "If someone asks you to sing" in prop.session_update()["session"]["instructions"]


def test_songs_play_in_order_one_per_request(tmp_path):
    prop, _ = song_prop(tmp_path)
    rate = 8000
    for name in ("b.wav", "c.wav"):
        write_wav(tmp_path / name, np.zeros(rate // 10, dtype=np.int16), np.zeros(rate // 10, dtype=np.int16), rate)
    ini = tmp_path / "config.ini"
    ini.write_text("[SONG]\nfile = song.wav, b.wav , c.wav\n")
    prop.song = tp.load_song_config(str(ini))
    assert [os.path.basename(f) for f in prop.song["files"]] == ["song.wav", "b.wav", "c.wav"]
    played = []
    real_open = wave.open

    def spy(path, mode="rb"):
        played.append(os.path.basename(path))
        return real_open(path, mode)

    import unittest.mock as mock
    with mock.patch("wave.open", side_effect=spy):
        for _ in range(4):
            prop.play_song()
    assert played == ["song.wav", "b.wav", "c.wav", "song.wav"]  # one per request, then wraps round


# ---------------------------------------------------------------- parrot sidekick
def test_parrot_config(tmp_path):
    jaw_settings = tp.load_chatterpi_config("/nonexistent.ini")
    off = tp.load_parrot_config("/nonexistent.ini", jaw_settings)
    assert off["enabled"] is False and off["beak"]["jaw_pin"] == 21 and off["name"] == "Polly"
    ini = tmp_path / "config.ini"
    ini.write_text("[PARROT]\nenabled = ON\nbeak_pin = 19\nname = Squawky\nchance = 0.3\nspeed = 1.6\nlevel1 = 900\n")
    cfg = tp.load_parrot_config(str(ini), jaw_settings)
    assert cfg["enabled"] and cfg["beak"]["jaw_pin"] == 19 and cfg["name"] == "Squawky"
    assert (cfg["chance"], cfg["speed"]) == (0.3, 1.6)
    assert cfg["beak"]["level1"] == 900 and cfg["beak"]["level2"] == jaw_settings["level2"]


def test_speed_up_shortens_audio():
    pcm = (np.sin(np.arange(1400) * 0.1) * 8000).astype(np.int16).tobytes()
    assert len(tp.speed_up(pcm, 1.4)) == 1000 * 2
    assert tp.speed_up(pcm, 1.0) == pcm


class AlwaysRng:
    def __init__(self, value):
        self.value = value

    def random(self):
        return self.value


def parrot_prop(chance_roll=0.0):
    args = tp.parse_args(["--url", "ws://x", "--no-servo", "--no-search"])
    jaw_settings = tp.load_chatterpi_config("/nonexistent.ini")
    jaw = tp.Jaw(jaw_settings, enabled=False)
    parrot = tp.load_parrot_config("/nonexistent.ini", jaw_settings)
    parrot["enabled"] = True
    beak = tp.Jaw(parrot["beak"], enabled=False)
    jaw_moves, beak_moves, sent = [], [], []
    jaw.move, beak.move = jaw_moves.append, beak_moves.append
    prop = tp.TalkingProp(args, jaw, None, None, parrot, beak, rng=AlwaysRng(chance_roll))
    prop.send = sent.append
    prop.connected.set()
    return prop, jaw_moves, beak_moves, sent


def event(prop, **fields):
    prop.on_message(None, json.dumps(fields))


def loud(n=3200):
    return base64.b64encode((np.sin(np.arange(n) * 0.3) * 12000).astype(np.int16).tobytes()).decode()


def test_parrot_chimes_in_after_captain_and_moves_beak():
    prop, jaw_moves, beak_moves, sent = parrot_prop(chance_roll=0.0)
    event(prop, type="conversation.item.input_audio_transcription.completed", transcript="Where's the treasure?")
    event(prop, type="response.created")
    event(prop, type="response.output_audio.delta", delta=loud())
    event(prop, type="response.output_audio_transcript.done", transcript="Buried on Skull Island, matey!")
    event(prop, type="response.done")
    assert prop.parrot_due
    prop.parrot_turn()
    prompt = sent[0]["item"]["content"][0]["text"]
    assert "Buried on Skull Island" in prompt and "Where's the treasure?" in prompt and "Polly" in prompt
    assert sent[1] == {"type": "response.create"}
    event(prop, type="response.created")  # this one is the parrot's
    event(prop, type="response.output_audio.delta", delta=loud(1400))
    event(prop, type="response.output_audio_transcript.done", transcript="Skull Island? Ha! He can't find his own feet!")
    event(prop, type="response.done")
    assert len(prop.parrot_buffer) == 1000 * 2  # sped up 1.4x
    assert not prop.parrot_due  # the parrot doesn't answer itself
    assert prop.last_said == "Buried on Skull Island, matey!"
    while prop.play_buffer or prop.parrot_buffer:
        prop.on_speaker(None, 320, None, None)
    assert jaw_moves and beak_moves
    assert min(beak_moves) < 90  # beak opened


def test_parrot_respects_chance_and_visitors():
    prop, _, _, _ = parrot_prop(chance_roll=0.99)  # roll above the 0.5 chance: stays quiet
    event(prop, type="response.created")
    event(prop, type="response.output_audio_transcript.done", transcript="Arr.")
    event(prop, type="response.done")
    assert not prop.parrot_due
    prop, _, _, _ = parrot_prop(chance_roll=0.0)
    event(prop, type="response.created")
    event(prop, type="response.output_audio_transcript.done", transcript="Arr.")
    event(prop, type="response.done")
    assert prop.parrot_due
    event(prop, type="conversation.item.input_audio_transcription.completed", transcript="Hello again")
    assert not prop.parrot_due  # a visitor spoke first


def test_parrot_mentioned_in_captain_instructions():
    prop, _, _, _ = parrot_prop()
    assert "Polly" in prop.session_update()["session"]["instructions"]


def test_mover_skips_tiny_and_repeated_servo_writes():
    cfg = tp.load_body_config("/nonexistent.ini")
    cfg["enabled"] = True
    body = tp.Eyes(cfg, enabled=False)
    body.active = True
    body.pan = FakeServo()
    assert body.step == 0.06 and abs(body.ease - (1 - 0.85 ** 2)) < 1e-9  # same speed per second
    body.target = [0.5, 0.0]
    body.pos = [0.2, 0.0]
    body.write()
    body.write()                      # unchanged: not sent again
    body.pos = [0.202, 0.0]
    body.write()                      # tiny move: skipped
    body.pos = [0.5, 0.0]
    body.write()                      # reaching the target is always sent
    assert body.pan.history == [0.2, 0.5]


def test_jaw_request_moves_servo_off_the_audio_thread():
    jaw = tp.Jaw(tp.load_chatterpi_config("/nonexistent.ini"), enabled=False)
    jaw.request(40)                       # no servo: moves at once (tests and --no-servo)
    assert jaw.last_angle == 40

    class SlowServo:
        def __init__(self):
            self.calls = []

        @property
        def angle(self):
            return None

        @angle.setter
        def angle(self, value):
            time.sleep(0.05)              # a slow pigpiod round trip
            self.calls.append(value)

    jaw.servo = SlowServo()
    start = time.monotonic()
    for angle in (10, 20, 30):
        jaw.request(angle)
    assert time.monotonic() - start < 0.03  # the caller never waits for the servo
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline and (not jaw.servo.calls or jaw.servo.calls[-1] != 30):
        time.sleep(0.01)
    assert jaw.servo.calls[-1] == 30 and len(jaw.servo.calls) <= 3  # latest position wins


def test_new_target_never_loops_forever_with_small_ranges():
    import random
    for pan_range in (0.0, 0.1, 0.25, 0.3, 0.8):
        cfg = tp.load_body_config("/nonexistent.ini")
        cfg["pan_range"] = pan_range
        body = tp.Eyes(cfg, enabled=False, rng=random.Random(1))
        for _ in range(50):
            target = body.new_target()   # used to hang at pan_range 0.25 from centre
            assert abs(target[0]) <= pan_range + 1e-9 and target[1] == 0
            body.target = target
