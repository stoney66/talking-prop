import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import duo  # noqa: E402
import talking_prop as tp  # noqa: E402

TOM = {"key": "tom", "name": "Tom", "aliases": ["tom", "tom servo", "thomas"], "voice": "",
       "persona": "You are Tom.", "config": ""}
CROW = {"key": "crow", "name": "Crow", "aliases": ["crow", "crowe", "crow t robot"],
        "voice": "/root/.cache/crow.wav", "persona": "You are Crow.", "config": ""}


def test_pick_responder_by_name_or_coin_flip():
    rng = random.Random(0)
    assert duo.pick_responder("Crow, what's your favorite movie?", [TOM, CROW], rng) == (CROW, True)
    assert duo.pick_responder("hey Tom Servo tell me a joke", [TOM, CROW], rng) == (TOM, True)
    assert duo.pick_responder("Hey, um, Crowe, sing!", [TOM, CROW], rng)[0] is CROW
    # Earliest name wins, and names late in the sentence don't count
    assert duo.pick_responder("Tom, what does Crow think?", [TOM, CROW], rng)[0] is TOM
    picked = {duo.pick_responder("what do you think about robots and the crow outside today",
                                 [TOM, CROW], random.Random(i))[0]["key"] for i in range(20)}
    assert picked == {"tom", "crow"}  # not named early: random
    assert duo.pick_responder("tomorrow is Friday", [TOM, CROW], rng)[1] is False  # whole words only


def test_load_duo_config(tmp_path):
    (tmp_path / "persona-crow.txt").write_text("You are Crow, snarky.")
    ini = tmp_path / "duo.ini"
    ini.write_text("[DUO]\nurl = ws://x:1/v1/realtime\nears = crow\nchime_chance = 2\n"
                   "[MEMBER tom]\nname = Tom\naliases = Thomas\n"
                   "[MEMBER crow]\nname = Crow\npersona = persona-crow.txt\nvoice = /root/.cache/crow.wav\n"
                   "config = config-crow.ini\n")
    cfg = duo.load_duo_config(str(ini))
    assert cfg["ears"] == "crow" and cfg["chime_chance"] == 1.0 and cfg["url"].startswith("ws://")
    tom, crow = cfg["members"]
    assert tom["aliases"] == ["tom", "thomas"] and crow["persona"] == "You are Crow, snarky."
    assert crow["config"] == str(tmp_path / "config-crow.ini") and crow["voice"] == "/root/.cache/crow.wav"


class Args:
    kid_safe = False
    language = "auto"
    brave_key = ""
    debug = False
    tail = 0.0
    mic_rate = out_rate = 16000
    mic_gain = 1.0


def make_duo(chime=0.0, seed=1):
    args = Args()
    jaws = {}
    members = []
    for spec, partner in ((TOM, "Crow"), (CROW, "Tom")):
        jaw = tp.Jaw(tp.load_chatterpi_config("/nonexistent.ini"), enabled=False)
        jaws[spec["key"]] = jaw
        members.append(duo.Member(spec, args, jaw, None, partner, ears=spec is TOM))
    cfg = {"ears": "tom", "chime_chance": chime, "name_words": 5, "members": [TOM, CROW], "url": ""}
    return duo.Duo(args, cfg, members, rng=random.Random(seed)), members


def kinds(member):
    return [m["type"] for m in member.outbox]


def drain(d):
    while not d.events.empty():
        d.handle(d.events.get())


def test_session_never_auto_answers_and_sets_voice():
    d, (tom, crow) = make_duo()
    s = crow.session_update()["session"]
    assert s["audio"]["input"]["turn_detection"]["create_response"] is False
    assert s["audio"]["output"]["voice"] == "/root/.cache/crow.wav"
    assert "voice" not in tom.session_update()["session"]["audio"]["output"]
    assert "Tom" in crow.instructions() and "double act" in crow.instructions()


def test_named_question_goes_to_that_member_and_partner_hears_about_it():
    d, (tom, crow) = make_duo(chime=0.0)
    d.on_event(tom, {"type": duo.TRANSCRIPT_DONE, "transcript": "Crow, what's your favorite movie?"})
    drain(d)
    assert kinds(tom) == [] and kinds(crow) == ["conversation.item.create", "response.create"]
    assert "favorite movie" in crow.outbox[0]["item"]["content"][0]["text"]
    crow.outbox.clear()
    d.on_event(crow, {"type": "response.created"})
    d.on_event(crow, {"type": "response.output_audio_transcript.done", "transcript": "Manos, obviously."})
    d.on_event(crow, {"type": "response.done"})
    drain(d)
    assert kinds(tom) == ["conversation.item.create"]  # told, not asked to speak
    assert "Manos" in tom.outbox[0]["item"]["content"][0]["text"]


def test_ears_answers_with_just_response_create_and_chime_in_once():
    d, (tom, crow) = make_duo(chime=1.0)
    d.on_event(tom, {"type": duo.TRANSCRIPT_DONE, "transcript": "Tom, sing something"})
    drain(d)
    assert kinds(tom) == ["response.create"]
    for member, line in ((tom, "La la la!"), (crow, "Please stop.")):
        d.on_event(member, {"type": "response.created"})
        d.on_event(member, {"type": "response.output_audio_transcript.done", "transcript": line})
        d.on_event(member, {"type": "response.done"})
        drain(d)
    assert kinds(crow) == ["conversation.item.create", "response.create"]  # chime-in asked
    assert "chime in" in crow.outbox[0]["item"]["content"][0]["text"]
    assert kinds(tom)[-1] == "conversation.item.create" and "Please stop" in str(tom.outbox[-1])
    assert d.turn is None  # no ping-pong


def test_tool_call_reply_waits_for_the_real_answer():
    d, (tom, crow) = make_duo()
    d.turn = {"question": "time?", "responder": crow, "chimer": None, "addressed": True}
    d.on_event(crow, {"type": "response.created"})
    crow.called_tool = True
    d.on_event(crow, {"type": "response.done"})
    assert d.events.empty()  # the tool's follow-up response is the answer


def test_speaker_plays_segments_in_order_moving_the_right_mouth():
    d, (tom, crow) = make_duo()
    loud = (np.ones(1600) * 8000).astype(np.int16).tobytes()  # 0.1 s
    tom_moves, crow_moves = [], []
    tom.jaw.request = tom_moves.append
    crow.jaw.request = crow_moves.append
    d.on_event(tom, {"type": "response.output_audio.delta", "delta": duo.base64.b64encode(loud).decode()})
    d.on_event(crow, {"type": "response.output_audio.delta", "delta": duo.base64.b64encode(loud).decode()})
    d.on_event(tom, {"type": "response.done"})
    d.on_event(crow, {"type": "response.done"})
    assert d.busy()
    for _ in range(5):
        d.on_speaker(None, 320, None, None)
    assert len(tom_moves) == 5 and crow_moves == []  # Tom first, all of him
    for _ in range(5):
        d.on_speaker(None, 320, None, None)
    assert len(crow_moves) == 5
    out, _ = d.on_speaker(None, 320, None, None)
    assert out == b"\x00" * 640 and not d.segments


def test_mic_is_muted_while_anyone_talks():
    d, (tom, crow) = make_duo()
    tom.connected.set()
    crow.response_idle.clear()  # Crow is generating
    d.mic_queue.put((np.ones(320) * 5000).astype(np.int16).tobytes())
    t = duo.threading.Thread(target=d.send_mic, daemon=True)
    t.start()
    time.sleep(0.3)
    d.stop.set()
    t.join(2)
    sent = [m for m in tom.outbox if m["type"] == "input_audio_buffer.append"]
    assert sent and not np.frombuffer(duo.base64.b64decode(sent[0]["audio"]), dtype=np.int16).any()
