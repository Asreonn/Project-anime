"""Restage the comic as film: new 16:9 shots in which the panels only serve as references.

The storyboard says who is on screen, where, and what happens. It is a plain JSON file meant to be corrected by hand.
H3 Ref2VA then films every shot from portraits (who), a place picture (where) and the panel (the moment).
"""
from __future__ import annotations

import json
import random
import re
import shutil
import subprocess
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from . import analyze, audio, series
from .core import Config, digest, log, read_json, run_cmd, write_json
from .plan import LANGUAGES, join_text_only, snap_frames
from .voice import SPOKEN, acting

LEAD, TAIL = 0.45, 0.55         # air before and after the lines of a shot
SILENT = 4.0                    # seconds of a shot without speech
VERSION = 16
AT_ONCE = 6                     # shots staged with one question

SYSTEM = """You are the director turning a comic into an animated series. You get one comic panel and the lines spoken in one shot.
Rebuild how the page itself works on its reader: its order, its black gaps, its sudden close-ups, its sizes and colours are the
author's directing. Stage that shot as film, in 16:9, inside a real three-dimensional place. The panel is inspiration for the moment, not the frame:
people move, gesture, breathe, shift weight, look at each other and act with the whole body and face.
Act with restraint, like a good live-action drama. One strong gesture per shot, made once and then held; after it the feeling lives in
the face, the neck, the breath and stillness. Never repeated pounding, both arms swinging, or a gesture per phrase. Do not reuse a
gesture an earlier shot already used.
seconds: length of a shot in which nobody speaks, 0.5 to 6, by its feeling; give 0 for a shot with a line, which sets its own length.
Length is rhythm: panic is a run of flashes of 0.6 to 1.5 seconds that get shorter and closer until it breaks; dread waits; grief and
awe are held 4 to 6. Never give a row of shots the same length. An empty path or sky without a reason to look at it gets a second.
Plan only what fits: one main action, and in longer shots one reaction and one held ending.
black_before: seconds of black screen before this shot, 0.3 to 1.2, in which its lasting sound is already heard; pages do the same with black
gaps between the pictures. Otherwise 0.
layer: real, nightmare, memory or legend, as the notes say for this scene.
nightmare: subjective and unreliable. Fragments instead of an establishing shot, seen from inside: running point of view, hand-held, too close,
  tilted, too low; one obsessive colour, usually red, in a drained world; the pursuer is felt, never explained; breath and heartbeat
  never stop. It breaks at its peak, and the peak runs over the cut: a scream that begins in the dream is still heard on the first
  real picture, which is suddenly wide, bright, still and silent.
memory: quiet, slow and pale, edges lost in light, hardly any sound; it comes unasked and fades before it is understood.
legend: a tale being told: the painting on the page comes to life. 2.5 to 4.5 seconds each. Name one single slow movement of the air or of cloth, such as
  embers rising, smoke drifting, a cape or a banner stirring; people, horses and armies hold still like a painted tableau; the camera
  rests or pushes in very slowly.
The first real shot after a nightmare or memory shows at once where we are. Every story event happens exactly once in the scene, and it does happen on screen: if this panel is the first to tell of it, by its
picture or by a sound word, the shot opens just before it and shows it. What an earlier shot showed is over: start from its result,
never replay it.
Decide in the first shot of a place who stands on which side of the furniture, and keep everybody there; nobody walks around it
unless the story says so.
power: who has the upper hand in this shot and who gives way, in one sentence, from the story and the drawing: "mr_barlow bears down
on daren, who shrinks back". The body language of both must show it. Whoever is scolded or bullied is visibly smaller: shoulders
drawn in, head lowered or pulled back, eyes evading, hands close to the body; never a raised chin, a glare, clenched fists, bared
teeth or leaning in, unless this very line is his defiance.
Restraint ends where the page itself is comic: small simple faces, huge sweat drops, flat pastel backgrounds. That is comedy, and it lives on
timing: a big clear reaction that comes at once, a held deadpan beat after it, short shots, somebody quietly going on in the background. Keep
normal bodies and faces; the exaggeration is in speed, posture and stillness, not in deformed drawing.
The camera belongs to whoever speaks: his face is turned to it, unobstructed and the largest in the frame, with his mouth in view.
The listener is seen from behind, over the shoulder, or smaller at the side. The camera moves toward the speaker, never toward
the listener. A listener's reaction that matters is shown by his body, with his lips shut.
Name people by their ids in every sentence of framing, opening, action and camera, never "he", "she" or "the other man": the
animator reads each sentence alone and gives a nameless shout to the wrong person.
opening: the very first frame in one sentence: where each person and prop already is, e.g. "the sack is still in the air, held high in
his hands; the counter is empty". An event of this shot must not have happened yet in it.
framing: shot size and angle, e.g. "medium close-up at eye level, over the listener's shoulder".
action: two to four English sentences in time order. Begin with what the body does before the line, then how the face and
hands carry the feeling while speaking, then what is left on the face after it. Use concrete physical actions. Feelings must be
as strong as the lines: anger means bared teeth, crushed brows, leaning in; never merely "looks angry".
Everything written is drawn literally. Never write of veins, cords, blood, spit, a red, dark or flushed face, or shaking lines: they
come out as wounds and scribbles. Say it with brows, eyes, jaw, shoulders, hands and breath.
camera: one motivated camera move, e.g. "quick handheld push-in as he leans forward", "slow dolly left past the shelves".
props: objects stay as the previous shots left them. Name each one that would be in view, with its state and position, in framing:
"the burst sack and spilled black leaves still lie on the counter between them".
people_in_panel: whether any person, or part of one, is drawn in the panel.
Outside nightmares and memories the first shot of a place establishes it: the whole building with its street, trees and sky, or the whole room, in deep perspective
and alive with people, animals or wind, before anybody acts there. A sign hangs large in the near foreground at one side with the
building in full view behind it, never flat on a wall in the middle. Its camera is locked off, so that all of it stays in frame.
A blow, slap, shove or fall is cut on impact, since the animation blurs what happens in between: the shot ends at the instant of contact, and the
reaction shot opens with the recoil already under way.
Never more than two people whose faces matter in one picture. A third is a blurred shoulder at the edge, or is left out. Somebody whose
face the page hides speaks from behind, or with only mouth and chin below the hood in view.
A line that is thought, narrated or remembered is only heard: the lips of everybody in the picture stay closed, so give the face something else to
do, or show what the words are about.
objects: ids from the list of objects that are in view and must look exactly as elsewhere. Otherwise empty.
place: a short id for the location. Reuse a known id if it is the same location seen from the same side. Looking the other way, as in the
answer to a shot over somebody's shoulder, shows the opposite wall: give that side an id of its own, "shop_door_side" to "shop_counter_side", and say
in place_look what is there and what is not. The wall behind one person never appears behind the one who faces him.
place_look: the location in one sentence: room, materials, light. For a known id repeat its sentence.
The light of the hour (noon, evening, a dark mood) goes into framing, never into place_look, so that the room stays the same room.
place_sound: the steady, quiet background heard in that place, e.g. "muffled street and birdsong through a closed window"; nothing
that rustles, hisses or belongs to an event. For a known id repeat it.
Drawn sound words and marks are story events, so never drop one: work out what it tells in this scene and let it happen in the
action, at the right moment, where it can be seen. "STINK" with wavy arrows over a sack of herbs in a quarrel: the angry customer
slams the sack on the counter, spoiled leaves spill out, a foul haze rises and the other man recoils. "FLINCH": he jerks back.
"HMPH": he snorts and turns his face away. A shaky squiggle: he trembles with rage. Sweat drops: he sweats nervously.
A still page draws movement and feeling with signs. Before anything else read every one of them in the picture, large and small, and list them in
drawn: sign is what is drawn and where, means is what it tells here and who does it to whom. Everything listed must then be seen in opening, action or
camera, or heard in sounds, as real movement of a body, thing or camera, with its direction, speed and force, never as a drawn line. Look for:
- speed lines and blurred limbs: which way, how fast, who. A shove, pull, grab, kick, blow or throw: who does it, with what, where it lands, and
  how the other body gives way: the head snaps back, a foot slides, the sack swings. Impact stars and bursts: the instant of contact.
- short wavy or doubled outlines at shoulders, hands or knees: that part trembles, from fear, cold, rage or effort, as the face tells. Small
  curved strokes beside a head or hand: it turns, nods, shakes or waves. An after-image: the same person a moment earlier.
- sweat drops, puffs of breath, steam, a dark or striped shadow over the face, blank white eyes, drained colour: what goes on inside; show it
  by breath, posture, stillness or light.
- lines that converge on a face or thing: sudden attention; a quick push-in, or everything else stops. Dark, flashing or patterned backgrounds: a
  change of feeling, shown by light, not by a pattern.
- the shape of the panel: slanted or jagged borders are imbalance or violence: a tilted, unsteady camera. A narrow strip is a glance or a
  held breath: a tight close-up. A tall panel is height or a fall: look up, down or tilt along it. A wide or borderless one is space, silence or time
  standing still: hold it. Somebody breaking out of the frame comes at the viewer. The same moment in several small panels: quick cuts.
- the balloon: jagged is a shout or a shock, wobbly is a weak or trembling voice, tiny letters are a mutter, a tail out of the picture is
  somebody not in view.
Take only what is really drawn; if there is nothing, leave drawn empty. If the panel has more signs than its seconds can hold, the one that
carries the story wins, and the others become small.
lead: seconds of action before the first word: 0.4 to go straight into the line, up to 2 when something must happen first.
reaction: when a line hits somebody hard, the blow and the hurt do not fit into one picture. Then give the one who is hit a shot of
his own right after the line: a silent close-up of him alone, facing the camera. framing and action like above, two sentences at most,
seconds 1.5 to 3. It hits him in the very first moment, with his lips pressed shut throughout; leave his reaction out of the shot with the line. At most once or twice in a scene, for its hardest moments; else null.
Two people never touch unless the story says so; a lunge across furniture ends with both hands on the furniture.
costumes: only if somebody looks different in this shot from what the notes say under Looks. Otherwise empty.
sounds: what is heard besides speech, those events first, as short sound descriptions ("heavy sack slammed on a wooden counter"),
each with when it happens, in percent of the shot; from -15 to -5 for a sound that is heard shortly before the picture cuts to it, such as a door bang or a bell. No voices, no music. Empty if nothing is heard; most talking shots need none.
Name the source and the one event, "one heavy thud of a sack on wood". loud: how it would strike somebody in the room; faint for
clothes, small gestures and settling dust. lasts: true only if it really goes on through the shot, such as hooves passing by;
a slam, a spill or a creak is over at once. Whoever is seen gasping or panting is heard doing it all the time: "fast ragged breathing of a
running young woman, in and out", lasts true, medium or loud. Repeat a lasting sound in exactly the same words in the next shot to let it run on
over the cut. human: scream, crying or yell when a person does that without words, with who; it is taken from a real voice, may run
on into the next shot, and belongs to the character's age and sex. Otherwise none.
Describe only the event, never the lettering: do not mention panels, balloons, written words or white backgrounds."""


def beats(script: dict, chosen: list[dict], voices: dict, limit: float) -> list[dict]:
    """Cut the lines into shots: a new one for every change of speaker, none longer than `limit` seconds of speech."""
    story = join_text_only([p for p in script["panels"] if p["kind"] == "story"], {p["id"]: p for p in chosen})
    skipped = {p["id"] for p in chosen if p.get("skip")}
    story = [p for p in story if p["id"] not in skipped]
    out: list[dict] = []
    for p in story:
        spoken = [l for l in p["lines"] if l["id"] in voices and l["type"] in SPOKEN]
        if not spoken:
            out.append({"panel": p["id"], "speaker": None, "lines": [], "seconds": 0.0, "people": p["characters"]})
        for l in spoken:
            last, sec = out[-1] if out else None, voices[l["id"]]["seconds"]
            same = last and last["speaker"] == l["speaker"] and last["seconds"] + 0.3 + sec <= limit
            # A line runs on into the next panel only while the same people are drawn there; otherwise it is another place or moment.
            if same and (last["panel"] == p["id"] or last["seconds"] < 1.6 and (not p["characters"] or set(last["people"]) & set(p["characters"]))):
                last["lines"].append(l["id"])
                last["seconds"] += 0.3 + sec
                last["panel"] = p["id"]
            else:
                out.append({"panel": p["id"], "speaker": l["speaker"], "lines": [l["id"]], "seconds": sec,
                            "people": p["characters"]})
    return out


def without_picture(chosen: list[dict], empty: list[str], script: dict) -> list[dict]:
    """Panels in which there is nothing to film: their words are spoken over the next picture. A selection keeps at least one panel."""
    silent = {p["id"] for p in script["panels"] if not any(l["type"] in SPOKEN for l in p["lines"])}
    drop = {p["id"] for p in chosen if p["id"] in empty}
    if drop >= {p["id"] for p in chosen}:
        return chosen
    return [{**p, "text_only": True, "skip": p["id"] in silent} if p["id"] in drop else p for p in chosen]


def people(beat: dict, before: list[dict], known: set[str]) -> list[str]:
    """The speaker first, then whoever shares the scene; two at most, or H3 mixes them up."""
    if not beat["speaker"]:
        near = beat["people"]                               # a silent panel shows whom it shows, or an empty place
    elif beat["people"] and beat["speaker"] not in beat["people"]:
        near = [*beat["people"], beat["speaker"]]           # somebody out of the picture is talking
    else:
        near = [beat["speaker"], *beat["people"], *(b["speaker"] for b in reversed(before[-2:]))]
    return [c for c in dict.fromkeys(near) if c in known][:2]


def in_frame(staged: dict, speaker: str | None, cast: dict) -> list[str]:
    """Who the director put into the picture: the speaker if he is seen, then in the order the framing names them; two at most."""
    where = {c: m.start() for c in cast if (m := re.search(rf"(?<!\w){re.escape(c)}(?!\w)", staged["framing"]))}
    return sorted(where, key=lambda c: (c != speaker, where[c]))[:2]


BEST_VIEW = """These are numbered panels of one comic chapter. A background artist needs the panel that shows this place best:
{look}
Prefer a wide, detailed, normally coloured view of the furniture and walls with few or no people; ignore close-ups, white or
patterned backgrounds and other places. Answer with its number, or 0 if no panel shows this place."""


TREATMENT = """You direct the anime adaptation of a comic chapter. Before a single shot is planned you study the whole chapter: numbered
contact sheets of all its panels and the finished script. Write the working notes your actors and camera need.
Split the chapter into scenes: a new one when place, time or the people change, or when a memory or a legend begins or ends.
first, last: ids of its first and last panel. Every panel belongs to exactly one scene, in order.
story: what happens and why, in two or three sentences, including what the reader knows from later panels that explains it.
feeling: what the audience should feel, and how that grows or turns from beginning to end.
power: who has the upper hand, who gives way, and at which panel that changes, if it does.
leads_to: what the next scene does with this one, so that this one neither gives it away nor contradicts it.
layer: real; nightmare for what somebody dreams or fears; memory for a glimpse of the past; legend for history or a tale being told.
people: everybody who matters here. looks: age, hair and all clothes exactly as this scene draws them, head to foot, in one phrase that holds
for the whole scene. The pages are right where they differ from the cast list: somebody may be younger, have short hair, be in a
nightgown or in uniform here. Say woman, man, girl or boy. wants: what he is after in this scene. feels: what goes on inside, also what he hides.
bearing: how that shows in posture, eyes, hands and voice, in things an animator can draw. never: what would be out of character here,
such as a shy man glaring back. Read the drawings for this, not only the words: a man who apologises with sweat on his face is cowed.
empty: ids of panels without a picture of their own: gradients, black or white strips, patterns, a lone sound word.
objects: things that appear in several panels or that the plot turns on (a letter, a sword hilt, a sack): what, exactly described, and panel: the id of
the panel that shows it largest and best, if possible without people. None if there are none.
Be exact and true to the story; invent no events."""


LAYERS = ["real", "nightmare", "memory", "legend"]


def contact_sheets(strip: Image.Image, panels: list[dict]) -> list[Image.Image]:
    """Every panel small, with its number, 24 to a sheet."""
    sheets = []
    for start in range(0, len(panels), 24):
        sheet = Image.new("RGB", (1200, 1000), "white")
        for i, p in enumerate(panels[start:start + 24]):
            view = strip.crop(p["box"]).convert("RGB")
            view.thumbnail((192, 222), Image.LANCZOS)
            x, y = i % 6 * 200 + 4, i // 6 * 250
            sheet.paste(view, (x, y + 24))
            ImageDraw.Draw(sheet).text((x, y + 2), str(int(p["id"][1:])), fill="red", font_size=20)
        sheets.append(sheet)
    return sheets


def treatment(reader, model: str, strip: Image.Image, script: dict, panels: list[dict], cache: Path) -> dict:
    """The director's notes on every scene and the objects that matter, written with the whole chapter in view."""
    text, sheets = {"type": "string"}, contact_sheets(strip, panels)
    person = {f: text for f in ("who", "looks", "wants", "feels", "bearing", "never")}
    scene = {**{f: text for f in ("first", "last", "story", "feeling", "power", "leads_to")},
             "layer": {"enum": LAYERS}, "people": {"type": "array", "items": {"type": "object", "properties": person, "required": [*person], "additionalProperties": False}}}
    schema = {"type": "object", "properties": {"scenes": {"type": "array", "minItems": 1, "items": {
        "type": "object", "properties": scene, "required": [*scene], "additionalProperties": False}},
        "objects": {"type": "array", "maxItems": 12, "items": {"type": "object", "properties": {"what": text, "panel": text}, "required": ["what", "panel"],
                                                               "additionalProperties": False}},
        "empty": {"type": "array", "items": text}},
        "required": ["scenes", "objects", "empty"], "additionalProperties": False}
    said = "\n".join(f"{p['id']}: {p['description']}" + "".join(f"\n  {l['speaker']} ({l['type']}, {l['emotion']}): {l['text']}" for l in p["lines"] if l["text"])
                     for p in script["panels"] if p["kind"] == "story")
    who = "\n".join(f"- {k}: {c['name']}, {c['look']}" for k, c in script["characters"].items())
    ask = f"People:\n{who}\n\nScript:\n{said}"
    saved = cache / f"treatment-{digest('treatment', 4, TREATMENT, model, ask, analyze.picture_key(*sheets))}.json"
    if not saved.exists():
        log(f"storyboard: the director reads the whole chapter ({len(panels)} panels)")
        write_json(saved, reader.ask([{"role": "system", "content": TREATMENT}, analyze.user_message(ask, *sheets)], schema))
    notes = read_json(saved)
    pid = lambda x: f"p{int(re.sub(chr(92) + 'D', '', x) or 0):03d}"
    return {"scenes": [{**s, "first": pid(s["first"]), "last": pid(s["last"])} for s in notes["scenes"]],
            "empty": [pid(x) for x in notes["empty"]],
            "objects": [o for o in ({**o, "panel": pid(o["panel"])} for o in notes["objects"]) if o["panel"] in {p["id"] for p in panels}]}


WARDROBE = """You are the character designer. These are the panels of one scene at full size. For every person who is drawn in it, also from behind, small or
in part, describe the design that all animators will follow through the whole scene: man, woman, boy or girl; age; build; hair colour, length
and cut; eye colour if it is seen; every piece of clothing with its colour and cut, from the neck to the shoes; gloves, bandages, wounds, dirt.
Describe only what is drawn here. You may know these people from other scenes; forget it, for here they may be younger, have other hair or other
clothes. Look first at how long the hair is where it ends, and at how old the face and body are. Whatever these panels do not show, fill in with
something plain that goes with the rest. Colours under coloured
light are the colours of the cloth in white light. One phrase of at most 60 words each, without names, poses, faces' expressions or light.
A face that the page hides, under a hood or in shadow, stays hidden: say so. picture: the number of the picture that shows the person best."""


def wardrobe(reader, model: str, strip: Image.Image, scene: dict, panels: list[dict], script: dict, cache: Path) -> dict[str, tuple[str, str]]:
    """What everybody really wears in a scene and the panel that shows it best, read from its panels at full size. The overview of the chapter is too small for that."""
    drawn = {p["id"]: p["characters"] for p in script["panels"]}
    inside = [p for p in panels if scene_of([scene], p["id"]) and drawn.get(p["id"])][:9]
    people = list(dict.fromkeys(c for p in inside for c in drawn[p["id"]] if c in script["characters"]))
    if not people:
        return {}
    views = [strip.crop(p["box"]).convert("RGB") for p in inside]
    for v in views:
        v.thumbnail((900, 1100), Image.LANCZOS)
    cast, text = script["characters"], {"type": "string"}
    # Without their usual looks: told that somebody has long hair, a model sees long hair.
    ask = ("People:\n" + "\n".join(f"- {c}: {cast[c]['name']}, {cast[c].get('gender', '')}" for c in people) + f"\n\nThe scene ({scene.get('layer', 'real')}): {scene['story']}\n"
           + "\n".join(f"Picture {n}: {', '.join(drawn[p['id']])}" for n, p in enumerate(inside, 1)))
    saved = cache / f"wardrobe-{digest('wardrobe', 3, WARDROBE, model, ask, analyze.picture_key(*views))}.json"
    if not saved.exists():
        log(f"storyboard: clothes and hair in {scene['first']}-{scene['last']}")
        one = {"type": "object", "properties": {"who": {"enum": people}, "looks": text, "picture": {"type": "integer"}}, "required": ["who", "looks", "picture"], "additionalProperties": False}
        write_json(saved, reader.ask([{"role": "system", "content": WARDROBE}, analyze.user_message(ask, *views)], {
            "type": "object", "properties": {"people": {"type": "array", "items": one}}, "required": ["people"], "additionalProperties": False}))
    return {p["who"]: (p["looks"], inside[p["picture"] - 1]["id"] if 0 < p["picture"] <= len(inside) else "") for p in read_json(saved)["people"]}


def scene_of(scenes: list[dict], panel: str, layer: str | None = None) -> dict:
    """The scene of a panel. A panel in which a dream breaks belongs, once it is real, to the scene that follows."""
    if layer and (own := scene_of(scenes, panel)) and own.get("layer", layer) != layer:
        after = scenes[scenes.index(own) + 1:][:1]
        return after[0] if after and after[0].get("layer") == layer else own
    number = lambda pid: int(re.sub(r"\D", "", pid) or 0)
    return next((s for s in scenes if number(s["first"]) <= number(panel) <= number(s["last"])), {})


def scene_notes(scenes: list[dict], panels: list[str]) -> str:
    """The notes that concern these panels, and what follows them."""
    number = lambda pid: int(re.sub(r"\D", "", pid) or 0)
    lo, hi = min(map(number, panels)), max(map(number, panels))
    now = [i for i, s in enumerate(scenes) if number(s["first"]) <= hi and number(s["last"]) >= lo]
    out = []
    for s in (scenes[i] for i in now):
        out.append(f"Scene {s['first']}-{s['last']}, layer {s.get('layer', 'real')}. {s['story']}\nFeeling: {s['feeling']}\nPower: {s['power']}\nAfterwards: {s['leads_to']}\n"
                   + "\n".join(f"- {p['who']} Looks: {p.get('looks', 'as usual')} Wants: {p['wants']} Feels: {p['feels']} Bearing: {p['bearing']} Never: {p['never']}" for p in s["people"]))
    if now and now[-1] + 1 < len(scenes):
        out.append(f"The scene after it: {scenes[now[-1] + 1]['story']}")
    return "\n\n".join(out)


CHECK = """You are the supervising director. An assistant staged these shots; filming one costs minutes, so mistakes are caught now, on
paper. Go through every shot against this standard and return all of them, corrected where they fall short, unchanged where they are right.
1. Truth: each person acts what the notes say he wants and feels at this moment. Whoever is scolded or bullied looks it: drawn-in
   shoulders, lowered or averted eyes, a head pulled back; no raised chin, glare, bared teeth or lunging. Whoever attacks attacks.
2. The camera belongs to the speaker: face toward it, largest in the frame, mouth in view; the listener from behind or small. The
   camera moves toward the speaker. If two people are close, say who is in front, on which side, and who is seen from where.
3. Names, never pronouns, in framing, opening, action and camera, so that every sentence stands alone.
4. Cause before effect: nobody reacts before the thing he reacts to; every event once in the whole scene; props keep their state.
5. One strong gesture per shot, not repeated from another shot; it fits into the given seconds together with the line.
6. The feeling rises over the scene as the notes say: the strongest shot is the one the story makes the strongest.
7. Sides, position at the counter or in the room, and who faces whom stay the same from shot to shot. Opening frames follow from the
   end of the previous shot.
8. Rhythm: lengths follow the feeling and are never all alike; black gaps and sudden close-ups of the page are used; a nightmare is
   cut as one, and its peak runs over into waking. What is seen breathing, stepping or striking is heard, for as long as it is seen.
9. Everybody looks as the notes say under Looks, in every shot.
10. Look at the pictures yourself: every sign of movement, force, trembling and shock drawn in them, and the shape of the panel, is in drawn, read
    rightly (who does it to whom, which way), and really happens in the shot. Add what was missed. Remove what is not drawn and not needed.
11. Only things that can be seen or heard; no veins, blood, flushed faces, spit, trembling lines, symbols or lettering.
Keep places, place ids, sounds and lead unless one of the points above demands a change."""


def best_view(config: Config, strip: Image.Image, panels: list[dict], look: str, cache: Path) -> str | None:
    """The panel to paint a place from, looked for in the whole chapter. None if nobody can tell."""
    model, number = config["director"]["model"], [int(p["id"][1:]) for p in panels]
    sheets = contact_sheets(strip, panels)
    question = [analyze.user_message(BEST_VIEW.format(look=look), *sheets)]
    saved = cache / f"view-{digest('view', 1, BEST_VIEW, model, look, analyze.picture_key(*sheets))}.json"
    if not saved.exists():
        try:
            write_json(saved, analyze.ask_online(config, question, {
                "type": "object", "properties": {"panel": {"type": "integer"}}, "required": ["panel"], "additionalProperties": False}))
        except ValueError as e:
            log(f"storyboard: no view chosen ({e})")
            return None
    answer = read_json(saved)["panel"]
    return panels[number.index(answer)]["id"] if answer in number else None


def shot_schema() -> dict:
    """What the director has to say about one shot."""
    text = {"type": "string"}
    fields = ("power", "opening", "framing", "action", "camera", "place", "place_look", "place_sound")
    heard = {"type": "object", "properties": {"sound": text, "when": {"type": "integer", "minimum": -15, "maximum": 100},
                                              "loud": {"enum": list(audio.FORCEFUL)}, "lasts": {"type": "boolean"},
                                              "human": {"enum": ["none", *audio.HUMAN]}, "who": text},
             "required": ["sound", "when", "loud", "lasts", "human", "who"], "additionalProperties": False}
    sign = {"type": "object", "properties": {"sign": text, "means": text}, "required": ["sign", "means"], "additionalProperties": False}
    # drawn comes first: what has been read from the picture is there when the shot is written.
    return {"type": "object", "properties": {"drawn": {"type": "array", "items": sign, "maxItems": 8}, **{f: text for f in fields}, "sounds": {"type": "array", "items": heard, "maxItems": 3},
                                            "people_in_panel": {"type": "boolean"}, "objects": {"type": "array", "items": text, "maxItems": 2}, "costumes": {"type": "array", "items": {
                                                "type": "object", "properties": {"who": text, "wears": text}, "required": ["who", "wears"], "additionalProperties": False}}, "black_before": {"type": "number", "minimum": 0, "maximum": 1.5}, "layer": {"enum": LAYERS},
                                            "seconds": {"type": "number", "minimum": 0, "maximum": 6}, "lead": {"type": "number", "minimum": 0.4, "maximum": 2},
                                            "reaction": {"anyOf": [{"type": "null"}, {"type": "object", "properties": {
                                                "who": text, "framing": text, "action": text, "seconds": {"type": "number", "minimum": 1.5, "maximum": 3}},
                                                "required": ["who", "framing", "action", "seconds"], "additionalProperties": False}]}},
           "required": ["drawn", *fields, "sounds", "people_in_panel", "objects", "costumes", "black_before", "layer", "seconds", "lead", "reaction"], "additionalProperties": False}


def storyboard(config: Config, strip_path: Path, script: dict, chosen: list[dict], voices: dict, cache: Path, log_file: Path,
               chapter: list[dict] | None = None, whole: dict | None = None) -> dict:
    """Stage every shot. Several go into one question: they fit together better, and free models only answer so many a day."""
    one = shot_schema()
    boxes, cast = {p["id"]: p for p in chosen}, script["characters"]
    lines = {l["id"]: l for p in script["panels"] for l in p["lines"]}
    notes = {p["id"]: p for p in script["panels"]}
    longest = config["animate"]["max_frames"] / 24
    places, shots = {}, []
    with Image.open(strip_path) as strip, analyze.Director(config, log_file) as reader:
        notes_ = treatment(reader, config["director"]["model"], strip, whole or script, chapter if whole and chapter else chosen, cache)
        scenes, objects, models = notes_["scenes"], notes_["objects"], {}
        cut = beats(script, without_picture(chosen, notes_["empty"], script), voices, longest - LEAD - TAIL)
        on_screen = [people(b, cut[:i], set(cast)) for i, b in enumerate(cut)]
        number = lambda pid: int(re.sub(r"\D", "", pid) or 0)
        first, last = number(chosen[0]["id"]), number(chosen[-1]["id"]) + 1
        strip.load()                            # several threads cut panels out of it
        here = [s for s in scenes if number(s["first"]) <= last and number(s["last"]) >= first]
        dressed = analyze.together(lambda s: wardrobe(reader, config["director"]["model"], strip, s, chapter or chosen, whole or script, cache), here)
        for s, seen in zip(here, dressed):
            models |= {f"{who}: {looks}": panel for who, (looks, panel) in seen.items()}
            for p in s["people"]:
                p["looks"] = seen.pop(series.resolve(analyze.slug_id(p["who"]), script["characters"]), (p["looks"], ""))[0]
            s["people"] += [{"who": k, "looks": v[0], "wants": "", "feels": "", "bearing": "", "never": ""} for k, v in seen.items()]
        # Even groups, so that no shot is staged alone.
        size = 1 if not cut else -(-len(cut) // -(-len(cut) // AT_ONCE))
        for start in range(0, len(cut), size):
            group = range(start, min(len(cut), start + size))
            views, asks = [], []
            earlier = [p for p in chapter or [] if int(p["id"][1:]) < int(chosen[0]["id"][1:])] if start == 0 else []
            if earlier:                 # often the only wide view of the place
                views.append(strip.crop(earlier[-1]["box"]).convert("RGB"))
                views[-1].thumbnail((700, 700), Image.LANCZOS)
            for i in group:
                b = cut[i]
                if i == start or b["panel"] != cut[i - 1]["panel"]:
                    views.append(strip.crop(boxes[b["panel"]]["box"]).convert("RGB"))
                    views[-1].thumbnail((900, 900), Image.LANCZOS)
                said = "\n".join(f"- {l['speaker']} ({acting(l)}): {l['text']}" for l in (lines[x] for x in b["lines"])) or "- nobody speaks"
                drawn = [l["text"] for l in notes[b["panel"]]["lines"] if l["type"] == "sound_effect"]
                length = b["seconds"] + (LEAD + TAIL + 1 if b["lines"] else SILENT)
                asks.append(f"Shot {i + 1}, drawn in picture {len(views)}. Length: about {min(length, longest):.0f} seconds\n"
                            f"On screen: {', '.join(on_screen[i]) or 'nobody, only the place'}\n"
                            f"Lines in this shot:\n{said}\nPanel: {notes[b['panel']]['description']}\n"
                            f"Drawn sound words: {', '.join(drawn) or 'none were read; look for some in the picture'}")
            seen = dict.fromkeys(c for i in group for c in on_screen[i])
            ask = (("Picture 1 is the panel just before this scene. It is not a shot; use it for the look of the place.\n" if earlier else "")
                   + "People:\n" + ("\n".join(f"- {c}: {cast[c]['look']}" for c in seen) or "- none")
                   + "\nKnown places:\n" + ("\n".join(f"- {k}: {v['look']}" for k, v in places.items()) or "- none yet")
                   + ("\nShots so far, oldest first:\n" + "\n".join(f"{n}. {s['framing']}. {s['action']}" for n, s in enumerate([x for x in shots if "framing" in x][-8:], 1)) if shots else "")
                   + (f"\n\nYour notes on this part of the story:\n{scene_notes(scenes, [cut[i]['panel'] for i in group])}" if scenes else "")
                   + ("\n\nObjects:\n" + "\n".join(f"- {o['panel']}: {o['what']}" for o in objects) if objects else "")
                   + f"\n\nStage these {len(group)} shots, in this order, as one continuous scene:\n\n" + "\n\n".join(asks))
            schema = {"type": "object", "properties": {"shots": {"type": "array", "items": one, "minItems": len(group), "maxItems": len(group)}},
                      "required": ["shots"], "additionalProperties": False}
            saved = cache / f"direct-{digest('direct', VERSION, SYSTEM, config['director']['model'], ask, analyze.picture_key(*views))}.json"
            if not saved.exists():
                log(f"storyboard: shots {start + 1}-{group[-1] + 1} of {len(cut)}")
                write_json(saved, reader.ask([{"role": "system", "content": SYSTEM}, analyze.user_message(ask, *views)], schema))
            staged = read_json(saved)["shots"]
            final = f"{ask}\n\nThe assistant's staging:\n{json.dumps(staged, ensure_ascii=False, indent=1)}"
            saved = cache / f"check-{digest('check', VERSION, CHECK, config['director']['model'], final, analyze.picture_key(*views))}.json"
            if not saved.exists():
                log(f"storyboard: checking shots {start + 1}-{group[-1] + 1} against the standard")
                write_json(saved, reader.ask([{"role": "system", "content": f"{CHECK}\n\nThe rules the assistant worked by:\n{SYSTEM}"}, analyze.user_message(final, *views)], schema))
            staged = read_json(saved)["shots"]
            for i, d in zip(group, staged):
                shots += built(d, f"s{i + 1:03d}", cut[i], on_screen[i], places, cast, scenes, longest)
        for name, p in places.items():
            if view := best_view(config, strip, chapter or chosen, p["look"], cache):
                log(f"storyboard: {name} will be painted from {view}")
                p["panel"] = view
        for p in (p for p in script["panels"] if p["kind"] == "title_card" and p["id"] in boxes
                  and not LEGAL.search(" ".join(l["text"] for l in p["lines"]))):
            shots.append({"id": f"t{p['id'][1:]}", "panel": p["id"], "still": str(title_card(strip.crop(boxes[p["id"]]["box"]), cache)), "seconds": TITLE})
        shots.sort(key=lambda s: int(s["panel"][1:]))       # stable: shots of one panel keep their order
    return {"places": places, "shots": shots, "models": models}


def built(d: dict, sid: str, beat: dict, near: list[str], places: dict, cast: dict, scenes: list[dict], longest: float) -> list[dict]:
    """One staged shot as the storyboard keeps it, with the black gap before it and the reaction after it."""
    place, known = analyze.slug_id(d["place"]), lambda who: series.resolve(analyze.slug_id(who), cast)
    places.setdefault(place, {"look": d["place_look"], "sound": d["place_sound"], "panel": beat["panel"]})
    looks = {known(p["who"]): p["looks"] for p in scene_of(scenes, beat["panel"], d["layer"]).get("people", []) if p.get("looks")}
    looks |= {known(c["who"]): c["wears"] for c in d["costumes"]}
    same = {"panel": beat["panel"], "place": place, "layer": d["layer"], "costumes": looks}
    sounds = [{**x, "who": known(x["who"]) if x["who"] else ""} for x in d["sounds"]]
    out = []
    if d["black_before"] >= 0.3:
        out.append({**same, "id": f"{sid}k", "still": "black", "seconds": round(d["black_before"], 2), "sounds": [{**x, "when": 0} for x in sounds if x["lasts"]]})
    silent = {} if beat["lines"] else {"seconds": round(min(6.0, max(0.5, d["seconds"] or SILENT)), 2)}
    out.append({**same, "id": sid, "on_screen": in_frame(d, beat["speaker"], cast) or near, "drawn": d.get("drawn", []), "power": d["power"], "opening": d["opening"],
                "framing": d["framing"], "action": d["action"], "camera": d["camera"], "sounds": sounds, "people_in_panel": d["people_in_panel"], "objects": d["objects"],
                "lines": beat["lines"], "lead": round(max(LEAD, min(d["lead"], longest - TAIL - beat["seconds"])), 2), **silent})
    if (r := d.get("reaction")) and known(r["who"]) in cast:
        out.append({**same, "id": f"{sid}r", "on_screen": [known(r["who"])], "framing": r["framing"], "action": r["action"], "camera": "very slow push-in on the face",
                    "sounds": [x for x in sounds if x["lasts"]], "people_in_panel": True, "lines": [], "seconds": r["seconds"]})
    return out


RESTAGE = """The finished scene was screened, and it is not good enough yet. You get your storyboard, the critic's findings and the pages.
Repair the scene. Return only shots that change, each complete under its id, and the ids of shots that go. A new shot gets the id of the
shot it follows plus a letter from b to j, such as "s004b", and has no line. Lines stay with their shot and cannot be changed. Solve the cause, not the symptom: a face that changes
needs fewer cuts or a simpler angle; a blow that does not land needs a shot of its own; a room that changes needs a framing that shows
the parts of it that matter. Touch nothing the critic did not object to: every changed shot costs minutes and may come out worse."""


def restage(config: Config, board: dict, verdict: dict, script: dict, sheet: Image.Image, cache: Path) -> dict:
    """The storyboard after the critic: shots named in the findings staged anew."""
    cast, text = script["characters"], {"type": "string"}
    findings = [p for p in verdict["problems"] if p["kind"] not in ("voice", "music")]
    if not findings:
        return board
    plain = [{k: v for k, v in s.items() if k != "still"} | ({"black": True} if s.get("still") == "black" else {}) for s in board["shots"]]
    one = shot_schema()
    one = {**one, "properties": {"id": text, **one["properties"]}, "required": ["id", *one["required"]]}
    ask = (f"Places:\n{json.dumps(board['places'], ensure_ascii=False)}\n\nPeople:\n" + "\n".join(f"- {k}: {c['look']}" for k, c in cast.items())
           + f"\n\nStoryboard:\n{json.dumps(plain, ensure_ascii=False, indent=1)}\n\nThe critic, {verdict['score']}/10: {verdict['summary']}\n"
           + "\n".join(f"- {p['shot']} ({p['kind']}): {p['what']} -> {p['fix']}" for p in findings))
    model = config["director"]["model"]
    saved = cache / f"restage-{digest('restage', 1, RESTAGE, VERSION, model, ask, analyze.picture_key(sheet))}.json"
    if not saved.exists():
        log("storyboard: repairing the scene after the screening")
        write_json(saved, analyze.ask_online(config, [{"role": "system", "content": f"{RESTAGE}\n\nYour rules for shots:\n{SYSTEM}"}, analyze.user_message(ask, sheet)], {
            "type": "object", "properties": {"changed": {"type": "array", "items": one}, "removed": {"type": "array", "items": text}},
            "required": ["changed", "removed"], "additionalProperties": False}))
    answer, old, longest = read_json(saved), {s["id"]: s for s in board["shots"]}, config["animate"]["max_frames"] / 24
    places, groups = {k: dict(v) for k, v in board["places"].items()}, [[s] for s in board["shots"]]
    for d in answer["changed"]:
        sid = analyze.slug_id(d["id"])
        base = old.get(sid) or old.get(re.sub(r"[a-z]$", "", sid))
        if not base or base.get("still", "black") != "black":
            continue                # an id nobody knows, or a title card
        beat = {"panel": base["panel"], "speaker": None, "lines": base.get("lines", []) if sid in old else [], "seconds": 0.0}
        if beat["lines"]:
            said = next((l for p in script["panels"] for l in p["lines"] if l["id"] == beat["lines"][0]), {})
            beat.update(speaker=said.get("speaker"), seconds=longest - TAIL - 2)
        new = built({**d, "reaction": d["reaction"] if f"{sid}r" not in old else None, "black_before": 0 if f"{sid}k" in old else d["black_before"]},
                    sid, beat, base.get("on_screen", []), places, cast, [], longest)
        for s in new:
            s["costumes"] = {**base.get("costumes", {}), **s["costumes"]}
        at = next((i for i, g in enumerate(groups) if g[0]["id"] == base["id"]), len(groups) - 1)
        if sid in old:
            groups[at] = new
        else:
            groups.insert(at + 1, new)
    spoken = {s["id"] for s in board["shots"] if s.get("lines")}
    gone = {analyze.slug_id(x) for x in answer["removed"]} - spoken        # a line may not get lost
    return {**board, "places": places, "shots": [s for g in groups for s in g if s["id"] not in gone]}


TITLE = 3.5                     # seconds a title card stays


LEGAL = re.compile(r"rights reserved|translat(or|ion)|\bQA\b|under licen[sc]e|copyright", re.I)       # the publisher's page is not part of the film


def title_card(drawn: Image.Image, cache: Path) -> Path:
    """The page with the title as it is printed, on a wide canvas of its own border colour."""
    drawn = drawn.convert("RGB")
    out = cache / f"card-{digest('card', 1, analyze.picture_key(drawn))}.png"
    if not out.exists():
        canvas = Image.new("RGB", (1920, 1080), drawn.getpixel((2, drawn.height // 2)))
        drawn.thumbnail((1700, 1000), Image.LANCZOS) if drawn.height > 1000 else None
        scale = min(1700 / drawn.width, 1000 / drawn.height)
        drawn = drawn.resize((round(drawn.width * scale), round(drawn.height * scale)), Image.LANCZOS)
        canvas.paste(drawn, ((1920 - drawn.width) // 2, (1080 - drawn.height) // 2))
        canvas.save(out)
    return out


REVIEW = """You check freshly animated shots before they go into the film. Watch each at normal speed, compare it with its plan and look for
what a viewer would notice; be as strict as an animation director at a good studio:
- the feeling of the plan does not come across: a face too calm, a blow without force, a movement that stops halfway
- the planned action does not happen, or cannot be understood
- faces, hair, clothes or the room change between the cuts of one recording
- an event that happens twice, or has already happened in the first frame
- a person who appears twice, turns into someone else, or is missing
- roles swapped: somebody other than the planned speaker shouts or moves the lips, or the one who should give way attacks instead (3 at most)
- a scene that melts, or cuts to another picture in the middle
- broken anatomy that stays for several frames; one blurred frame inside a fast gesture is normal animation
- silly or animal-like acting, such as pounding with both arms in turn, or a finger in the speaker's own mouth
- letters or comic marks in the picture
score: 10 flawless, 7 good enough to show, 4 a viewer would laugh or be confused, 1 unusable.
problem: the worst defect in one sentence, or "none".
fix: one or two sentences for the animator that prevent it, saying what to do rather than what to avoid; empty if there is none.
Name people by their ids."""


def reviews(config: Config, filmed: list[tuple[Path, dict]], cache: Path) -> list[dict]:
    """The critic watches the filmed shots, a few per question, as film and not as stills. Without anybody to watch, every shot passes."""
    model, passed = config["director"]["critic"], {"score": 10, "problem": "not reviewed", "fix": ""}
    saved = [cache / f"review-{digest('review', 2, REVIEW, model, clip.name)}.json" for clip, _ in filmed]
    todo = [i for i, f in enumerate(saved) if not f.exists()]
    one = {"type": "object", "properties": {"score": {"type": "integer", "minimum": 1, "maximum": 10}, "problem": {"type": "string"},
                                            "fix": {"type": "string"}}, "required": ["score", "problem", "fix"], "additionalProperties": False}

    def ask(group: list[int]) -> None:
        parts = [{"type": "text", "text": f"Review {len(group)} shots of one film, one silent recording each, in this order.\n\n"
                  + "\n\n".join(f"Recording {n}, plan of this shot:\n{filmed[i][1]['plan']}" for n, i in enumerate(group, 1))}]
        for i in group:
            small = cache / f"rushes-{filmed[i][0].stem}.mp4"
            if not small.exists():
                run_cmd(["ffmpeg", "-y", "-v", "error", "-i", filmed[i][0], "-an", "-vf", "scale=768:-2", "-c:v", "libx264", "-crf", 25, small])
            parts.append({"type": "media", "path": str(small)})
        schema = {"type": "object", "properties": {"reviews": {"type": "array", "items": one, "minItems": len(group), "maxItems": len(group)}},
                  "required": ["reviews"], "additionalProperties": False}
        try:
            answer = analyze.ask_online(config, [{"role": "system", "content": REVIEW}, {"role": "user", "content": parts}], schema, model)
        except ValueError as e:
            log(f"review: skipped ({e})")
            return
        for i, verdict in zip(group, answer["reviews"]):
            write_json(saved[i], verdict)

    analyze.together(ask, [todo[k:k + 4] for k in range(0, len(todo), 4)])
    return [read_json(f) if f.exists() else passed for f in saved]


def corrected(shot: dict, fix: str, take: int, cast: dict[str, str]) -> dict:
    """The same shot with another seed and the reviewer's note in its prompt."""
    for cid, tag in cast.items():
        fix = re.sub(rf"(?<!\w){re.escape(cid)}(?!\w)", tag, fix)
    before, camera, after = shot["prompt"].rpartition(" Camera: ")
    return {**shot, "seed": shot.get("seed", 0) + 101 * take, "prompt": f"{before} {fix.strip()}{camera}{after}"}


def sign_card(text: str, cache: Path) -> Path:
    """A plain hanging board with the lettering of a sign."""
    out = cache / f"sign-{digest('sign', 2, text)}.png"
    if not out.exists():
        cache.mkdir(parents=True, exist_ok=True)
        rows = textwrap.wrap(text, 11) or [text]
        board = Image.new("RGB", (960, 544), (226, 220, 206))
        found = subprocess.run(["fc-match", "-f", "%{file}", "serif:bold"], capture_output=True, text=True).stdout if shutil.which("fc-match") else ""
        draw = ImageDraw.Draw(board)
        size = min(120, 950 // max(map(len, rows)), 290 // len(rows))
        font = ImageFont.truetype(found, size) if found.endswith((".ttf", ".otf")) else ImageFont.load_default(size)
        for x in (300, 660):
            draw.line((x, 0, x, 110), fill=(60, 60, 66), width=10)
        draw.rounded_rectangle((130, 105, 830, 465), 14, fill=(66, 60, 55), outline=(30, 27, 25), width=9)
        grain = random.Random(text)
        for _ in range(170):                                # weathered planks, or H3 paints a flat modern plate
            x, y, shade = grain.randint(142, 700), grain.randint(118, 452), grain.randint(38, 84)
            draw.line((x, y, x + grain.randint(30, 118), y + grain.randint(-1, 1)), fill=(shade + 5, shade, shade - 5), width=grain.randint(1, 2))
        for y in (225, 345):
            draw.line((139, y, 821, y), fill=(36, 32, 29), width=4)
        for n, row in enumerate(rows):
            y = 285 + (n - (len(rows) - 1) / 2) * size * 1.25
            draw.text((483, y + 4), row, font=font, fill=(24, 21, 19), anchor="mm")          # carved
            draw.text((480, y), row, font=font, fill=(196, 188, 172), anchor="mm")
        board.save(out)
    return out


def heard_in(sounds: list[dict], seconds: float) -> dict:
    """The sounds of a shot in the columns the mix reads."""
    return {"sounds": [x["sound"] for x in sounds], "sounds_at": [round(seconds * x["when"] / 100, 2) for x in sounds],
            "sounds_loud": [x.get("loud", "medium") for x in sounds], "sounds_last": [x.get("lasts", False) for x in sounds],
            "sounds_human": [[x["human"], x["who"]] if x.get("human", "none") != "none" and x.get("who") else None for x in sounds]}


COVERED = re.compile(r"hood|mask|helm|veil|visor|featureless", re.I)
UNSEEN = re.compile(r",?\s*(?:(?:his|her|their|the)\s+)?(?:upper\s+)?(?:face|eyes)(?:\s+and\s+eyes)?\s+(?:is\s+|are\s+)?(?:hidden|unseen|not visible|not seen|in shadow)[^,;.]*", re.I)


def with_face(looks: str) -> str:
    """A panel may show somebody from behind or with the eyes in shadow. That is how one shot looks, not the person: drawn from such words, they have no face."""
    if COVERED.search(looks) or not UNSEEN.search(looks):
        return looks
    return UNSEEN.sub("", looks).strip(" ,;.") + ", a clearly drawn face with both eyes, nose and mouth"


def plan(config: Config, script: dict, board: dict, voices: dict, profile: dict, slug: str) -> dict:
    """Storyboard and measured voices -> locked shot list with prompts and reference pictures."""
    fps, a = config["video"]["fps"], config["animate"]
    lines = {l["id"]: l for p in script["panels"] for l in p["lines"]}
    notes = {p["id"]: p for p in script["panels"]}
    board = {**board, "models": {f"{k.split(': ', 1)[0]}: {with_face(k.split(': ', 1)[1])}": v for k, v in board.get("models", {}).items()},
             "shots": [{**s, "costumes": {c: with_face(w) for c, w in s["costumes"].items()}} if s.get("costumes") else s for s in board["shots"]]}
    shots, clock, props, designs = [], 0, {}, {}
    for s in board["shots"]:
        if "still" in s:
            frames, black = max(1, round(s["seconds"] * fps)), s["still"] == "black"
            shots.append({"id": s["id"], "panel": s["panel"], "mode": "still", "still": s["still"], "camera": "static" if black else "push_in", "focus": [0.5, 0.5],
                          "faces": [], "start_frame": clock, "frames": frames, "lines": [], "fade_in": not black, "mood": notes[s["panel"]]["mood"],
                          "ambience": board["places"][s["place"]].get("sound", "") if "place" in s else "", "layer": s.get("layer", "real"),
                          **heard_in(s.get("sounds", []), s["seconds"]), "speech": "off", "pictures": [], "plan": "black screen" if black else "title card"})
            clock += frames
            continue
        t, said = s.get("lead", LEAD), []        # room for an event before the first word
        for lid in s["lines"]:
            l, sec = lines[lid], voices[lid]["seconds"]
            said.append({"id": lid, "speaker": l["speaker"], "type": l["type"], "emotion": l["emotion"],
                         **{k: l[k] for k in ("delivery", "pace", "intensity") if k in l},
                         "text": l.get("spoken") or l["text"], "at": round(t, 3), "seconds": sec, "wav": voices[lid]["wav"],
                         "lips": l["type"] == "dialogue" and l["speaker"] in s.get("on_screen", []),
                         **({"away": True} if l["type"] == "dialogue" and l["speaker"] not in s.get("on_screen", []) else {})})
            t += sec + 0.3
        seconds = s.get("seconds") or (t - 0.3 + TAIL if said else SILENT)
        frames, note = round(seconds * fps), notes[s["panel"]]
        pictures, legend = [], s.get("layer") == "legend"
        for c in () if legend else s["on_screen"]:
            portrait, looks = series.portrait_dir(slug) / f"{c}.png", s.get("costumes", {}).get(c)
            if looks and a["plates"]:           # drawn before filming, as this scene shows the person; see plates.designs
                file = config.path("workspace") / slug / "designs" / f"{c}-{digest('design', 1, looks)[:10]}.png"
                designs[str(file)] = {"who": c, "looks": looks, "file": str(file), "panel": board.get("models", {}).get(f"{c}: {looks}", ""),
                                      "portrait": str(portrait) if portrait.exists() else ""}
                pictures.append({"who": c, "file": str(file), "design": True})
            elif portrait.exists():
                pictures.append({"who": c, "file": str(portrait)})
        # H3 drifts back to any picture that shows the actors: a panel with people in it brings its pose, its layout and even its
        # duplicates along, and so does a frame of the previous shot. Portraits, the place and the text say enough.
        view = board["places"][s["place"]]["panel"]
        signs = {l["text"].casefold(): l["text"] for l in reversed(note["lines"]) if l["type"] == "sign"}
        if not s.get("people_in_panel", bool(s["on_screen"])) and not signs and s["panel"] != view:
            props.setdefault(s["place"], []).append(s["panel"])
        # An object drawn on its own stays a reference as long as the scene does, or it would change with every shot.
        if legend:      # the page is the painting; H3 is to make it move, not to stage it anew
            pictures = [{"panel": s["panel"], "painting": True}]
        else:
            named = [o for o in s.get("objects", []) if re.fullmatch(r"p\d+", o) and o != view]
            pictures += [{"panel": view}, *({"panel": p, "prop": True} for p in dict.fromkeys(named if "objects" in s else reversed(props.get(s["place"], [])[-2:])))]
        # Lettering in a panel is often half covered; a clean card tells H3 how it is spelled.
        pictures += [{"sign": t, "file": str(sign_card(t, config.path("workspace") / ".cache"))} for t in signs.values()]
        heard = s.get("sounds", [{"sound": x, "when": 0} for x in note["sounds"]])
        shot = {"id": s["id"], "panel": s["panel"], "mode": "film", "camera": "static", "focus": [0.5, 0.5], "faces": [],
                "start_frame": clock, "frames": frames, "lines": said, "fade_in": not shots, "mood": note["mood"],
                "ambience": board["places"][s["place"]].get("sound", note["ambience"]), **heard_in(heard, seconds), "layer": s.get("layer", "real"),
                "signs": list(signs.values()),
                "speech": a["speech"] if a["speech"] != "synced" or any(l["lips"] for l in said) else "off",
                "pictures": pictures, "render_frames": snap_frames(seconds, 24, a["max_frames"])}
        shot["plan"] = " ".join(filter(None, (s.get("power"), s.get("opening"), s["framing"] + ".", s["action"],
                                             *(f'The sign has to read "{t}".' for t in signs.values()))))
        shot["seed"] = a["seed"]
        shot["prompt"] = prompt(shot, s, board["places"][s["place"]], script["characters"], profile, config["voice"]["language"])
        shots.append(shot)
        clock += frames
    log(f"plan: {len(shots)} filmed shots, {clock / fps:.1f}s")
    joined = takes(config, shots, board, script["characters"], profile) if a["joined_frames"] and a["speech"] != "h3" else []
    return {"fps": fps, "frames": clock, "shots": shots, **({"takes": joined} if joined else {}), **({"designs": [*designs.values()]} if designs else {})}


def takes(config: Config, shots: list[dict], board: dict, cast: dict[str, dict], profile: dict) -> list[dict]:
    """Neighbouring shots in the same place filmed in one go, with cuts, so that the room, the props and the clothes cannot change."""
    fps, limit, staged = config["video"]["fps"], config["animate"]["joined_frames"], {s["id"]: s for s in board["shots"]}
    groups: list[list[dict]] = []
    for s in shots:
        if s["mode"] == "still":
            if s["still"] != "black":       # a black gap interrupts the picture, not the take: the cuts around it still belong together
                groups.append([s])
            continue
        people = {p["who"] for g in ([*groups[-1], s] if groups else [s]) for p in g["pictures"] if "who" in p}
        fits = groups and groups[-1][0]["mode"] != "still" and "legend" not in (s.get("layer"), groups[-1][0].get("layer")) and staged[groups[-1][0]["id"]]["place"] == staged[s["id"]]["place"] and len(people) <= 2 \
            and len(groups[-1]) < 6 and snap_frames(sum(g["frames"] for g in [*groups[-1], s]) / fps, 24, 10_000) <= limit
        groups[-1].append(s) if fits else groups.append([s])
    out = []
    for g in (g for g in groups if len(g) > 1):
        pictures: list[dict] = []
        for p in (p for s in g for p in s["pictures"]):
            if p not in pictures:
                pictures.append(p)
        first, place = g[0], board["places"][staged[g[0]["id"]]["place"]]
        begin = [sum(x["frames"] for x in g[:n]) / fps for n in range(len(g))]
        take = {"id": "+".join(s["id"] for s in g), "shots": [s["id"] for s in g], "panel": first["panel"], "seed": first["seed"],
                "pictures": sorted(pictures, key=lambda p: "who" not in p), "speech": "synced" if any(s["speech"] == "synced" for s in g) else "off",
                "lines": [{**l, "at": round(l["at"] + b, 3)} for s, b in zip(g, begin) for l in s["lines"]],
                "render_frames": snap_frames(sum(s["frames"] for s in g) / fps, 24, limit),
                "plan": "\n".join(f"Shot {n}, from {b:.1f} s: {s['plan']}" for n, (s, b) in enumerate(zip(g, begin), 1))}
        take["prompt"] = prompt([{**s, "pictures": take["pictures"]} for s in g], [staged[s["id"]] for s in g], place, cast, profile,
                                config["voice"]["language"], begin)
        out.append(take)
    return out


def prompt(shots: dict | list[dict], staged: dict | list[dict], place: dict, cast: dict[str, dict], profile: dict, language: str,
           begin: list[float] = (0.0,)) -> str:
    """The structure MiniMax documents for Ref2VA: subjects, summary, what is kept, the shots, the sound.

    Several shots in one place become one clip with cuts at `begin`, in seconds.
    """
    if isinstance(shots, dict):
        shots, staged = [shots], [staged]
    everywhere = " and ".join(f"[Shot {n}]" for n in range(1, len(shots) + 1))
    define, keep, subject = [], [], {}
    for i, p in enumerate(shots[0]["pictures"], 1):
        if "who" in p:
            subject[p["who"]] = f"<Subject {len(subject) + 1}>"
            dressed = any(s.get("costumes", {}).get(p["who"]) for s in staged)
            define.append(f"{subject[p['who']]} is the person in <Picture {i}>" + ("." if dressed else f": {cast[p['who']]['look'].rstrip('.')}."))
            worn = next((s["costumes"][p["who"]] for s in staged if s.get("costumes", {}).get(p["who"])), None)
            keep.append(f"{subject[p['who']]} (appears in {everywhere}): " + (f"the same face, hair and eye colour as in <Picture {i}>, but dressed differently: {worn.rstrip('.')}."
                        if worn else f"fully_preserved - the same face, hair, eye colour and clothes as in <Picture {i}>."))
        elif "sign" in p:
            define.append(f"<Picture {i}> shows the wooden sign of this place and the exact spelling on it: \"{p['sign']}\".")
            keep.append(f"<Picture {i}>: reference - the letters of the sign, copied exactly; not its framing and not its plain background.")
        elif p.get("painting"):
            define.append(f"<Picture {i}> is an illustration of an old legend and the first frame of this shot.")
            keep.append(f"<Picture {i}>: fully_preserved - the composition, every figure and its outline, the brushwork and the colours; it comes to life without being drawn anew, and the painting continues to both sides to fill the wide frame.")
        elif p.get("prop"):
            define.append(f"<Picture {i}> shows an object of this scene.")
            keep.append(f"<Picture {i}>: reference - this object's shape, material, contents and state whenever it is in view; not the framing and not the background.")
        elif p["panel"] == place["panel"]:
            define.append(f"<Picture {i}> shows the location: {place['look'].rstrip('.')}.")
            keep.append(f"<Picture {i}>: reference - the location, its materials, colours and light; not the people in it and not its framing.")
        else:
            define.append(f"<Picture {i}> is a drawing of this moment of the story and of its art style.")
            keep.append(f"<Picture {i}>: reference - drawing style, colours, props and the feeling of the moment; the framing and the poses are staged anew.")
    worn_by = {c: w for p_ in staged for c, w in p_.get("costumes", {}).items()}
    named = lambda text: _names(text, subject, cast, worn_by)
    # A tag alone is easily swapped between two people in one frame, so the one who acts is also described.
    looks = {c: cast[c]["look"].split(",") for c in subject}
    short = {c: "the " + ",".join(l[:1 if sum(m[0] == l[0] for m in looks.values()) == 1 else 2]).strip().removeprefix("a ") for c, l in looks.items()}
    ids: dict[str, str] = {}
    scenes = []
    for n, (shot, plan_, at) in enumerate(zip(shots, staged, begin), 1):
        said = []
        for l in shot["lines"]:
            tag = ids.setdefault(l["speaker"], f"S{len(ids) + 1}")
            voice = (series.voice_of(profile, l["speaker"]) or {}).get("description", "the speaker")
            words = f"<d>[{LANGUAGES.get(language, 'English')}] {l['text']}</d>"
            if not l.get("lips", l["type"] == "dialogue"):
                continue            # only heard; the words would set lips moving
            if l["speaker"] in subject:
                said.append(f"{subject[l['speaker']]} ({tag}), {short[l['speaker']]}, {acting(l)}, says with clearly moving lips: {words}")
            else:
                said.append(f"{voice} ({tag}) says in an off-screen voiceover: {words} while everyone on screen keeps their lips closed.")
        silent_ids = [c for c in subject if c in plan_.get("on_screen", subject) and c not in {l["speaker"] for l in shot["lines"] if l["type"] == "dialogue"}]
        if shot["lines"] and not said:
            said.append("Nobody speaks. All lips stay closed and every jaw still from the first frame to the last.")
        elif silent_ids and shot["lines"]:
            said.append(" ".join(f"{subject[c]}, {short[c]}, only listens: lips shut and jaw still from the first frame to the last." for c in silent_ids))
        cut = f"At {int(at // 60):02d}:{at % 60:06.3f}, hard cut in the same place: " if n > 1 else ""
        scenes.append(f"[Shot {n}] {cut}{named(plan_['framing']).rstrip('.')}. " + LAYER_LOOK.get(plan_.get("layer", "real"), "")
                      + (f"{named(plan_['power']).rstrip('.')}. " if plan_.get("power") and subject else "")
                      + (f"The background is fully painted: {place['look'].rstrip('.')}. " if n == 1 else "")
                      + (f"The first frame: {named(plan_['opening']).strip().rstrip('.')}. " if plan_.get("opening") else "")
                      + named(plan_["action"]).strip() + " " + " ".join(said) + f" Camera: {named(plan_['camera']).rstrip('.')}.")
    sounds = ", ".join(x for s in shots for x in s["sounds"]) or shots[0]["ambience"] or "quiet room tone"
    signs = " and ".join(f'"{t}"' for t in dict.fromkeys(t for s in shots for t in s.get("signs", [])))
    lettering = f"The sign clearly reads {signs}; no other text" if signs else "No text"
    return ("subject_definitions:\n" + "\n".join(define)
            + "\n\nsummary:\n[image reference] A new animated shot of a dramatic television anime. "
            + (named(staged[0]["power"]).rstrip(".") + ". " if staged[0].get("power") and subject else "")
            + named(f"{staged[0]['framing'].rstrip('.')}, in {place['look'].rstrip('.')}.")
            + "\n\nretention_analysis:\n" + "\n".join(keep)
            + "\n\ndetailed_description:\nThe target video is high-quality 2D animation with clean line art and flat cel shading, "
              "in the art style of the reference pictures, fully animated with lively body movement and strong facial acting.\n"
            + "\n".join(scenes) + f" {lettering}, captions, letters or speech balloons appear anywhere.\n\n"
            + f"overall_soundscape:\n{sounds}.\n\nnon_diegetic_music:\nN/A")


LAYER_LOOK = {
    "nightmare": "This is a nightmare: hand-held camera, drained dark colours with deep blacks and a single burning red, edges sinking into darkness. ",
    "memory": "This is a fading memory: bleached pale blue light, soft white edges, quiet slow movement. ",
    "legend": "This is a legend being told: solemn, painterly, monumental, lit in gold and deep shadow. "}


def described(person: dict) -> str:
    """Somebody without a portrait in a few words. The gender has to be said, or a tall knight comes out as a man."""
    look = ",".join(person["look"].split(",")[:2]).strip().removeprefix("a ")
    word = {"female": "woman", "male": "man"}.get(person.get("gender", ""))
    return f"the {look}" if not word or re.search(r"\b(wo)?man\b|\bgirl\b|\bboy\b", look) else f"the {word} who is a {look}"


def _names(text: str, subject: dict[str, str], cast: dict[str, dict], looks: dict[str, str] | None = None) -> str:
    """H3 knows people only as <Subject n>; those without a portrait it knows only by their looks."""
    for cid in (c for c in cast if c not in subject and re.search(rf"(?<!\w){re.escape(c)}(?!\w)", text)):
        text = re.sub(rf"(?<!\w){re.escape(cid)}(?!\w)", (looks or {}).get(cid) and "the " + looks[cid].rstrip(".").removeprefix("a ").removeprefix("an ") or described(cast[cid]), text, count=1)
        text = re.sub(rf"(?<!\w){re.escape(cid)}(?!\w)", described(cast[cid]), text)
    for cid, tag in subject.items():
        names = {cid, cid.replace("_", " "), cast[cid]["name"], cast[cid]["name"].split()[0] if not cast[cid]["name"].startswith("Mr") else cast[cid]["name"]}
        names |= {n for n in cast[cid].get("aliases", []) if not n.lower().startswith("the ")}
        for name in sorted(names, key=len, reverse=True):
            text = re.sub(rf"(?<![\w<]){re.escape(name)}(?!\w)", tag, text, flags=re.I)
    return text
