"""Deterministic explanation used when Claude is unavailable (and as its baseline)."""

from __future__ import annotations


def _leave(q: float) -> str:
    if q < 0.12:
        return "with no clear shot at all"
    if q < 0.3:
        return "with only a hard shot"
    if q < 0.5:
        return "with a tricky shot"
    return "with a makeable shot, so it's a gamble"


def render(f: dict) -> str:
    t = f["shot_type"]
    if t == "safety":
        parts = [f"Play safe off the {f['ball']}: {f['tip']} at {f['speed']} speed."]
        parts.append(f"No pot is intended; {f['cue_ball_after']}, leaving your opponent {_leave(f['opponent_leave_quality_0_to_1'])}.")
        if f.get("foul_risk_pct", 0) >= 10:
            parts.append(f"Hit the ball cleanly: about {f['foul_risk_pct']}% of attempts foul.")
        return " ".join(parts)

    if t == "kiss":
        note = next((n for n in f.get("notes", []) if n.startswith("kiss shot")), "kiss shot")
        lead = f"Kiss shot: {note.split(': ', 1)[-1]} and drops into the {f['pocket']}."
    elif t == "combo":
        lead = f"Combination: play the {f.get('combination_first_ball', 'first ball')} into the {f['ball']}, toward the {f['pocket']}."
    elif t == "kick":
        rails = next((n for n in f.get("notes", []) if n.startswith("kick off")), "kick off the cushion")
        lead = f"Kick shot: {rails} to reach the {f['ball']} and send it into the {f['pocket']}."
    elif t == "bank":
        two = next((n for n in f.get("notes", []) if n.startswith("two-rail")), None)
        lead = (f"Two-rail bank: send the {f['ball']} {two.split(': ', 1)[1]} into the {f['pocket']}." if two
                else f"Bank the {f['ball']} into the {f['pocket']}: {f['cut']}.")
    else:
        lead = f"Pot the {f['ball']} into the {f['pocket']}: {f['cut']}."
    parts = [lead]
    if f["game_result_if_made"] == "win":
        parts.append(f"Hit it {f['speed']} with {f['tip']}. Making it wins the game.")
    else:
        stroke = f"Use {f['tip']} at {f['speed']} speed so {f['cue_ball_after']}"
        if f.get("sets_up"):
            stroke += f", leaving {f['sets_up']} next"
        parts.append(stroke + ".")
    risk = []
    if f["scratch_risk_pct"] >= 10:
        risk.append(f"watch the scratch (about {f['scratch_risk_pct']}%)")
    if f.get("make_probability_pct", 100) < 50:
        hidden = t in ("kick", "combo", "kiss") or any(n.startswith("two-rail") for n in f.get("notes", []))
        risk.append("few would even see this one; it's worth learning" if hidden else "it's a tough pot, so commit to the aim")
    if risk:
        parts.append(risk[0][0].upper() + risk[0][1:] + (f", and {risk[1]}" if len(risk) > 1 else "") + ".")
    return " ".join(parts)
