"""Big Five persona text in two formats: numeric scores and adjective descriptions."""

TRAITS = ["Neuroticism", "Conscientiousness", "Agreeableness", "Openness", "Extraversion"]
ABBR = {"N": "Neuroticism", "C": "Conscientiousness", "A": "Agreeableness", "O": "Openness", "E": "Extraversion"}

ADJECTIVES = {
    "Neuroticism": ("calm, relaxed, and emotionally stable", "anxious, tense, and easily upset"),
    "Conscientiousness": ("careless, disorganized, and impulsive", "organized, disciplined, and responsible"),
    "Agreeableness": ("self-centered, competitive, and indifferent to others",
                      "warm, cooperative, and considerate of others"),
    "Openness": ("conventional, practical, and fond of the familiar",
                 "curious, imaginative, and open to new ideas"),
    "Extraversion": ("reserved, quiet, and solitary", "outgoing, sociable, and energetic"),
}

MID = 3.5


def _qualifier(score):
    """Map a 1-6 score to (side, qualifier); side None means average."""
    d = score - MID
    if abs(d) < 0.75:
        return None, None
    side = 1 if d > 0 else 0
    return side, ("very" if abs(d) >= 2.25 else "quite" if abs(d) >= 1.75 else "somewhat")


def numeric_text(scores):
    body = ", ".join(f"{t}: {scores[t]:.1f}/6" for t in TRAITS)
    return f"- Personality Traits (Big Five Scores, range 1-6): {body}"


def adjective_text(scores):
    sentences = []
    for t in TRAITS:
        side, q = _qualifier(scores[t])
        if side is not None:
            sentences.append(f"You are {q} {ADJECTIVES[t][side]}.")
    if not sentences:
        return "- Personality: You are average on every major personality dimension."
    if len(sentences) < len(TRAITS):
        sentences.append("In other respects you are average.")
    return "- Personality: " + " ".join(sentences)


def persona_text(scores, fmt):
    if fmt == "numeric":
        return numeric_text(scores)
    if fmt == "text":
        return adjective_text(scores)
    raise ValueError(fmt)


def scores_with(trait=None, value=MID):
    s = {t: MID for t in TRAITS}
    if trait is not None:
        s[ABBR.get(trait, trait)] = value
    return s
