"""Finds test readings such as "moisture 18.2%" or "organic 0.3 g of 20 g"."""
import re

from categories import percentage

NAMES = {
    "moisture": "moisture",
    "inorganic": "inorganic",
    "organic": "organic",
    "damaged": "damaged_total",
    "immature": "immature",
    "admixture": "admixture",
}
LABELS = {
    "moisture": "Moisture",
    "inorganic": "Inorganic",
    "organic": "Organic",
    "damaged_total": "Damaged group",
    "immature": "Immature",
    "admixture": "Admixture of lower class",
}
_NAME = "|".join(sorted(NAMES, key=len, reverse=True))
_NUMBER = r"(?<![\d.\-])(\d+(?:\.\d+)?)"
_FILLER = r"(?:\s*(?:content|matter|grains?|reading|level|pile|is|was|came|shows|at|of|=|:|-)\s*)*\s*"
AFTER = re.compile(rf"\b({_NAME})\b{_FILLER}{_NUMBER}\s*(%|percent|per cent|grams?|gm|g\b)?", re.I)
BEFORE = re.compile(rf"{_NUMBER}\s*(%|percent|per cent|grams?|gm|g\b)\s*(?:of\s+)?({_NAME})\b", re.I)
SAMPLE = re.compile(rf"(?:out of|of|in|from|sample(?:\s+(?:is|was|of|weight))*)\s*(?:a\s+)?{_NUMBER}\s*(?:grams?|gm|g)\b", re.I)


def read_message(text):
    """Return (readings in %, True if grams were given without a sample weight)."""
    found = {}
    taken = []
    for match in AFTER.finditer(text):
        found[NAMES[match[1].lower()]] = (match[2], match[3])
        taken.append(match.span())
    for match in BEFORE.finditer(text):
        if not any(a < match.end() and match.start() < b for a, b in taken):
            found[NAMES[match[3].lower()]] = (match[1], match[2])
    sample = SAMPLE.search(text)
    readings, missing_sample = {}, False
    for section, (number, unit) in found.items():
        if unit and unit.lower().startswith("g"):
            if not sample:
                missing_sample = True
                continue
            readings[section] = round(percentage(number, sample[1]), 2)
        else:
            readings[section] = float(number)
    return readings, missing_sample


def describe(readings):
    return ", ".join(f"{LABELS[s]} {v:g}%" for s, v in readings.items())


def explain(result):
    """Turn the checker's result into words. The numbers never come from a model."""
    lines = []
    if result["status"] == "non-FAQ":
        lines.append("Result: non-FAQ. One check above its limit is enough.")
        lines += [f"- {LABELS[s]} is {extra:g}% above the limit." for s, extra in result["extras"].items()]
    elif result["status"] == "FAQ":
        lines.append("Result: FAQ. Every check is within its limit." if not result["not_tested"]
                     else "Result: FAQ. Every check that was done is within its limit.")
    else:
        lines.append("Nothing tested so far is above its limit, but the result is not complete.")
    if result["not_tested"]:
        lines.append(("Not tested: " if result["status"] == "FAQ" else "Not tested yet: ") + ", ".join(LABELS[s].lower() for s in result["not_tested"]) + ".")
    return "\n".join(lines)
