"""Checks one paddy sample against the official quality limits.

Source: Government of India, Uniform Specification of All Varieties of Paddy,
Kharif Marketing Season 2026-27 (F. No. 8-1/2022-S&I, 17.08.2026).
"""
from decimal import Decimal

SEASON = "KMS 2026-27"

# Maximum limit (%) for each section. Moisture is first because it is the
# most urgent one for the farmer.
LIMITS = {
    "moisture": Decimal("17.0"),
    "inorganic": Decimal("1.0"),
    "organic": Decimal("1.0"),
    # damaged + discoloured + sprouted + weevilled
    "damaged_total": Decimal("5.0"),
    # the same group without discoloured grains (footnote in the document)
    "damaged_without_discoloured": Decimal("4.0"),
    "immature": Decimal("3.0"),
    "admixture": Decimal("6.0"),
}


def check_paddy(results, grade="A"):
    """Return the status, the extra in each failed section, and what is untested.

    status: "non-FAQ"    at least one section is above its limit
            "FAQ"        every section was tested and is within its limit
            "incomplete" nothing failed, but some sections were not tested
    """
    if grade not in ("A", "Common"):
        raise ValueError("grade must be 'A' or 'Common'")
    unknown = set(results) - set(LIMITS)
    if unknown:
        raise ValueError(f"unknown section: {', '.join(sorted(unknown))}")

    extras, not_tested = {}, []
    for section, limit in LIMITS.items():
        # The report form measures this as coarse paddy mixed into Grade A.
        if section == "admixture" and grade == "Common":
            continue
        value = results.get(section)
        if value is None:
            not_tested.append(section)
            continue
        value = Decimal(str(value))
        if not value.is_finite() or not 0 <= value <= 100:
            raise ValueError(f"{section} must be between 0 and 100")
        if value > limit:
            extras[section] = float(value - limit)

    total = results.get("damaged_total")
    part = results.get("damaged_without_discoloured")
    if total is not None and part is not None and part > total:
        raise ValueError("damaged_without_discoloured cannot be more than damaged_total")

    if extras:
        status = "non-FAQ"
    elif not_tested:
        status = "incomplete"
    else:
        status = "FAQ"
    return {"status": status, "extras": extras, "not_tested": not_tested, "season": SEASON}
