"""What belongs in each category, and how a pile's weight becomes a percentage.

The sample is sorted by hand into five piles: good grain and the first four below.
Admixture (another class of paddy mixed in) is a separate check.
Each pile is weighed once, as a whole. The items only decide which pile
something goes into; they are not weighed one by one.
"""
from decimal import Decimal

CATEGORIES = {
    "inorganic": ["sand", "soil", "grit", "stones", "dust"],
    "organic": ["sticks", "straw", "husk", "chaff", "empty grains"],
    "damaged_total": ["damaged", "discoloured", "sprouted", "weevilled"],
    "immature": ["immature", "unripe", "green", "bent", "shrunken"],
    "admixture": ["coarse paddy mixed in Grade A"],
}


def find_category(item):
    """Return the category an item belongs to, or None if it is not listed."""
    item = item.strip().lower()
    for category, items in CATEGORIES.items():
        if item in items:
            return category
    return None


def percentage(pile_grams, sample_grams):
    """Return the pile as a percentage of the whole sample."""
    pile, sample = Decimal(str(pile_grams)), Decimal(str(sample_grams))
    if sample <= 0 or not 0 <= pile <= sample:
        raise ValueError("pile must be between 0 and the sample weight")
    return float(pile / sample * 100)
