import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from categories import CATEGORIES, find_category, percentage
from checker import LIMITS, check_paddy


class Categories(unittest.TestCase):
    def test_items_go_to_the_right_category(self):
        self.assertEqual(find_category("Sprouted"), "damaged_total")
        self.assertEqual(find_category("green"), "immature")
        self.assertEqual(find_category("straw"), "organic")
        self.assertIsNone(find_category("plastic"))

    def test_every_category_has_a_limit(self):
        self.assertLessEqual(set(CATEGORIES), set(LIMITS))

    def test_percentage(self):
        self.assertEqual(percentage(1.2, 20), 6.0)
        for pile, sample in ((1, 0), (21, 20), (-1, 20)):
            with self.assertRaises(ValueError):
                percentage(pile, sample)

    def test_grams_to_result(self):
        r = check_paddy({"damaged_total": percentage(1.2, 20)})
        self.assertEqual(r["extras"], {"damaged_total": 1.0})


if __name__ == "__main__":
    unittest.main()
