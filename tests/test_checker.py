import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from checker import check_paddy
from readings import explain

GOOD = {"moisture": 16, "inorganic": 0.5, "organic": 0.5, "damaged_total": 3,
        "immature": 2, "admixture": 4}


class CheckPaddy(unittest.TestCase):
    def test_all_within_limits(self):
        self.assertEqual(check_paddy(GOOD)["status"], "FAQ")

    def test_exactly_on_the_limit_passes(self):
        self.assertEqual(check_paddy({**GOOD, "moisture": 17})["status"], "FAQ")

    def test_one_failure_is_enough(self):
        r = check_paddy({**GOOD, "moisture": 17.1})
        self.assertEqual((r["status"], r["extras"]), ("non-FAQ", {"moisture": 0.1}))

    def test_several_extras_with_blanks(self):
        r = check_paddy({"moisture": 16.4, "inorganic": 0.2, "organic": 1.5,
                         "damaged_total": 7.9, "immature": 5.9})
        self.assertEqual(r["status"], "non-FAQ")
        self.assertEqual(r["extras"], {"organic": 0.5, "damaged_total": 2.9, "immature": 2.9})
        self.assertEqual(r["not_tested"], ["admixture"])

    def test_damaged_pile_is_judged_as_a_whole(self):
        self.assertEqual(check_paddy({**GOOD, "damaged_total": 5})["status"], "FAQ")
        self.assertEqual(check_paddy({**GOOD, "damaged_total": 5.5})["extras"], {"damaged_total": 0.5})

    def test_moisture_is_listed_first(self):
        r = check_paddy({**GOOD, "immature": 5, "moisture": 18})
        self.assertEqual(list(r["extras"])[0], "moisture")

    def test_missing_section_is_not_called_faq(self):
        r = check_paddy({**GOOD, "moisture": None})
        self.assertEqual((r["status"], r["not_tested"]), ("incomplete", ["moisture"]))

    def test_blank_admixture_does_not_hold_up_the_result(self):
        r = check_paddy({**GOOD, "admixture": None})
        self.assertEqual((r["status"], r["not_tested"]), ("FAQ", ["admixture"]))
        self.assertIn("Not tested: admixture", explain(r))
        self.assertEqual(check_paddy({**GOOD, "admixture": 7})["status"], "non-FAQ")

    def test_common_grade_skips_admixture(self):
        r = check_paddy({**GOOD, "admixture": None}, grade="Common")
        self.assertEqual(r["status"], "FAQ")

    def test_bad_input_is_refused(self):
        for bad in ({"moisture": -1}, {"moisture": 101}, {"moisture": float("nan")}, {"moistur": 16},
                    {"damaged_without_discoloured": 3}):
            with self.assertRaises(ValueError):
                check_paddy(bad)


if __name__ == "__main__":
    unittest.main()
