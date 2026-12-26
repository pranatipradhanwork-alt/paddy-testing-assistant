import pytest

from readings import read_message


@pytest.mark.parametrize("text, expected", [
    ("moisture 18.2", {"moisture": 18.2}),
    ("My moisture is 18%", {"moisture": 18}),
    ("moisture: 16.4, organic 1.5, damaged 7.9 and immature 5.9",
     {"moisture": 16.4, "organic": 1.5, "damaged_total": 7.9, "immature": 5.9}),
    ("inorganic 0.2", {"inorganic": 0.2}),
    ("18% moisture", {"moisture": 18}),
    ("organic 0.3 g of 20 g", {"organic": 1.5}),
    ("damaged without discoloured 4.5", {"damaged_without_discoloured": 4.5}),
    ("What is the moisture limit?", {}),
    ("how many kg will the mill cut for 19 moisture", {}),
    ("what does 335 mean", {}),
])
def test_read_message(text, expected):
    assert read_message(text) == (expected, False)


def test_grams_need_a_sample_weight():
    assert read_message("organic 0.3 g") == ({}, True)
