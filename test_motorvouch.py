import unittest

import pandas as pd

import motorvouch as m


class Motorvouch(unittest.TestCase):
    def test_words_become_numbers_in_their_real_order(self):
        row = {"buying": "vhigh", "maint": "med", "doors": "5more", "persons": "more", "lug_boot": "small", "safety": "high"}
        self.assertEqual(m.encoder().fit_transform(pd.DataFrame([row])).tolist(), [[3, 1, 3, 2, 0, 2]])

    def test_an_unknown_rating_is_refused(self):
        with self.assertRaises(ValueError):
            m.encoder().fit(m.x.assign(safety="unknown"))

    def test_tree_beats_guessing_on_unseen_cars(self):
        tree = m.models["Decision tree"].fit(m.x_train, m.y_train)
        self.assertFalse(set(m.x_train.index) & set(m.x_test.index))
        self.assertGreater(tree.score(m.x_test, m.y_test), 0.97)
        self.assertAlmostEqual(1 - m.y_test.mean(), 0.701, places=3)

    def test_unsafe_and_two_seat_cars_are_never_accepted(self):
        tree = m.models["Decision tree"].fit(m.x_train, m.y_train)
        refused = (m.x["safety"] == "low") | (m.x["persons"] == "2")
        self.assertFalse(m.y[refused].any())
        self.assertFalse(tree.predict(m.x[refused]).any())


if __name__ == "__main__":
    unittest.main()
