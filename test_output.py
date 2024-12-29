import unittest
import pandas as pd
from check_output import COLUMNS, validate


class OutputTests(unittest.TestCase):
    def setUp(self):
        self.ids = pd.Series(['a', 'b'])
        self.frame = pd.DataFrame({COLUMNS[0]: self.ids, COLUMNS[1]: 1})

    def test_valid(self):
        validate(self.frame, self.ids)

    def test_shape_and_order(self):
        for frame in (self.frame.iloc[::-1], self.frame.iloc[:1],
                      self.frame.iloc[:, ::-1], self.frame.assign(extra=1)):
            with self.assertRaises(ValueError):
                validate(frame, self.ids)

    def test_values(self):
        for value in (None, -1, float('inf')):
            self.frame[COLUMNS[1]] = value
            with self.assertRaises(ValueError):
                validate(self.frame, self.ids)
