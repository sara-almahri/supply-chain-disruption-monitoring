"""The tables printed by analysis/tables.py hold the values reported in the thesis.

    python -m unittest discover -s analysis/tests -t .
"""

import unittest

from analysis import tables


def row(table, label):
    return next(r for r in table()[1] if r[0] == label)[1:]


class Chapter3(unittest.TestCase):
    def test_table_3_1(self):
        self.assertEqual(row(tables.table_3_1, "entities overall"),
                         ["0.724 ± 0.020", "0.426 ± 0.022", "0.536 ± 0.019", "0.476 ± 0.017"])
        self.assertEqual(row(tables.table_3_1, "relations overall"),
                         ["0.446 ± 0.035", "0.272 ± 0.028", "0.337 ± 0.028", "0.346 ± 0.028"])

    def test_table_3_2(self):
        self.assertEqual([r[1:] for r in tables.table_3_2()[1]],
                         [["629", "629", "629"], ["534", "560", "554"], ["0.900", "0.938", "0.973"]])

    def test_table_3_3(self):
        self.assertEqual(row(tables.table_3_3, "entities overall"), ["1,158", "635 ± 31"])
        self.assertEqual(row(tables.table_3_3, "relations overall"), ["611", "350 ± 39"])

    def test_table_3_4(self):
        self.assertEqual([r[2] for r in tables.table_3_4()[1]],
                         ["0.448 ± 0.010", "0.505 ± 0.015", "0.433 ± 0.025", "0.557 ± 0.007", "0.612 ± 0.025",
                          "0.597 ± 0.021"])
        self.assertEqual([r[4] for r in tables.table_3_4()[1]],
                         ["0.340 ± 0.009", "0.326 ± 0.045", "0.356 ± 0.025", "0.309 ± 0.022", "0.423 ± 0.017",
                          "0.358 ± 0.008"])

    def test_second_set_of_runs(self):
        _, entity_mcc, _, relation_mcc = row(tables.second_set, "second set of three")
        self.assertEqual((entity_mcc, relation_mcc), ("0.465 ± 0.010", "0.356 ± 0.009"))


class Chapter4(unittest.TestCase):
    def test_table_4_4(self):
        self.assertEqual(tables.table_4_4()[1], [["Tesla Inc", "34", "239", "511", "303"],
                                                 ["Mercedes-Benz Group AG", "92", "352", "561", "98"],
                                                 ["Bayerische Motoren Werke AG", "100", "357", "560", "93"]])

    def test_table_4_5(self):
        self.assertEqual(row(tables.table_4_5, "False alerts"), ["1", "309", "997"])
        self.assertEqual(row(tables.table_4_5, "MCC"), ["0.995 [0.986, 1.000]", "0.439", "0.000"])

    def test_table_4_6(self):
        self.assertEqual([r[5] for r in tables.table_4_6()[1]],
                         ["0.972", "1.000", "1.000", "0.549", "0.719", "0.994", "0.994", "0.992"])

    def test_table_4_7(self):
        self.assertEqual([r[2:] for r in tables.table_4_7()[1]],
                         [["0.991", "0.995"], ["0.909", "0.953"], ["0.665", "0.815"], ["0.165", "0.406"]])

    def test_table_4_8(self):
        self.assertEqual(tables.table_4_8()[1], [["Shell PLC", "United Kingdom", "0.580", "1", "11", "23"],
                                                 ["TotalEnergies SE", "France", "0.552", "2", "11", "22"],
                                                 ["ArcelorMittal SA", "Luxembourg", "0.515", "1", "5", "22"],
                                                 ["SK Innovation Co Ltd", "South Korea", "0.500", "0", "5", "19"],
                                                 ["SK Inc", "South Korea", "0.483", "0", "4", "20"]])


class Chapter5(unittest.TestCase):
    def test_table_5_4(self):
        self.assertEqual(row(tables.table_5_4, "Disruption Monitor"),
                         ["0.613", "[0.353, 0.847]", "0.580", "[0.347, 0.800]", "0.180", "[0.033, 0.387]"])

    def test_table_5_5(self):
        self.assertEqual([r[1] for r in tables.table_5_5b()[1]],
                         ["0.780", "0.963", "0.615", "1.000", "0.898", "0.846", "0.969", "0.837", "0.817"])

    def test_table_5_6(self):
        self.assertEqual([r[1:] for r in tables.table_5_6()[1]],
                         [["58", "63", "123"], ["28", "36", "49"], ["25", "20", "34"], ["0", "3", "3"],
                          ["25", "23", "37"]])

    def test_table_5_7(self):
        self.assertEqual(row(tables.table_5_7, "Decisions correct"),
                         ["0.833", "[0.633, 0.973]", "0.847", "[0.720, 0.960]", "0.753", "[0.540, 0.947]"])

    def test_table_5_8(self):
        self.assertEqual(row(tables.table_5_8, "Analysis correct"),
                         ["-0.033", "[-0.233, 0.160]", "-0.433", "[-0.727, -0.120]"])


if __name__ == "__main__":
    unittest.main()
