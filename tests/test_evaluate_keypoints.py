import io
import importlib.util
import sys
import types
from unittest.mock import patch
import unittest

from evaluate_keypoints import evaluate, make_predictor, read_examples


class EvaluationTests(unittest.TestCase):
    def test_csv_coordinates(self):
        row = "2," + ",".join(["0.25"] * 42) + "\n"
        examples = list(read_examples(io.StringIO(row)))
        self.assertEqual(examples, [(2, [0.25] * 42)])

    def test_invalid_rows_report_line(self):
        for row in ("0,1\n", "-1," + ",".join(["0"] * 42),
                    "0," + ",".join(["nan"] * 42)):
            with self.subTest(row=row):
                with self.assertRaisesRegex(ValueError, "CSV line 1"):
                    list(read_examples(io.StringIO(row)))

    def test_metrics_and_matrix_order(self):
        report = evaluate([(2, [2]), (0, [2]), (2, [2]), (0, [0])], lambda x: x[0])
        self.assertEqual(report["class_ids"], [0, 2])
        self.assertEqual(report["confusion_matrix"], [[1, 1], [0, 2]])
        self.assertEqual(report["accuracy"], 0.75)
        self.assertEqual(report["per_class"]["2"]["recall"], 1.0)

    def test_prediction_only_class(self):
        report = evaluate([(0, [1])], lambda x: x[0])
        self.assertEqual(report["per_class"]["1"]["support"], 0)
        self.assertEqual(report["per_class"]["1"]["f1"], 0.0)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy is optional")
    def test_tflite_adapter_with_stub(self):
        import numpy as np

        class Interpreter:
            def __init__(self, **kwargs):
                self.input = None

            def allocate_tensors(self):
                pass

            def get_input_details(self):
                return [{"shape": (1, 42), "dtype": np.float32, "index": 0}]

            def get_output_details(self):
                return [{"index": 1}]

            def set_tensor(self, index, value):
                self.input = value
                assert index == 0 and value.shape == (1, 42)

            def invoke(self):
                assert self.input is not None

            def get_tensor(self, index):
                assert index == 1
                return np.array([[0.1, 0.8, 0.1]], dtype=np.float32)

        tensorflow = types.SimpleNamespace(lite=types.SimpleNamespace(Interpreter=Interpreter))
        with patch.dict(sys.modules, {"tensorflow": tensorflow}):
            self.assertEqual(make_predictor("example.tflite")([0.0] * 42), 1)

    def test_empty_dataset(self):
        with self.assertRaisesRegex(ValueError, "no examples"):
            evaluate([], lambda x: 0)


if __name__ == "__main__":
    unittest.main()
