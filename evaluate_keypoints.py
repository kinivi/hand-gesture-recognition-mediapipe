"""Evaluate the hand-keypoint TFLite classifier on labeled CSV rows."""
import argparse
import csv
import json
import math
from collections import Counter


def read_examples(stream):
    """Read class ID followed by 42 normalized coordinates per row."""
    for line, row in enumerate(csv.reader(stream), 1):
        if not row or all(not value.strip() for value in row):
            continue
        try:
            if len(row) != 43:
                raise ValueError("expected a class ID and 42 coordinates")
            label = int(row[0])
            features = [float(value) for value in row[1:]]
            if label < 0 or not all(math.isfinite(value) for value in features):
                raise ValueError("expected a nonnegative class ID and finite coordinates")
        except ValueError as exc:
            raise ValueError(f"CSV line {line}: {exc}") from exc
        yield label, features


def evaluate(examples, predict):
    """Return counts and per-class metrics using a callable predictor."""
    counts = Counter()
    for actual, features in examples:
        predicted = int(predict(features))
        if predicted < 0:
            raise ValueError("predicted class ID must be nonnegative")
        counts[actual, predicted] += 1
    if not counts:
        raise ValueError("no examples to evaluate")
    labels = sorted({label for pair in counts for label in pair})
    total = sum(counts.values())
    per_class = {}
    for label in labels:
        tp = counts[label, label]
        support = sum(counts[label, other] for other in labels)
        predicted_count = sum(counts[other, label] for other in labels)
        precision = tp / predicted_count if predicted_count else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[str(label)] = {
            "support": support, "precision": precision, "recall": recall, "f1": f1
        }
    return {
        "examples": total,
        "accuracy": sum(counts[label, label] for label in labels) / total,
        "class_ids": labels,
        "confusion_matrix": [[counts[actual, predicted] for predicted in labels]
                             for actual in labels],
        "per_class": per_class,
    }


def make_predictor(model_path):
    # Keep TensorFlow optional for CSV validation and metric unit tests.
    import numpy as np
    import tensorflow as tf

    interpreter = tf.lite.Interpreter(model_path=model_path, num_threads=1)
    interpreter.allocate_tensors()
    input_info = interpreter.get_input_details()[0]
    output_info = interpreter.get_output_details()[0]
    if tuple(input_info["shape"]) != (1, 42) or input_info["dtype"] != np.float32:
        raise ValueError("expected a float32 model with input shape (1, 42)")

    def predict(features):
        interpreter.set_tensor(input_info["index"], np.asarray([features], dtype=np.float32))
        interpreter.invoke()
        scores = interpreter.get_tensor(output_info["index"]).reshape(-1)
        if scores.size == 0 or not np.isfinite(scores).all():
            raise ValueError("model returned empty or non-finite scores")
        return int(np.argmax(scores))

    return predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="model/keypoint_classifier/keypoint_classifier.tflite")
    parser.add_argument("--csv", required=True, help="Labeled CSV with 42 coordinates per row")
    args = parser.parse_args()
    try:
        with open(args.csv, newline="", encoding="utf-8-sig") as stream:
            examples = list(read_examples(stream))
        report = evaluate(examples, make_predictor(args.model))
    except (OSError, ValueError, ImportError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
