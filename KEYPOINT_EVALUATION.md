# Offline keypoint evaluation

Evaluate the keypoint classifier against a labeled CSV without opening a webcam.
Run from the repository root in an environment with NumPy and TensorFlow installed.

```sh
python evaluate_keypoints.py --csv model/keypoint_classifier/keypoint.csv
python evaluate_keypoints.py --model path/to/model.tflite --csv path/to/held-out.csv
python -m unittest discover -s tests -v
```

Each CSV row contains an integer class ID followed by 42 normalized coordinates
in the same order used by the training notebook. The model must accept a
float32 tensor of shape (1, 42) and return class scores.

The JSON report includes accuracy, per-class precision, recall and F1, and a
confusion matrix. Matrix rows are actual classes and columns are predicted
classes, both in the order listed under `class_ids`. Classes without support
or predictions receive zero for the corresponding undefined metric.

The bundled CSV may have been used for training. Results on it are useful
for checking the pipeline and do not estimate performance on unseen hands.
Use an independently collected, held-out dataset for generalization claims.
