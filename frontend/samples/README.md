# Sample clips

`samples.json` has the hand points of three clips from the validation part of [FSboard](https://www.kaggle.com/datasets/googleai/fsboard) by Georg et al., licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). `python -m ml.export_samples` writes it.

Changes: each video was reduced to 21 hand points per frame with MediaPipe, at 15 frames per second. There is no video, face, signer id, or clip name. FSboard's authors ask users not to identify the signers.

The clips were picked by hand. They spell place names, and the page's model reads two of them without a mistake and one with a mistake. They are examples, not a measure of accuracy.

Each frame is `[milliseconds, world points, image points]`, or only the time when no hand was found. World points are x, y, z in 0.01 mm, image points x, y in 1/10,000 of the frame.
