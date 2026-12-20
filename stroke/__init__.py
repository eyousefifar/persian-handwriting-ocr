"""Text-to-stroke prototype: Persian handwriting as pen strokes, generated from text.

POH-Db InkML writepads -> relative pen offsets (`data`) -> a small conditional autoregressive model (`model`,
`train`) -> sampled strokes for arbitrary words, rendered and read back (`generate`, `recognize`).
"""
