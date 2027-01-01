"""Real embedding model (all-MiniLM-L6-v2). Used by app.py and eval/, never by tests."""

import os
from pathlib import Path


def load_embedder():
    """Use sentence-transformers, or an ONNX copy of the model if MINILM_ONNX_DIR is set."""
    onnx_dir = os.environ.get("MINILM_ONNX_DIR")
    if not onnx_dir:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        return lambda text: model.encode(text).tolist()

    import numpy as np
    import onnxruntime
    from tokenizers import Tokenizer

    root = Path(onnx_dir)
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    tokenizer.enable_truncation(256)
    tokenizer.no_padding()
    session = onnxruntime.InferenceSession(str(root / "onnx" / "model_quantized.onnx"))
    names = {i.name for i in session.get_inputs()}

    def embed(text):
        enc = tokenizer.encode(text)
        feed = {"input_ids": enc.ids, "attention_mask": enc.attention_mask,
                "token_type_ids": enc.type_ids}
        out = session.run(None, {k: np.array([v], dtype=np.int64)
                                 for k, v in feed.items() if k in names})[0]
        return out[0].mean(axis=0).tolist()

    return embed
