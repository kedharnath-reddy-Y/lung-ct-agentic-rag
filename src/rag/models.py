"""Install the small CPU models with python -m src.rag.models."""
from functools import lru_cache
from time import time_ns

import numpy as np
import requests

from src.rag.build import CORPUS

CACHE = CORPUS.parent / ".cache"
MODELS = {
    "rank": ("ms-marco-MiniLM-L-6-v2", "a09144355adeed5f58c8ed011d209bf8ee5a1fec"),
    "embed": ("all-MiniLM-L6-v2", "751bff37182d3f1213fa05d7196b954e230abad9"),
    "verify": ("nli-deberta-v3-xsmall", "2a4f614a701367a02d51389039afc998faeda637"),
}


def install():
    for role, (name, revision) in MODELS.items():
        folder = CACHE / role
        folder.mkdir(parents=True, exist_ok=True)
        for filename in ["config.json", "tokenizer.json", "onnx/model_quantized.onnx"]:
            target = folder / filename.split("/")[-1]
            if target.exists():
                continue
            url = f"https://huggingface.co/Xenova/{name}/resolve/{revision}/{filename}"
            for attempt in range(2):
                # A cached redirect can expire before the model is downloaded.
                params = {"download": "true", "retry": time_ns()} if attempt else None
                try:
                    with requests.get(url, params=params, stream=True, timeout=(8, 35)) as response:
                        response.raise_for_status()
                        temp = target.with_suffix(".part")
                        with temp.open("wb") as output:
                            for chunk in response.iter_content(1024 * 1024):
                                output.write(chunk)
                        temp.replace(target)
                    break
                except requests.RequestException as exc:
                    status = exc.response.status_code if exc.response is not None else "connection"
                    print("Reference download failed", role, target.name, status)
                    if attempt:
                        raise
            print(name, target.name)


@lru_cache(maxsize=3)
def load(role):
    from onnxruntime import InferenceSession, SessionOptions
    from tokenizers import Tokenizer

    folder = CACHE / role
    options = SessionOptions()
    options.intra_op_num_threads = 2
    session = InferenceSession(str(folder / "model_quantized.onnx"), options,
                               providers=["CPUExecutionProvider"])
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=256 if role == "embed" else 512)
    tokenizer.enable_padding(pad_id=0)
    return session, tokenizer


def run(role, texts):
    session, tokenizer = load(role)
    batch = tokenizer.encode_batch(texts)
    inputs = {"input_ids": np.array([x.ids for x in batch]),
              "attention_mask": np.array([x.attention_mask for x in batch]),
              "token_type_ids": np.array([x.type_ids for x in batch])}
    output = session.run(None, {i.name: inputs[i.name] for i in session.get_inputs()})[0]
    return output, inputs["attention_mask"]


if __name__ == "__main__":
    install()
