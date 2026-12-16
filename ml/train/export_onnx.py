"""Exports a trained rubert-tiny2 to ONNX and refuses the export unless it matches torch on val."""

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ml.data.manifest import DEFAULT_MANIFEST, DEFAULT_PROCESSED, file_sha256, load_split
from ml.encoding import INPUT_NAMES, encode
from ml.server.backends import BERT_MODELS_DIR, newest_model_dir, onnx_scorer, torch_scorer
from ml.train.baseline import MANIFEST_FILE

log = logging.getLogger(__name__)

ONNX_FILE = "model.onnx"
OPSET = 18
PARITY_TOLERANCE = 1e-4  # on probabilities
PARITY_TEXTS = 256
PARITY_BATCH = 32


class _Logits(torch.nn.Module):
    """Positional inputs and a bare tensor output, which is what the exporter traces cleanly."""

    def __init__(self, model: Any) -> None:
        super().__init__()
        self.model = model

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor, token_type_ids: torch.Tensor
    ) -> torch.Tensor:
        logits: torch.Tensor = self.model(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids
        ).logits
        return logits


def export_onnx(model_dir: Path, processed_dir: Path, data_manifest_path: Path) -> float:
    """Writes model.onnx next to the weights, records it in the manifest and returns the parity gap.

    The manifest switches to the onnx backend only when the largest probability difference on the
    first val texts is within PARITY_TOLERANCE; otherwise it is left as it was and this raises.
    """
    manifest_path = model_dir / MANIFEST_FILE
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, local_files_only=True, dtype=torch.float32, attn_implementation="eager"
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    sample = encode(tokenizer, ["первое сообщение", "второе"], int(manifest["max_length"]))
    batch, sequence = torch.export.Dim("batch"), torch.export.Dim("seq")
    onnx_path = model_dir / ONNX_FILE
    torch.onnx.export(
        _Logits(model).eval(),
        tuple(torch.from_numpy(sample[name]) for name in INPUT_NAMES),
        str(onnx_path),
        input_names=list(INPUT_NAMES),
        output_names=["logits"],
        opset_version=OPSET,
        dynamo=True,
        dynamic_shapes=tuple({0: batch, 1: sequence} for _ in INPUT_NAMES),
        external_data=False,
        # The progress lines of the exporter contain emoji and crash a cp1251 console.
        verbose=False,
    )

    entry: dict[str, Any] = {"file": ONNX_FILE, "sha256": file_sha256(onnx_path), "opset": OPSET}
    candidate = manifest | {"backend": "onnx", "onnx": entry}
    texts = load_split(processed_dir, "val", data_manifest_path).column("text_norm").to_pylist()
    texts = texts[:PARITY_TEXTS]
    exported = onnx_scorer(model_dir, candidate)
    trained = torch_scorer(model_dir, manifest)
    max_diff = max(
        float(np.max(np.abs(exported(chunk) - trained(chunk))))
        for chunk in (texts[i : i + PARITY_BATCH] for i in range(0, len(texts), PARITY_BATCH))
    )
    if max_diff > PARITY_TOLERANCE:
        raise ValueError(f"onnx differs from torch by {max_diff:.2e}, tolerance {PARITY_TOLERANCE:g}")
    entry["parity"] = {"max_abs_diff": max_diff, "n_val_texts": len(texts), "tolerance": PARITY_TOLERANCE}
    manifest_path.write_text(json.dumps(candidate, indent=2) + "\n", encoding="utf-8", newline="\n")
    log.info("%s: max |onnx - torch| = %.2e on %d val texts", onnx_path, max_diff, len(texts))
    return max_diff


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m ml.train.export_onnx", description=__doc__)
    parser.add_argument("--model-dir", type=Path, help=f"default: newest run under {BERT_MODELS_DIR}")
    parser.add_argument("--processed", type=Path, default=DEFAULT_PROCESSED)
    parser.add_argument("--data-manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    export_onnx(args.model_dir or newest_model_dir(BERT_MODELS_DIR), args.processed, args.data_manifest)


if __name__ == "__main__":
    main()
