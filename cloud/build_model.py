"""Makes the compressed website model from app/model. Only needed again after retraining.

    cd cloud
    uv venv --python 3.12 .venv-build
    uv pip install --python .venv-build/bin/python torch transformers==4.57.6 onnx onnxruntime==1.32.0 onnxscript
    .venv-build/bin/python build_model.py

Then upload model/model.onnx.data to a new GitHub release, and put its link and the printed
SHA-256 in streamlit_app.py.
"""
import hashlib
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
APP = HERE.parent / "app"
sys.path.insert(0, str(APP))

import onnx
import torch
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

from model import Classifier


class ForExport(torch.nn.Module):
    """Returns only what the app needs: three label scores and the last layer's attention."""

    def __init__(self, classifier):
        super().__init__()
        full = classifier.model
        self.body = full.model
        self.head = torch.nn.Linear(full.config.hidden_size, len(classifier.label_ids), bias=False)
        self.head.weight.data = full.lm_head.weight.data[classifier.label_ids].clone()

    def forward(self, input_ids):
        n = input_ids.shape[1]
        mask = torch.triu(torch.full((n, n), -1e9), diagonal=1)[None, None]
        out = self.body(input_ids=input_ids, attention_mask=mask, position_ids=torch.arange(n)[None],
                        use_cache=False, output_attentions=True)
        return self.head(out.last_hidden_state[:, -1]), out.attentions[-1][0].mean(0)[-1]


def main():
    classifier = Classifier(APP / "model")
    classifier.model.to("cpu").float().set_attn_implementation("eager")
    out = HERE / "model"
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        full = str(Path(tmp) / "full.onnx")
        torch.onnx.export(ForExport(classifier).eval(), (torch.randint(5, 30000, (1, 37)),), full,
                          input_names=["input_ids"], output_names=["scores", "attention"], dynamo=True,
                          external_data=True,
                          dynamic_shapes={"input_ids": {1: torch.export.Dim("n", min=2, max=2048)}})
        small = MatMulNBitsQuantizer(onnx.load(full), bits=4, block_size=32, is_symmetric=True,
                                     accuracy_level=4)
        small.process()
    for old in ("model.onnx", "model.onnx.data"):
        (out / old).unlink(missing_ok=True)  # onnx adds to an existing data file
    model = small.model.model
    for part in [model.graph, *model.graph.node, *model.graph.value_info, *model.functions]:
        part.ClearField("metadata_props")  # debugging notes that contain folder names from this computer
        part.ClearField("doc_string")
    onnx.save(model, str(out / "model.onnx"), save_as_external_data=True,
              all_tensors_to_one_file=True, location="model.onnx.data")
    for name in ("app_settings.json", "tokenizer.json"):
        shutil.copy(APP / "model" / name, out / name)
    with open(out / "model.onnx.data", "rb") as f:
        print("SHA-256:", hashlib.file_digest(f, "sha256").hexdigest())


if __name__ == "__main__":
    main()
