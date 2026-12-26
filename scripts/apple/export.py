"""Export weight-free FP16 matmuls. Both operands come from llama.cpp."""
import sys
from pathlib import Path

import coremltools as ct
import torch
from coreai_torch import TorchConverter, get_decomp_table
from coremltools.converters.mil.mil import Builder as mb, types


class Product(torch.nn.Module):
    def forward(self, lhs, rhs):
        return lhs @ rhs.transpose(-1, -2)


def export(root, m, n, k):
    base = root / f"{m}-{n}-{k}"
    shapes = [(1, 1, m, k), (1, 1, n, k)]
    args = tuple(torch.empty(s, dtype=torch.float16) for s in shapes)
    ep = torch.export.export(Product().eval(), args).run_decompositions(get_decomp_table())
    converter = TorchConverter().add_exported_program(
        ep, input_names=["lhs", "rhs"], output_names=["product"])
    converter.to_coreai().save_asset(base.with_suffix(".aimodel"))

    @mb.program(input_specs=[mb.TensorSpec(shape=s, dtype=types.fp16) for s in shapes],
                opset_version=ct.target.iOS18)
    def program(lhs, rhs):
        return mb.matmul(x=lhs, y=rhs, transpose_y=True, name="product")

    model = ct.convert(program, minimum_deployment_target=ct.target.iOS18, skip_model_load=True)
    model.save(str(base.with_suffix(".mlpackage")))


for rows in (32, 512):
    for outputs, inputs in ((576, 576), (192, 576), (1536, 576), (576, 1536)):
        export(Path(sys.argv[1]), rows, outputs, inputs)
export(Path(sys.argv[1]), 32, 49152, 576)
