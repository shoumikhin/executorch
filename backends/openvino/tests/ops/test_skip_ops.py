import torch
import torch.nn.functional as F
from executorch.backends.openvino.partitioner import OpenvinoPartitioner
from executorch.backends.openvino.tests.ops.base_openvino_op_test import (
    BaseOpenvinoOpTest,
)
from executorch.exir import to_edge_transform_and_lower
from executorch.exir.backend.backend_details import CompileSpec


class AddMul(torch.nn.Module):
    def forward(self, x):
        return (x + 1) * 2


class Stack(torch.nn.Module):
    def forward(self, x):
        return torch.stack([x + 1, x * 2]) * 3


class Upsample(torch.nn.Module):
    def forward(self, x):
        return F.interpolate(x + 1, scale_factor=2, mode="bilinear") * 2


class TestSkipOps(BaseOpenvinoOpTest):

    def test_skipped_ops_are_not_delegated(self):
        # stack and upsample are also ops the partitioner keeps whole.
        for module, x, op_type, node_name, cpu_op in (
            (
                AddMul(),
                torch.randn(2, 3),
                "aten.mul.Tensor",
                "aten_mul_tensor",
                "aten::mul",
            ),
            (
                Stack(),
                torch.randn(2, 3),
                "aten.stack.default",
                "aten_stack_default",
                "aten::stack",
            ),
            (
                Upsample(),
                torch.randn(1, 2, 4, 4),
                "aten.upsample_bilinear2d.vec",
                "aten_upsample_bilinear2d_vec",
                "aten::upsample_bilinear2d",
            ),
        ):
            for skip in (
                {"op_types_to_skip": {op_type}},
                {"op_names_to_skip": {node_name}},
            ):
                with self.subTest(**skip):
                    program = to_edge_transform_and_lower(
                        torch.export.export(module, (x,)),
                        partitioner=[
                            OpenvinoPartitioner(
                                [CompileSpec("device", self.device.encode())], **skip
                            )
                        ],
                    ).to_executorch()
                    plan = program.executorch_program.execution_plan[0]
                    self.assertEqual([op.name for op in plan.operators], [cpu_op])
                    (outputs,) = self.execute_program(program, [(x,)])
                    torch.testing.assert_close(
                        outputs[0], module(x), atol=self.atol, rtol=self.rtol
                    )
