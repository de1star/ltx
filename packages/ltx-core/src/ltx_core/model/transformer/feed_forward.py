import torch

from ltx_core.model.transformer.gelu_approx import GELUApprox
from ltx_core.timing import timing_context


class FeedForward(torch.nn.Module):
    def __init__(self, dim: int, dim_out: int, mult: int = 4) -> None:
        super().__init__()
        inner_dim = int(dim * mult)
        project_in = GELUApprox(dim, inner_dim)

        self.net = torch.nn.Sequential(project_in, torch.nn.Identity(), torch.nn.Linear(inner_dim, dim_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with timing_context("ff.project_in_gelu"):
            x = self.net[0](x)
        with timing_context("ff.project_out"):
            return self.net[2](x)
