"""Setup checks that fail in seconds instead of minutes into the 65 GB model load.

Run as a file (python vm/gpu_check.py): Triton's @jit reads the kernel's source code,
which does not exist for code piped in on stdin.
"""

from importlib.metadata import entry_points, version

import torch
import triton
import triton.language as tl


@triton.jit
def _add(x, y, out, n: tl.constexpr):
    i = tl.arange(0, n)
    tl.store(out + i, tl.load(x + i) + tl.load(y + i))


def main() -> None:
    eps = [e.name for e in entry_points(group="vllm.general_plugins")]
    assert "sarvam_loop" in eps, f"plugin not registered: {eps}"
    print("vllm", version("vllm"), "| lm_eval", version("lm_eval"), "| torch", torch.__version__,
          "| cuda:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")

    from vllm.model_executor.models import sarvam

    import sarvam_loop

    sarvam_loop.patch_sarvam(sarvam)
    assert sarvam.SarvamMLABlock._sarvam_loop_patched
    print("loop patch applies to this vLLM's SarvamMLABlock")

    # vLLM's Triton kernels, and the torch.compile'd MoE router it uses even in eager
    # mode, build a C extension on first use that needs gcc and Python.h.
    a = torch.ones(16, device="cuda")
    c = torch.empty_like(a)
    _add[(1,)](a, a, c, 16)
    assert c.sum().item() == 32, "Triton kernel gave a wrong result"
    f = torch.compile(lambda t: (t * 2).sum())
    assert f(a).item() == 32, "torch.compile gave a wrong result"
    print("Triton and torch.compile build and run on this GPU")


if __name__ == "__main__":
    main()
