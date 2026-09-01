# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`ml_utils` is the shared PyTorch ML library that nearly every project under `~/workspace/`
depends on as a local editable install. General-purpose ML components belong here, not in
the downstream projects. The library is built around **packed sequences** (variable-length
sequences stored flat as `(total_tokens, features)` plus `cu_seqlens: (batch+1,)`, no
padding); most components operate on this representation rather than padded `(B, L, F)` batches.

The `README.md` documents the public API with usage examples for every module — read it for
*how to call* a component. This file covers *how the code is organized* and *how to work in it*.

## Coding standards

A strict, mandatory style skill lives at `.claude/skills/ml-utils-guidelines/SKILL.md` and
**activates automatically** for any code work here. It is the source of truth for conventions
(BaseComponent/Wrapper inheritance, frozen-dataclass configs, `import torch as th`, jaxtyping
annotations, docstring style, member ordering). Follow it; do not restate or contradict it.

## Commands

```bash
uv sync --all-extras --group dev          # set up the environment

uv run pytest tests/path/to/test_file.py::test_name -v   # run ONE test (preferred)
uv run pytest tests/                       # full suite (slower; avoid for quick iteration)
uv run ruff check src/ tests/              # lint
uv run pyright src/                        # type-check
```

Use `uv` exclusively — never `pip`/`poetry`/`conda`. Add deps with `uv add <pkg>`.
Tests use `pytest` + `hypothesis` (property-based; `.hypothesis/` caches examples).

## Architecture

### Config-driven components

Every component follows the same shape: a frozen `@dataclass` config plus a class whose
`__init__` takes `in_features` (an int) as the first positional arg and a `config=` object as
the second. Configs compose via `field(default_factory=SubConfig)` so a top-level config (e.g.
`TransformerEncoderConfig`) nests block-level configs (`TransformerEncoderBlockConfig`) which
nest leaf configs (`SelfAttentionConfig`). This means wiring a new component is mostly about
threading a new config field through the nesting, not rewriting constructors.

All modules inherit from `BaseComponent` (`components/base.py`), an `ABC` over `nn.Module` that
forces `in_features`/`out_features` properties and offers an opt-in `reset_parameters()` hook.
Downstream code relies on `out_features` to size the next layer, so it must be accurate.

### Wrapper delegation (recursion hazard)

`components/wrapper/base.py` defines `Wrapper`, the base for anything that wraps another
feature-preserving component (`Residual`, `ResidualWithContext`, drop-path). It overrides
`__getattr__`/`__setattr__` to transparently delegate attribute access to `wrapped_component`.
Any genuinely-local attribute **must** be registered in the class-level
`_base_local_attrs: ClassVar[set[str]]` (unioned with the parent's set) or you get infinite
recursion. `tests/components/test_wrapper_get_set_attr.py` guards this.

### Attention backends

`components/attention/_backends/` abstracts attention kernels behind common interfaces so the
rest of the code is kernel-agnostic:
- FlashAttention is imported optionally; if `flash-attn` is absent the package logs a warning
  and falls back to a pure-PyTorch SDPA interface (`torch_flash_interface.py`). Code must keep
  working without flash installed — tests and CPU runs depend on the fallback.
- Bias attention (additive attention bias, used by PairFormer/bias-transformer) has
  interchangeable `"triton"` and `"math"` implementations selected by
  `select_bias_attention_function`. The Triton kernels (`triton_bias.py`) and the math
  reference must stay numerically equivalent — `tests/components/test_bias_attention.py`
  checks them against each other.

When touching attention, verify changes against *both* the fast kernel and the reference path.

### Packed-sequence ops

`torch_utils/packing.py` (and its numpy mirror `np_utils/packing.py`) hold the primitives that
convert between padded and packed forms and manipulate `cu_seqlens` (`pack_tensor(s)`,
`unpack_tensor(s)`, `prepend_tokens_to_packed_tensor`, `remove_tokens_from_packed_tensor`,
`get_masked_cu_seqlens`, `get_packed_mean_loss`). Canonical shape aliases live in
`torch_utils/types.py` (`PackedTensor`, `CulensTensor`, `BatchSequenceTensor`, etc.) — use them
in annotations instead of repeating jaxtyping strings.

### Module layout

- `components/` — neural-net building blocks: `attention/`, `transformer/`, `pairformer/`,
  `swiglu/`, `wrapper/`, plus `mlp.py`, `embedding.py`. Public names are re-exported from
  `components/__init__.py`.
- `torch_utils/` — packing ops, misc tensor helpers, `types.py`, and `optim/` (`AdamWS`,
  `Muon`, LR schedulers).
- `data_utils.py` — `CumulativeSeqlengthCollator`, `SequenceBucketingSampler`.
- `h5_utils.py` — `load_packed_datasets`, `load_fixed_datasets`.
- `lightning_utils.py` — `LightningConfig`, optimizer configurators, `WandBSaveConfigCallback`.
- `callbacks/` — Lightning callbacks (e.g. finetuning).
- `snakemake.py` — CLI helpers for Snakemake workflows.

## Environment notes

Runs on an HPC cluster (RHEL 9, NVIDIA Ampere GPUs). Triton/FlashAttention kernels require a
GPU; the pure-PyTorch fallbacks make the package usable (and testable) on CPU-only nodes.
Targets Python 3.11+ and recent PyTorch (see `pyproject.toml`).
</content>
