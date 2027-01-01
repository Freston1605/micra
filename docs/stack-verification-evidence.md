# Stack verification evidence

This note records installed-version and smoke-check evidence for the patched
Pillow and PyTorch stack on the delivery channels supported after ADR-0011.
The disposition of the original Dependabot baseline is recorded separately in
[dependabot-baseline-disposition.md](dependabot-baseline-disposition.md).

## Supported delivery channels

[ADR-0011](adr/0011-linux-first-distribution-scope.md) retires the desktop ZIP
and auto-updater and defers PyPI publication. The two supported channels are:

| Channel | Install | Evidence command |
| --- | --- | --- |
| Locked source checkout | `uv sync --locked --extra gui` | `uv run python -m polyx.hpc.check_env --stack` |
| Apptainer image | `container/hpc.def` built from the pinned offline wheelhouse | `apptainer exec --nv polyx-v100.sif python -m polyx.hpc.check_env` |

Both commands print the installed versions of `micra`, `Pillow`, `torch` and
`torchvision`, the usable accelerator backend and the check result. Both fail
when Pillow is below 13.0.0, torch is below 2.13.0 or torchvision is below
0.28.0. The Apptainer command additionally enforces the V100 contract: CUDA
must be available, `sm_70` must be reported, the CUDA runtime must be 12.6 and
a real FP16 AMP pass must succeed.

## Installed-version evidence

- Locked source checkout: the resolved stack is Pillow 13.0.0 and torch 2.13.0
  with torchvision 0.28.0. Pillow was updated in
  [#207](https://github.com/Freston1605/micra/pull/207) and retained by
  [#214](https://github.com/Freston1605/micra/pull/214); the PyTorch pair was
  updated in [#219](https://github.com/Freston1605/micra/pull/219). Running
  the `--stack` check records the versions actually installed in a checkout
  and rejects an older image or training stack.
- Offline wheelhouse install recorded by #219: the cu126 wheels installed into
  a clean Python 3.11 virtual environment with `--no-index`; torch reported
  CUDA 12.6 and `sm_70` in its compiled architecture list, and numpy stayed at
  1.26.4. That was an installed-stack check, not a real V100 execution or an
  Apptainer build.
- No fabricated command output is stored here. The evidence command above is
  what a maintainer records and links from the verification issues when a
  delivery path is exercised.

## Smoke-check evidence

- On-cluster smoke:
  [#231](https://github.com/Freston1605/micra/issues/231) covers building the
  Apptainer image, running `python -m polyx.hpc.check_env` and one short
  training execution on the OCÉANO V100 partition. Status: **pending**; link
  the issue outcome here when it runs.
- Fit, fresh-process resume and re-score:
  [#244](https://github.com/Freston1605/micra/issues/244) covers fit,
  fresh-process resume and re-score on the pinned V100 image. Status:
  **pending**; link the issue outcome here when it runs. The runs are not
  duplicated in this note.

## What is not claimed

- No published release is claimed from merged pins alone.
- No completed accelerator rollout or real V100/Apptainer verification is
  claimed while #231 and #244 are pending.
- The Dependabot baseline disposition stays separate: the repository pins are
  code-patched, which does not prove that every installed environment has been
  replaced.
