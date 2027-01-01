# Dependabot baseline disposition

This note records the disposition of the Dependabot baseline reviewed for
issue [#203](https://github.com/Freston1605/micra/issues/203). It is separate
from installation and accelerator smoke evidence, which is recorded in
[stack-verification-evidence.md](stack-verification-evidence.md).

## Reviewed baseline

- 134 open alerts were reviewed: 129 entries for 43 distinct Pillow
  advisories and 5 entries for 5 distinct PyTorch advisories.
- Pillow 12.3.0 was the affected image-workflow dependency; torch 2.7.1 was
  the locked training/runtime dependency also selected by the old desktop
  installer path.

## Code and pin disposition

- Pillow was updated to 13.0.0 in
  [#207](https://github.com/Freston1605/micra/pull/207) and retained by
  [#214](https://github.com/Freston1605/micra/pull/214).
- PyTorch was updated to 2.13.0 and torchvision to 0.28.0 in
  [#219](https://github.com/Freston1605/micra/pull/219). The PR records the
  locked setup and offline CUDA 12.6 wheelhouse install, not real V100
  execution.
- [ADR-0011](adr/0011-linux-first-distribution-scope.md) retired the desktop
  ZIP and auto-updater. Supported delivery channels are the locked source
  checkout and the Apptainer image; PyPI publication is deferred.

## Installed-version and smoke-check evidence

- Supported-path installed-version and smoke-check evidence is tracked in
  [stack-verification-evidence.md](stack-verification-evidence.md) and linked
  to [#231](https://github.com/Freston1605/micra/issues/231) (OCÉANO V100
  smoke) and [#244](https://github.com/Freston1605/micra/issues/244) (fit,
  fresh-process resume, and re-score on the pinned V100 image). This note does
  not duplicate or claim that evidence.
- No published release or completed accelerator rollout is claimed from merged
  pins alone.

## Baseline status

The original Dependabot baseline is dispositioned as code-patched in the
repository pins for Pillow and PyTorch. Alert closure on the fork, installed
environment replacement, and on-cluster accelerator verification remain
separate evidence items and are not claimed complete here.
