# 03 - Publish Release And Transfer Between Systems

This guide explains GitHub-only transfer for code, model, and dataset packages.

## Transfer Strategy

- Code and docs: normal git commits.
- Final model files: Git LFS in artifacts/releases.
- Full dataset: GitHub Release assets as split archives.

## Step 1: Make Dataset Package (Training Machine)

Create compressed parts (example with zip split):

```bash
cd Data
zip -r -s 1900m isl_cslrt_dataset.zip ISL_CSLRT_Corpus
```

This creates multiple files under Data:
- isl_cslrt_dataset.z01
- isl_cslrt_dataset.z02
- ...
- isl_cslrt_dataset.zip

Generate checksum file:

```bash
cd Data
sha256sum isl_cslrt_dataset.z* isl_cslrt_dataset.zip > isl_cslrt_dataset.sha256
```

## Step 2: Create GitHub Release

From GitHub web UI:

1. Open repository Releases page.
2. Click "Draft a new release".
3. Choose tag v1.0.0-final.
4. Title: "Sign Language Recognition v1.0.0 Final".
5. Add release notes:
   - training split settings
   - top-1 accuracy and macro-F1
   - benchmark FPS and latency
6. Upload assets:
   - artifacts/releases/deep_cnn_lstm_best_v1.0.0.pt
   - artifacts/releases/deep_cnn_lstm_best_v1.0.0_fp16.ts
   - artifacts/releases/deep_cnn_lstm_best_v1.0.0_fp16.meta.json
   - results/eval/signer_final/metrics.json
   - results/live_benchmark_final.json
   - Data/isl_cslrt_dataset.z* and Data/isl_cslrt_dataset.zip
   - Data/isl_cslrt_dataset.sha256

## Step 3: Restore Dataset On Another Machine

1. Download all dataset parts from GitHub Release.
2. Put all parts in the same folder.
3. Verify checksums:

```bash
sha256sum -c isl_cslrt_dataset.sha256
```

4. Extract archive:

```bash
unzip isl_cslrt_dataset.zip
```

5. Move extracted folder into project Data directory so final path is:

Data/ISL_CSLRT_Corpus

## Step 4: Pull Code And LFS Models On Other Machine

```bash
git fetch --tags
git checkout v1.0.0-final
git lfs pull
```

## Step 5: Validate Machine State

Office machine:

```bash
python scripts/release_preflight.py --profile office
```

Showcase laptop:

```bash
python scripts/release_preflight.py --profile showcase
```

## Rules For Team (Important)

- Do not commit Data directory to git.
- Do not commit intermediate checkpoints from artifacts/deep.
- Commit only final files under artifacts/releases.
- Every examiner build must have a tag and release manifest update.
