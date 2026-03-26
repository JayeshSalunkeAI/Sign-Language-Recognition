# 01 - Setup On All Machines

This guide is for everyone in the team. Follow it exactly on each machine.

## Goal

Prepare the same project environment on:
- High-end training PC
- Office low-end PC
- Personal Windows laptop (final showcase)

## Before You Start

- You need a GitHub account with access to this repository.
- You must install Git.
- You must install Git LFS.
- You must install Python 3.11.x (recommended: 3.11.9).

## Step 1: Install Git and Git LFS

### Windows

1. Install Git from Git for Windows.
2. Open PowerShell and run:

```powershell
git lfs install
```

### Linux

1. Install Git and Git LFS from package manager.
2. Run:

```bash
git lfs install
```

## Step 2: Clone Repository

```bash
git clone <YOUR_GITHUB_REPO_URL>
cd Sign-Language-Recognition
```

## Step 3: Checkout Stable Tag Or Main

For final demo preparation, always prefer the tagged release:

```bash
git fetch --tags
git checkout v1.0.0-final
```

If tag is not created yet:

```bash
git checkout main
git pull
```

## Step 4: Create And Activate Virtual Environment

### Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

## Step 5: Install Dependencies

Use locked dependencies for reproducibility:

```bash
pip install --upgrade pip
pip install -r requirements-lock.txt
```

If lock install fails for your platform, use fallback:

```bash
pip install -r requirements.txt
```

## Step 6: Pull LFS Files

```bash
git lfs pull
```

## Step 7: Run Preflight Check

Training machine:

```bash
python scripts/release_preflight.py --profile training
```

Office machine:

```bash
python scripts/release_preflight.py --profile office
```

Showcase laptop:

```bash
python scripts/release_preflight.py --profile showcase
```

## Expected Result

You should see "All preflight checks passed".

If it fails, open docs/05_troubleshooting.md and fix the reported item first.
