# Respiratory Sound Analysis

A reproducible research project for exploring respiratory audio using the
[ICBHI 2017 Respiratory Sound Database](https://bhichallenge.med.auth.gr/).

The initial goal is to inspect the recordings and annotations, visualize
waveforms and spectrograms, and build a reliable data pipeline before training
any machine-learning models.

> Research/education only. 
> This project is not a medical device and does not provide clinical diagnoses.

## Dataset

Download the database and accompanying metadata from the official ICBHI
challenge website. Extract the original files into:

```text
data/raw/icbhi/
```

Keep the original filenames. The directory should contain the `.wav` recordings,
their corresponding annotation `.txt` files, and the metadata files supplied
with the dataset. The inspection script searches recursively, so subfolders
are also acceptable.

The original dataset is not uploaded to Git! It is not included in this repository.
Review and comply with the dataset's current terms and cite the original dataset
paper when publishing work based on it.

## Getting started

There are two ways to set up and run this project:

- **Docker:** Runs the project inside an isolated container with its own Python environment and dependencies. This helps ensure consistent behaviour across different machines.
- **Local Python environment:** Runs the project directly on your computer using a Python virtual environment (`venv`). This avoids Docker but requires Python and any necessary system dependencies to be installed locally.

## Quick start (Docker)

Requirements: Docker Engine/Desktop with the Compose plugin.

```bash
git clone <your-repository-url>
cd respiratory-sound-analysis

# Build the image
docker compose build

# Start JupyterLab
docker compose up
```

Open the URL printed by JupyterLab in the terminal. The project directory is
mounted into the container, so notebooks and outputs persist on your machine.

To inspect the dataset from the command line:

```bash
docker compose run --rm app python -m respiratory_sound_analysis.inspect_dataset
```

To stop JupyterLab, press `Ctrl+C`, then run:

```bash
docker compose down
```

## Quick start (local Python)

Python 3.11 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
python -m respiratory_sound_analysis.inspect_dataset
```

## First milestone

- [ ] Download and place ICBHI files in `data/raw/icbhi/`
- [ ] Verify recordings have matching annotation files
- [ ] Inspect sample rates, durations and channel counts
- [ ] Visualize a recording and its respiratory-cycle annotations
- [ ] Summarize class counts before deciding on preprocessing

## Research hygiene

- Split data by **patient**, not by respiratory cycle or recording, when creating
  validation partitions.
- Keep the official challenge split available for comparison.
- Report class imbalance and per-class metrics, not accuracy alone.
- Distinguish acoustic event classification (crackles/wheezes) from diagnosis
  prediction. Do not describe model outputs as clinical diagnoses.

## Citation

Please cite the original ICBHI database paper and follow the citation guidance
on the official challenge website.
