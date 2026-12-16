# Respiratory Sound Analysis (MuLu)

A reproducible research project for exploring respiratory audio using the
[ICBHI 2017 Respiratory Sound Database](https://bhichallenge.med.auth.gr/).

The initial goal is to explore respiratory sound recordings, extract and identify relevant acoustic features, and investigate their relatioship with the presence of crackles and wheezes. Based on this analysis, the project will develop a data pipeline and evaluate machine-learning models for classifying respiratory sound events.

> *Research/education only*
> *This project is not a medical device and does not provide clinical diagnoses.*

MuLu, short for *`Music in the Lungs`* is the informal name of this project, reflecting the author's interest in exploring the connections between music production and respiratory sound analysis.

## Dataset

Download the database and accompanying metadata from the official ICBHI challenge website. 
7Extract the original files into:

```
data/raw/icbhi/
```

Keep the original filenames. The directory should contain `.wav` recordings,
their corresponding annotation `.txt` files, and the metadata files supplied
with the dataset.

The original dataset is not included in this repository.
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
