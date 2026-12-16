
"""Functions for preparing and organizing respiratory sound data."""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import soundfile as sf
from IPython.display import Audio, display


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "icbhi"


def importAudioMetadata(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """
    Import recording metadata from the ICBHI WAV files.
    One row per recording. Eight columns per row with metadata.
    Audio signals are (yet) not loaded into memory.
    """

    # Check whether the dataset directory exists.
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {data_dir.resolve()}"
        )

    # Find all WAV recordings.
    recordings = sorted(data_dir.rglob("*.wav"))
    if not recordings:
        raise FileNotFoundError(
            f"No WAV recordings found in: {data_dir.resolve()}"
        )

    # Create a list to store the metadata.
    metadata = []

    for recording in recordings:
        # Extract information from the filename.
        filename = recording.stem
        patient_number, recording_index, chest_location, acquisition_mode, recording_equipment = (
            recording.stem.split("_")
        )

        # Read WAV metadata without loading the audio signal.
        audio_info = sf.info(recording)

        # Store the information for this recording.
        metadata.append({
            "filename": filename,
            "patient_number": int(patient_number),
            "recording_index": recording_index,
            "chest_location": chest_location,
            "acquisition_mode": acquisition_mode,
            "recording_equipment": recording_equipment,
            "sampling_frequency": audio_info.samplerate,
            "file_path": recording.relative_to(PROJECT_ROOT)  # just location
        })

    # Convert the metadata into a Pandas DataFrame.
    metadata_table = pd.DataFrame(metadata)

    print(f"Successfully imported metadata for {len(metadata_table)} recordings.")

    return metadata_table


def load_annotations(annotation_path: Path) -> pd.DataFrame:
    """
    Load respiratory cycle annotations from a TXT file.
    Each row contains:
    - Start time
    - End time
    - Crackles (0 or 1)
    - Wheezes (0 or 1)
    (presence = 1, absence = 0)
    """

    if not annotation_path.exists():
        raise FileNotFoundError(
            f"Annotation file not found: {annotation_path}"
        )

    annotations = pd.read_csv(
        annotation_path,
        sep=r"\s+",
        header=None,
        names=[
            "start_time",
            "end_time",
            "crackles",
            "wheezes"
        ]
    )

    return annotations


def _display_recordings(patient_recordings: pd.DataFrame, markings: bool = False) -> None:
    """
    Display the audio player and waveform for each recording.
    Optionally include respiratory cycle annotations (defined by 'markings').
    Helper function for `analyse_recording()`.
    """

    for _, recording in patient_recordings.iterrows():

        # Load the audio signal.
        audio, sample_rate = sf.read(
            PROJECT_ROOT / recording["file_path"]
        )

        duration = len(audio) / sample_rate

        print(f"\nRecording: {recording['filename']}")
        print(f"Sample rate: {sample_rate} Hz")
        print(f"Duration: {duration:.2f} seconds")

        # Display the audio player.
        display(Audio(audio, rate=sample_rate, normalize=False))

        # Convert stereo audio to mono for waveform visualisation.
        if audio.ndim == 2:
            waveform = audio.mean(axis=1)
        else:
            waveform = audio

        time = np.arange(len(waveform)) / sample_rate

        # Create the figure layout.
        fig = plt.figure(figsize=(13, 4.5), layout="constrained")

        if markings:
            grid = fig.add_gridspec(
                3, 1,
                height_ratios=[0.12, 1, 0.12]
            )
        else:
            grid = fig.add_gridspec(
                2, 1,
                height_ratios=[0.12, 1]
            )

        # Area 1: Header.
        header_ax = fig.add_subplot(grid[0])
        header_ax.axis("off")
        header_ax.text(
            0.5, 0.5,
            recording["filename"],
            ha="center",
            va="center",
            fontsize=12,
            fontweight="bold"
        )

        # Area 2: Waveform.
        ax = fig.add_subplot(grid[1])

        ax.plot(time, waveform, linewidth=0.5)

        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("Amplitude")
        ax.set_xlim(0, duration)
        ax.grid(True, alpha=0.3)

        # Add respiratory cycle annotations if requested.
        if markings:
                    
            legend_elements = [
                Line2D([], [], color="none", label="Crackles (C)"),
                Line2D([], [], color="none", label="Wheezes (W)"),
                Line2D([], [], color="green", linestyle="--",
                    label="Cycle beginning"),
                Line2D([], [], color="red", linestyle="--",
                    label="Cycle ending")
            ]

            # Area 3: Footer legend.
            legend_ax = fig.add_subplot(grid[2])
            legend_ax.axis("off")

            legend_ax.legend(
                handles=legend_elements,
                loc="center",
                ncol=4,
                frameon=False,
                fontsize=9,
                handlelength=2
            )

            annotation_path = (
                PROJECT_ROOT / recording["file_path"]
            ).with_suffix(".txt")

            annotations = load_annotations(annotation_path)

            for _, cycle in annotations.iterrows():

                start = cycle["start_time"]
                end = cycle["end_time"]

                # Mark the beginning and end of the respiratory cycle.
                ax.axvline(start, color="green", linestyle="--", alpha=0.7, ymin=0.5, ymax=1)
                ax.axvline(end, color="red", linestyle="--", alpha=0.7, ymin=0, ymax=0.5)

                # Describe the events present in this cycle.
                crackles = "Yes" if cycle["crackles"] == 1 else "No"
                wheezes = "Yes" if cycle["wheezes"] == 1 else "No"

                ax.text(
                    (start + end) / 2,
                    0.98,
                    f"C: {crackles}\nW: {wheezes}",
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    va="top",
                    fontsize=8
                )

        plt.show()

def analyse_recording(metadata: pd.DataFrame, markings: bool = False) -> None:
    """
    Display all recordings belonging to a patient.

    Each recording is presented with its metadata, an audio player
    and an amplitude waveform.
    """
    
    if metadata.empty:
        print("The metadata table is empty.")
        return
    
    # Extract the available patient IDs from the metadata table.
    patient_ids = sorted(metadata["patient_number"].unique())

    if not patient_ids:
        print("No patient IDs found in the metadata table.")
        return

    # Display the available patient ID range.
    print(f"\nAvailable patient IDs: {patient_ids[0]} - {patient_ids[-1]}")

    # Ask the user to select a patient.
    while True:
        choice = input("\nEnter patient ID (or q to quit): ").strip()

        if choice.lower() == "q":
            return

        if choice.isdigit() and int(choice) in patient_ids:
            patient_number = int(choice)
            break

        print("Patient ID not found. Please try again.")


    # Select all recordings belonging to the specified patient.
    patient_recordings = metadata[
        metadata["patient_number"] == patient_number
    ]

    # Check whether recordings are available for this patient.
    if patient_recordings.empty:
        print(f"No recordings found for patient {patient_number}.")
        return

    print(f"\nPatient {patient_number}")
    print(f"Number of recordings: {len(patient_recordings)}")

    # Display the recordings.
    _display_recordings(patient_recordings, markings=markings)

    # Offer annotated view after the initial unmarked view.
    if not markings:

        while True:
            choice = input(
                "\nWould you like to see the same graphs with annotations, "
                "i.e. beginning and end of respiratory cycle and "
                "presence/absence of crackles and wheezes? (y/n): "
            ).strip().lower()

            if choice == "y":
                _display_recordings(patient_recordings, markings=True)
                break

            elif choice == "n":
                print("No annotated graphs will be displayed.")
                break

            else:
                print("Please enter 'y' or 'n'.")


# next