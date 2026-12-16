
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

CHEST_LOCATIONS = {
    "Tc": "Trachea",
    "Al": "Anterior left",
    "Ar": "Anterior right",
    "Pl": "Posterior left",
    "Pr": "Posterior right",
    "Ll": "Lateral left",
    "Lr": "Lateral right"
}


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


def _display_recordings(patient_recordings: pd.DataFrame, stereo_view: bool, markings: bool = False) -> None:
    """
    Display the audio player and waveform for each recording.
    Optionally display left and right channels separately, alongisde their mean waveform (defined by 'stereo_view')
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
        print(f"Duration: {duration:.2f} seconds")

        # Display the original audio player.
        display(Audio(audio, rate=sample_rate, normalize=False))

        # Determine whether the recording is stereo.
        is_stereo = audio.ndim == 2 and audio.shape[1] == 2

        # Create the mono/mean waveform.
        if is_stereo:
            waveform = audio.mean(axis=1)
        else:
            waveform = audio

        time = np.arange(len(waveform)) / sample_rate

        # Load annotations if requested.
        if markings:
            annotation_path = (
                PROJECT_ROOT / recording["file_path"]
            ).with_suffix(".txt")

            annotations = load_annotations(annotation_path)

        # Create the figure layout.
        if stereo_view and is_stereo:
            fig = plt.figure(figsize=(13, 7), layout="constrained")

            grid = fig.add_gridspec(
                4, 1,
                height_ratios=[0.12, 1, 1, 0.18]
            )

            # Area 1: Header.
            header_ax = fig.add_subplot(grid[0])

            # Area 2: Separate stereo channels.
            channel_grid = grid[1].subgridspec(1, 2)

            left_ax = fig.add_subplot(channel_grid[0])
            right_ax = fig.add_subplot(channel_grid[1])

            # Area 3: Mean waveform.
            ax = fig.add_subplot(grid[2])

            # Plot the left channel.
            left_ax.plot(time, audio[:, 0], linewidth=0.5)
            left_ax.set_title("Left channel")
            left_ax.set_xlabel("Time (seconds)")
            left_ax.set_ylabel("Amplitude")
            left_ax.set_xlim(0, duration)
            left_ax.grid(True, alpha=0.3)

            # Plot the right channel.
            right_ax.plot(time, audio[:, 1], linewidth=0.5)
            right_ax.set_title("Right channel")
            right_ax.set_xlabel("Time (seconds)")
            right_ax.set_ylabel("Amplitude")
            right_ax.set_xlim(0, duration)
            right_ax.grid(True, alpha=0.3)
            

        else:
            fig = plt.figure(figsize=(13, 4.5), layout="constrained")

            grid = fig.add_gridspec(
                3, 1,
                height_ratios=[0.12, 1, 0.18]
            )

            # Area 1: Header.
            header_ax = fig.add_subplot(grid[0])

            # Area 2: Mono or mean waveform.
            ax = fig.add_subplot(grid[1])

        # Configure the header.
        header_ax.axis("off")
        header_ax.text(
            0.5, 0.5,
            recording["filename"],
            ha="center",
            va="center",
            fontsize=12,
            fontweight="bold"
        )

        # Plot the mono or mean waveform.
        ax.plot(time, waveform, linewidth=0.5)

        if stereo_view and is_stereo:
            ax.set_title("Mean of left and right channels")

        elif stereo_view and not is_stereo:
            ax.set_title("Mono recording (single channel)")

        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("Amplitude")
        ax.set_xlim(0, duration)
        ax.grid(True, alpha=0.3)

        # Add respiratory cycle annotations if requested.
        if markings:

            for _, cycle in annotations.iterrows():

                start = cycle["start_time"]
                end = cycle["end_time"]

                # Mark the beginning and end of the respiratory cycle.
                ax.axvline(
                    start, color="green", linestyle="--",
                    alpha=0.7, ymin=0.5, ymax=1
                )
                ax.axvline(
                    end, color="red", linestyle="--",
                    alpha=0.7, ymin=0, ymax=0.5
                )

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

        # Create the metadata legend.
        chest_location = recording["chest_location"]
        chest_description = CHEST_LOCATIONS.get(
            chest_location, "Unknown location"
        )

        legend_elements = [
            Line2D([], [], color="none",
                   label=f"Patient: {recording['patient_number']}"),
            Line2D([], [], color="none",
                   label=f"Recording index: {recording['recording_index']}"),
            Line2D([], [], color="none",
                   label=f"Chest location: {chest_description} ({chest_location})"),
            Line2D([], [], color="none",
                   label=f"Acquisition mode: {recording['acquisition_mode']}"),
            Line2D([], [], color="none",
                   label=f"Recording equipment: {recording['recording_equipment']}"),
            Line2D([], [], color="none",
                   label=f"Sampling frequency: {sample_rate} Hz")
        ]

        # Add annotation legend entries when markings are enabled.
        if markings:
            legend_elements.extend([
                Line2D([], [], color="none", label="Crackles (C)"),
                Line2D([], [], color="none", label="Wheezes (W)"),
                Line2D([], [], color="green", linestyle="--",
                       label="Cycle beginning"),
                Line2D([], [], color="red", linestyle="--",
                       label="Cycle ending")
            ])

        # Area 4: Metadata and optional annotation legend.
        legend_ax = fig.add_subplot(grid[-1])
        legend_ax.axis("off")

        legend_ax.legend(
            handles=legend_elements,
            loc="center",
            ncol=3,
            frameon=False,
            fontsize=8,
            handlelength=2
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
    
    # Ask the user to select the visualization mode.
    while True:
        choice = input(
            "\nVisualization mode: "
            "(m) Mono or (s) Stereo inspection? "
        ).strip().lower()

        if choice == "m":
            stereo_view = False
            break

        elif choice == "s":
            stereo_view = True
            break

        else:
            print("Please enter 'm' or 's'.")

    # Display the recordings.
    _display_recordings(patient_recordings, stereo_view=stereo_view, markings=markings)

    # Offer annotated view after the initial unmarked view.
    if not markings:

        while True:
            choice = input(
                "\nWould you like to see the same graphs with annotations, "
                "i.e. beginning and end of respiratory cycle and "
                "presence/absence of crackles and wheezes? (y/n): "
            ).strip().lower()

            if choice == "y":
                _display_recordings(patient_recordings, stereo_view=stereo_view, markings=True)
                break

            elif choice == "n":
                print("No annotated graphs will be displayed.")
                break

            else:
                print("Please enter 'y' or 'n'.")


# next