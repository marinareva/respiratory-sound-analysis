
"""Functions for preparing and organizing respiratory sound data."""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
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
        filename = recording.name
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



def analyse_recording(metadata: pd.DataFrame) -> None:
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

    # Process each recording belonging to the patient.
    for _, recording in patient_recordings.iterrows():

        # Load the audio signal.
        audio, sample_rate = sf.read(
            PROJECT_ROOT / recording["file_path"]
        )

        # Calculate recording duration.
        duration = len(audio) / sample_rate

        # Display recording information.
        print(f"\nRecording: {recording['filename']}")
        print(f"Sample rate: {sample_rate} Hz")
        print(f"Duration: {duration:.2f} seconds")

        # Display the audio player.
        display(Audio(audio, rate=sample_rate, normalize=False))

        # Convert stereo recordings to mono for waveform visualisation.
        if audio.ndim == 2:
            # if stereo, calculate avg of two channels at each time sample
            # simplification for visualization: original recording untouched
            waveform = audio.mean(axis=1)
        else:
            waveform = audio

        # Create the time axis.
        time = np.arange(len(waveform)) / sample_rate

        # Plot the amplitude waveform.
        fig, ax = plt.subplots(figsize=(13, 3))

        ax.plot(time, waveform, linewidth=0.5)

        ax.set_title(recording["filename"])
        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("Amplitude")

        ax.set_xlim(0, duration)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()