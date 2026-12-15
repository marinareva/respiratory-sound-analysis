
"""Functions for preparing and organizing respiratory sound data."""

from pathlib import Path

import soundfile as sf
from IPython.display import Audio, display
import pandas as pd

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
            "patient_number": patient_number,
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


def play_recording(data_dir: Path = DATA_DIR) -> None:
    """Let the user select and listen to an ICBHI recording."""

    # Find all WAV recordings.
    recordings = sorted(data_dir.rglob("*.wav"))

    if not recordings:
        print("No WAV recordings found.")
        return

    # Extract patient IDs from the recording filenames.
    patient_ids = sorted({
        int(recording.stem.split("_")[0])
        for recording in recordings
        if recording.stem.split("_")[0].isdigit()
    })
    
    if not patient_ids:
        print("No valid patient IDs found in the filenames.")
        return
    
    # Display the available patient ID range.
    print(f"\nAvailable patient IDs: {patient_ids[0]} - {patient_ids[-1]}")

    # Ask the user to select a patient.
    while True:
        choice = input("\nEnter patient ID (or q to quit): ").strip()

        if choice.lower() == "q":
            return

        if choice.isdigit() and int(choice) in patient_ids:
            patient_id = int(choice)
            break

        print("Patient ID not found. Please try again.")

    # Find all recordings belonging to the selected patient.
    patient_recordings = [
        recording for recording in recordings
        if recording.stem.split("_")[0].isdigit()
        and int(recording.stem.split("_")[0]) == patient_id
    ]
    
    print(f"\nRecordings available for patient {patient_id}:")
    for i, recording in enumerate(patient_recordings, start=1):
        print(f"  {i}. {recording.name}")

    # If there is only one recording, select it automatically.
    if len(patient_recordings) == 1:
        sample_index = 0

    else:
        # Ask the user to select one of the patient's recordings.
        while True:
            choice = input(
                f"\nChoose recording (1-{len(patient_recordings)}): "
            ).strip()

            if choice.isdigit():
                sample_index = int(choice) - 1

                if 0 <= sample_index < len(patient_recordings):
                    break

            print(f"Please enter a number between 1 and {len(patient_recordings)}.")

    # Select the recording.
    sample_path = patient_recordings[sample_index]
    
    print(f"\nSelected recording: {sample_path.name}")

    # Load and play the audio.
    audio, sample_rate = sf.read(sample_path)

    print(f"Sample rate: {sample_rate} Hz")
    print(f"Duration: {len(audio) / sample_rate:.2f} seconds")

    display(Audio(audio, rate=sample_rate, normalize=False))
