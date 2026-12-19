# Developed by: Marina Reva

from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def analyse_frequency_spectrum(metadata: pd.DataFrame) -> None:
    """
    Display the relative frequency spectrum of a selected recording.

    The FFT is calculated from the original audio samples.
    Only the positive-frequency components are displayed,
    excluding the zero-frequency (DC) component.
    """

    # Ask for a patient ID.
    patient_id = int(input("Enter patient ID: "))

    # Select recordings belonging to the chosen patient.
    patient_recordings = (
        metadata[metadata["patient_number"] == patient_id]
        .sort_values("filename")
        .reset_index(drop=True)
    )

    if patient_recordings.empty:
        print(f"No recordings found for patient {patient_id}.")
        return

    # Display the available recordings.
    print(f"\nRecordings available for patient {patient_id}:")

    for index, recording in patient_recordings.iterrows():
        print(f"{index + 1}. {recording['filename']}")

    # Ask the user to select a recording.
    selection = int(input("\nSelect a recording number: "))

    if selection < 1 or selection > len(patient_recordings):
        print("Invalid recording selection.")
        return

    recording = patient_recordings.iloc[selection - 1]

    # Load the original audio samples.
    # Use the sampling frequency stored in the metadata (checks if match for safety)
    file_path = PROJECT_ROOT / recording["file_path"]
    audio, file_sample_rate = sf.read(file_path)
    sample_rate = int(recording["sampling_frequency"])
    if file_sample_rate != sample_rate:
        raise ValueError(
            "Sampling frequency in metadata does not match the WAV file."
        )

    # Calculate the FFT and its magnitude spectrum. 
    # Construct the frequency axis.
    fft_values = np.fft.rfft(audio)
    
    magnitude = np.abs(fft_values)
    frequencies = np.fft.rfftfreq(
        len(audio),
        d=1 / sample_rate
    )
    # Exclude the zero-frequency (DC) component.
    frequencies = frequencies[1:]
    magnitude = magnitude[1:]

    # Normalize the magnitude spectrum for visualization.
    max_magnitude = np.max(magnitude)

    if max_magnitude == 0:
        print("The recording has no non-zero frequency components.")
        return

    relative_magnitude = magnitude / max_magnitude

    # Display the relative frequency spectrum.
    plt.figure(figsize=(13, 5))

    plt.plot(frequencies, relative_magnitude, linewidth=0.6)

    plt.title(f"Relative Frequency Spectrum: {recording['filename']}")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Relative Magnitude")
    plt.xlim(0, sample_rate / 2)
    plt.ylim(0, 1.05)
    plt.grid(True, alpha=0.3)

    plt.show()
    
    


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def calculate_fft(metadata: pd.DataFrame, ena_features: pd.DataFrame = None) -> pd.DataFrame:
    """
    Calculate relative frequency spectrum for every recording.
    The FFT is calculated from the original audio samples.
    Results are stored in ena_features:
        - frequencies_hz
        - magnitude_db
    """

    # Validate the input tables.
    if not isinstance(metadata, pd.DataFrame):
        raise TypeError("metadata must be a pandas DataFrame.")

    required_columns = {
        "filename",
        "file_path",
        "sampling_frequency"
    }

    # Maintain check for reproduceability in case of changes in previous stages
    if not required_columns.issubset(metadata.columns):
        raise ValueError(
            f"metadata must contain: {required_columns}"
        )

    # Create the feature table if it does not exist.
    if ena_features is None:
        ena_features = metadata[[
            "filename",
            "patient_number"
        ]].copy()

        print("Feature table 'ena_features' created.")

    else:
        # Ensure that all required columns exist.
        required_columns = [
            "filename",
            "patient_number"
        ]

        for column in required_columns:
            if column not in ena_features.columns:
                ena_features[column] = metadata[column].values

        # Check that the recording identifiers match.
        if not ena_features["filename"].equals(metadata["filename"]):
            raise ValueError(
                "ena_features does not correspond to metadata "
                "in the same row order."
            )

    frequencies_list = []
    magnitudes_list = []
    total_recordings = len(metadata)
    batch_size = 50
    

    # Calculate the FFT for each recording.
    for i, (_, recording) in enumerate(metadata.iterrows(), start=1):

        file_path = PROJECT_ROOT / Path(recording["file_path"])
        audio, file_sample_rate = sf.read(file_path)
        sample_rate = int(recording["sampling_frequency"])

        # Calculate the FFT.
        fft_values = np.fft.rfft(audio)
        magnitude = np.abs(fft_values)

        # Construct the frequency axis.
        frequencies = np.fft.rfftfreq(
            len(audio),
            d=1 / sample_rate
        )

        # Exclude the zero-frequency (DC) component.
        frequencies = frequencies[1:]
        magnitude = magnitude[1:]

        # Normalize the magnitude spectrum.
        max_magnitude = np.max(magnitude)

        if max_magnitude == 0:
            relative_magnitude = np.zeros_like(magnitude)
        else:
            relative_magnitude = magnitude / max_magnitude

        # Convert relative magnitudes into decibels.
        magnitude_db = 20 * np.log10(
            np.maximum(relative_magnitude, 1e-12)
        )

        frequencies_list.append(frequencies)
        magnitudes_list.append(magnitude_db)
        
        # Store results every 50 recordings or at the end.
        if i % batch_size == 0 or i == total_recordings:

            start_index = i - len(frequencies_list)
            end_index = i

            ena_features.loc[
                start_index:end_index - 1, "frequencies_hz"
            ] = frequencies_list

            ena_features.loc[
                start_index:end_index - 1, "magnitude_db"
            ] = magnitudes_list

            # Clear temporary lists.
            frequencies_list.clear()
            magnitudes_list.clear()
        
        # Display progress.
        percentage = (i / total_recordings) * 100

        print(
            f"\rCalculating FFT: {i}/{total_recordings} "
            f"recordings ({percentage:.1f}%)",
            end="",
            flush=True
        )

    print()

    print(f"\nFFT calculated for {len(ena_features)} recordings.")

    return ena_features



def plot_frequency_spectrum(ena_features: pd.DataFrame, filename: str) -> None:
    """
    Plot already-calculated relative frequency spectrum.
    The frequency axis uses a logarithmic scale.
    Magnitude is displayed in decibels relative to the maximum spectral magnitude.
    """

    # Validate the feature table.
    required_columns = {
        "filename",
        "frequencies_hz",
        "magnitude_db"
    }

    if not isinstance(ena_features, pd.DataFrame):
        raise TypeError("ena_features must be a pandas DataFrame.")

    if not required_columns.issubset(ena_features.columns):
        raise ValueError(
            f"ena_features must contain: {required_columns}"
        )

    # Retrieve the selected recording.
    selected = ena_features[
        ena_features["filename"] == filename
    ]

    if selected.empty:
        raise ValueError(f"Recording not found: {filename}")

    if len(selected) > 1:
        raise ValueError(f"Duplicate filename: {filename}")

    recording = selected.iloc[0]

    frequencies = recording["frequencies_hz"]
    magnitude_db = recording["magnitude_db"]

    # Plot the frequency spectrum.
    fig, ax = plt.subplots(figsize=(13, 5))

    ax.plot(frequencies, magnitude_db, linewidth=0.6)

    ax.set_title(f"Relative Frequency Spectrum: {filename}")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Relative Magnitude (dB)")

    ax.set_xscale("log")
    ax.set_xlim(frequencies[0], frequencies[-1])

    ax.grid(True, which="both", alpha=0.3)

    plt.show()

