# Developed by: Marina Reva

from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def calculate_fft(
    metadata: pd.DataFrame, 
    ena_features: pd.DataFrame = None,
    n_recordings: int = None
    ) -> pd.DataFrame:
    """
    Calculate relative frequency spectrum for every recording.
    The FFT is calculated from the original audio samples.
    Results are stored in ena_features:
        - frequencies_hz
        - magnitude_db
    """
    
     # Validate input 
    if n_recordings is not None:
        if not isinstance(n_recordings, int) or isinstance(n_recordings, bool):
            raise TypeError("n_recordings must be an integer or None.")

        if n_recordings < 1:
            raise ValueError("n_recordings must be greater than zero.")
    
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

        # Check recording identifiers.
        if not ena_features["filename"].equals(metadata["filename"]):
            raise ValueError(
                "ena_features does not correspond to metadata "
                "in the same row order."
            )
            
    if "fft_path" not in ena_features.columns:
        ena_features["fft_path"] = pd.NA

    total_recordings = (
        len(metadata) if n_recordings is None
        else min(n_recordings, len(metadata))
    )

    fft_output_dir = PROJECT_ROOT / "data" / "processed" / "fft"
    fft_output_dir.mkdir(parents=True, exist_ok=True)

    metadata = metadata.iloc[:total_recordings]

    # Calculate the FFT for each recording.
    for i, (_, recording) in enumerate(metadata.iterrows(), start=1):

        file_path = PROJECT_ROOT / Path(recording["file_path"])
        audio, file_sample_rate = sf.read(file_path)
        sample_rate = int(recording["sampling_frequency"])

        # Safeguard
        if file_sample_rate != sample_rate:
            raise ValueError(
                f"Sampling frequency mismatch for {recording['filename']}"
            )
            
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

        output_path = fft_output_dir / f"{recording['filename']}.npz"

        np.savez_compressed(
            output_path,
            frequencies_hz=frequencies,
            magnitude_db=magnitude_db
        )

        ena_features.loc[
            ena_features["filename"] == recording["filename"],
            "fft_path"
        ] = str(output_path.relative_to(PROJECT_ROOT))
       
       
        # Display progress.
        percentage = (i / total_recordings) * 100

        print(
            f"\rCalculating FFT: {i}/{total_recordings} "
            f"recordings ({percentage:.1f}%)",
            end="",
            flush=True
        )

    print()
    print(f"\nFFT calculated for {total_recordings} recordings.")

    return ena_features



def plot_frequency_spectrum(
    ena_features: pd.DataFrame, 
    patient_number: int
    ) -> None:
    """
    Plot already-calculated relative frequency spectrum.
    The frequency axis uses a logarithmic scale.
    Magnitude is displayed in decibels relative to the maximum spectral magnitude.
    """

    # Validate the feature table.
    required_columns = {
        "filename",
        "patient_number",
        "fft_path"
    }
    
    if not isinstance(ena_features, pd.DataFrame):
        raise TypeError("ena_features must be a pandas DataFrame.")

    if not required_columns.issubset(ena_features.columns):
        raise ValueError(
            f"ena_features must contain: {required_columns}"
        )

    # Retrieve recordings belonging to the selected patient.
    patient_recordings = ena_features[
        ena_features["patient_number"] == patient_number
    ]
    
    if patient_recordings.empty:
        raise ValueError(f"Patient not found: {patient_number}")
    
    # Keep only recordings with calculated FFTs.
    patient_recordings = patient_recordings[
        patient_recordings["fft_path"].notna()
    ]

    if patient_recordings.empty:
        raise ValueError(
            f"No FFT data available for patient {patient_number}."
        )

    # Display available recordings.
    print(f"\nRecordings for patient {patient_number}:")
    for i, (_, recording) in enumerate(
        patient_recordings.iterrows(), start=1
    ):
        print(f"{i}. {recording['filename']}")
    
    # Ask the user to select a recording.
    selection = int(input("\nSelect a recording: "))

    if selection < 1 or selection > len(patient_recordings):
        raise ValueError("Invalid recording selection.")

    recording = patient_recordings.iloc[selection - 1]

    # Retrieve the FFT data.
    fft_path = PROJECT_ROOT / Path(recording["fft_path"])

    if not fft_path.is_file():
        raise FileNotFoundError(
            f"FFT file not found: {fft_path}"
        )
    
    with np.load(fft_path) as fft_data:
        frequencies = fft_data["frequencies_hz"]
        magnitude_db = fft_data["magnitude_db"]
    
    # Plot the frequency spectrum.
    fig, ax = plt.subplots(figsize=(13, 5))

    ax.plot(frequencies, magnitude_db, linewidth=0.6)

    ax.set_title(f"Relative Frequency Spectrum: {recording['filename']}")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Relative Magnitude (dB)")

    ax.set_xscale("log")
    ax.set_xlim(frequencies[0], frequencies[-1])

    ax.grid(True, which="both", alpha=0.3)

    plt.show()

