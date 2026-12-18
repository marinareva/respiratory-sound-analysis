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