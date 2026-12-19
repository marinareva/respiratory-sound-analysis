# Developed by: Marina Reva

from pathlib import Path

from pathlib import Path
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def save_feature_table(
    dataframe: pd.DataFrame, 
    file_path: Path
        )-> None:
    
    file_path.parent.mkdir(parents=True, exist_ok=True)

    dataframe.to_csv(file_path, index=False)

    file_size = file_path.stat().st_size / 1024

    print(f"{file_path.stem} saved to: {file_path}")
    print(f"File size: {file_size:.2f} KB")