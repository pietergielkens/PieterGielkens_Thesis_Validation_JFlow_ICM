

# in cmd type: py "C:\MasterThesis\Brugge\flood_validation\transform_csv.py"

import pandas as pd
import os

input_file = r'C:\MasterThesis\Brugge\flood_validation\flood_validation_T1000_current_2016\diagnostic_points_T1000.csv'
output_file = r'C:\MasterThesis\Brugge\flood_validation\flood_validation_T1000_current_2016\cleaned_diagnostic_points_T1000.xlsx'

def run_conversion():
    try:
        # 1. Load the CSV
        df = pd.read_csv(input_file)

        # 2. Clean the numbers
        float_cols = ['icm_m', 'jflow_m', 'abs_diff_m']
        for col in float_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce').round(6)

        # 3. Export to Excel
        df.to_excel(output_file, index=False, engine='openpyxl')
        print(f"Success! Excel file created at: {output_file}")

    except PermissionError:
        print("ERROR: The Excel file is currently open. Please close it and run the script again.")
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    run_conversion()