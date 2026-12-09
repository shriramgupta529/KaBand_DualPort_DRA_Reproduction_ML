# Ka-Band Dual-Port DRA — S11 Machine-Learning Materials

## Research paper
**Dual-Port Millimeter-Wave Circularly Polarized Dielectric Resonator Antenna for Ka-Band Satellite-IoT Uplink Systems**

**Manuscript ID:** 11282  
**Journal:** IEEE Latin America Transactions

## Repository purpose
This repository contains the author-supplied S11 dataset and Python machine-learning script provided for the manuscript's computational analysis. The dataset is a CSV export and the script compares regression models for predicting the final numeric column (dB(S(1,1))) from the preceding numeric columns.

## Repository contents
- `Dataset/S11_Plot.csv` — full supplied dataset (313,344 data rows; 11 columns).
- `Python_Code/ML_code_for_S11_Final.py` — supplied Python analysis script.
- `requirements.txt` — Python package dependencies.
- `Documentation/CODE_AVAILABILITY_STATEMENT.pdf` — submission statement template. **Replace the placeholder repository URL with this repository's actual public URL before submitting it to the journal.**

## Dataset columns
- `C1 [mm]`
- `C2 [mm]`
- `H1 [mm]`
- `H2 [mm]`
- `H3 [mm]`
- `R1 [mm]`
- `RR2 [mm]`
- `RR3 [mm]`
- `RR4 [mm]`
- `Freq [GHz]`
- `dB(S(1,1)) []`

The script treats the last numeric column as the target and all preceding numeric columns as input features.

## Software requirements
- Python 3.x
- Packages listed in `requirements.txt`

## How to set up
1. Download or clone this repository.
2. Install dependencies:
   ```bash
   python -m pip install -r requirements.txt
   ```
3. Open `Python_Code/ML_code_for_S11_Final.py`.
4. Set `file_path` to the location of `Dataset/S11_Plot.csv` on your computer.
5. Run the script from your Python environment.

## Important reproducibility notes
The Python file is the supplied research script and is included without changing its modelling logic. Before execution, update its `file_path` setting: it currently contains a machine-specific Windows path (`D:\\pandas\\S11.csv`). It also sets `max_rows = 200_000`; therefore, when run on the full dataset, it randomly samples 200,000 rows (with `random_state=42`) rather than training on all 313,344 rows. Set `max_rows` to a value at least as large as the dataset size if the intention is to process every row.

The script fits `StandardScaler` before the train/test split. This can cause data leakage into the test set. For a rigorous independent evaluation, fit preprocessing only on the training partition (preferably using a scikit-learn `Pipeline`) and rerun the analysis. Also verify model outputs and plots after execution. The repository does not claim that these methodological issues have been independently resolved.

## Output files
The script is designed to write model-comparison tables (CSV, XLSX and LaTeX) and prediction plots to the directory derived from `file_path`.

## Citation
If you use this repository, please cite the associated paper once its final bibliographic details and DOI are available.

## Authors
Shriram Gupta and co-authors.
