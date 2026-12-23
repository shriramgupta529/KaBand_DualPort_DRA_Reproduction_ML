# Ka-Band Dual-Port DRA — HFSS Simulation Models & S11 Machine-Learning Materials

## Research paper
**Dual-Port Millimeter-Wave Circularly Polarized Dielectric Resonator Antenna for Ka-Band Satellite-IoT Uplink Systems**

**Submission / Manuscript ID:** 11282  
**Journal:** IEEE Latin America Transactions  

**Authors:**  
Shriram Gupta¹, Jayant Kumar Rai², Pinku Ranjan¹, Rakesh Chowdhury¹, and Thai Dinh Nguyen³\*

¹ *Atal Bihari Vajpayee–Indian Institute of Information Technology and Management (ABV-IIITM), Gwalior, Madhya Pradesh, India.*  
² *Faculty of Electronic and Communication Engineering, Government Polytechnic Kanker, Chhattisgarh, India.*  
³ *Faculty of Electrical and Electronic Engineering, Phenikaa School of Engineering, Phenikaa University, Hanoi 12116, Vietnam.*  
\* *Corresponding author.*

## Repository purpose
This repository contains the author-supplied ANSYS HFSS electromagnetic simulation models, the full-wave $S_{11}$ parametric dataset, and the Python machine-learning script provided for the computational analysis of the manuscript. The `.aedt` project files provide the 3D electromagnetic antenna designs, while the CSV dataset and Python script compare regression models for predicting the final numeric column (`dB(S(1,1))`) from the preceding geometrical and frequency input features.

## Repository contents
- `Final_design.aedt` — ANSYS HFSS project file containing the base/single-element circularly polarized DRA design used for design evolution and parametric simulation.
- `two_port_1_final.aedt` — ANSYS HFSS project file containing the proposed dual-port circularly polarized MIMO DRA in the antiparallel coplanar configuration ($20 \times 10\text{ mm}^2$ planar footprint).
- `S11_Plot.csv` — full supplied $S_{11}$ dataset (313,344 data rows; 11 columns).
- `ML_code_for_S11_Final.py` — supplied Python machine-learning regression and model-comparison script.
- `requirements.txt` — Python package dependencies.
- `README.md` — repository documentation.

## Electromagnetic simulation files (`.aedt`)
The antenna designs were modeled and simulated using **ANSYS HFSS 2019 R3**:
- **Dielectric Resonator (DR):** Rogers RO3010 ($\varepsilon_r = 10.2$), cubic elements ($3.6 \times 3.6 \times 3.6\text{ mm}^3$).
- **Substrate:** Rogers RT/Duroid 5880 ($\varepsilon_r = 2.2$, thickness $h = 0.254\text{ mm}$, $\tan\delta = 0.0009$).
- **Operating Band:** Ka-band, 24.6–30.37 GHz (resonant frequency at 27.33 GHz).

Both `.aedt` files can be opened directly in ANSYS Electronics Desktop (HFSS 2019 R3 or a newer compatible version) to inspect the antenna geometry, material assignments, port excitations, boundary conditions, and simulation setups, or to re-run full-wave electromagnetic simulations.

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

The Python script treats the last numeric column (`dB(S(1,1)) []`) as the target variable and all ten preceding numeric columns as input features.

## Software requirements
- **Electromagnetic Simulation:** ANSYS Electronics Desktop (HFSS) 2019 R3 or later.
- **Machine Learning:** Python 3.x (tested with Python 3.12) and the packages listed in `requirements.txt`.

## How to set up and run

### 1. Electromagnetic simulations (ANSYS HFSS)
1. Clone or download this repository.
2. Launch ANSYS Electronics Desktop (HFSS 2019 R3 or newer).
3. Open `Final_design.aedt` or `two_port_1_final.aedt` via **File → Open**.
4. Validate and run the analysis setup (**HFSS → Analyze All**) to reproduce the electromagnetic results (S-parameters, axial ratio, electric-field distributions, radiation patterns, and MIMO metrics).

### 2. Machine-learning analysis (Python)
1. Download or clone this repository.
2. Install dependencies:
   ```bash
   python -m pip install -r requirements.txt
