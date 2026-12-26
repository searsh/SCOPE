# Inputs for the applications

The application scripts read the six input files below. Keep their names and relative paths if using a separate data directory. Sections 5.1–5.4 simulate their own observations. To check the input files against the original snapshots, run `sha256sum -c SHA256SUMS` in this directory on Linux.

## Section 5.5

Each MATLAB file under `hyperspectral/` contains a reflectance or radiance cube in `data` (rows, columns, bands) and a binary anomaly mask in `map`. The image collection is described in [Lin et al., Hyperspectral Anomaly Detection via Sparse Representation and Collaborative Representation](https://doi.org/10.1109/JSTARS.2022.3229834).

| File | Rows | Columns | Bands |
|---|---:|---:|---:|
| San Diego-I.mat | 70–90 | 20–40 | 189 |
| abu-urban-1.mat | 25–50 | 25–50 | 204 |
| HYDICE.mat | 60–80 | 0–50 | 175 |
| abu-beach-4.mat | 65–80 | 0–25 | 102 |
| SpecTIR.mat | 135–150 | 105–120 | 120 |

The bounds are zero-based Python slices with exclusive stops. The regions were chosen around known anomalies. The RX detector fits all pixels in a region, including potential anomalies. The fitting and tuning functions receive only the spectra. The masks are used for AUC evaluation and visualization. Figure 5 uses bands 50, 30 and 10 for the color composite and follows the file order of Table 6.

## Section 5.6

`49_Industry_Portfolios_Wout_Div.csv` contains the monthly value-weighted returns excluding dividends for the 49 industries in the [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html). The first column is YYYYMM and the other columns are returns in percent. The reader checks for 476 consecutive observations from January 1986 through August 2025 and converts returns to decimal units. Historical values can change in subsequent data releases. Use the snapshot identified in [SHA256SUMS](SHA256SUMS) to reproduce this backtest.

The original data providers retain their rights to the input datasets.
