# Inputs for the applications

Sections 5.1–5.4 and the A/B experiment simulate their own observations. For Sections 5.5 and 5.6, obtain the inputs separately and arrange them as shown below. Keep the same relative paths when using `--data` to specify another directory.

~~~text
data/
├── hyperspectral/
│   ├── San Diego-I.mat
│   ├── abu-urban-1.mat
│   ├── HYDICE.mat
│   ├── abu-beach-4.mat
│   └── SpecTIR.mat
└── 49_Industry_Portfolios_Wout_Div.csv
~~~

[SHA256SUMS](SHA256SUMS) identifies the exact input files used for the paper. On Linux, run `sha256sum -c SHA256SUMS` in this directory to compare local files with those snapshots. Re-saving a MATLAB file or reformatting a CSV can change its checksum even if the observations are identical.

## Section 5.5

The image collection is described in [Lin et al., Hyperspectral Anomaly Detection via Sparse Representation and Collaborative Representation](https://doi.org/10.1109/JSTARS.2022.3229834). Use one MATLAB file per scene containing a spectral cube named `data` and a binary anomaly mask named `map`. The cube dimensions below are rows × columns × bands. The crop bounds are zero-based Python slices with exclusive stops.

| File | Full cube | Crop rows | Crop columns |
|---|---|---|---|
| San Diego-I.mat | 100 × 100 × 189 | 70:90 | 20:40 |
| abu-urban-1.mat | 100 × 100 × 204 | 25:50 | 25:50 |
| HYDICE.mat | 80 × 100 × 175 | 60:80 | 0:50 |
| abu-beach-4.mat | 100 × 100 × 102 | 65:80 | 0:25 |
| SpecTIR.mat | 180 × 180 × 120 | 135:150 | 105:120 |

The [DFAN-HAD collection](https://github.com/ChengXi-1217/DFAN-HAD/tree/d2a5fdf8f3b7705fbb1f7d9af1992db661482b56/Data) contains matching copies of `HYDICE.mat` and `abu-urban-1.mat`. Its `abu-beach-4.mat` is larger. To match the version used for Figure 5, retain the first 100 rows and 100 columns of both arrays before applying the crop above. For San Diego-I and SpecTIR, use the versions described by Lin et al. with the dimensions shown above.

The regions were chosen around known anomalies. The RX detector fits all pixels in a region, including potential anomalies. The fitting and tuning functions receive only the spectra. The masks are used for AUC evaluation and visualization. Figure 5 uses bands 50, 30 and 10 for the color composite and follows the file order of Table 6.

## Section 5.6

1. Download [49 Industry Portfolios excluding dividends (CSV archive)](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_Wout_Div_CSV.zip) from the [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html).
2. Extract the block labeled **Average Value Weighted Returns -- Monthly**. Keep the industry header and the 476 rows from January 1986 through August 2025, inclusive. Omit the file preamble, section title, blank lines and other blocks.
3. Save this block as `49_Industry_Portfolios_Wout_Div.csv`. The first column contains the month in YYYYMM format. Keep the 49 monthly returns in percent. The script checks the dates and converts the values to decimal units.

Historical values may change in subsequent data releases. Exact replication of the backtest requires the original monthly observations. The original data providers retain their rights to the input datasets.
