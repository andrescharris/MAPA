# MAPA (Python)

**Multiplet-Assisted Peak Alignment (MAPA)** for ¹H NMR-based metabolomics: peaks are aligned
by matching the multiplet profiles of f1 traces from J-resolved (JRES) spectra, overcoming
peak overlap and frequency crossovers.

Python version of the original MATLAB GUI (MAPA_2024_1). Work in progress.

## Features (so far)

- Load JRES data sets: MestReNova `.csv` exports (one file per spectrum) or a MATLAB `.mat` file (jres_data, jres_f1, jres_f2)
- Tilt (with or without interpolation) and symmetrization
- p-JRES projections and mean JRES contour plot
- View panel: pan, box / horizontal / vertical zoom; contour levels with the mouse wheel

## Installation

    pip install -r requirements.txt

## Usage

    python MAPA.py

## Citation

If you use MAPA, please cite:

Charris-Molina, A.; Burdisso, P.; Hoijemberg, P. A.
**Multiplet-Assisted Peak Alignment for ¹H NMR-Based Metabolomics.**
*J. Proteome Res.* **2024**, 23, 430–448.
DOI: [10.1021/acs.jproteome.3c00638](https://doi.org/10.1021/acs.jproteome.3c00638)

## License

MIT. See [LICENSE](LICENSE).