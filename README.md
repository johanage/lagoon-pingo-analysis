# lagoon-pingo-analysis
Analysis and data processing of the Moskus lagoon pingo across the fjord from Longyearbyen - from field campaign Aug-Sept 2024. In development.

# Data
Flight records, wind and methane concentration measurements have been synchronized and merged into one netCDF file via `merge_datafiles.py`. Time-series converted to .pt-files (pytorch tensors) in `ds2tensor.py`.

## Flight records
Flight records from DJI Matrice 300RTK.

## Altum PT mapping
Multispectral, discrete band and thermal images taken from the Micasense Altum-PT: https://eaglenxt.com/products/sensors/micasense-series/altum-pt/.

## Li-Cor TriSonica Anemometer
3D wind measurments from Li-Cor TriSonica ultrasonic anemometer: https://www.licor.com/products/trisonica/LI-560-sphere.

## Aeris MIRO Stratos closed path gas analyser
Methane dry molar fractions measured with the Aeris MIRO Strato closed path gas analyser: https://aerissensors.com/products/mira-strato/.
