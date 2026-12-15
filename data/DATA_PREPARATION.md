# Hannover Dataset Preparation

Download the dataset from the official LUIS repository and extract it under `data/raw/`.

## Official experiment facts
- 35 structural states measured over three days.
- Added-mass positions: 40, 60, 80, 100, 120 cm.
- Added masses: 1, 2.5, 5, 10, 25, 50 g.
- One reference state per measurement day.
- Accelerometers at 50, 72, 94, 116 cm.
- Sampling frequency: 600 Hz.
- Five minutes per state.
- Modal-identification windows: 30 s.
- The official ReadMe references `LiveBeamModalData.mat` for identified eigenfrequencies and their standard deviations.

## One-time preparation
Run `python scripts/00_inventory_dataset.py` after extraction. It creates `data/interim/dataset_inventory.json` and prints MAT-file variables and shapes.

Then complete `data/metadata.csv` with:
`file,state_id,day,position_cm,mass_g,is_reference`.

Keeping metadata explicit makes labels auditable and avoids accidental leakage from filename parsing.

If the acceleration measurements are stored in a more complex MAT structure than expected, adjust only `src/data_io.py::load_acceleration_file`. The remainder of the pipeline is independent of raw-file layout.
