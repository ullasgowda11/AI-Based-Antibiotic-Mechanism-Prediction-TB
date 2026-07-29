# External Dataset Benchmarking Report

**Status**: Framework Active & Ready for Independent Public Datasets

## Current Benchmark Context
- **Dataset Evaluated**: Primary Dataset (External Framework Ready)
- **Accuracy**: `97.50%`
- **ROC-AUC**: `0.9706`
- **F1-Score**: `0.8663`

## External Benchmarking Guidelines
To benchmark new independent datasets (e.g. WHO Microscopy Repositories, ZN-stained public sets):
1. Place images into `datasets/external_validation/microscopy/positive/` and `datasets/external_validation/microscopy/negative/`.
2. Run `python backend/test_external_validation.py` or trigger via the Frontend Validation Dashboard.
3. The engine will automatically execute zero-shot external benchmarking and update scores.
