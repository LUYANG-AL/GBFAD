# GBFAD
Granular Ball-based Fuzzy Neighborhood Anomaly Detection

### Algorithm Info
Fully deterministic algorithm, no random operations, no random seed needed.

### Environment
Python >= 3.7
- numpy == 1.21.0
- scipy == 1.7.0
- scikit-learn == 1.0.2

Install: `pip install numpy==1.21.0
                      scipy==1.7.0
                      scikit-learn==1.0.2`

### Files
- GBFAD.py: Main code
- GB.py: Granular ball module (must be in the same folder)
- requirements.txt: Dependencies

### How to Use
1. Add your dataset loading code in the main function.
2. Adjust `k` (2~60) and normalized feature columns.
3. Run: `python GBFAD.py`

### Output
AUC-ROC & Running Time
