# Data

Source: MAGIC Gamma Telescope Dataset (Kaggle, abhinand05/magic-gamma-telescope-dataset).
Monte Carlo simulated detections of gamma particles (signal) and hadrons (background).

## Files

- `telescope_data.csv`: raw file, never modified. 19020 rows, 10 features + `class`.
  The first column has no name; it is only a row number.
- `telescope_clean.csv`: output of `src/clean_data.py`. 18905 rows, 10 features + `class`.
  115 exact duplicate rows removed (all hadron, copies of the same event).

## Class balance (clean data)

- g (gamma): 12332 rows
- h (hadron): 6573 rows

The dataset description states that the number of h events is underestimated
(in real data, h is the majority). Plain accuracy is therefore not meaningful;
the ROC curve should be used to compare classifiers.

## Features and units

| Column   | Meaning                                                          | Unit         |
| -------- | ---------------------------------------------------------------- | ------------ |
| fLength  | major axis of the ellipse                                        | mm           |
| fWidth   | minor axis of the ellipse                                        | mm           |
| fSize    | 10-log of the sum of the content of all pixels                   | log10(#phot) |
| fConc    | sum of the two highest pixels / fSize                            | ratio        |
| fConc1   | highest pixel / fSize                                            | ratio        |
| fAsym    | distance from highest pixel to center, projected onto major axis | mm           |
| fM3Long  | 3rd root of third moment along major axis                        | mm           |
| fM3Trans | 3rd root of third moment along minor axis                        | mm           |
| fAlpha   | angle of major axis with vector to origin                        | deg          |
| fDist    | distance from origin to center of ellipse                        | mm           |
| class    | g = gamma (signal), h = hadron (background)                      | label        |

## Notes

- No missing values.
- Outliers (IQR rule) were counted with `src/outliers.py` but kept: they are physical, and all values lie in valid ranges (fAlpha 0-90, fConc and fConc1 0-1).
- No scaling is done here. Scaling must be fitted on the training set only, after the train/test split.

## Dataset License

The original MAGIC Gamma Telescope dataset is licensed under
Creative Commons Attribution 4.0 International (CC BY 4.0).

Original citation:
Bock, R. (2004). MAGIC Gamma Telescope [Dataset].
UCI Machine Learning Repository.

DOI: 10.24432/C52C8B

The cleaned dataset was created by removing 115 duplicate rows.
The dataset remains subject to its original license.
