# DS3000-Project

Two questions about the Purdue UAS sighting reports (Sept 2016 to Aug 2019):

1. How does the number of reported sightings change over time?
2. How does distance from the airport relate to whether the pilot took evasive action?

## Notebooks

```text
DS3000-Project/
|-- notebooks/
|   |-- 01_data_exploration.ipynb
|   |-- 02_linear_regression.ipynb
|   `-- 03_random_forest.ipynb
|-- src/
|   `-- evaluation.py
|-- data/                 # downloaded locally, not committed
`-- requirements.txt
```

Install the dependencies and choose the resulting Python environment as the
Jupyter kernel:

```sh
pip install -r requirements.txt
```

Run `01_data_exploration.ipynb` first. It downloads the Purdue bundle,
extracts the Excel workbook, and saves it under `data/raw/`. The model
notebooks load that workbook on their own and can be run in any order.

| Notebook | Question | Model | Library |
| --- | --- | --- | --- |
| 02_linear_regression | 1 (sightings over time) | Linear regression | Manual, NumPy |
| 03_random_forest | 2 (evasive action) | Random forest | scikit-learn |

The shared evaluation functions are in `src/evaluation.py`.
