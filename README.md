# DS3000-Project

## Notebooks

```text
DS3000-Project/
|-- notebooks/
|   |-- 01_data_exploration.ipynb
|   |-- 02_logistic_regression.ipynb
|   `-- 03_random_forest.ipynb
|-- data/                 # downloaded locally; not committed
`-- requirements.txt
```

Install the dependencies and choose the resulting Python environment as the
Jupyter kernel:

```sh
pip install -r requirements.txt
```

Run the notebooks in order. `01_data_exploration.ipynb` downloads the Purdue
bundle, extracts the Excel workbook, and saves it under `data/raw/`. The two
model notebooks load that workbook independently. Run `02_logistic_regression.ipynb`
before `03_random_forest.ipynb` to include both models in the final comparison
table; headline metrics are saved under `data/processed/`.

The logistic regression is implemented with NumPy; the random forest and
evaluation utilities use scikit-learn.