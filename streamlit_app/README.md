# Attack Scenario Classifier (Streamlit)

Pages: **Classify**, **Batch prediction**, **Model performance**, **Data explorer**, **About**.

## Run it locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Files
| File / folder | What it is |
|---|---|
| `app.py` | the Streamlit app |
| `utils.py` | cleaning, feature building and the model pipeline (same code as the notebook) |
| `train_model.py` | trains the reference model (configuration B) and creates `model/` and `data/` |
| `model/model.joblib` | the saved pipeline (TF-IDF, chi-square, Random Forest) |
| `data/` | sample records (for "Load example" and the sample file) and category counts |
| `tables/`, `figures/` | exports of the notebook (Section 18.1) shown on the Model performance and Data explorer pages |

## After you run the notebook in Colab
1. Unzip the `results.zip` that the notebook downloads and copy its `tables/` and `figures/` folders here
   (replace the existing ones) so the app shows your own numbers.
2. If you want the saved model to match your own library versions, put `Attack_Dataset.csv` next to
   `train_model.py` and run `python train_model.py`. It rebuilds `model/` and `data/`.
   Keep the `scikit-learn` version in `requirements.txt` equal to the one you trained with.

## Deploy on Streamlit Community Cloud
1. Push this folder to a GitHub repository (`model/model.joblib` is about 16 MB).
2. On https://share.streamlit.io choose **New app**, select the repository, and set the main file to `app.py`.
