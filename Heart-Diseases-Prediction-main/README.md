# Deep Neural Network Framework for Early Heart Disease Prediction (Real Dataset Ready)

This project is prepared to work with the **UCI Heart Disease (Cleveland)** dataset. The repository includes:
- `src/download_data.py` — script to download and process the UCI dataset into `data/heart_cleveland.csv`.
- `src/train_model.py` — TensorFlow/Keras training script that trains on `data/heart_cleveland.csv` and saves `model/heart_model.h5` and preprocessing pipeline.
- `app.py` — Streamlit app that can use your trained model after running training.
- `data/heart_cleveland_example.csv` — synthetic example shaped like the Cleveland dataset for demo purposes.
- `requirements.txt` — packages needed.

## Important
- The real UCI dataset is **not embedded** due to environment download constraints, but `src/download_data.py` will fetch it from the UCI Machine Learning Repository and save `data/heart_cleveland.csv` when you run it locally.
- The UCI Heart Disease dataset is licensed CC BY 4.0. Please cite the dataset if you publish results:
  Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). Heart Disease [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X

## Quick start (recommended)
1. Create an environment and install requirements:
   ```bash
   pip install -r requirements.txt
   ```
2. (Optional) Download the real dataset:
   ```bash
   python src/download_data.py
   ```
   This will create `data/heart_cleveland.csv`.
3. Train your model:
   ```bash
   python src/train_model.py --data data/heart_cleveland.csv --out_model model/heart_model.h5
   ```
4. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```

## Notes
- Model and demo artifacts are for demonstration only and are **not** clinical-grade.
