import pickle, numpy as np, pandas as pd
from tensorflow.keras.models import load_model

def load_artifacts(model_path='model/heart_model.h5', prep_path='model/preprocess.pkl'):
    model = load_model(model_path)
    with open(prep_path, 'rb') as f:
        prep = pickle.load(f)
    return model, prep

def preprocess_input(input_dict, prep):
    df = pd.DataFrame([input_dict])
    for c in prep['numeric_cols']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    for c in prep['cat_cols']:
        df[c] = pd.to_numeric(df[c], errors='coerce').astype(int)
    X_num = prep['scaler'].transform(df[prep['numeric_cols']])
    X_num_df = pd.DataFrame(X_num, columns=prep['numeric_cols'])
    X_cat = df[prep['cat_cols']].astype(int).astype(str)
    X_cat_ohe = pd.get_dummies(X_cat, columns=prep['cat_cols'])
    X_full = pd.concat([X_num_df.reset_index(drop=True), X_cat_ohe.reset_index(drop=True)], axis=1).fillna(0)
    for c in prep['ohe_columns']:
        if c not in X_full.columns:
            X_full[c] = 0
    X_full = X_full[prep['ohe_columns']]
    return X_full.values

def predict_single(input_dict, model, prep):
    x = preprocess_input(input_dict, prep)
    prob = float(model.predict(x)[0,0])
    pred = int(prob >= 0.5)
    return {'prediction': pred, 'probability': prob}
