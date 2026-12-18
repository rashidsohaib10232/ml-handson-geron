import pandas as pd
import numpy as np
import sklearn
import streamlit as st

import pickle

model  = pickle.load(open('lr_model.pkl','rb'))

st.title("Scikt-Lear linear Regression model ")

tv = st.text_input("Enter TV Sales ")
radio = st.text_input("Enter Radio sales ")
news = st.text_input("Enter newspaper sales ")

if st.button("predict"):
    features = np.array([[tv, radio, news]], dtype=np.float64)
    results = model.predict(features.reshape(1,-1))
    st.write("Predicted...", results[0])