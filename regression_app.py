import pandas as pd
import numpy as np
import streamlit as st
import pickle
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
import tensorflow as tf

model=tf.keras.models.load_model('model2.h5')

with open('enc.pkl', 'rb') as f:
    enc=pickle.load(f)

with open('ohe.pkl', 'rb') as f:
    ohe=pickle.load(f)

with open('scaler.pkl', 'rb') as f:
    scaler=pickle.load(f)




st.title("Estimated Salary Prediction")

geography=st.selectbox('Geography', ohe.categories_[0])
gender=st.selectbox('Gender', enc.classes_)
age=st.slider('Age',18,92)
balance=st.number_input('Balance', step=1, value=0)
cr_score=st.number_input('Credit Score', step=1, value=0)
tenure=st.number_input('Tenure', step=1, value=0)
num_of_products=st.slider('Num Of Products', 1,4)
has_cr_card=st.selectbox('Has Credit Card', [0, 1])
is_active_member=st.selectbox('Is Active Member', [0, 1])
exited=st.selectbox('Exited', [0,1])

input_data=pd.DataFrame({
    'CreditScore': [cr_score],
    'Gender': [enc.transform([gender])[0]],
    'Age': [age],
    'Tenure': [tenure],
    'Balance': [balance],
    'NumOfProducts': [num_of_products],
    'HasCrCard': [has_cr_card],
    'IsActiveMember': [is_active_member],
    'Exited': [exited]
})


geo=ohe.transform([[geography]])
geo_df=pd.DataFrame(geo, columns=ohe.get_feature_names_out(['Geography']))

input_data=pd.concat([input_data.reset_index(drop=True), geo_df], axis=1)

input_scaled=scaler.transform(input_data)

prediction= model.predict(input_scaled)


st.write(f"Predicted Estimated Salary: {prediction}")