import pandas as pd
import numpy as np
import tensorflow as tf
import streamlit as st
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
import pickle

model=tf.keras.models.load_model('model.h5')

with open('label_enc_gender.pkl', 'rb') as f:
    label_enc_gender=pickle.load(f)

with open('ohe_geo.pkl', 'rb') as f:
    ohe_geo=pickle.load(f)

with open('scaler.pkl', 'rb') as f:
    scaler=pickle.load(f)



st.title('Customer Chrun Classifier')


geography=st.selectbox('Geography', ohe_geo.categories_[0])
gender=st.selectbox('Gender', label_enc_gender.classes_)
age=st.slider('Age', 18, 92)
balance=st.number_input('Balance', step=1, value=0)
credit_score=st.number_input('CreditScore', step=1, value=0)
estimated_salary=st.number_input('EstimatedSalary', step=1, value=0)
tenure=st.slider('Tenure', 0,10)
num_of_products=st.slider('NumOfProducts', 1,4)
has_cr_card=st.selectbox('HasCrCard', [0, 1])
is_active_member=st.selectbox('IsActiveMember', [0, 1])


input_data=pd.DataFrame({
    'CreditScore': [credit_score],
    'Gender': [label_enc_gender.transform([gender])[0]],
    'Age': [age],
    'Tenure': [tenure],
    'Balance': [balance],
    'NumOfProducts': [num_of_products],
    'HasCrCard': [has_cr_card],
    'IsActiveMember': [is_active_member],
    'EstimatedSalary': [estimated_salary]
    })


geo=ohe_geo.transform([[geography]])
geo_df=pd.DataFrame(geo, columns=ohe_geo.get_feature_names_out(['Geography']))

input_data= pd.concat([input_data.reset_index(drop=True), geo_df], axis=1)

scaled_input_data=scaler.transform(input_data)

prediction=model.predict(scaled_input_data)
prediction_proba = prediction[0][0]

st.write(f"Churn Probability : {prediction_proba:.2f}")

if prediction[0][0] > 0.5:
    st.write("The customer is likely to churn.")
else:
    st.write("The customer is not likely to churn.")

