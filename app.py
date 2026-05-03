import streamlit as st
import joblib
import pandas as pd

#load the brain

model=joblib.load('healthcare_model.pkl')

#2Setup the page title
st.set_page_config(page_title="Healthcare Premium predictor")
st.write("Enter details below to estimate your annual insurance premium")

#3 create the ui inputs
col1,col2=st.columns(2)

with col1:
    age=st.slider("Select your age",18,100,30)
    bmi=st.number_input("Enter your BMI ",min_value=10,max_value=50,value=25)

with col2:
    smoker_choice=st.selectbox("Are you a smoker ",["Yes","No"])

#Predict button

if st.button("Calculate Premium"):

    #convert inputs to match model format
    smoker= 1 if smoker_choice == "Yes" else 0
    input_df=pd.DataFrame([[age,bmi,smoker]],columns=['age','bmi','smoker'])
    #Get prediction
    prediction=model.predict(input_df)[0]
    #display result
    st.success(f"Estimate Annual Premium :{prediction:,.2f}")
    st.info("Note: This is The Basic Ml Model estimate based on provided training data")

