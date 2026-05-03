import joblib
import pandas as pd


model=joblib.load('healthcare_model.pkl')
#2 Create a function that frontend will eventually call

def get_prediction(age,bmi,smoker_text):
    #convert yes or no text from UI to 1/0 for the model
    smoker=1 if smoker_text.lower() =='yes' else 0
    #wrap input in a dataframe so the model recornizes feture names

    input_data=pd.DataFrame([[age,bmi,smoker]],columns=['age','bmi','smoker'])
    prediction=model.predict(input_data)
    return prediction

result=get_prediction(age=30,bmi=25.0,smoker_text='No')
print(f"Step 2 success : The loaded model predicted a premium of Rs {result[0]:.2f}")
