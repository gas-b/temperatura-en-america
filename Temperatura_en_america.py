import numpy as np
!pip install streamlit 
import streamlit as st
import pandas as pd
import joblib

st.write(''' # Predicción de Temperatura por Ciudad ''')
st.image("ejemplo_temperatura.jpg", caption="Introduce una ciudad, mes y año para estimar la temperatura")

st.header('Datos de consulta')

def user_input_features():
    city = st.text_input('Ciudad:')
    month = st.number_input('Mes (1-12):', min_value=1, max_value=12, value=1, step=1)
    year = st.number_input('Año:', min_value=1700, max_value=2100, value=2000, step=1)
    data = {'city': city, 'month': month, 'year': year}
    features = pd.DataFrame(data, index=[0])
    return features

df = user_input_features()

model = joblib.load('temp_model.joblib')
le_city = joblib.load('le_city.joblib')
imputer = joblib.load('imputer.joblib')

data_full = pd.read_csv('AmericaTemperaturesByCity2.csv')

data_full['year'] = data_full['year'].astype(int)
data_full['month'] = data_full['month'].astype(int)

st.subheader('Predicción')

if st.button("Calcular temperatura"):
    city = df.iloc[0]['city']
    month = int(df.iloc[0]['month'])
    year = int(df.iloc[0]['year'])

    match = data_full[(data_full['City'].str.lower()==city.lower()) & (data_full['month']==month) & (data_full['year']==year)]

    if len(match)>0 and not pd.isna(match.iloc[0]['AverageTemperature']):
        st.write(f"Registro encontrado. Temperatura estimada: {match.iloc[0]['AverageTemperature']:0.2f} °C")
    else:
        if city.lower() in data_full['City'].str.lower().values:
            city_name = data_full[data_full['City'].str.lower()==city.lower()]['City'].iloc[0]
            city_enc = le_city.transform([city_name])[0]
        else:
            city_enc = -1

        lat_med = data_full[data_full['City'].str.lower()==city.lower()]['Latitude_num'].median() if city.lower() in data_full['City'].str.lower().values else data_full['Latitude_num'].median()
        lon_med = data_full[data_full['City'].str.lower()==city.lower()]['Longitude_num'].median() if city.lower() in data_full['City'].str.lower().values else data_full['Longitude_num'].median()

        entry = pd.DataFrame([{
            'temp': np.nan,
            'AverageTemperatureUncertainty': data_full['AverageTemperatureUncertainty'].median(),
            'year': year,
            'month': month,
            'Latitude_num': lat_med,
            'Longitude_num': lon_med,
            'City_enc': city_enc if city_enc!=-1 else data_full['City_enc'].median() if 'City_enc' in data_full.columns else 0
        }])

        entry_imp = pd.DataFrame(imputer.transform(entry), columns=['temp','AverageTemperatureUncertainty','year','month','Latitude_num','Longitude_num','City_enc'])

        X_pred = entry_imp.drop(columns=['temp'])
        pred = model.predict(X_pred)[0]

        st.write(f"Predicción aproximada: {pred:0.2f} °C")
