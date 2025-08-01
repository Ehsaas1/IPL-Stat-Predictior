import streamlit as st
import pandas as pd
import pickle
import os

teams = ['Sunrisers Hyderabad', 'Mumbai Indians','Royal Challengers Bangalore',
       'Kolkata Knight Riders', 'Kings XI Punjab','Chennai Super Kings', 
         'Rajasthan Royals','Delhi Capitals']

cities = ['Hyderabad', 'Pune', 'Rajkot', 'Indore', 'Bangalore', 'Mumbai',
       'Kolkata', 'Delhi', 'Chandigarh', 'Kanpur', 'Jaipur', 'Chennai',
       'Cape Town', 'Port Elizabeth', 'Durban', 'Centurion',
       'East London', 'Johannesburg', 'Kimberley', 'Bloemfontein',
       'Ahmedabad', 'Cuttack', 'Nagpur', 'Dharamsala', 'Kochi',
       'Visakhapatnam', 'Raipur', 'Ranchi', 'Abu Dhabi', 'Sharjah',
       'Mohali', 'Bengaluru']




# script_dir = os.path.dirname(os.path.abspath(__file__))

# # Construct the absolute path to the pickle file
# pickle_file_path = os.path.join(script_dir, 'pipe.pkl')

# # Load the model
# with open(pickle_file_path, 'rb') as file:
#     model1 = pickle.load(file)




model1 = pickle.load(open('pipe.pkl','rb'))
st.title("IPL Win Predictor")

col1,col2 = st.columns(2)

with col1:
    batting_team = st.selectbox('Select the batting team',teams)

with col2:
    bowling_team = st.selectbox('Select the bowling team',teams)

city = st.selection('Select host City',sorted(cities))

target = st.number_input('Target')

col3,col4,col5 = st.columns(3)

with col3:
    score = st.number_input('Score')

with col4:
    overs = st.number_input('Over completed')

with col5:
    wickets = st.number_input('Wickets outs')

if st.button('Predict Probability'):
    runs_left = target -score
    balls_left = 120 - (overs*6)
    wicket = 10 - wickets
    crr =score/overs
    rrr=(runs_left*6)/balls_left

    input_df = pd.DataFrame({'batting_team':[batting_team],'bowling_team':[bowling_team],'city':[city],'runs_left':[runs_left],'balls_left':[balls_left],'wickets':[wicket],'total_runs_x':[target],'crr':[crr],'rrr':[rrr]})

    result = model1.predict_proba(input_df)

    loss =result[0][0]
    win = result[0][1]

    st.header(batting_team + " - " + str(round(win*100))+"%") 
    st.header(bowling_team + " - " + str(round(loss*100))+"%") 

    st.header()