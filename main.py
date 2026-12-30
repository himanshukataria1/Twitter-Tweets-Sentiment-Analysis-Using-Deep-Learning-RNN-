import streamlit as st
from tensorflow.keras.models import load_model
import pickle
from tensorflow.keras.preprocessing.sequence import pad_sequences
import numpy as np


### Loading the tensorflow model for prediction

model = load_model('model.h5')

with open('tokenizer.pkl','rb') as file:
    tokenizer = pickle.load(file)

st.title('Twitter Tweets Sentiment Analysis')


tweet = st.text_area('Enter the Tweet:')

if st.button('predict') and tweet.strip():
    sequences = tokenizer.texts_to_sequences([tweet])
    sequences = pad_sequences(sequences, padding = 'post', maxlen = 99)

    prediction = model.predict(sequences) ## in prediction we are getting probabilities value for each of the category of the output
    predicted_class = np.argmax(prediction, axis = 1)[0] ## we are not interested in P values but on class to which it belongs

    sentiment_map = {0:'Negative',1:'Neutral',2:'Positive'}
    st.write('Sentiment :', sentiment_map[predicted_class])


