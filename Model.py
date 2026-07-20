#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd 
import numpy as np 
import re 
import pickle 
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report 
from tensorflow.keras.preprocessing.text import Tokenizer 
from tensorflow.keras.preprocessing.sequence import pad_sequences 
from tensorflow.keras.models import Model 
from tensorflow.keras.layers import (Input,Embedding,Bidirectional,GRU,Dense,
Dropout,Attention,GlobalAveragePooling1D)
from tensorflow.keras.callbacks import EarlyStopping , ModelCheckpoint


# In[2]:


fake = fake = pd.read_csv("Fake.csv")# News was Fake 
true = pd.read_csv("True.csv") # News was Real 


# In[3]:


fake['label'] = 1
true['label'] = 0


# In[4]:


df =  pd.concat([fake,true],axis=0)


# In[5]:


df=df.sample(frac=1,random_state=42) # shuffle rows to balance data in train test split 


# In[6]:


def clean_text(text):
    text = text.lower()
    text = re.sub(r'https\S+',"",text) # To remove https links 
    text = re.sub(r'[^a-zA-Z ]'," ",text ) # to get only alphbets and space 
    text= re.sub(r"\s+"," " , text) # punctuation marks
    return text.strip()


# In[7]:


'    kunal arora     '.strip()


# In[8]:


df['content'] =  df['text']+' '+df['title']


# In[9]:


df['content'] = df['content'].apply(lambda x: clean_text(x))


# # Tokenization 

# In[10]:


max_words = 50000
max_len = 500


# In[11]:


tokenizer= Tokenizer(num_words=max_words , oov_token = '<OOV>')


# In[12]:


tokenizer.fit_on_texts(df['content'])

import os

os.makedirs("models", exist_ok=True)

with open("models/tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)


# In[13]:


len(tokenizer.word_index)


# In[14]:


X =  tokenizer.texts_to_sequences(df['content'])


# In[15]:


X= pad_sequences(
    X,
    maxlen=max_len,
    padding='post',
    truncating='post')
    


# In[16]:


X


# In[17]:


max([max(i) for i in X if len(i)>1])


# In[18]:


y=df['label']


# In[19]:


y


# In[20]:


X


# In[21]:


x_train,x_test,y_train,y_test=train_test_split(X,y,
                                              test_size=0.25,
                                              random_state=42,
                                              stratify=y)


# In[22]:


inputs=Input(
    shape=(max_len,)
)
embedding= Embedding(
    input_dim=max_words,
    output_dim=128
)(inputs)

gru1=Bidirectional(
    GRU(128 ,return_sequences=True))(embedding)

gru2=Bidirectional(
    GRU(64 , return_sequences=True))(gru1)

attention=Attention()(
    [gru2,gru2]
)

pool= GlobalAveragePooling1D()(attention)

dense=Dense(64,activation='relu')(pool)

drop=Dropout(0.3)(dense)

outputs= Dense(1,activation='sigmoid')(drop)

model=Model(inputs,outputs)


# In[23]:


model.compile(optimizer='adam',loss='binary_crossentropy',metrics=['accuracy'])


# In[24]:


model.summary()


# In[25]:


checkpoint =ModelCheckpoint('models/bigru_attention_model.h5',
                           save_best_only=True,
                           monitor='val_accuracy',
                           mode='max')


# In[26]:


earlystopping=EarlyStopping(
    patience=3,
    restore_best_weights=True)


# In[27]:


history=model.fit(x_train,y_train,validation_split=0.2,epochs=2,batch_size=64,
                  callbacks=[checkpoint,earlystopping])
                  


# In[30]:


preds = (
    model.predict(x_test) > 0.5
).astype(int)

print(
    classification_report(
        y_test,
        preds
    )
)


# In[ ]:





# In[ ]:




