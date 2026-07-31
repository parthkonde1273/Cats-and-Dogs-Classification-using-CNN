# -*- coding: utf-8 -*-
"""
Cats and Dogs classification using Kaggle dataset
"""
import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2
import random
import os
import zipfile
with zipfile.ZipFile(r"C:\Users\parth\Downloads\kagglecatsanddogs_5340.zip","r") as zip_ref:
    zip_ref.extractall(r"C:\Users\parth\Downloads\Data")
data_directory =   r"C:\Users\parth\Downloads\Data\PetImages"  
classes = ['cat','dog',]
training_images_and_labels=[]
for cls in classes:
    path = os.path.join(data_directory,cls)
    # print(path)
    #print(os.listdir(path))
    for img in os.listdir(path):
        try:
         image_path = os.path.join(data_directory,cls,img)
         image=cv2.imread(image_path)
         resized_image=cv2.resize(image,(64,64))
         training_images_and_labels.append([resized_image,classes.index(cls)])
         plt.imshow(image)
         break
        except:
            pass
       
random.shuffle(training_images_and_labels)
training_images = []
training_labels = []
for x,y in training_images_and_labels:
    training_images.append(x)
    training_labels.append(y)
training_images = np.array(training_images)    
training_labels = np.array(training_labels)   
test_images = training_images[1800:]
test_labels = training_labels[1800:]
test_images = training_images[:1800]
test_labels = training_labels[:1800]
training_images[0]
training_labels[0]
model = tf.keras.models.Sequential()
model.add(tf.keras.layers.Conv2D(64,kernel_size=(3,3),strides=(1,1),activation='relu',input_shape=(64,64,3)))
model.add(tf.keras.layers.Conv2D(64,kernel_size=(3,3),strides=(1,1),activation='relu'))
model.add(tf.keras.layers.MaxPool2D(pool_size=(3,3),strides=(2,2)))         
model.add(tf.keras.layers.Flatten())
model.add(tf.keras.layers.Dense(128,activation='relu'))    
model.add(tf.keras.layers.Dense(2,activation='softmax')) 
model.compile(loss='sparse_categorical_crossentropy',optimizer='adam',metrics = ['accuracy'])
model.fit(training_images,training_labels,epochs = 15)
test_images[0]
test_labels[0]
test_data = test_images[0].reshape(1,64,64,3)
predict = model.predict(test_data)
predict
np.argmax(predict)
if predict[0,0]>predict[0,1]:
    print('it is a cat')
else:
    print('it is a dog')
    
