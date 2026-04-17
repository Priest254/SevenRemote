import os
import PIL
import requests
import shapefile as sf
import geopandas  as gpd
import matplotlib.pyplot as plt

import cv2
import numpy as  np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator ,img_to_array, load_img


# Inputs
# C:/Users/Quspy_T/Documents/Seven Remote/Data/Test Shapefile/test1.shp
# Shapefile directory
# Agriculture Vegetation Urban Bareland
shp_dir = input("Shapefile Directory: ")

# Class ID
ID_list = [
    input("Urban ID: "),
    input("Bareland ID: "),
    input("Vegetation ID: "),
    input("Agriculture ID: ")
    ]

#Read Shapefile
shp_file = gpd.read_file(shp_dir)

#current coordinate system
shp_file.crs

shp_file.plot()

# Enter your Google Maps API Key
api_key = 'AIzaSyCK6qnCVI-HdIfuxXDgugBgpFxL6hbW0yk'

# Loading CNN Model
model = load_model("C:/Users/Quspy_T/Documents/Seven Remote/outputs/models/final0001.h5")

# Initializing classes
classes = ["Agriculture", "Bareland","Urban","Vegetation"]

# initialize list of image directories
dir_list = []

#Extracting Coordinates
coords = shp_file['geometry']
for coord in coords:
    #extract lattitude and longitude of each point
    lat = (str)(coord.y)
    lng = (str)(coord.x)

    # Construct the URL for the Google Maps Static API
    url = 'https://maps.googleapis.com/maps/api/staticmap?center='+lat+','+lng+'&scale=2&zoom=19&size=200x200&maptype=satellite&key='+api_key

    # Make the request to the Google Maps Static API
    response = requests.get(url)
    with open(f"C:/Users/Quspy_T/Documents/Seven Remote/outputs/screens/screenshot{lat} {lng}.jpg", 'wb') as f:
        f.write(response.content)

    #Adding directories to a list
    img_dir = f"C:/Users/Quspy_T/Documents/Seven Remote/outputs/screens/screenshot{lat} {lng}.jpg"
    dir_list.append(img_dir)


G_values = shp_file['GrndTruth']
#Image preparation
for i, image in enumerate(dir_list):
    img_size = 180
    img_array = cv2.imread(image,cv2.IMREAD_COLOR)
    new_array = cv2.resize(img_array, (img_size, img_size))
    new_array = new_array.reshape(-1, img_size,img_size,3)
    predictions = model.predict([new_array])
    print(predictions)
    score = tf.nn.softmax(predictions[0])

    #Updating ground truth values
    if classes[np.argmax(predictions)] == 'Agriculture':
        G_values[i] = ID_list[3]
    elif classes[np.argmax(predictions)] == 'Urban':
        G_values[i] = ID_list[1]
    elif classes[np.argmax(predictions)] == 'Vegetation':
        G_values[i] = ID_list[0]
    else:
        G_values[i] = ID_list[2]

    print(
     "This image most likely belongs to {} with a {:.2f} percent confidence."
    .format(classes[np.argmax(score)], 100 * np.max(score))
    )



# New G_Values
shp_file['GrndTruth'] = G_values

# Creating new shapefile with updated ground truth values
shp_file.to_file("updated.shp")