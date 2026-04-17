import cv2
import tensorflow as tf
from tensorflow.keras.models import load_model

#Loading Model
model = load_model("C:\\Users\\Quspy_T\\Documents\\Seven Remote\\Outputs\\bestmodel.h5")
classes = ["Agriculture", "Urban","Bareland","Vegetation"]

#Image preparation
img_dir = "C:\\Users\\Quspy_T\\Documents\\Year 4\\RSS\\EarthImagery\\Vegetation\\vege-1.04111564107825 37.02566157079608.jpg"
img_size = 244
img_array = cv2.imread(img_dir,cv2.IMREAD_GRAYSCALE)
new_array = cv2.resize(img_array, (img_size, img_size))
#model.predict([re_array])