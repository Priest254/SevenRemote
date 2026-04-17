import os
import shutil
import numpy as np
import tensorflow as tf
import seaborn as sbs
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Conv2D, Flatten, Dense, Dropout, MaxPool2D
from tensorflow.keras.preprocessing.image import ImageDataGenerator ,img_to_array, load_img
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from tensorflow.keras.models import load_model

#ROOT_DIR = "C:\\Users\\Quspy_T\\Documents\\Seven Remote\\Training Data\\EarthImagery"

TRAIN_DIR = "C:\\Users\\Quspy_T\\Documents\\Seven Remote\\Data\\EarthImagery"
dirs = ["train", "test", "valid"]
ROOT_DIR = "./data_dir"

if not os.path.exists(ROOT_DIR):
  for d in dirs:
    os.makedirs(os.path.join(ROOT_DIR,d))

##for dir in os.listdir(TRAIN_DIR):
##  de = os.path.join(ROOT_DIR,"train",dir)
##  os.mkdir(de)
##  for img in np.random.choice(os.listdir(os.path.join(TRAIN_DIR,dir)),int(len(os.listdir(os.path.join(TRAIN_DIR,dir)))*0.7), replace=False):
##    org = os.path.join(TRAIN_DIR, dir, img)
##    dest = os.path.join(de, img)
##    shutil.copyfile(org, dest)
##    os.remove(org)
##
##for dir in os.listdir(TRAIN_DIR):
##  de = os.path.join(ROOT_DIR,"test",dir)
##  os.mkdir(de)
##  for img in np.random.choice(os.listdir(os.path.join(TRAIN_DIR,dir)),int(len(os.listdir(os.path.join(TRAIN_DIR,dir)))*0.5), replace=False):
##    org = os.path.join(TRAIN_DIR, dir, img)
##    dest = os.path.join(de, img)
##    shutil.copyfile(org, dest)
##    os.remove(org)
##
##for dir in os.listdir(TRAIN_DIR):
##  de = os.path.join(ROOT_DIR,"valid",dir)
##  os.mkdir(de)
##  for img in np.random.choice(os.listdir(os.path.join(TRAIN_DIR,dir)),int(len(os.listdir(os.path.join(TRAIN_DIR,dir)))*1), replace=False):
##    org = os.path.join(TRAIN_DIR, dir, img)
##    dest = os.path.join(de, img)
##    shutil.copyfile(org, dest)
##    os.remove(org)



x = []
y = []

for folder in os.listdir(ROOT_DIR):
  d = {"Agriculture": 0, "Urban":0, "Bareland":0, "Vegetation":0}
  class_dir = os.path.join(ROOT_DIR, folder)

  for cls in os.listdir(class_dir):
    images = os.path.join(class_dir, cls)
    d[cls]= len(os.listdir(images))
    y.append(d[cls])
    x.append(f"{folder}_{cls}")

print(x)
print(y)
sbs.set(font_scale=0.5)
sbs.set_style("darkgrid")
plt.figure(figsize=(12,5))
a = sbs.barplot(x=x,y=y, width = 1).set_title("DATA DISTRIBUTION")
plt.show()


imagedatagen = ImageDataGenerator(rescale=1.0/255,
                                  zoom_range=0.4,
                                  rotation_range = 0.3,
                                  vertical_flip = True,
                                  horizontal_flip = True)
train_data = imagedatagen.flow_from_directory(directory="./data_dir/train",
                                              class_mode = "categorical",
                                              target_size =(224,224))



validatagen = ImageDataGenerator(rescale =1.0/255)
valid_data = validatagen.flow_from_directory(directory="./data_dir/valid",
                                              class_mode = "categorical",
                                              target_size =(224,224))


testdatagen = ImageDataGenerator(rescale =1.0/255)
test_data = testdatagen.flow_from_directory(directory="./data_dir/test",
                                              class_mode = "categorical",
                                              target_size =(224,224))

#Build Model
model = Sequential()
model.add(Conv2D(filters =16, kernel_size  = (3,3),activation = "relu",input_shape =(224,224,3)))
model.add(Conv2D(filters =32, kernel_size  = (3,3),activation = "relu"))
model.add(MaxPool2D(pool_size = (2,2)))

model.add(Conv2D(filters =64, kernel_size  = (3,3),activation = "relu"))
model.add(MaxPool2D(pool_size = (2,2)))

model.add(Conv2D(filters =128, kernel_size  = (3,3),activation = "relu"))
model.add(MaxPool2D(pool_size = (2,2)))

model.add(Flatten())

model.add(Dense(64,activation = "relu"))
model.add(Dense(1,activation = "sigmoid"))
model.summary()

model.compile(loss=tf.keras.losses.binary_crossentropy,
              optimizer = "adam",
              metrics = "accuracy")

es = EarlyStopping(monitor = "val_accuracy", min_delta = 0.01, patience = 5, verbose =1)
model_cp = ModelCheckpoint(filepath = "bestmodel.h5", monitor = "val_accuracy",
                           save_best_only =  True,
                           verbose = 1)
histoy = model.fit(train_data,
                   validation_data = valid_data,
                   validation_steps = 4,
                   steps_per_epoch = 4,
                   epochs = 10,
                   verbose = 1,
                   callbacks= [es,model_cp])

model = load_model("C:\\Users\\Quspy_T\\Documents\\Seven Remote\\Python\\bestmodel.h5")

model.evaluate(test_data)

h = histoy.history
h.keys()

plt.plot(h["accuracy"], c ="yellow")
plt.plot(h["val_accuracy"], c= "red")
plt.show()

plt.plot(h["loss"], c ="yellow")
plt.plot(h["val_loss"], c= "red")
plt.show()