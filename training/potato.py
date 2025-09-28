import tensorflow as tf
from tensorflow.keras import models,layers
import matplotlib.pyplot as plt
from keras import Sequential
import numpy as np
import os

image_size=256
batch_size=32
channels=3 #RGB
epochs=50

#dwnld tf dataset 
dataset=tf.keras.preprocessing.image_dataset_from_directory(
    'image',
    shuffle=True,
    image_size=(image_size, image_size),
    batch_size=batch_size)


#names of the img folders
class_names=dataset.class_names
print(class_names)

print(len(dataset))

plt.figure(figsize=(10,10))
for image_batch, label_batch in dataset.take(1):
    for i in range(12):
        plt.subplot(3, 4, i + 1)
        plt.imshow(image_batch[i].numpy().astype('uint8'))
        plt.title(class_names[label_batch[i]])
        plt.axis('off')
    plt.show()
    print(image_batch[0].shape)


#split our datset
# 80%==training
# 20%==10% validation , 10% testing

train_size=0.8
print(len(dataset)*train_size)

train_ds=dataset.take(54)
print(len(train_ds))

test_ds=dataset.skip(54)
print(len(test_ds))

val_size=0.1
print(len(dataset)*val_size)

val_ds=test_ds.take(6)
print(len(val_ds))


test_ds=test_ds.skip(6)
print(len(test_ds))  #actul test ds


def get_dataset_partitions_tf(ds,train_split=0.8,val_split=0.1,test_split=0.1,shuffle=True,shuffle_size=10000):

    ds_size=len(ds)

    if shuffle:
        ds=ds.shuffle(shuffle_size,seed=12)

    train_size=int(train_split*ds_size)
    val_size=int(val_split*ds_size)

    train_ds=ds.take(train_size)

    val_ds=ds.skip(train_size).take(val_size)
    test_ds=ds.skip(train_size).skip(val_size)

    return train_ds,val_ds,test_ds

train_ds,val_ds,test_ds=get_dataset_partitions_tf(dataset)

print(len(train_ds))
print(len(val_ds))
print((len(test_ds)))


#cache and prefetch
train_ds=train_ds.cache().shuffle(1000).prefetch(buffer_size=tf.data.AUTOTUNE)
val_ds=val_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)
test_ds=test_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)

resizing_and_rescaling = tf.keras.Sequential([
    layers.Resizing(image_size,image_size),
    layers.Rescaling(1.0/255)
])

#data augmentation
data_augmentation=tf.keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.2)
])


from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Input

input_shape = (image_size, image_size, channels)
n_classes = len(class_names)

model = models.Sequential([
    Input(shape=input_shape),   
    resizing_and_rescaling,
    data_augmentation,

    Conv2D(32, (3,3), activation='relu'),
    MaxPooling2D((2,2)),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D((2,2)),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D((2,2)),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D((2,2)),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D((2,2)),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D((2,2)),

    Flatten(),
    Dense(64, activation='relu'),
    Dense(n_classes, activation='softmax')
])


model.summary()

model.compile(optimizer='adam',loss='sparse_categorical_crossentropy',metrics=['accuracy'])
history=model.fit(train_ds,epochs=epochs,batch_size=batch_size,verbose=1,validation_data=val_ds)


scores=model.evaluate(test_ds)

print(history)

print(history.params)

print(history.history.keys())

acc=history.history['accuracy']
val_acc=history.history['val_accuracy']

loss=history.history['loss']
val_loss=history.history['val_loss']

plt.figure(figsize=(8,8))
plt.subplot(1,2,1)
plt.plot(range(epochs),acc,label='Training Accuracy')
plt.plot(range(epochs),val_acc,label='Validation Accuracy')
plt.legend(loc='lower right')
plt.title('Training and Validation Accuracy')

plt.subplot(1,2,2)
plt.plot(range(epochs),loss,label='Training loss')
plt.plot(range(epochs),val_loss,label='Validation loss')
plt.legend(loc='upper right')
plt.title('Training and Validation loss')
plt.show()

for images_batch, labels_batch in test_ds.take(1):
    first_image=images_batch[0].numpy().astype('uint8')
    first_label=labels_batch[0].numpy()

    print('first image to predict')
    plt.imshow(first_image)
    print("actual label:",class_names[first_label])

    batch_prediction=model.predict(images_batch)
    print('predicted label:',class_names[np.argmax(batch_prediction[0])])

def predict(model, img):
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0)

    predictions = model.predict(img_array)
    predicted_class = class_names[np.argmax(predictions[0])]
    confidence = round(100 *(np.max(predictions[0])), 2)
    return predicted_class, confidence

plt.figure(figsize=(10, 10))
for images, labels in test_ds.take(1):
    for i in range(9):
        ax = plt.subplot(3,3,i+1)
        plt.imshow(images[i].numpy().astype("uint8"))

        predicted_class,confidence = predict(model,images[i].numpy())
        actual_class=class_names[labels[i]]

        plt.title(f'Actual:{actual_class},\n predicted:{predicted_class}.\n confidence:{confidence}%')
        plt.axis('off')
plt.show()

model.save('potato_model.h5')