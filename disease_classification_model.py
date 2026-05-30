# import libraries
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.preprocessing import LabelEncoder


# loading data

def load_metadata():
    data = pd.read_csv('./data/train.csv')

    print("Dataset Shape:", data.shape)
    print("Disease Classes:", data['label'].unique().tolist())
    print("Rice Varieties:", data['variety'].unique().tolist())

    return data


def show_sample_images(data, path):

    normal = data[data['label'] == 'normal']
    normal = normal[normal['variety'] == 'ADT45']
    five_normals = normal.image_id[:5].values

    dead = data[data['label'] == 'dead_heart']
    dead = dead[dead['variety'] == 'ADT45']
    five_dead = dead.image_id[:5].values

    plt.figure(figsize=(20, 10))
    columns = 5

    for i, image_loc in enumerate(np.concatenate((five_normals, five_dead))):

        plt.subplot(10 // columns + 1, columns, i + 1)

        if i < 5:
            image = plt.imread(path + "normal/" + image_loc)
            plt.title("Normal")
        else:
            image = plt.imread(path + "dead_heart/" + image_loc)
            plt.title("Dead Heart")

        plt.imshow(image)
        plt.axis("off")

    plt.tight_layout()
    plt.show()


# preprocessing the data

def encode_labels(data):

    data['label'] = LabelEncoder().fit_transform(data['label'])
    data['variety'] = LabelEncoder().fit_transform(data['variety'])

    return data


def create_datasets(path, batch_size, img_height, img_width):

    train_ds = tf.keras.utils.image_dataset_from_directory(
        path,
        validation_split=0.2,
        subset="training",
        seed=123,
        image_size=(img_height, img_width),
        batch_size=batch_size
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        path,
        validation_split=0.2,
        subset="validation",
        seed=123,
        image_size=(img_height, img_width),
        batch_size=batch_size
    )

    return train_ds, val_ds


# model

def build_model(num_classes):

    model = tf.keras.Sequential([

        tf.keras.layers.Rescaling(1. / 255),

        tf.keras.layers.Conv2D(32, 3, activation='relu'),
        tf.keras.layers.MaxPooling2D(),

        tf.keras.layers.Conv2D(64, 3, activation='relu'),
        tf.keras.layers.MaxPooling2D(),

        tf.keras.layers.Conv2D(64, 3, activation='relu'),
        tf.keras.layers.MaxPooling2D(),

        tf.keras.layers.Flatten(),

        tf.keras.layers.Dropout(0.25),

        tf.keras.layers.Dense(128, activation='relu'),

        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
        metrics=['accuracy']
    )

    return model


# main function

def main():

    # parameters
    batch_size = 16
    img_height = 224
    img_width = 224

    path = './data/train_images/'

    # load metadata
    data = load_metadata()

    # visualization
    plot_distributions(data)

    # sample images
    show_sample_images(data, path)

    # encode labels
    data = encode_labels(data)

    # create datasets
    train_ds, val_ds = create_datasets(
        path,
        batch_size,
        img_height,
        img_width
    )

    # class names
    class_names = train_ds.class_names
    print("Classes:", class_names)

    # build model
    model = build_model(len(class_names))

    model.summary()

    # train model
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=10
    )


if __name__ == "__main__":
    main()