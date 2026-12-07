import numpy as np
import tensorflow as tf
from tf_keras.preprocessing.image import ImageDataGenerator
from tf_keras.utils import image_dataset_from_directory
from sklearn.utils.class_weight import compute_class_weight


def get_preprocess_fn(model_name):
    """Returns the architecture-appropriate input preprocessing function."""
    model_name = str(model_name).lower()
    import tf_keras.applications as apps

    if "efficientnet" in model_name:
        return apps.efficientnet.preprocess_input
    if "mobilenetv3" in model_name or "mobilenet_v3" in model_name:
        return apps.mobilenet_v3.preprocess_input
    if "resnet" in model_name:
        return apps.resnet50.preprocess_input
    if "vgg16" in model_name:
        return apps.vgg16.preprocess_input
    if "vgg19" in model_name:
        return apps.vgg19.preprocess_input
    if "densenet" in model_name:
        return apps.densenet.preprocess_input
    return lambda x: x / 255.0


class DataLoader:
    def __init__(self, config):
        self.config = config

    def get_generators(self, model_name="efficientnetb0"):
        """
        Builds artifact-preserving training, validation, and test generators.
        Avoids Gaussian blur/noise which erase subtle GAN and diffusion artifacts.
        """
        try:
            base_prep = get_preprocess_fn(model_name)

            train_datagen = ImageDataGenerator(
                preprocessing_function=base_prep,
                horizontal_flip=True,
                rotation_range=5,
                zoom_range=0.05,
                brightness_range=[0.9, 1.1],
                fill_mode="nearest",
            )
            val_test_datagen = ImageDataGenerator(preprocessing_function=base_prep)

            train_gen = train_datagen.flow_from_directory(
                self.config.TRAIN_DIR,
                target_size=self.config.IMG_SIZE,
                batch_size=self.config.BATCH_SIZE,
                class_mode="binary",
                seed=self.config.SEED,
                shuffle=True,
            )
            valid_gen = val_test_datagen.flow_from_directory(
                self.config.VALID_DIR,
                target_size=self.config.IMG_SIZE,
                batch_size=self.config.BATCH_SIZE,
                class_mode="binary",
                seed=self.config.SEED,
                shuffle=True,
            )
            test_gen = val_test_datagen.flow_from_directory(
                self.config.TEST_DIR,
                target_size=self.config.IMG_SIZE,
                batch_size=self.config.BATCH_SIZE,
                class_mode="binary",
                seed=self.config.SEED,
                shuffle=False,
            )
            return train_gen, valid_gen, test_gen
        except Exception as e:
            raise RuntimeError(f"Error creating data generators: {str(e)}")

    def get_fast_datasets(self, model_name="efficientnetb0"):
        """
        Fast tf.data.Dataset pipeline with prefetching and lightweight flips
        for high-throughput CPU training without destroying synthetic pixel artifacts.
        """
        base_prep = get_preprocess_fn(model_name)
        autotune = tf.data.AUTOTUNE

        train_ds = image_dataset_from_directory(
            self.config.TRAIN_DIR,
            labels="inferred",
            label_mode="binary",
            image_size=self.config.IMG_SIZE,
            batch_size=self.config.BATCH_SIZE,
            shuffle=True,
            seed=self.config.SEED,
        )
        valid_ds = image_dataset_from_directory(
            self.config.VALID_DIR,
            labels="inferred",
            label_mode="binary",
            image_size=self.config.IMG_SIZE,
            batch_size=self.config.BATCH_SIZE,
            shuffle=True,
            seed=self.config.SEED,
        )

        def prep_train(x, y):
            x = tf.image.random_flip_left_right(x)
            x = tf.cast(x, tf.float32)
            x = base_prep(x)
            return x, y

        def prep_eval(x, y):
            x = tf.cast(x, tf.float32)
            x = base_prep(x)
            return x, y

        train_ds = train_ds.map(prep_train, num_parallel_calls=autotune).prefetch(autotune)
        valid_ds = valid_ds.map(prep_eval, num_parallel_calls=autotune).prefetch(autotune)
        return train_ds, valid_ds

    def get_class_weights(self, train_gen):
        """Computes balanced class weights for imbalanced datasets."""
        try:
            classes = train_gen.classes
            unique_classes = np.unique(classes)
            weights = compute_class_weight(
                class_weight="balanced",
                classes=unique_classes,
                y=classes,
            )
            return dict(zip(unique_classes, weights))
        except Exception:
            return {0: 1.0, 1: 1.0}
