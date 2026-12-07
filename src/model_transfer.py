import tf_keras as keras
from tf_keras.models import Model
from tf_keras.layers import Input, GlobalAveragePooling2D, BatchNormalization, Dense, Dropout
from tf_keras.optimizers import Adam
from tf_keras.losses import BinaryCrossentropy
import tf_keras.applications as apps


def build_transfer_model(model_name, config, weights="imagenet"):
    """
    Builds a transfer learning model with a frozen base model and calibrated head.
    Supports: efficientnetb0, efficientnetb4, mobilenetv3large, resnet50,
    vgg16, vgg19, densenet121, densenet169, densenet201.
    """
    app_mapping = {
        "efficientnetb0": apps.EfficientNetB0,
        "efficientnetb4": apps.EfficientNetB4,
        "mobilenetv3large": apps.MobileNetV3Large,
        "resnet50": apps.ResNet50,
        "vgg16": apps.VGG16,
        "vgg19": apps.VGG19,
        "densenet121": apps.DenseNet121,
        "densenet169": apps.DenseNet169,
        "densenet201": apps.DenseNet201,
    }

    if model_name not in app_mapping:
        raise ValueError(
            f"Unsupported transfer model: {model_name}. Supported models: {list(app_mapping.keys())}"
        )

    base_class = app_mapping[model_name]
    base_model = base_class(
        weights=weights,
        include_top=False,
        input_shape=(224, 224, 3),
    )
    base_model.trainable = False

    inputs = Input(shape=(224, 224, 3))
    x = base_model(inputs, training=False)
    x = GlobalAveragePooling2D(name="transfer_gap")(x)
    x = BatchNormalization(name="transfer_bn")(x)
    x = Dropout(0.3, name="transfer_dropout_1")(x)
    x = Dense(256, activation="relu", name="transfer_dense_1")(x)
    x = Dropout(0.2, name="transfer_dropout_2")(x)
    outputs = Dense(1, activation="sigmoid", name="transfer_output")(x)

    model = Model(inputs=inputs, outputs=outputs, name=f"Transfer_{model_name}")
    model.compile(
        optimizer=Adam(learning_rate=config.LEARNING_RATE),
        loss=BinaryCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )
    return model


def unfreeze_for_finetuning(model, n_layers, fine_tune_lr):
    """
    Unfreezes the last n_layers of the base model while keeping BatchNormalization
    layers frozen to preserve ImageNet running statistics during fine-tuning.
    """
    base_model = None
    for layer in model.layers:
        if isinstance(layer, keras.Model) or (hasattr(layer, "layers") and len(layer.layers) > 0):
            base_model = layer
            break

    if base_model is None:
        raise ValueError("Could not find the base pretrained model layer structure.")

    base_model.trainable = True
    for layer in base_model.layers:
        layer.trainable = False

    for layer in base_model.layers[-n_layers:]:
        if not isinstance(layer, BatchNormalization):
            layer.trainable = True

    model.compile(
        optimizer=Adam(learning_rate=fine_tune_lr),
        loss=BinaryCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )
    return model
