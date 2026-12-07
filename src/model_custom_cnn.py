from tf_keras.models import Model
from tf_keras.layers import Input, Conv2D, BatchNormalization, Activation, MaxPooling2D, GlobalAveragePooling2D, Dense, Dropout
from tf_keras.optimizers import Adam

def build_custom_cnn(input_shape=(224, 224, 3)):
    """
    Builds a custom CNN model from scratch using Keras functional API.
    - 6 Convolutional Blocks (Filters: 32, 64, 128, 256, 512, 512)
    - Batch Normalization & Pooling in each block
    - Global Average Pooling -> Dual Dense Layers with Dropout -> Sigmoid Output
    """
    inputs = Input(shape=input_shape)
    x = inputs
    
    # 6 convolutional blocks
    filters_list = [32, 64, 128, 256, 512, 512]
    for i, filters in enumerate(filters_list):
        x = Conv2D(filters, (3, 3), padding='same', name=f'custom_conv_{i+1}')(x)
        x = BatchNormalization(name=f'custom_bn_{i+1}')(x)
        x = Activation('relu', name=f'custom_act_{i+1}')(x)
        x = MaxPooling2D((2, 2), name=f'custom_pool_{i+1}')(x)
        
    # Global pooling
    x = GlobalAveragePooling2D(name='global_avg_pool')(x)
    
    # Classification Head
    x = Dense(512, activation='relu', name='head_dense_1')(x)
    x = Dropout(0.5, name='head_dropout_1')(x)
    x = Dense(256, activation='relu', name='head_dense_2')(x)
    x = Dropout(0.3, name='head_dropout_2')(x)
    outputs = Dense(1, activation='sigmoid', name='output_layer')(x)
    
    # Construct Model
    model = Model(inputs=inputs, outputs=outputs, name='Custom_CNN')
    
    # Compile
    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    return model
