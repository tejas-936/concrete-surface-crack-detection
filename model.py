from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import ResNet50
import config

def build_multiscale_resnet(input_shape=(224, 224, 3), num_classes=4):
    base_model = ResNet50(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape
    )
    base_model.trainable = False

    layer_names = [
        'conv2_block3_out',
        'conv3_block4_out',
        'conv4_block6_out',
        'conv5_block3_out'
    ]

    scale_outputs = [base_model.get_layer(name).output for name in layer_names]
    multi_scale_model = Model(inputs=base_model.input, outputs=scale_outputs, name="ResNet_Feature_Extractor")

    inputs = keras.Input(shape=input_shape)
    s1, s2, s3, s4 = multi_scale_model(inputs, training=False)

    processed_scales = []
    for scale in [s1, s2, s3, s4]:
        x = layers.GlobalAveragePooling2D()(scale)
        x = layers.Dense(128, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        processed_scales.append(x)

    merged = layers.Concatenate()(processed_scales)

    x = layers.Dense(512, activation='relu')(merged)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(num_classes, activation='softmax')(x)
    model = keras.Model(inputs=inputs, outputs=outputs, name="MultiScale_Crack_Classifier")

    return model, base_model
