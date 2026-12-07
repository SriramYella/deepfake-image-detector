import tensorflow as tf
import numpy as np
import cv2
import base64
import tf_keras as keras

_grad_model_cache = {}


def generate_gradcam(model, img_array, model_name):
    """
    Generates a Grad-CAM heatmap visualization overlaid on the input image.
    - model: Trained Keras model
    - img_array: Preprocessed image tensor of shape (1, 224, 224, 3)
    - model_name: Name of the model architecture
    """
    try:
        model_name = model_name.lower()
        last_conv_layer_name = None
        
        # 1. Auto-detect last convolutional layer by architecture type
        if "efficientnet" in model_name:
            last_conv_layer_name = 'top_activation'
        elif "mobilenetv3" in model_name or "mobilenet_v3" in model_name:
            last_conv_layer_name = 'Conv_2'
        elif "resnet50" in model_name:
            last_conv_layer_name = 'conv5_block3_out'
        elif "vgg16" in model_name:
            last_conv_layer_name = 'block5_conv3'
        elif "vgg19" in model_name:
            last_conv_layer_name = 'block5_conv4'
        elif "densenet" in model_name:
            last_conv_layer_name = 'relu'
        else:
            # Fallback scan for the last Conv2D layer
            def find_last_conv(m):
                for layer in reversed(m.layers):
                    if hasattr(layer, 'layers') and len(layer.layers) > 0:
                        inner = find_last_conv(layer)
                        if inner:
                            return inner
                    if layer.__class__.__name__ == 'Conv2D':
                        return layer
                return None
            
            conv_layer = find_last_conv(model)
            if conv_layer:
                last_conv_layer_name = conv_layer.name
            else:
                raise ValueError("Could not find a convolutional layer in the model structure.")

        # 2. Extract base model layer if nesting exists
        base_model = None
        for layer in model.layers:
            if hasattr(layer, 'layers') and len(layer.layers) > 0:
                try:
                    layer.get_layer(last_conv_layer_name)
                    base_model = layer
                    break
                except ValueError:
                    pass

        # 3. Run GradientTape trace to capture activation maps and gradients (cached sub-model)
        cache_key = (id(model), last_conv_layer_name)
        if base_model:
            if cache_key not in _grad_model_cache:
                _grad_model_cache[cache_key] = keras.models.Model(
                    inputs=[base_model.input],
                    outputs=[base_model.get_layer(last_conv_layer_name).output, base_model.output]
                )
            grad_model = _grad_model_cache[cache_key]

            with tf.GradientTape() as tape:
                conv_outputs, base_outputs = grad_model(img_array, training=False)
                # Compute forward pass through main model's head layers
                x = base_outputs
                base_idx = model.layers.index(base_model)
                for layer in model.layers[base_idx + 1:]:
                    x = layer(x, training=False)
                predictions = x

            grads = tape.gradient(predictions, conv_outputs)
        else:
            if cache_key not in _grad_model_cache:
                _grad_model_cache[cache_key] = keras.models.Model(
                    inputs=[model.input],
                    outputs=[model.get_layer(last_conv_layer_name).output, model.output]
                )
            grad_model = _grad_model_cache[cache_key]
            with tf.GradientTape() as tape:
                conv_outputs, predictions = grad_model(img_array, training=False)
            grads = tape.gradient(predictions, conv_outputs)

        # 4. Pool gradients and compute weighted activation heatmap
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_outputs = conv_outputs[0]
        
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        
        # Apply ReLU activation and normalize map
        heatmap = tf.maximum(heatmap, 0)
        max_val = tf.math.reduce_max(heatmap)
        if max_val > 0:
            heatmap = heatmap / max_val
            
        heatmap = heatmap.numpy()
        
        # Fallback to zeros if map contains NaN values
        if np.isnan(heatmap).any():
            heatmap = np.zeros((224, 224), dtype=np.float32)

        # 5. Render overlays with OpenCV
        # Reconstruct base image and denormalize range to [0, 255]
        orig_img = img_array[0].copy()
        orig_min, orig_max = np.min(orig_img), np.max(orig_img)
        if orig_min < 0 or orig_max <= 1.0:
            orig_img = (orig_img - orig_min) / (orig_max - orig_min + 1e-8) * 255.0
        orig_img = orig_img.astype(np.uint8)
        
        # Convert RGB to BGR for OpenCV encoding and blending
        orig_img_bgr = cv2.cvtColor(orig_img, cv2.COLOR_RGB2BGR)
        
        # Resize heatmap and apply colormap
        heatmap_resized = cv2.resize(heatmap, (224, 224))
        heatmap_resized = np.uint8(255 * heatmap_resized)
        heatmap_colored = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)
        
        # Alpha overlay (40% opacity heatmap)
        overlaid_img = cv2.addWeighted(orig_img_bgr, 0.6, heatmap_colored, 0.4, 0)
        
        # Base64 encoder helper
        def mat_to_b64(mat):
            _, buffer = cv2.imencode('.png', mat)
            return base64.b64encode(buffer).decode('utf-8')

        prob_val = float(predictions.numpy().squeeze())

        return {
            "original_b64": mat_to_b64(orig_img_bgr),
            "gradcam_b64": mat_to_b64(overlaid_img),
            "prob": prob_val
        }
        
    except Exception as e:
        # Safe fallback dictionary
        return {
            "original_b64": "",
            "gradcam_b64": "",
            "error": f"Failed to generate Grad-CAM: {str(e)}"
        }
