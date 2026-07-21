from flask import Flask, render_template, request
import cv2
import numpy as np
import tensorflow as tf
import os

app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

model = tf.keras.models.load_model("vit_model.h5")

label_mapping = {
    0: 'No_DR',
    1: 'Mild',
    2: 'Moderate',
    3: 'Severe',
    4: 'Proliferate_DR'
}

def generate_gradcam(model, img_array, layer_name="conv2d_1"):
    grad_model = tf.keras.models.Model(
        model.inputs,
        [model.get_layer(layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_output, preds = grad_model(img_array)
        loss = preds[:, tf.argmax(preds[0])]

    grads = tape.gradient(loss, conv_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_output = conv_output[0]
    heatmap = tf.reduce_sum(tf.multiply(pooled_grads, conv_output), axis=-1)
    heatmap = np.maximum(heatmap, 0)
    heatmap /= np.max(heatmap)

    return heatmap

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "POST":
        file = request.files["image"]
        filename = file.filename

        original_path = os.path.join(UPLOAD_FOLDER, "original_" + filename)
        heatmap_path = os.path.join(UPLOAD_FOLDER, "heatmap_" + filename)
        super_path = os.path.join(UPLOAD_FOLDER, "super_" + filename)

        file.save(original_path)

        image = cv2.imread(original_path)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        img_resized = cv2.resize(image, (224, 224)) / 255.0
        img_array = np.expand_dims(img_resized, axis=0)

        preds = model.predict(img_array)
        class_id = np.argmax(preds)
        class_name = label_mapping[class_id]

        # Grad-CAM
        heatmap = generate_gradcam(model, img_array)
        heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))

        heatmap_color = cv2.applyColorMap(
            np.uint8(255 * heatmap), cv2.COLORMAP_JET
        )
        cv2.imwrite(heatmap_path, heatmap_color)

        superimposed = cv2.addWeighted(image_rgb, 0.6, heatmap_color, 0.4, 0)
        cv2.imwrite(super_path, cv2.cvtColor(superimposed, cv2.COLOR_RGB2BGR))

        return render_template(
            "result.html",
            prediction=class_name,
            original=original_path,
            heatmap=heatmap_path,
            superimposed=super_path
        )

    return render_template("predict.html")

if __name__ == "__main__":
    app.run(debug=True)
