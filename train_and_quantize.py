import time
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

# Features: [T_norm, RH_norm, gas_norm, dT_norm, dGas_norm]
np.random.seed(42)
N = 3000

X0 = np.random.uniform([0.2, 0.3, 0.0, 0.0, 0.0], [0.55, 0.65, 0.25, 0.2, 0.15], (N//3, 5))
y0 = np.zeros(N//3, dtype=int)

X1 = np.random.uniform([0.6, 0.7, 0.0, 0.3, 0.0], [1.0, 1.0, 0.35, 1.0, 0.25], (N//3, 5))
y1 = np.ones(N//3, dtype=int)

X2 = np.random.uniform([0.2, 0.2, 0.55, 0.0, 0.4], [0.9, 0.9, 1.0, 0.8, 1.0], (N//3, 5))
y2 = np.full(N//3, 2, dtype=int)

X = np.vstack([X0, X1, X2]).astype(np.float32)
y = np.concatenate([y0, y1, y2])
X = np.clip(X + np.random.normal(0, 0.03, X.shape).astype(np.float32), 0.0, 1.0)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(5,)),
    tf.keras.layers.Dense(16, activation='relu'),
    tf.keras.layers.Dense(8, activation='relu'),
    tf.keras.layers.Dense(3, activation='softmax')
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.fit(X_train, y_train, epochs=25, batch_size=32, verbose=0)

def evaluate_tflite(tflite_model, name, is_int8=False):
    interpreter = tf.lite.Interpreter(model_content=tflite_model)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    preds = []
    start = time.perf_counter()
    for i in range(len(X_test)):
        sample = X_test[i:i+1]
        if is_int8:
            scale, zp = input_details['quantization']
            sample = np.round(sample / scale + zp).astype(np.int8)
        interpreter.set_tensor(input_details['index'], sample)
        interpreter.invoke()
        out = interpreter.get_tensor(output_details['index'])
        if is_int8:
            out_scale, out_zp = output_details['quantization']
            out = (out.astype(np.float32) - out_zp) * out_scale
        preds.append(np.argmax(out[0]))
    end = time.perf_counter()

    acc = accuracy_score(y_test, preds) * 100
    f1 = f1_score(y_test, preds, average='macro')
    size_kb = len(tflite_model) / 1024
    latency_ms = ((end - start) / len(X_test)) * 1000
    print(f"{name:16s} | Flash: {size_kb:.2f} KB | Acc: {acc:.2f}% | Macro-F1: {f1:.4f} | Host Latency: {latency_ms:.4f} ms")
    if is_int8:
        in_scale, in_zp = input_details['quantization']
        out_scale, out_zp = output_details['quantization']
        print(f"  -> INT8 params | in_scale={in_scale:.6f}, in_zp={in_zp}, out_scale={out_scale:.6f}, out_zp={out_zp}")

conv_fp32 = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_fp32 = conv_fp32.convert()

conv_fp16 = tf.lite.TFLiteConverter.from_keras_model(model)
conv_fp16.optimizations = [tf.lite.Optimize.DEFAULT]
conv_fp16.target_spec.supported_types = [tf.float16]
tflite_fp16 = conv_fp16.convert()

def representative_data_gen():
    for i in range(500):
        yield [X_train[i:i+1]]

conv_int8 = tf.lite.TFLiteConverter.from_keras_model(model)
conv_int8.optimizations = [tf.lite.Optimize.DEFAULT]
conv_int8.representative_dataset = representative_data_gen
conv_int8.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
conv_int8.inference_input_type = tf.int8
conv_int8.inference_output_type = tf.int8
tflite_int8 = conv_int8.convert()

print("\n=== RESULTS ===")
evaluate_tflite(tflite_fp32, "FP32 Baseline", is_int8=False)
evaluate_tflite(tflite_fp16, "FP16 Quantized", is_int8=False)
evaluate_tflite(tflite_int8, "INT8 PTQ", is_int8=True)
