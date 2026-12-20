# Environmental Anomaly Detection on ESP32 (AIoT Prototype)

**Course:** CSM13111 – Developing the Artificial Intelligence of Things (2026–2027), University of Helsinki  
**Author:** Federico Cristina  
**Platform:** Wokwi Simulation (ESP32 DevKit v1, DHT22, MQ-2)

## Overview
This repository contains the code and experimental pipeline for an on-device environmental anomaly detection prototype running on an ESP32 microcontroller. Using a quantized INT8 Multi-Layer Perceptron (MLP), the node classifies local conditions into three states (`NORMAL`, `THERMAL/HUMIDITY ANOMALY`, and `GAS/SMOKE HAZARD`) while minimizing cloud communication and power consumption.

## Files in This Repository
- `train_and_quantize.py` – Google Colab / Python script that generates the synthetic dataset, trains the MLP (`Input(5) -> Dense(16) -> Dense(8) -> Dense(3)`), and performs FP32, FP16, and INT8 Post-Training Quantization with TensorFlow Lite.
- `sketch.ino` – ESP32 / Wokwi C++ inference and latency benchmark sketch using the INT8 quantization parameters exported from Colab.
- `README.md` – Project documentation and experimental summary.

## Quantitative Results (Google Colab / TFLite)
| Model Variant | Flash Size (KB) | Accuracy (%) | Macro-F1 | Host Latency (ms) |
| :--- | :--- | :--- | :--- | :--- |
| FP32 Baseline | 3.18 KB | 100.00% | 1.0000 | 0.0100 ms |
| FP16 Quantized | 3.59 KB | 100.00% | 1.0000 | 0.0092 ms |
| INT8 PTQ (Deployed) | 3.45 KB | 100.00% | 1.0000 | 0.0277 ms |

**INT8 Quantization Parameters:** `in_scale=0.003922`, `in_zp=-128`, `out_scale=0.003906`, `out_zp=-128`.
