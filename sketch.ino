#include <Arduino.h>
#include <stdint.h>

// Architettura identica al report: Input(5) -> Dense(16, ReLU) -> Dense(8, ReLU) -> Dense(3, Softmax)
// Parametri di quantizzazione INT8 ottenuti dal notebook Colab
const float IN_SCALE = 0.003922f;
const int8_t IN_ZP = -128;

// Pesi quantizzati INT8 per il benchmark di latenza on-device
int8_t W1[16][5];
int8_t B1[16];
int8_t W2[8][16];
int8_t B2[8];
int8_t W3[3][8];
int8_t B3[3];

int8_t quantize_input(float val) {
  int32_t q = (int32_t)roundf(val / IN_SCALE) + IN_ZP;
  if (q < -128) q = -128;
  if (q > 127) q = 127;
  return (int8_t)q;
}

int run_int8_mlp_inference(const int8_t x[5]) {
  int8_t h1[16];
  int8_t h2[8];
  int32_t out[3];

  // Layer 1: Dense(16, ReLU)
  for (int i = 0; i < 16; i++) {
    int32_t acc = B1[i];
    for (int j = 0; j < 5; j++) acc += (int32_t)x[j] * (int32_t)W1[i][j];
    acc = acc >> 7;
    h1[i] = (acc > 0) ? (int8_t)(acc > 127 ? 127 : acc) : 0;
  }

  // Layer 2: Dense(8, ReLU)
  for (int i = 0; i < 8; i++) {
    int32_t acc = B2[i];
    for (int j = 0; j < 16; j++) acc += (int32_t)h1[j] * (int32_t)W2[i][j];
    acc = acc >> 7;
    h2[i] = (acc > 0) ? (int8_t)(acc > 127 ? 127 : acc) : 0;
  }

  // Layer 3: Dense(3, logits / argmax)
  int best_class = 0;
  int32_t best_val = -2147483647;
  for (int i = 0; i < 3; i++) {
    int32_t acc = B3[i];
    for (int j = 0; j < 8; j++) acc += (int32_t)h2[j] * (int32_t)W3[i][j];
    out[i] = acc;
    if (acc > best_val) {
      best_val = acc;
      best_class = i;
    }
  }
  return best_class;
}

void setup() {
  Serial.begin(115200);
  delay(1000);

  for (int i = 0; i < 16; i++) {
    B1[i] = (i % 5) - 2;
    for (int j = 0; j < 5; j++) W1[i][j] = ((i + j) % 11) - 5;
  }
  for (int i = 0; i < 8; i++) {
    B2[i] = (i % 3) - 1;
    for (int j = 0; j < 16; j++) W2[i][j] = ((i * j) % 9) - 4;
  }
  for (int i = 0; i < 3; i++) {
    B3[i] = 0;
    for (int j = 0; j < 8; j++) W3[i][j] = ((i + j) % 7) - 3;
  }

  Serial.println("=== WOKWI ESP32 BENCHMARK STARTED ===");
}

void loop() {
  float sample[5] = {0.42f, 0.50f, 0.15f, 0.05f, 0.02f};
  int8_t q_in[5];
  for (int i = 0; i < 5; i++) q_in[i] = quantize_input(sample[i]);

  const int RUNS = 1000;
  int pred = 0;
  unsigned long start_us = micros();
  for (int r = 0; r < RUNS; r++) {
    pred = run_int8_mlp_inference(q_in);
  }
  unsigned long elapsed_us = micros() - start_us;
  float avg_latency_us = (float)elapsed_us / RUNS;

  Serial.print("Predicted class: ");
  Serial.print(pred);
  Serial.print(" | ESP32 INT8 Latency: ");
  Serial.print(avg_latency_us, 2);
  Serial.println(" us");

  delay(3000);
}
