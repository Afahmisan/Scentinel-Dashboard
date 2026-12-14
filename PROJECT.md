# Scentinel — Project baseline (P0 draft)

Status: proposed foundation, hardware verification pending. This file is identical in both repositories.

## Purpose
Research prototype for smoke-source classification and evaluation of false alarms, using SVM and IoT. Not a certified fire detector or substitute for independent fire protection.

## Architecture
- Firmware: ESP32-C3 SuperMini, five MQ sensors fitted on the E-NOSE 6 MQ V1.0 board (MQ-2, MQ-5, MQ-7, MQ-8, MQ-135), DHT11 temperature/humidity on GPIO 2, dual external ADC, sampling pump relay K1/Q3 (J3 COM/NO, active HIGH) on GPIO 10. PlatformIO + Arduino C++.
- Physical placement per the EasyEDA design: S1 MQ-2 on ADC1 A0 (RL 10k), S2 MQ-5 on ADC1 A1 (RL 200k), S3 MQ-7 on ADC1 A2 (RL 20k), S4 MQ-8 on ADC1 A3 (RL 10k), S6 MQ-135 on ADC2 A1 (RL 10k). S5 is reserved and empty; ADC2 A2/A3 are routed to the J4 spare header. MQ-138 is not fitted.
- ADC supply is 5 V nominal in the design and has not been measured. The ADC channel mapping is design-derived, not physically verified. DHT11 is configured on GPIO 2 and enabled.
- MQ-135 is a monitoring channel only; the SVM feature set uses the four core MQ sensors plus DHT11 temperature and humidity (Variant C: `mq2_mv`, `mq5_mv`, `mq7_mv`, `mq8_mv`, `temperature_c`, `humidity_rh`).
- Socket-to-ADC-channel mapping is NOT verified. The reference values came from a sibling board and are recorded as proposed; S1..S4 must not be assumed to follow ADC channel order. DHT11 on GPIO 2 and the sampling pump relay on GPIO 10 are owner-confirmed.
- Dashboard repository: FastAPI Python backend, scikit-learn, pandas/numpy, joblib, SQLAlchemy + SQLite, React/TypeScript/Vite/Tailwind/Recharts frontend.
- Local Wi-Fi network: device posts telemetry to backend; response includes prediction status and optional explicitly authorized actuator command. Backend exposes REST and WebSocket to browser. Browser never communicates with hardware directly. No cloud or paid service required.
- Serial diagnostics independent of Wi-Fi. Single device MVP. Shared protocol docs/schema versioned identically in both repos. No invented pin mapping, fabricated hardware observations, or production demo data.

## MVP capabilities
Overview; sensor diagnostics (freshness, validity, warm-up, flatline/saturation suspects, baseline and response testing); data collection with operator ground-truth labels; dataset management with session provenance and CSV export; SVM training and evaluation; model registry/manual activation; live inference; alarm decisions; events, settings and supervised actuator tests.

## Modes
IDLE, COLLECT, DETECT, DIAGNOSTIC; TRAINING is independent backend job state, not a device mode. Only one recording session per device; collection labels set by operator, never by predictions. Starting a collection recording turns ON the sampling pump relay (GPIO 10, active HIGH, renewable TTL lease), and stopping recording turns it OFF. Detection requires active compatible model and valid fresh features (including DHT11 temperature and humidity). No model, stale data or incompatible configuration => unavailable/fault, not NORMAL. Fire-alarm physical actuation remains disabled (virtual alarm only). Independent certified fire alarm remains necessary.

## Provisional research scope
Start with normal, dupa, rokok, kayu, kain (five reference classes); kertas, daun, plastik optional later, pending safe experimental procedure and user approval. Source label and risk scenario are separate; do not label a material intrinsically safe or dangerous. No automatic fire-alarm physical actuation until alarm policy is explicitly approved and bench tested. Compare A: MQ-2/5/7; B: A+MQ-8; C: B+temperature/humidity (active default). All classifiers SVM. Record all features even if not used. DHT11 contribution must be evaluated against baseline variants.

## Reference
Pratama, A. & Lelono, D. (2025), IJEIS 15(2), 147–156, doi:10.22146/ijeis.105828. The reference reports SVM with RBF, 80:20, Min-Max scaling, grid search and 93% average class accuracy; its sensor MQ-5/MQ-6 and scaler descriptions are inconsistent. Its realtime matrix has 129/150 correct (86% multiclass accuracy). Scentinel baseline follows MQ-5 per actual hardware and uses MinMaxScaler as an explicit design choice. See uploaded ETS proposal and journal; no claim of achieved Scentinel accuracy.

## P0 gates
Repo access and baseline commit; source references copied locally; shared protocol approved; hardware map measured before powered testing/actuation. P0 document draft alone does not pass P1. No pin guessing or fictitious test results.
