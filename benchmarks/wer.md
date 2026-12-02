# WER и скорость whisper на FLEURS

Данные: `google/fleurs@70bb2e84b976b7e960aa89f1c648e09c59f894dd`, split `test`, 100 фраз на язык, seed 0 (id фраз — в `wer.json`).
Железо: Intel(R) Core(TM) Ultra 7 155H, 16 ядер / 22 потоков, 31.5 ГБ RAM; Windows-11-10.0.26300-SP0.
Whisper: faster-whisper, CPU, int8, 4 потоков, beam 5, VAD, язык задан явно.
Нормализация: lower, ё->е, keep letters/digits/apostrophe, collapse spaces.

| Модель | Язык | Фраз | Аудио, с | Распознавание, с | RTF | WER |
|---|---|---:|---:|---:|---:|---:|
| tiny | ru | 100 | 1121 | 43.5 | 0.039 | 29.6% |
| tiny | en | 100 | 948 | 35.8 | 0.038 | 13.0% |
| base | ru | 100 | 1121 | 71.4 | 0.064 | 20.7% |
| base | en | 100 | 948 | 63.7 | 0.067 | 9.3% |
| small | ru | 100 | 1121 | 197.5 | 0.176 | 9.7% |
| small | en | 100 | 948 | 170.0 | 0.179 | 6.0% |

RTF — время распознавания / длительность аудио (меньше — быстрее).
