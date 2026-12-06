# WER и скорость whisper на Common Voice 17.0

Данные: `fsicoli/common_voice_17_0@8262c16bf297c87a9cd88c51997c4758ed7a8ba2`, split `test`, 100 фраз на язык, seed 0 (id фраз — в json рядом).
Железо: Intel(R) Core(TM) Ultra 7 155H, 16 ядер / 22 потоков, 31.5 ГБ RAM; Windows-11-10.0.26300-SP0.
Whisper: faster-whisper, CPU, int8, 4 потоков, beam 5, VAD, язык задан явно.
Нормализация: lower, ё->е, keep letters/digits/apostrophe, collapse spaces.

| Модель | Язык | Фраз | Аудио, с | Распознавание, с | RTF | WER |
|---|---|---:|---:|---:|---:|---:|
| tiny | ru | 100 | 576 | 57.7 | 0.100 | 41.5% |
| tiny | en | 100 | 630 | 49.5 | 0.079 | 35.5% |
| base | ru | 100 | 576 | 81.6 | 0.142 | 31.3% |
| base | en | 100 | 630 | 79.5 | 0.126 | 27.6% |
| small | ru | 100 | 576 | 219.3 | 0.381 | 15.8% |
| small | en | 100 | 630 | 202.0 | 0.320 | 17.5% |

RTF — время распознавания / длительность аудио (меньше — быстрее).
