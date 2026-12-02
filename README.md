# WhisperLLM — голосовой ассистент

Приложение принимает аудиозапись, транскрибирует её с тайм-кодами (faster-whisper) и отвечает
на вопросы по транскрипту через LLM: «Что говорилось на 12:30?», «Что говорили про погоду?».
Фрагмент с ответом можно прослушать в веб-интерфейсе.

> Статус: каркас проекта. Транскрипция, LLM, API и UI ещё не реализованы.

## Быстрый старт (разработка)

```bash
uv sync
uv run pre-commit install
uv run voice --help
uv run pytest
```

Настройки — через переменные окружения, см. [.env.example](.env.example).

## Проверки

```bash
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run pytest -m "not slow" --cov
```

## Структура

```
src/voice/
  audio/       конвертация (ffmpeg), VAD, параллельная транскрипция
  transcript/  SQLite + полнотекстовый поиск, экспорт SRT/VTT/Markdown
  llm/         вопросы-ответы с тайм-кодами, конспект, список задач
  api/         FastAPI
  ui/          Gradio
  cli.py       командная строка
  config.py    настройки из окружения
  log.py       JSON-логи
```

## TODO для README

- схема архитектуры и обоснование решений;
- запуск одной командой (`docker compose up`);
- таблица WER / скорость для tiny / base / small;
- известные ограничения.
