# Выбор CORE

LiteRT и OpenAI CORE могут работать одновременно. По умолчанию они слушают
разные Unix sockets:

```text
/run/cat-agent/litert.sock
/run/cat-agent/openai.sock
```

Оба CORE используют общий Task SYSTEM и не создают отдельных копий реестра
TASK, таймеров или очереди запусков.

## Автоматический выбор

Обычные интерфейсные launcher'ы можно запускать без аргумента:

```sh
./start_tui.sh
./start_web.sh
./start_voice.sh
```

В этом режиме `scripts/select_core.sh` обращается к общему TASK SYSTEM через
административный режим `start_system_core.sh`:

```sh
./start_system_core.sh cores
```

и выбирает первый READY CORE в порядке:

```text
openai
litert
```

Если ни один CORE не READY, launcher завершается с ошибкой и печатает
полученный статус.

Автоматический выбор выполняется только при старте интерфейса. Уже подключённая
сессия не мигрирует на другой CORE посреди диалога.

## Явный выбор

Для административной проверки или привязки интерфейса к конкретному backend
можно передать один аргумент:

```sh
./start_tui.sh litert
./start_web.sh openai
./start_voice.sh litert
```

Для TUI/WEB допустимы только `litert` и `openai`; VOICE принимает также `litert-tools`.
Неизвестное имя или больше одного
аргумента считаются ошибкой.

Явный выбор задаёт:

```text
CAT_AGENT_CORE_SOCKET=/run/cat-agent/<backend>.sock
```

и не зависит от текущего READY-статуса Task SYSTEM. Если выбранный CORE не
работает, ошибка проявится при подключении интерфейса.

## Низкоуровневый override

`CAT_AGENT_CORE_SOCKET` имеет приоритет над автоматическим и явным выбором.
Это предназначено для тестов, отладки и административных запусков:

```sh
CAT_AGENT_CORE_SOCKET=/tmp/debug.sock ./start_tui.sh openai
```

Override задаёт адрес подключения интерфейса. Рабочий OpenAI CORE в
`start_openai_agent.sh` использует фиксированный `openai.sock`;
эта переменная не меняет его путь. Один адрес нельзя одновременно
отдавать двум работающим CORE.

CORE блокирует адрес через `<socket>.lock`, удаляет при остановке только свой
Unix socket и допускает повторный запуск после аварии, если оставшийся socket
больше не слушается. Обычный файл, symlink или активный чужой socket по
выбранному пути не удаляются.

Файл блокировки может оставаться на диске после остановки; это нормально.

## Task SYSTEM и выбор диалогового CORE

Выбор CORE для Web/TUI/Voice и выбор исполнителя сохранённого TASK — разные
механизмы.

Интерфейс выбирает CORE один раз при подключении. Для TASK с
`executor=auto` общий Task SYSTEM самостоятельно выбирает READY OpenAI,
иначе READY LiteRT, при каждой выдаче нового RUN. Поэтому диалог через LiteRT
не заставляет автономные задания выполняться на LiteRT и наоборот.

`CAT_AGENT_TASK_SOCKET` задаёт адрес общего Task SYSTEM и не связан с
`CAT_AGENT_CORE_SOCKET`.

Подробнее: [task-system.md](task-system.md).

## Два Web gateway

Если требуется одновременно запустить два Web gateway, подключённых к разным
CORE, им нужны разные HTTP/WS-порты. Выбор CORE разделяет Unix socket модели,
но не создаёт отдельные сетевые порты автоматически.

Обычная домашняя конфигурация запускает один Web gateway и выбирает нужный CORE
через стандартный launcher.

## Новый native LiteRT CORE рядом с OpenAI

Отдельная native-реализация работает параллельно со старым OpenAI CORE,
подключаясь к **тому же** TASK SYSTEM, но к собственному IPC:

```text
OpenAI CORE:         /run/cat-agent/openai.sock
Native LiteRT CORE:  /run/cat-agent/litert-tools.sock
Shared TASK SYSTEM:  /run/cat-agent/tasks.sock
```

`./start_litert_core.sh` запускает native CORE по активному CPU/GPU-профилю
`litert` из `cat-agent.yaml`. Его терминал — `./start_tui_tools.sh`.
`cat-agent-litert.service` теперь тоже запускает именно native CORE через
`start_litert_core.sh` с `Type=simple`.
Старый `./start_tui.sh litert` **не переключается** на native CORE:
он продолжает обращаться к прежнему LiteRT-порту
`/run/cat-agent/litert.sock`. Старый `litert_agent.main` больше не стартует штатным скриптом или
systemd-службой. Стандартные `start_tui.sh` и Web пока используют прежний IPC;
для native CORE используйте `start_tui_tools.sh`.

VOICE поддерживает оба CORE:

```sh
./start_voice.sh litert
./start_voice.sh litert-tools
./start_voice.sh openai
```

Оба варианта LiteRT направляют голосовой интерфейс в native socket.
Автоматический выбор сохраняет приоритет READY OpenAI, затем LiteRT;
для LiteRT VOICE также выбирает native socket. Явный
`CAT_AGENT_CORE_SOCKET` по-прежнему имеет высший приоритет, в том числе
для диагностики старого `litert.sock`.

VOICE Native CORE использует отдельный клон прогретого BASE и общий
последовательный scheduler. Потоковые сообщения `voice_chunk` содержат
только текст ответа; native tools и AGENT остаются на стороне CORE.
Обычный запрос не сохраняет голосовой контекст, команды «чат» / «начало чата» и
«конец чата» включают и выключают многоходовой режим. После 60 секунд
ожидания речи в голосовом чате клиент проигрывает три коротких тональных
сигнала, закрывает чат без инференса и возвращается к ожиданию ключевого
слова. Время синтеза и выполнения модели в этот тайм-аут не входит.
Голосовые запросы
приоритетнее ожидающих человеческих и фоновых задач, но не прерывают
уже выполняющийся нативный вызов. TUI/WEB-контекст не изменяется.

Полная схема, ограничения и команды: [shared-native-core.md](shared-native-core.md).

## Голосовой синтез

В `cat-agent.yaml` в секции `voice.tts` выбирается backend. Штатная
конфигурация Q8B использует Silero v5.6:

```yaml
voice:
  # Остальные настройки voice сохраняются.
  tts:
    backend: silero
    silero_model: /opt/silero/v5_6_ru.pt
    silero_speaker: baya
    silero_sample_rate: 24000
    silero_threads: 2
```

Модель должна быть заранее скачана с официального сервера Silero:
`https://models.silero.ai/models/tts/ru/v5_6_ru.pt`.
Используется установленный PyTorch, без TTS HTTP-сервера. Загрузка и один
неозвучиваемый прогрев выполняются при старте VOICE. Каждый текстовый
фрагмент независимо синтезируется в PCM и отправляется в существующий aplay.
При переключении на `backend: piper` используется прежняя модель Piper.
Старые конфигурации без `voice.tts` сохраняют Piper по умолчанию.
Перезапуск CORE при смене TTS не нужен, достаточно перезапустить VOICE.
Для Silero установите `python3 -m pip install --break-system-packages num2words==0.5.14`.
Целые числа, десятичные дроби, знаки температуры, проценты и распространённые
единицы измерения датчиков разворачиваются в русские слова перед синтезом.
Полная контекстная нормализация падежей, дат и сокращений RuVoice пока не
перенесена; общий фильтр Markdown применяется к обоим backend.
