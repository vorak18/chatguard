# ChatGuard

Контекстный модератор чатов GTA RP: Go-сервис (де-обфускация, словарь мата, политика каналов, скользящее окно, gRPC-клиент с батчингом) и Python (обучение на OK.RU Toxic Comments, gRPC-инференс).
Архитектура, контракты и риски: @docs/ARCHITECTURE.md

## Карта модулей

| Путь | Ответственность | Не делает |
|---|---|---|
| `internal/deobfuscator` | NFKC, невидимые символы, омоглифы/leet, склейка, повторы | I/O, сеть, знание о модели |
| `internal/profanity` | поиск мата по корням на нормализованном тексте, исключения | нормализацию, решения |
| `internal/policy` | каналы, пороги, `Validate`, `Decide`, `Escalate` | хранение истории, вызов модели |
| `internal/window` | окно по `player_id`, ограничение памяти | решения о блокировке |
| `internal/mlclient` | gRPC, микро-батч, дедлайны, очередь, breaker | бизнес-правила |
| `internal/moderation` | связывает модули, интерфейс `Classifier` | собственную логику порогов |
| `internal/httpapi` | HTTP, валидация, `/metrics`, `/healthz`, `/readyz` | бизнес-логику |
| `cmd/chatguard` | конфиг, сборка, graceful shutdown | логику |
| `cmd/deobf` | JSONL-обёртка над нормализатором и словарём для ML и бенчмарков | собственных правил |
| `cmd/loadgen` | open-loop нагрузка, HdrHistogram | |
| `ml/data` | парсинг, нормализация через `cmd/deobf`, дедуп, сплит, манифест | обучение |
| `ml/train` | baseline TF-IDF+LR, rubert-tiny2, экспорт ONNX | выбор порогов |
| `ml/server` | `ToxicityClassifier` на grpc.aio | политику |
| `ml/eval` | метрики, калибровка порогов на val, adversarial-оценка | правку модели |
| `benchmarks/` | генератор искажений, отчёты, графики | правку модулей |

Пакеты `internal/*` не импортируют друг друга. Исключения: `internal/moderation` импортирует остальные; `internal/httpapi` импортирует только `internal/moderation` (типы `Message`, `Verdict`, `ChannelByName` и границу `Moderator`).

## Команды

```
make setup          # uv sync, go mod download, git config core.hooksPath .githooks
make doctor         # проверка тулчейна: go, gcc (для -race), uv, buf
make proto          # buf generate -> gen/go, gen/python
make test-go        # go test -race -count=1 ./...
make test-ml        # uv run pytest -q -m "not slow and not gpu"
make test-ml-slow   # обучающие smoke-тесты (slow); test_onnx_parity требует var/models
make test           # оба набора
make lint           # gofmt -l, go vet, golangci-lint, ruff, mypy --strict ml benchmarks
make fuzz           # go test -fuzz для deobfuscator и profanity, по 60s
make data           # var/data/raw -> var/data/processed + ml/data/manifest.json
make train-baseline
make train-bert
make calibrate      # пишет пороги в configs/policy.yaml по val-сплиту
make serve-ml       # python -m ml.server
make run            # go run ./cmd/chatguard -config configs/policy.yaml
make bench-quality  # adversarial-оценка -> benchmarks/results/*.json
make bench-load     # loadgen -> benchmarks/results/*.json
make plots          # benchmarks/results -> docs/img
make up             # docker compose -f deploy/docker-compose.yml up --build
```

Один тест: `go test -race -run TestName ./internal/policy/` или `uv run pytest ml/tests/test_split.py::test_name`.
Python 3.12 через uv (`.python-version`). Go — версия из `go.mod`. Gen-код не редактируется руками, только `make proto`.

## Метки

В OK.ru `OBSCENITY` — описание или угроза сексуального насилия, не мат. Мата в разметке нет; его находит словарь `internal/profanity`.

## Жёсткие инварианты

Бизнес-правила (не ослабляются ни кодом, ни конфигом, ни тестами):
1. `rp_command` (`/me /do /try /todo`): пропускается только NORMAL без мата. Мат или любая токсичная метка выше порога — блок. При отказе модели — блок.
2. `ooc` (`/b /vr /ad`): блок мата, INSULT, THREAT и OBSCENITY по порогам канала.
3. `ic`: мат и умеренный INSULT допускаются. THREAT или OBSCENITY выше порога — `admin_alert` без блокировки и мута.
4. Окно по `player_id`: серийная токсичность (INSULT, THREAT, OBSCENITY; мат не считается) даёт `admin_alert`, автомута нет.
5. Де-обфускатор не меняет защищённые термины (`dm pg sk gps id rp ooc ic` и др.) и обычные русские слова из golden-корпуса. Словарь мата не срабатывает на чистых словах из golden-корпуса («рубля», «употреблять», «мандарин»).
6. В ML и в словарь уходит только текст после `deobfuscator.Normalize`; модель обучена на выводе той же версии.

Инженерные:
- Контракты `proto/**`, `api/*.schema.json`, `benchmarks/schema/**` заморожены. Правка — только когда человек запустил сессию с `CHATGUARD_UNLOCK_CONTRACTS=1`.
- Закоммиченные golden-файлы (`**/testdata/golden/**`, `benchmarks/golden/**`) не правятся. Новый golden-файл можно создать, после коммита он заморожен. Если golden-кейс кажется неверным — остановись и опиши проблему человеку.
- Тест падает — чинится реализация. Подгонять ожидания теста под текущее поведение, ставить `t.Skip`, `pytest.mark.skip`, `xfail` без согласования запрещено.
- Ошибки не глушатся: никаких `_ = err`, пустых `except`, `except Exception: pass`, `recover()` без логирования и повторного возврата ошибки.
- Метрики берутся только из файлов, записанных прогоном. Пороги и выбор модели — только на val, отчёт — на test.
- Сырые датасеты, веса, ONNX, joblib, чекпоинты живут в `var/` и в git не попадают.

## Git

- `main` всегда зелёный. Работа — в ветке `feat/<module>` (`feat/deobfuscator`, `feat/profanity`, `feat/policy-window`, ...), исправления — `fix/<module>`.
- Мерж в `main` делает человек после Verification Gate сессии. Не мержить, не пушить, не переписывать историю без прямой просьбы.
- Автор коммитов — `vorak18 <365507401+vorak18@users.noreply.github.com>` (локальный `git config`, глобальный не трогать).
- Conventional Commits, одна строка до 72 символов, повелительное наклонение, по-английски:
  `feat(deobf): collapse repeated letters after homoglyph mapping`
  Scopes: `deobf profanity policy window mlclient moderation api cmd ml-data ml-train ml-server ml-eval bench proto build docs`.
- Тело коммита — максимум 3 строки и только если заголовка не хватает. Без трейлеров `Co-Authored-By`, без упоминаний ИИ, ассистентов и инструментов генерации. Это проверяет `.githooks/commit-msg`.
- TDD-порядок коммитов в модуле: `test(<scope>): ...` с падающими тестами по контракту, затем `feat(<scope>): ...`.
- `--no-verify`, `push --force`, `reset --hard`, `git add -f` запрещены.

## Язык

Код, идентификаторы, комментарии, коммиты — английский. `docs/` и README — русский, сухой инженерный стиль (см. `.claude/rules/human-craft.md`).

## Окружение

Windows 10, Git Bash, Go с MinGW gcc (`-race` работает при `CGO_ENABLED=1`), Docker Desktop, GPU GTX 1060 6 GB (Pascal, sm_61): PyTorch ставится из индекса CUDA 12.6, обучение в fp32. Датасет: `var/data/raw/dataset.txt` (sha256 `426e6bd2…048381`, CC BY-NC-SA 4.0, в git не попадает). Секреты (`.env`, `~/.kaggle`) не читаются.
