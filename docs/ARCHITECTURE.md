# ChatGuard: архитектура и контракты

Контекстный модератор чатов GTA RP. Go-сервис принимает сообщение, нормализует обфускацию, ищет мат по словарю, получает вероятности классов от Python-модели по gRPC и принимает решение по правилам канала и истории игрока.

Мат и токсичность разделены: модель обучена на OK.ru, где нет метки для нецензурной лексики, поэтому мат ловит детерминированный словарь `internal/profanity` на нормализованном тексте. Он же работает, когда модель недоступна.

## Поток запроса

```mermaid
flowchart LR
    GS[Игровой сервер] -->|POST /v1/moderate| API[httpapi]
    API --> MOD[moderation.Service]
    MOD -->|ParseChannel| POL[policy]
    MOD -->|Normalize| DEOBF[deobfuscator]
    MOD -->|Find| PROF[profanity<br/>словарь корней]
    MOD -->|Classify| MLC[mlclient<br/>micro-batch, deadline, breaker]
    MLC -->|gRPC ClassifyBatch| SRV[ml/server<br/>onnx / torch / tfidf]
    MOD -->|Decide| POL
    MOD -->|Record| WIN[window<br/>player_id ring buffer]
    MOD -->|Escalate| POL
    MOD --> API
```

Порядок в `moderation.Service.Moderate`:

1. `policy.ParseChannel(text, hint)` — канал и тело без команды (`/me достал ствол` → `rp_command`, `достал ствол`).
2. `deobfuscator.Normalize(body)`.
3. `profanity.Find(normalized)` — найденные матерные токены.
4. `mlclient.Classify(ctx, normalized)` — вызов попадает в общий батч. NFKC удлиняет текст до 11 раз (U+FDFA даёт 18 букв), поэтому текст, который модель отклоняет как слишком длинный (`ErrTextTooLong`), делится пополам по пробелу у середины и оценивается по частям; по каждой метке берётся максимум.
5. `policy.Decide(channel, scores, profane, mlErr)` — базовое решение канала.
6. `window.Record(playerID, decision.Toxic, now)` — статистика окна, включая текущее сообщение.
7. `policy.Escalate(decision, stats)` — серийная токсичность даёт `admin_alert`, но не автомут.

Внутренние пакеты не импортируют друг друга. Связывает их только `internal/moderation`; `cmd/chatguard` собирает зависимости.

## Дерево репозитория

```
cmd/
  chatguard/          HTTP-сервис: конфиг, сборка зависимостей, graceful shutdown
  deobf/              CLI: JSONL stdin -> stdout; тот же нормализатор для обучения и бенчмарков
  loadgen/            open-loop генератор нагрузки, HdrHistogram
internal/
  deobfuscator/       чистая функция string -> Result, без I/O и глобального состояния
  profanity/          поиск мата по корням на нормализованном тексте, список исключений
  policy/             каналы, пороги, инварианты бизнес-правил, решение, эскалация
  window/             скользящее окно по player_id: шарды, кольцевые буферы, инъекция часов
  mlclient/           gRPC-клиент: микро-батчинг, дедлайны, ограниченная очередь, breaker
  moderation/         composition root конвейера, интерфейс Classifier для тестов
  httpapi/            HTTP-обработчики, валидация по api/moderation.schema.json, /metrics
proto/chatguard/v1/   inference.proto — контракт Go <-> Python
api/                  moderation.schema.json — HTTP-контракт для игрового сервера
configs/              policy.yaml
gen/go, gen/python    код buf generate; руками не редактируется
ml/
  data/               чтение OK.RU, нормализация через cmd/deobf, дедуп, сплит, манифест
  train/              baseline (char TF-IDF + LR), rubert-tiny2, экспорт ONNX
  server/             grpc.aio сервер, бэкенды onnx | torch | tfidf
  eval/               метрики, калибровка порогов, adversarial-оценка
  tests/
benchmarks/
  adversarial/        генератор искажений с фиксированным seed
  schema/             report.schema.json
  golden/             манифест adversarial-набора (sha256, размеры)
  results/            JSON-отчёты замеров (малые, коммитятся)
  plots/              matplotlib-скрипты: results/*.json -> docs/img/*.png
deploy/               Dockerfile.chatguard, Dockerfile.ml, docker-compose.yml, prometheus.yml
docs/                 этот файл, img/
var/                  gitignored: data/raw, data/processed, models, runs
```

## Контракты

| Контракт | Файл | Владелец | Кто потребляет |
|---|---|---|---|
| gRPC инференс | `proto/chatguard/v1/inference.proto` | замороженный | `internal/mlclient`, `ml/server` |
| HTTP API | `api/moderation.schema.json` | замороженный | `internal/httpapi`, игровой сервер |
| Отчёт бенчмарка | `benchmarks/schema/report.schema.json` | замороженный | `benchmarks/**`, `benchmarks/plots` |
| Конфиг политики | `configs/policy.yaml` + `policy.Validate` | `internal/policy` | `cmd/chatguard`, `ml/eval/calibrate.py` |
| Версия нормализатора | `deobfuscator.Version` | `internal/deobfuscator` | `ModelInfo.normalizer_version` |

Изменение замороженных файлов блокирует хук `.claude/hooks/guard.py`, пока человек не запустит сессию с `CHATGUARD_UNLOCK_CONTRACTS=1`.

### Модель данных классов

OK.RU Toxic Comments размечен мульти-лейблом: комментарий либо `NORMAL`, либо один или несколько из `OBSCENITY`, `INSULT`, `THREAT`. Модель выдаёт три независимые сигмоиды. `NORMAL` означает, что ни одна токсичная вероятность не превысила порог канала. Скрипт `ml/data` проверяет, что `NORMAL` не встречается вместе с токсичными метками, и падает, если это не так.

В разметке OK.ru `OBSCENITY` — это не мат, а описание или угроза сексуального насилия (карточка датасета: «comments that contain a description or a threat of a sexual assault»). Отдельной метки для нецензурной лексики в датасете нет. Распределение: NORMAL 203 685, INSULT 28 567, INSULT+THREAT 6 317, THREAT 5 460, OBSCENITY 2 245, INSULT+OBSCENITY 1 766, остальные сочетания 250.

### Go-интерфейсы между модулями

```go
package deobfuscator

const Version = "deobf/1" // меняется при любом изменении поведения; сверяется с ModelInfo.normalizer_version

type Stage uint8 // StageNFKC, StageInvisible, StageHomoglyph, StageJoin, StageRepeat

type Result struct {
    Text    string
    Changed bool
    Stages  []Stage // этапы, которые изменили текст, в порядке применения
}

type Options struct {
    Protected []string // термины, которые не трогают омоглифы и схлопывание: dm, pg, sk, gps, id, ...
}

func New(opts Options) (*Normalizer, error)
func (n *Normalizer) Normalize(text string) Result // безопасен для конкурентного вызова
```

```go
package profanity

// Словари корней и исключений встроены через go:embed (roots.txt, exceptions.txt).
// Токен матерный, если после отбрасывания приставки (по, за, на, вы, от, при, раз, рас,
// у, до, об, пере, недо, о, с, под, подъ, съ, въ) он начинается с корня и не входит
// в исключения: «рубля», «употреблять», «бляха», «мандарин», «колебаться».
// «*» и «#» между буквами заменяют по одной букве («с*ка»): не меньше двух
// букв, масок не больше половины; подробности в internal/profanity/doc.go.
type Detector struct{ /* неизменяемые таблицы */ }

func New() (*Detector, error)
func (d *Detector) Find(normalized string) []string // найденные токены в порядке появления; nil, если мата нет
```

```go
package policy

type Channel uint8 // ChannelIC, ChannelOOC, ChannelRPCommand
type Label uint8   // LabelObscenity, LabelInsult, LabelThreat

type Scores struct{ Obscenity, Insult, Threat float32 }

type Decision struct {
    Action     Action // ActionAllow | ActionBlock
    AdminAlert bool
    Toxic      bool   // пересечён escalation-порог по INSULT, THREAT или OBSCENITY; мат не считается; идёт в window
    Degraded   bool   // решение принято без модели
    Reasons    []Reason
}

type History struct {
    ToxicEvents int
    Span        time.Duration
}

func LoadConfig(path string) (Config, error) // вызывает Validate
func (c Config) Validate() error            // инварианты бизнес-правил, см. ниже
func New(cfg Config) (*Engine, error)
func ParseChannel(text string, hint Channel) (Channel, string)
func (e *Engine) Decide(ch Channel, s Scores, profane bool, mlErr error) Decision // profane учитывается и при mlErr != nil
func (e *Engine) Escalate(d Decision, h History) Decision
```

```go
package window

type Config struct {
    Horizon    time.Duration
    MaxEvents  int // размер кольцевого буфера на игрока
    MaxPlayers int // жёсткий потолок памяти; при переполнении вытесняются самые давние
    Shards     int
}

type Stats struct {
    Messages    int
    ToxicEvents int
    Span        time.Duration
}

func New(cfg Config) (*Tracker, error)
func (t *Tracker) Record(playerID string, toxic bool, at time.Time) Stats
func (t *Tracker) Sweep(now time.Time) int // вытесняет игроков без событий в Horizon
```

```go
package mlclient

type Prediction struct{ Obscenity, Insult, Threat float32 }

var (
    ErrOverloaded  = errors.New("mlclient: queue full")
    ErrUnavailable = errors.New("mlclient: circuit open")
)

type Config struct {
    Addr        string
    MaxBatch    int           // <= ModelInfo.max_batch_size
    MaxWait     time.Duration // сколько ждать добора батча
    QueueSize   int
    CallTimeout time.Duration // бюджет вызова от постановки в очередь: очередь, слот и RPC; дедлайн вызывающего короче — побеждает он
    Breaker     BreakerConfig
}

func Dial(ctx context.Context, cfg Config, normalizerVersion string) (*Client, error) // GetModelInfo, сверка версии
func (c *Client) Classify(ctx context.Context, text string) (Prediction, error)
func (c *Client) ModelID() string
func (c *Client) Close() error
```

```go
package moderation

// Classifier — граница для подмены модели в тестах; в проде её реализует *mlclient.Client.
type Classifier interface {
    Classify(ctx context.Context, text string) (mlclient.Prediction, error)
}

type Message struct {
    MessageID, PlayerID, ServerID, Text string
    ChannelHint policy.Channel
}

func New(n *deobfuscator.Normalizer, p *profanity.Detector, c Classifier, e *policy.Engine, w *window.Tracker, now func() time.Time) *Service
func (s *Service) Moderate(ctx context.Context, m Message) (Verdict, error)
```

### Инварианты конфига политики

`policy.Validate` отклоняет конфиг, который ослабляет бизнес-правила. Сами правила не настраиваются, настраиваются только пороги.

| Канал | Инвариант |
|---|---|
| `rp_command` (`/me /do /try /todo`) | заданы пороги для всех трёх меток; `on_toxic: block`; `on_ml_unavailable: block`; `profanity: block`; каждый порог не выше порога той же метки в `ooc` |
| `ooc` (`/b /vr /ad`) | заданы пороги `insult`, `threat`, `obscenity`; `on_toxic: block`; `profanity: block` |
| `ic` | заданы `threat` и `obscenity`; `insult` не задан; `on_toxic: alert` (блокировка запрещена); `profanity: allow` |
| `escalation` | `action: alert`; заданы пороги `insult`, `threat`, `obscenity`; мат не участвует |
| все | пороги в (0, 1); `calibration.source` не пуст |

Сводка правил:

| | мат (словарь) | INSULT | THREAT | OBSCENITY (сексуальное насилие) |
|---|---|---|---|---|
| `rp_command` | блок | блок | блок | блок |
| `ooc` | блок | блок | блок | блок |
| `ic` | пропуск | пропуск | пропуск + алерт | пропуск + алерт |

Отказ модели (`mlErr != nil`): `rp_command` блокирует, остальные каналы пропускают с `degraded: true` и метрикой `chatguard_degraded_total`. Проверка мата по словарю при этом продолжает работать: в `ooc` мат блокируется и без модели. Это компромисс в пользу доступности чата; он описан в README в Limitations.

## Пять главных инженерных рисков

**1. Де-обфускатор портит нормальные слова и RP-термины.** Отображение омоглифов превращает `DM` в `дм`, склейка собирает слова из союзов `а я в`, схлопывание повторов ломает `длинный` и `класс`.
Защита: омоглифы применяются только внутри токенов со смешанным алфавитом или в полностью латинских токенах из одних омоглифов в кириллическом контексте; список защищённых терминов; склейка требует однобуквенных фрагментов с единым разделителем; повторы ≥3 сводятся к двум буквам, если такая форма есть в словаре двойных букв, иначе к одной. Golden-корпус чистых RP/OOC-строк с порогом: 0 искажённых защищённых терминов и не более 1% строк, изменённых сверх `lower(NFKC(x))`. Fuzz-тест на идемпотентность `Normalize(Normalize(x)) == Normalize(x)`.
Та же проблема у словаря мата (Scunthorpe-эффект: «рубля», «употреблять», «оскорблять», «мандарин»). Защита: корень матчится только с начала токена после приставки, список исключений, golden-корпус чистых слов, содержащих корни внутри, с требованием 0 срабатываний.

**2. Утечка данных train/test в OK.RU и подгонка под бенчмарк.** В датасете есть дубликаты и почти-дубликаты; adversarial-набор легко случайно собрать из train; пороги легко выбрать на тесте; правила де-обфускатора легко подогнать под генератор искажений.
Защита: дедуп по нормализованному тексту до сплита, групповой стратифицированный сплит 80/10/10 с seed, тест на пустое пересечение хешей между сплитами; пороги и выбор модели только на val; adversarial-набор строится только из test, его sha256 лежит в `benchmarks/golden/`; де-обфускатор пишется до генератора искажений и без доступа к `var/data`, а в генераторе есть семейство `holdout`, которое де-обфускатор заведомо не обрабатывает.

**3. Рост p99 под нагрузкой.** Python-инференс однопоточен по сути, неограниченные очереди копят задержку, а закрытый цикл нагрузки прячет её (coordinated omission).
Защита: микро-батчинг в Go (`MaxBatch`, `MaxWait`), ограниченная очередь с мгновенным `ErrOverloaded`, бюджет `CallTimeout` на весь вызов от постановки в очередь (вызов с истёкшим бюджетом выбрасывается до отправки, RPC получает самый поздний дедлайн живых вызовов батча, а каждый вызывающий возвращается из `Classify` по своему бюджету), сервер проверяет оставшийся бюджет до запуска модели, ONNX Runtime на CPU, circuit breaker; `DEADLINE_EXCEEDED` считается в breaker, только если RPC ушёл с половиной `CallTimeout` или больше. Нагрузка открытым циклом с постоянной интенсивностью и HdrHistogram; в отчёте p50/p90/p99/p99.9 и доля отказов на каждой ступени RPS.

**4. Расхождение train/serve в нормализации.** Если модель учили на сыром тексте, а в проде она получает вывод де-обфускатора, качество деградирует без видимых ошибок.
Защита: обучающий текст проходит через тот же бинарь `cmd/deobf`; `deobfuscator.Version` пишется в манифест модели и возвращается в `ModelInfo.normalizer_version`; `mlclient.Dial` отказывается стартовать при расхождении.

**5. Ослабление бизнес-правил при доработках.** Правка порога или теста может тихо разрешить мат в `/me` или включить автомут в IC.
Защита: правила закодированы в `policy.Validate`, а не только в YAML; golden-таблица решений `internal/policy/testdata/golden/decisions.jsonl` коммитится до реализации; правка закоммиченных golden-файлов и контрактов блокируется хуком; окно игрока ограничено по памяти (`MaxPlayers`, `Sweep`), чтобы поток уникальных `player_id` не мог вырастить кучу.

## Метрики качества

Все метрики считаются на test-сплите, пороги выбираются на val.

- PR-AUC по каждой токсичной метке и macro-среднее.
- Macro-F1 при порогах, выбранных на val.
- Recall@FPR=1% и Recall@FPR=5% для каждой метки относительно `NORMAL`.
- Для adversarial-набора: recall при порогах профиля `ooc` в трёх условиях (`clean`, `obfuscated_raw`, `obfuscated_deobf`) по каждому семейству искажений и FPR на искажённых `NORMAL`-сообщениях.
- Для де-обфускатора отдельно: доля восстановленных до исходной нормализованной формы сообщений и доля изменённых чистых сообщений.
- Для словаря мата: в датасете нет разметки мата, поэтому опорой служат test-сообщения, где словарь находит мат в чистом тексте. На их искажённых версиях считается доля, где мат найден без де-обфускатора и с ним. Отдельно — доля срабатываний на чистом golden-корпусе без мата. Это проверка устойчивости к обходам, а не полноты словаря, и в README это сказано прямо.

Формат отчёта задаёт `benchmarks/schema/report.schema.json`.
