package mlclient

import (
	"context"
	"errors"
	"fmt"
	"strconv"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/prometheus/client_golang/prometheus"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/connectivity"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/status"

	pb "github.com/vorak18/chatguard/gen/go/chatguard/v1"
)

// Prediction holds the independent label probabilities of one text.
type Prediction struct{ Obscenity, Insult, Threat float32 }

// Errors returned without contacting the server. An RPC failure is returned
// wrapped and keeps its gRPC status: status.Code(err) gives the code.
var (
	ErrOverloaded  = errors.New("mlclient: queue full")
	ErrUnavailable = errors.New("mlclient: circuit open")
	ErrClosed      = errors.New("mlclient: client closed")
	ErrTextTooLong = errors.New("mlclient: text longer than the server's max_text_bytes")
	ErrInvalidText = errors.New("mlclient: text is not valid UTF-8")

	ErrNormalizerMismatch = errors.New("mlclient: model was trained on another normalizer version")
	ErrMaxBatchTooLarge   = errors.New("mlclient: MaxBatch exceeds the server's max_batch_size")
)

// BreakerConfig sets when the client stops calling a failing server.
type BreakerConfig struct {
	// Failures is the number of consecutive RPCs ending in UNAVAILABLE or
	// DEADLINE_EXCEEDED that opens the breaker. Other codes reset the count:
	// the server answered.
	Failures int
	// Cooldown is how long an open breaker refuses calls before it lets one
	// probe call through.
	Cooldown time.Duration
}

// Config tunes the batching client. All durations and sizes must be positive.
type Config struct {
	Addr        string
	MaxBatch    int           // items per RPC; at most ModelInfo.max_batch_size
	MaxWait     time.Duration // how long the first call of a batch waits for more
	QueueSize   int           // calls waiting for a batch; beyond it Classify fails with ErrOverloaded
	MaxInFlight int           // batches sent and not yet answered
	// CallTimeout is the RPC deadline. A caller's earlier deadline wins: the
	// RPC gets the earliest deadline of the calls in its batch.
	CallTimeout time.Duration
	Breaker     BreakerConfig
	// DialOptions are appended after the insecure transport credentials, so
	// they can override them or supply a custom dialer.
	DialOptions []grpc.DialOption
}

func (cfg Config) validate() error {
	switch {
	case cfg.MaxBatch <= 0:
		return errors.New("mlclient: MaxBatch must be positive")
	case cfg.MaxWait <= 0:
		return errors.New("mlclient: MaxWait must be positive")
	case cfg.QueueSize <= 0:
		return errors.New("mlclient: QueueSize must be positive")
	case cfg.MaxInFlight <= 0:
		return errors.New("mlclient: MaxInFlight must be positive")
	case cfg.CallTimeout <= 0:
		return errors.New("mlclient: CallTimeout must be positive")
	case cfg.Breaker.Failures <= 0:
		return errors.New("mlclient: Breaker.Failures must be positive")
	case cfg.Breaker.Cooldown <= 0:
		return errors.New("mlclient: Breaker.Cooldown must be positive")
	}
	return nil
}

// Client batches Classify calls. It is safe for concurrent use and owns one
// batcher goroutine plus one goroutine per batch in flight; Close ends them.
type Client struct {
	cfg          Config
	conn         *grpc.ClientConn
	stub         pb.ToxicityClassifierClient
	modelID      string
	maxTextBytes int
	breaker      *breaker
	batchSize    prometheus.Histogram

	queue    chan *call
	slots    chan struct{} // one token per batch in flight
	stop     chan struct{} // closed by Close
	done     chan struct{} // closed once the batcher and every batch have finished
	inFlight sync.WaitGroup

	closeOnce sync.Once
	closeErr  error
}

type call struct {
	// ctx is kept so the batcher can drop calls whose caller has gone and
	// take the earliest deadline of a batch.
	ctx    context.Context
	text   string
	probe  bool
	result chan result // buffered: the sender never waits for a caller that left
}

type result struct {
	pred Prediction
	err  error
}

// Dial connects to addr and checks the served model before any traffic:
// ModelInfo.normalizer_version must equal normalizerVersion (otherwise
// ErrNormalizerMismatch) and cfg.MaxBatch must fit max_batch_size (otherwise
// ErrMaxBatchTooLarge). ctx bounds only this check.
func Dial(ctx context.Context, cfg Config, normalizerVersion string) (*Client, error) {
	if err := cfg.validate(); err != nil {
		return nil, err
	}
	opts := append([]grpc.DialOption{grpc.WithTransportCredentials(insecure.NewCredentials())}, cfg.DialOptions...)
	conn, err := grpc.NewClient(cfg.Addr, opts...)
	if err != nil {
		return nil, fmt.Errorf("mlclient: dial %s: %w", cfg.Addr, err)
	}
	stub := pb.NewToxicityClassifierClient(conn)
	info, err := stub.GetModelInfo(ctx, &pb.GetModelInfoRequest{})
	if err != nil {
		err = fmt.Errorf("mlclient: model info from %s: %w", cfg.Addr, err)
	} else {
		err = checkModel(info, cfg, normalizerVersion)
	}
	if err != nil {
		if closeErr := conn.Close(); closeErr != nil {
			err = errors.Join(err, fmt.Errorf("mlclient: close: %w", closeErr))
		}
		return nil, err
	}

	c := &Client{
		cfg:          cfg,
		conn:         conn,
		stub:         stub,
		modelID:      info.GetModelId(),
		maxTextBytes: int(info.GetMaxTextBytes()),
		breaker:      newBreaker(cfg.Breaker),
		batchSize: prometheus.NewHistogram(prometheus.HistogramOpts{
			Name:    "chatguard_ml_batch_size",
			Help:    "Items per ClassifyBatch RPC.",
			Buckets: prometheus.ExponentialBuckets(1, 2, 7),
		}),
		queue: make(chan *call, cfg.QueueSize),
		slots: make(chan struct{}, cfg.MaxInFlight),
		stop:  make(chan struct{}),
		done:  make(chan struct{}),
	}
	go c.run()
	return c, nil
}

func checkModel(info *pb.ModelInfo, cfg Config, normalizerVersion string) error {
	if got := info.GetNormalizerVersion(); got != normalizerVersion {
		return fmt.Errorf("%w: model %s has %q, service has %q",
			ErrNormalizerMismatch, info.GetModelId(), got, normalizerVersion)
	}
	if limit := int(info.GetMaxBatchSize()); cfg.MaxBatch > limit {
		return fmt.Errorf("%w: %d > %d", ErrMaxBatchTooLarge, cfg.MaxBatch, limit)
	}
	return nil
}

// Classify scores one normalized text. It returns at once with
// ErrUnavailable while the breaker is open and with ErrOverloaded when the
// queue is full; otherwise it waits for its batch or for ctx.
func (c *Client) Classify(ctx context.Context, text string) (Prediction, error) {
	if err := ctx.Err(); err != nil {
		return Prediction{}, err
	}
	select {
	case <-c.stop:
		return Prediction{}, ErrClosed
	default:
	}
	// One bad item fails the whole RPC, so it must not reach a shared batch.
	if len(text) > c.maxTextBytes {
		return Prediction{}, fmt.Errorf("%w: %d > %d bytes", ErrTextTooLong, len(text), c.maxTextBytes)
	}
	if !utf8.ValidString(text) {
		return Prediction{}, ErrInvalidText
	}

	ok, probe := c.breaker.admit()
	if !ok {
		return Prediction{}, ErrUnavailable
	}
	cl := &call{ctx: ctx, text: text, probe: probe, result: make(chan result, 1)}
	select {
	case c.queue <- cl:
	default:
		if probe {
			c.breaker.abandonProbe()
		}
		return Prediction{}, ErrOverloaded
	}

	select {
	case r := <-cl.result:
		return r.pred, r.err
	case <-ctx.Done():
		return Prediction{}, ctx.Err()
	case <-c.done:
		// A call enqueued after the batcher drained the queue gets no result.
		select {
		case r := <-cl.result:
			return r.pred, r.err
		default:
			return Prediction{}, ErrClosed
		}
	}
}

// ModelID is the id the server reported at Dial.
func (c *Client) ModelID() string { return c.modelID }

// Ready reports whether the breaker is closed and the connection is not
// failing.
func (c *Client) Ready() bool {
	switch c.conn.GetState() {
	case connectivity.TransientFailure, connectivity.Shutdown:
		return false
	default:
		return c.breaker.closed()
	}
}

// Close fails queued calls with ErrClosed, waits for batches in flight and
// closes the connection. Later calls to Close return the same result.
func (c *Client) Close() error {
	c.closeOnce.Do(func() {
		close(c.stop)
		<-c.done
		c.breaker.stop()
		if err := c.conn.Close(); err != nil {
			c.closeErr = fmt.Errorf("mlclient: close: %w", err)
		}
	})
	return c.closeErr
}

// Describe implements prometheus.Collector.
func (c *Client) Describe(ch chan<- *prometheus.Desc) { c.batchSize.Describe(ch) }

// Collect implements prometheus.Collector.
func (c *Client) Collect(ch chan<- prometheus.Metric) { c.batchSize.Collect(ch) }

func (c *Client) run() {
	defer close(c.done)
	defer c.inFlight.Wait()
	for {
		batch, ok := c.collect()
		if !ok {
			return
		}
		select {
		case c.slots <- struct{}{}:
		case <-c.stop:
			fail(batch, ErrClosed)
			c.drain()
			return
		}
		c.inFlight.Add(1)
		go c.send(batch)
	}
}

// collect returns the next batch: MaxBatch calls, or fewer once MaxWait has
// passed since the first one arrived. ok is false when the client is closing.
func (c *Client) collect() (batch []*call, ok bool) {
	var first *call
	select {
	case first = <-c.queue:
	case <-c.stop:
		c.drain()
		return nil, false
	}
	batch = append(make([]*call, 0, c.cfg.MaxBatch), first)
	if len(batch) == c.cfg.MaxBatch {
		return batch, true
	}
	timer := time.NewTimer(c.cfg.MaxWait)
	defer timer.Stop()
	for len(batch) < c.cfg.MaxBatch {
		select {
		case cl := <-c.queue:
			batch = append(batch, cl)
		case <-timer.C:
			return batch, true
		case <-c.stop:
			fail(batch, ErrClosed)
			c.drain()
			return nil, false
		}
	}
	return batch, true
}

func (c *Client) drain() {
	for {
		select {
		case cl := <-c.queue:
			cl.result <- result{err: ErrClosed}
		default:
			return
		}
	}
}

func fail(batch []*call, err error) {
	for _, cl := range batch {
		cl.result <- result{err: err}
	}
}

func (c *Client) send(batch []*call) {
	defer c.inFlight.Done()
	defer func() { <-c.slots }()

	live := batch[:0]
	probe := false
	for _, cl := range batch {
		if cl.ctx.Err() != nil {
			if cl.probe {
				c.breaker.abandonProbe()
			}
			continue
		}
		probe = probe || cl.probe
		live = append(live, cl)
	}
	if len(live) == 0 {
		return
	}

	// Not derived from any caller: one caller leaving must not cancel the
	// RPC for the others. Close waits for it, bounded by CallTimeout.
	ctx, cancel := context.WithTimeout(context.Background(), c.cfg.CallTimeout)
	defer cancel()
	if deadline, ok := earliestDeadline(live); ok {
		var cancelEarliest context.CancelFunc
		ctx, cancelEarliest = context.WithDeadline(ctx, deadline)
		defer cancelEarliest()
	}

	req := &pb.ClassifyBatchRequest{Items: make([]*pb.Item, len(live))}
	for i, cl := range live {
		req.Items[i] = &pb.Item{Id: strconv.Itoa(i), Text: cl.text}
	}
	c.batchSize.Observe(float64(len(live)))
	resp, err := c.stub.ClassifyBatch(ctx, req)
	code := status.Code(err)
	c.breaker.record(code == codes.Unavailable || code == codes.DeadlineExceeded, probe)
	if err != nil {
		fail(live, fmt.Errorf("mlclient: classify batch of %d: %w", len(live), err))
		return
	}

	byID := make(map[string]*pb.Prediction, len(resp.GetPredictions()))
	for _, p := range resp.GetPredictions() {
		byID[p.GetId()] = p
	}
	for i, cl := range live {
		p, ok := byID[strconv.Itoa(i)]
		if !ok {
			cl.result <- result{err: fmt.Errorf("mlclient: response has no prediction for item %d", i)}
			continue
		}
		cl.result <- result{pred: Prediction{Obscenity: p.GetObscenity(), Insult: p.GetInsult(), Threat: p.GetThreat()}}
	}
}

func earliestDeadline(calls []*call) (time.Time, bool) {
	var earliest time.Time
	found := false
	for _, cl := range calls {
		if d, ok := cl.ctx.Deadline(); ok && (!found || d.Before(earliest)) {
			earliest, found = d, true
		}
	}
	return earliest, found
}
