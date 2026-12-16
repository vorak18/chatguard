package mlclient_test

import (
	"context"
	"errors"
	"net"
	"slices"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/prometheus/client_golang/prometheus/testutil"
	"go.uber.org/goleak"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"google.golang.org/grpc/test/bufconn"

	pb "github.com/vorak18/chatguard/gen/go/chatguard/v1"
	"github.com/vorak18/chatguard/internal/mlclient"
)

func TestMain(m *testing.M) {
	goleak.VerifyTestMain(m)
}

const normalizerVersion = "deobf/test"

type seenBatch struct {
	texts    []string
	at       time.Time
	deadline time.Time
}

// fakeServer scores a text by its length, insult = len/100, and answers in
// reverse order so that the client has to match predictions by id.
type fakeServer struct {
	pb.UnimplementedToxicityClassifierServer

	info *pb.ModelInfo
	// handle replaces the scoring when set; it runs after the batch is recorded.
	handle func(ctx context.Context) error

	mu      sync.Mutex
	batches []seenBatch
}

func newFakeServer() *fakeServer {
	return &fakeServer{info: &pb.ModelInfo{
		ModelId:           "fake-model",
		NormalizerVersion: normalizerVersion,
		MaxBatchSize:      64,
		MaxTextBytes:      4096,
	}}
}

func (s *fakeServer) GetModelInfo(context.Context, *pb.GetModelInfoRequest) (*pb.ModelInfo, error) {
	return s.info, nil
}

func (s *fakeServer) ClassifyBatch(ctx context.Context, req *pb.ClassifyBatchRequest) (*pb.ClassifyBatchResponse, error) {
	seen := seenBatch{at: time.Now()}
	seen.deadline, _ = ctx.Deadline()
	for _, item := range req.GetItems() {
		seen.texts = append(seen.texts, item.GetText())
	}
	s.mu.Lock()
	s.batches = append(s.batches, seen)
	s.mu.Unlock()

	if s.handle != nil {
		if err := s.handle(ctx); err != nil {
			return nil, err
		}
	}
	resp := &pb.ClassifyBatchResponse{ModelId: s.info.GetModelId()}
	for _, item := range slices.Backward(req.GetItems()) {
		resp.Predictions = append(resp.Predictions, &pb.Prediction{
			Id:     item.GetId(),
			Insult: float32(len(item.GetText())) / 100,
		})
	}
	return resp, nil
}

func (s *fakeServer) seen() []seenBatch {
	s.mu.Lock()
	defer s.mu.Unlock()
	return slices.Clone(s.batches)
}

// serve starts s on an in-memory listener and returns the option that dials it.
func serve(t *testing.T, s *fakeServer) grpc.DialOption {
	t.Helper()
	lis := bufconn.Listen(1 << 20)
	srv := grpc.NewServer()
	pb.RegisterToxicityClassifierServer(srv, s)
	served := make(chan error, 1)
	go func() { served <- srv.Serve(lis) }()
	t.Cleanup(func() {
		srv.Stop()
		if err := <-served; err != nil {
			t.Errorf("fake server: %v", err)
		}
	})
	return grpc.WithContextDialer(func(ctx context.Context, _ string) (net.Conn, error) {
		return lis.DialContext(ctx)
	})
}

func baseConfig() mlclient.Config {
	return mlclient.Config{
		Addr:        "passthrough:///bufnet",
		MaxBatch:    8,
		MaxWait:     10 * time.Millisecond,
		QueueSize:   64,
		MaxInFlight: 2,
		CallTimeout: time.Second,
		Breaker:     mlclient.BreakerConfig{Failures: 3, Cooldown: time.Second},
	}
}

// dial connects a client to s; tweak adjusts the base config first.
func dial(t *testing.T, s *fakeServer, tweak func(*mlclient.Config)) *mlclient.Client {
	t.Helper()
	cfg := baseConfig()
	if tweak != nil {
		tweak(&cfg)
	}
	cfg.DialOptions = append(cfg.DialOptions, serve(t, s))
	c, err := mlclient.Dial(t.Context(), cfg, normalizerVersion)
	if err != nil {
		t.Fatalf("Dial: %v", err)
	}
	t.Cleanup(func() {
		if err := c.Close(); err != nil {
			t.Errorf("Close: %v", err)
		}
	})
	return c
}

type outcome struct {
	pred    mlclient.Prediction
	err     error
	elapsed time.Duration
}

// classifyAsync runs Classify in a goroutine and delivers its outcome.
func classifyAsync(ctx context.Context, c *mlclient.Client, text string) <-chan outcome {
	out := make(chan outcome, 1)
	go func() {
		start := time.Now()
		p, err := c.Classify(ctx, text)
		out <- outcome{pred: p, err: err, elapsed: time.Since(start)}
	}()
	return out
}

func TestDial(t *testing.T) {
	cases := []struct {
		name    string
		info    func(*pb.ModelInfo)
		cfg     func(*mlclient.Config)
		wantErr error
	}{
		{
			name:    "normalizer version differs from the model",
			info:    func(i *pb.ModelInfo) { i.NormalizerVersion = "deobf/0" },
			wantErr: mlclient.ErrNormalizerMismatch,
		},
		{
			name:    "max batch above the server limit",
			info:    func(i *pb.ModelInfo) { i.MaxBatchSize = 4 },
			cfg:     func(c *mlclient.Config) { c.MaxBatch = 5 },
			wantErr: mlclient.ErrMaxBatchTooLarge,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			s := newFakeServer()
			tc.info(s.info)
			cfg := baseConfig()
			if tc.cfg != nil {
				tc.cfg(&cfg)
			}
			cfg.DialOptions = []grpc.DialOption{serve(t, s)}
			c, err := mlclient.Dial(t.Context(), cfg, normalizerVersion)
			if !errors.Is(err, tc.wantErr) {
				t.Fatalf("Dial error = %v, want %v", err, tc.wantErr)
			}
			if c != nil {
				t.Fatal("Dial returned a client together with an error")
			}
		})
	}

	t.Run("max batch equal to the server limit", func(t *testing.T) {
		s := newFakeServer()
		s.info.MaxBatchSize = 8
		c := dial(t, s, nil)
		if got := c.ModelID(); got != "fake-model" {
			t.Errorf("ModelID = %q, want fake-model", got)
		}
	})

	invalid := []struct {
		name  string
		tweak func(*mlclient.Config)
	}{
		{"zero max batch", func(c *mlclient.Config) { c.MaxBatch = 0 }},
		{"zero max wait", func(c *mlclient.Config) { c.MaxWait = 0 }},
		{"zero queue", func(c *mlclient.Config) { c.QueueSize = 0 }},
		{"zero in flight", func(c *mlclient.Config) { c.MaxInFlight = 0 }},
		{"zero call timeout", func(c *mlclient.Config) { c.CallTimeout = 0 }},
		{"zero breaker failures", func(c *mlclient.Config) { c.Breaker.Failures = 0 }},
		{"zero breaker cooldown", func(c *mlclient.Config) { c.Breaker.Cooldown = 0 }},
	}
	for _, tc := range invalid {
		t.Run("rejects "+tc.name, func(t *testing.T) {
			cfg := baseConfig()
			tc.tweak(&cfg)
			if _, err := mlclient.Dial(t.Context(), cfg, normalizerVersion); err == nil {
				t.Fatal("Dial accepted an invalid config")
			}
		})
	}
}

func TestClassifyMatchesPredictionsByID(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		s := newFakeServer()
		c := dial(t, s, nil)

		texts := []string{"a", "bb", "ccc", "dddd", "eeeee"}
		outs := make([]<-chan outcome, len(texts))
		for i, text := range texts {
			outs[i] = classifyAsync(t.Context(), c, text)
		}
		for i, text := range texts {
			o := <-outs[i]
			if o.err != nil {
				t.Fatalf("Classify(%q): %v", text, o.err)
			}
			if want := float32(len(text)) / 100; o.pred.Insult != want {
				t.Errorf("Classify(%q).Insult = %v, want %v", text, o.pred.Insult, want)
			}
		}
		if n := len(s.seen()); n != 1 {
			t.Errorf("%d RPCs, want 1 batch for %d calls", n, len(texts))
		}
	})
}

func TestConcurrentCallsShareBatches(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		const calls, maxBatch = 37, 8
		s := newFakeServer()
		c := dial(t, s, func(cfg *mlclient.Config) { cfg.MaxBatch = maxBatch })

		outs := make([]<-chan outcome, calls)
		for i := range calls {
			outs[i] = classifyAsync(t.Context(), c, strings.Repeat("x", i+1))
		}
		for i, out := range outs {
			if o := <-out; o.err != nil {
				t.Fatalf("call %d: %v", i, o.err)
			}
		}

		batches := s.seen()
		if limit := (calls + maxBatch - 1) / maxBatch; len(batches) > limit {
			t.Errorf("%d RPCs for %d calls, want at most %d", len(batches), calls, limit)
		}
		items := 0
		for _, b := range batches {
			if len(b.texts) > maxBatch {
				t.Errorf("batch of %d items, MaxBatch is %d", len(b.texts), maxBatch)
			}
			items += len(b.texts)
		}
		if items != calls {
			t.Errorf("%d items sent, want %d", items, calls)
		}
	})
}

func TestMaxWaitFlushesPartialBatch(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		const maxWait = 25 * time.Millisecond
		s := newFakeServer()
		c := dial(t, s, func(cfg *mlclient.Config) { cfg.MaxWait = maxWait })

		start := time.Now()
		if _, err := c.Classify(t.Context(), "one"); err != nil {
			t.Fatalf("Classify: %v", err)
		}
		batches := s.seen()
		if len(batches) != 1 {
			t.Fatalf("%d RPCs, want 1", len(batches))
		}
		if waited := batches[0].at.Sub(start); waited != maxWait {
			t.Errorf("batch sent after %v, want MaxWait %v", waited, maxWait)
		}
	})
}

func TestFullBatchIsSentWithoutWaiting(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		const maxBatch = 4
		s := newFakeServer()
		c := dial(t, s, func(cfg *mlclient.Config) {
			cfg.MaxBatch = maxBatch
			cfg.MaxWait = time.Hour
		})

		start := time.Now()
		outs := make([]<-chan outcome, maxBatch)
		for i := range maxBatch {
			outs[i] = classifyAsync(t.Context(), c, "text")
		}
		for _, out := range outs {
			if o := <-out; o.err != nil {
				t.Fatalf("Classify: %v", o.err)
			}
		}
		batches := s.seen()
		if len(batches) != 1 || len(batches[0].texts) != maxBatch {
			t.Fatalf("batches = %d, want one batch of %d", len(batches), maxBatch)
		}
		if waited := batches[0].at.Sub(start); waited != 0 {
			t.Errorf("full batch waited %v, want 0", waited)
		}
	})
}

func TestCancelledCallIsDroppedBeforeSend(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		s := newFakeServer()
		c := dial(t, s, func(cfg *mlclient.Config) { cfg.MaxWait = 20 * time.Millisecond })

		cancelled, cancel := context.WithCancel(t.Context())
		gone := classifyAsync(cancelled, c, "cancelled")
		kept := classifyAsync(t.Context(), c, "kept")
		synctest.Wait()
		cancel()

		if o := <-gone; !errors.Is(o.err, context.Canceled) || o.pred != (mlclient.Prediction{}) {
			t.Errorf("cancelled call = (%+v, %v), want zero prediction and context.Canceled", o.pred, o.err)
		}
		o := <-kept
		if o.err != nil {
			t.Fatalf("kept call: %v", o.err)
		}
		if o.pred.Insult != 0.04 {
			t.Errorf("kept call Insult = %v, want 0.04", o.pred.Insult)
		}
		batches := s.seen()
		if len(batches) != 1 || !slices.Equal(batches[0].texts, []string{"kept"}) {
			t.Errorf("sent batches = %+v, want one batch with only the kept text", batches)
		}
	})
}

func TestCallsCancelledBeforeSendCauseNoRPC(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		s := newFakeServer()
		c := dial(t, s, nil)

		ctx, cancel := context.WithCancel(t.Context())
		out := classifyAsync(ctx, c, "gone")
		synctest.Wait()
		cancel()
		if o := <-out; !errors.Is(o.err, context.Canceled) {
			t.Fatalf("Classify error = %v, want context.Canceled", o.err)
		}
		if _, err := c.Classify(t.Context(), "next"); err != nil {
			t.Fatalf("Classify after a dropped batch: %v", err)
		}
		if batches := s.seen(); len(batches) != 1 {
			t.Errorf("%d RPCs, want 1: an all-cancelled batch must not be sent", len(batches))
		}
	})
}

// TestQueueOverflowFailsFast runs on the real clock: the point is the wall
// time of a refused call.
func TestQueueOverflowFailsFast(t *testing.T) {
	const queue = 2
	release := make(chan struct{})
	arrived := make(chan struct{}, 1)
	s := newFakeServer()
	s.handle = func(ctx context.Context) error {
		select {
		case arrived <- struct{}{}:
		default:
		}
		select {
		case <-release:
			return nil
		case <-ctx.Done():
			return ctx.Err()
		}
	}
	c := dial(t, s, func(cfg *mlclient.Config) {
		cfg.MaxBatch = 1
		cfg.MaxInFlight = 1
		cfg.QueueSize = queue
		cfg.CallTimeout = time.Minute
	})
	released := false
	t.Cleanup(func() {
		if !released {
			close(release)
		}
	})

	first := classifyAsync(t.Context(), c, "first")
	<-arrived
	// The server holds the first batch, the batcher then holds one call that
	// waits for a slot, and the queue takes the rest. A filler times out on its
	// own context but keeps its place until the batcher sends it, which cannot
	// happen while the server is blocked.
	for accepted := 0; ; accepted++ {
		if accepted > 1+queue {
			t.Fatalf("%d calls accepted behind a blocked batch, want at most %d", accepted, 1+queue)
		}
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Millisecond)
		_, err := c.Classify(ctx, "filler")
		cancel()
		if errors.Is(err, mlclient.ErrOverloaded) {
			break
		}
		if !errors.Is(err, context.DeadlineExceeded) {
			t.Fatalf("filler: error %v, want a queued call timing out", err)
		}
	}

	for i := range 50 {
		start := time.Now()
		_, err := c.Classify(t.Context(), "x")
		elapsed := time.Since(start)
		if !errors.Is(err, mlclient.ErrOverloaded) {
			t.Fatalf("call %d on a full queue: error %v, want ErrOverloaded", i, err)
		}
		if elapsed >= time.Millisecond {
			t.Errorf("call %d: ErrOverloaded after %v, want under 1ms", i, elapsed)
		}
	}

	close(release)
	released = true
	if o := <-first; o.err != nil {
		t.Errorf("first call: %v", o.err)
	}
}

func TestBatchDeadlineIsLatestCallerDeadline(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		s := newFakeServer()
		c := dial(t, s, func(cfg *mlclient.Config) { cfg.CallTimeout = 5 * time.Second })

		start := time.Now()
		short, cancelShort := context.WithTimeout(t.Context(), 200*time.Millisecond)
		defer cancelShort()
		long, cancelLong := context.WithTimeout(t.Context(), time.Second)
		defer cancelLong()
		a := classifyAsync(short, c, "short")
		b := classifyAsync(long, c, "long")
		for _, out := range []<-chan outcome{a, b} {
			if o := <-out; o.err != nil {
				t.Fatalf("Classify: %v", o.err)
			}
		}

		batches := s.seen()
		if len(batches) != 1 {
			t.Fatalf("%d RPCs, want 1", len(batches))
		}
		got := batches[0].deadline.Sub(start)
		if got < 999*time.Millisecond || got > time.Second {
			t.Errorf("RPC deadline %v after start, want the latest caller deadline 1s", got)
		}
	})
}

// A call near the end of its budget must not shorten the RPC for the calls
// batched with it: each caller is held to its own budget by Classify.
func TestExpiringCallDoesNotFailItsBatch(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		const serverDelay, shortBudget = 100 * time.Millisecond, 50 * time.Millisecond
		s := slowServer(serverDelay)
		c := dial(t, s, func(cfg *mlclient.Config) { cfg.CallTimeout = time.Second })

		short, cancel := context.WithTimeout(t.Context(), shortBudget)
		defer cancel()
		expiring := classifyAsync(short, c, "expiring")
		fresh := classifyAsync(t.Context(), c, "fresh")

		o := <-fresh
		if o.err != nil {
			t.Fatalf("fresh call: %v, want a prediction: the expiring call cut the RPC short", o.err)
		}
		if want := float32(len("fresh")) / 100; o.pred.Insult != want {
			t.Errorf("fresh call: insult %v, want %v", o.pred.Insult, want)
		}
		if o := <-expiring; !isDeadline(o.err) || o.elapsed > shortBudget {
			t.Errorf("expiring call: error %v after %v, want deadline exceeded within %v", o.err, o.elapsed, shortBudget)
		}
		if n := len(s.seen()); n != 1 {
			t.Errorf("%d RPCs, want both calls in one batch", n)
		}
	})
}

func TestCallerLeavingAfterSendKeepsTheBatch(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		s := slowServer(100 * time.Millisecond)
		c := dial(t, s, nil)

		leaving, leave := context.WithCancel(t.Context())
		defer leave()
		gone := classifyAsync(leaving, c, "leaving")
		synctest.Wait()
		staying := classifyAsync(t.Context(), c, "staying")
		for len(s.seen()) == 0 {
			synctest.Wait()
			time.Sleep(time.Millisecond)
		}
		leave()

		if o := <-gone; !errors.Is(o.err, context.Canceled) {
			t.Errorf("leaving call: error %v, want context.Canceled", o.err)
		}
		if o := <-staying; o.err != nil {
			t.Errorf("staying call: %v: the first caller leaving cancelled the RPC", o.err)
		}
		if b := s.seen(); len(b) != 1 || len(b[0].texts) != 2 {
			t.Errorf("RPCs %+v, want one batch with both calls", b)
		}
	})
}

func TestCallTimeoutCountsFromQueueing(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		const callTimeout, maxWait = 300 * time.Millisecond, 20 * time.Millisecond
		s := newFakeServer()
		c := dial(t, s, func(cfg *mlclient.Config) {
			cfg.CallTimeout = callTimeout
			cfg.MaxWait = maxWait
		})

		start := time.Now()
		if _, err := c.Classify(t.Context(), "text"); err != nil {
			t.Fatalf("Classify: %v", err)
		}
		b := s.seen()[0]
		if sent := b.at.Sub(start); sent != maxWait {
			t.Fatalf("batch sent %v after Classify, want MaxWait %v", sent, maxWait)
		}
		if got := b.deadline.Sub(start); got < callTimeout-time.Millisecond || got > callTimeout {
			t.Errorf("RPC deadline %v after Classify, want CallTimeout %v: the wait for the batch is part of the budget",
				got, callTimeout)
		}
	})
}

// isDeadline accepts both ways a spent budget reaches the caller: its own
// context ending first, or the RPC's DEADLINE_EXCEEDED arriving first.
func isDeadline(err error) bool {
	return errors.Is(err, context.DeadlineExceeded) || status.Code(err) == codes.DeadlineExceeded
}

// hang blocks the RPC until its deadline: a server that accepted the batch and
// never answers.
func hang(ctx context.Context) error {
	<-ctx.Done()
	return ctx.Err()
}

// slowServer answers every batch after delay, or gives up at the RPC deadline.
func slowServer(delay time.Duration) *fakeServer {
	s := newFakeServer()
	s.handle = func(ctx context.Context) error {
		timer := time.NewTimer(delay)
		defer timer.Stop()
		select {
		case <-timer.C:
			return nil
		case <-ctx.Done():
			return ctx.Err()
		}
	}
	return s
}

func TestStalledServerNeverHoldsCallerPastCallTimeout(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		const calls, callTimeout, queue = 1000, 500 * time.Millisecond, 64
		s := newFakeServer()
		s.handle = hang
		c := dial(t, s, func(cfg *mlclient.Config) {
			cfg.CallTimeout = callTimeout
			cfg.QueueSize = queue
			cfg.MaxWait = 5 * time.Millisecond
		})

		outs := make([]<-chan outcome, calls)
		for i := range calls {
			outs[i] = classifyAsync(t.Context(), c, "x")
		}
		timedOut := 0
		for i, out := range outs {
			o := <-out
			switch {
			case isDeadline(o.err):
				timedOut++
			case errors.Is(o.err, mlclient.ErrOverloaded), errors.Is(o.err, mlclient.ErrUnavailable):
			default:
				t.Fatalf("call %d: error %v, want deadline exceeded, ErrOverloaded or ErrUnavailable", i, o.err)
			}
			// The fake clock has no scheduling delay, so the allowance over
			// CallTimeout is zero here.
			if o.elapsed > callTimeout {
				t.Errorf("call %d returned after %v, want at most CallTimeout %v", i, o.elapsed, callTimeout)
			}
		}
		if timedOut < queue {
			t.Errorf("%d calls timed out, want at least the %d the queue holds", timedOut, queue)
		}
	})
}

func TestCallerDeadlineShorterThanCallTimeoutIsHonoured(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		s := newFakeServer()
		s.handle = func(ctx context.Context) error {
			<-ctx.Done()
			return ctx.Err()
		}
		c := dial(t, s, func(cfg *mlclient.Config) { cfg.CallTimeout = 10 * time.Second })

		ctx, cancel := context.WithTimeout(t.Context(), 50*time.Millisecond)
		defer cancel()
		o := <-classifyAsync(ctx, c, "slow")
		if !errors.Is(o.err, context.DeadlineExceeded) && status.Code(o.err) != codes.DeadlineExceeded {
			t.Errorf("Classify error = %v, want deadline exceeded", o.err)
		}
		if o.elapsed > 50*time.Millisecond {
			t.Errorf("Classify returned after %v, want within the caller's 50ms", o.elapsed)
		}
	})
}

func TestRPCErrorReachesEveryCallerWithStatus(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		s := newFakeServer()
		s.handle = func(context.Context) error {
			return status.Error(codes.ResourceExhausted, "batch queue is full")
		}
		c := dial(t, s, nil)

		outs := []<-chan outcome{
			classifyAsync(t.Context(), c, "a"),
			classifyAsync(t.Context(), c, "b"),
			classifyAsync(t.Context(), c, "c"),
		}
		for i, out := range outs {
			if o := <-out; status.Code(o.err) != codes.ResourceExhausted {
				t.Errorf("caller %d: error %v, want status RESOURCE_EXHAUSTED", i, o.err)
			}
		}
		if n := len(s.seen()); n != 1 {
			t.Errorf("%d RPCs, want 1", n)
		}
	})
}

func TestClassifyRejectsTextOverServerLimit(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		s := newFakeServer()
		s.info.MaxTextBytes = 8
		c := dial(t, s, nil)

		if _, err := c.Classify(t.Context(), "123456789"); !errors.Is(err, mlclient.ErrTextTooLong) {
			t.Errorf("Classify error = %v, want ErrTextTooLong", err)
		}
		if _, err := c.Classify(t.Context(), "bad\xff"); !errors.Is(err, mlclient.ErrInvalidText) {
			t.Errorf("Classify of invalid UTF-8: error %v, want ErrInvalidText", err)
		}
		if _, err := c.Classify(t.Context(), "12345678"); err != nil {
			t.Errorf("Classify at the limit: %v", err)
		}
		if n := len(s.seen()); n != 1 {
			t.Errorf("%d RPCs, want 1: an oversized text must not fail a shared batch", n)
		}
	})
}

// failingServer answers with code while failing is set.
type failingServer struct {
	*fakeServer
	mu      sync.Mutex
	code    codes.Code
	failing bool
	gate    chan struct{} // when set, the next RPC waits for it to close
}

func newFailingServer(code codes.Code) *failingServer {
	f := &failingServer{fakeServer: newFakeServer(), code: code, failing: true}
	f.handle = func(ctx context.Context) error {
		f.mu.Lock()
		failing, code, gate := f.failing, f.code, f.gate
		f.gate = nil
		f.mu.Unlock()
		if gate != nil {
			select {
			case <-gate:
			case <-ctx.Done():
				return ctx.Err()
			}
		}
		if failing {
			return status.Error(code, "injected")
		}
		return nil
	}
	return f
}

func (f *failingServer) set(failing bool, gate chan struct{}) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.failing, f.gate = failing, gate
}

func TestBreaker(t *testing.T) {
	const failures, cooldown = 3, time.Second
	breakerConfig := func(cfg *mlclient.Config) {
		cfg.Breaker = mlclient.BreakerConfig{Failures: failures, Cooldown: cooldown}
		cfg.MaxWait = time.Millisecond
	}
	// open fails `failures` calls in a row and checks that the breaker opened.
	open := func(t *testing.T, c *mlclient.Client, s *failingServer) {
		t.Helper()
		before := len(s.seen())
		for i := range failures {
			if _, err := c.Classify(t.Context(), "x"); status.Code(err) != s.code {
				t.Fatalf("failure %d: error %v, want status %v", i, err, s.code)
			}
		}
		start := time.Now()
		if _, err := c.Classify(t.Context(), "x"); !errors.Is(err, mlclient.ErrUnavailable) {
			t.Fatalf("after %d failures: error %v, want ErrUnavailable", failures, err)
		}
		if waited := time.Since(start); waited != 0 {
			t.Errorf("ErrUnavailable after %v, want at once", waited)
		}
		if sent := len(s.seen()) - before; sent != failures {
			t.Errorf("%d RPCs, want %d: an open breaker must not reach the server", sent, failures)
		}
		if c.Ready() {
			t.Error("Ready() = true with the breaker open")
		}
	}

	for _, code := range []codes.Code{codes.Unavailable, codes.DeadlineExceeded} {
		t.Run("opens on "+code.String()+" and closes after a good probe", func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				s := newFailingServer(code)
				c := dial(t, s.fakeServer, breakerConfig)
				if !c.Ready() {
					t.Fatal("Ready() = false before any failure")
				}
				open(t, c, s)

				// Advances the bubble's fake clock; no real time passes. Wait
				// lets the cooldown timer that fires at the same instant run.
				time.Sleep(cooldown)
				synctest.Wait()
				gate := make(chan struct{})
				s.set(false, gate)
				probe := classifyAsync(t.Context(), c, "probe")
				synctest.Wait()
				if _, err := c.Classify(t.Context(), "x"); !errors.Is(err, mlclient.ErrUnavailable) {
					t.Errorf("second call during the probe: error %v, want ErrUnavailable", err)
				}
				close(gate)
				if o := <-probe; o.err != nil {
					t.Fatalf("probe: %v", o.err)
				}
				if !c.Ready() {
					t.Error("Ready() = false after a successful probe")
				}
				if _, err := c.Classify(t.Context(), "x"); err != nil {
					t.Errorf("call after the breaker closed: %v", err)
				}
			})
		})
	}

	t.Run("failed probe opens it again for a full cooldown", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			s := newFailingServer(codes.Unavailable)
			c := dial(t, s.fakeServer, breakerConfig)
			open(t, c, s)

			time.Sleep(cooldown)
			synctest.Wait()
			if _, err := c.Classify(t.Context(), "probe"); status.Code(err) != codes.Unavailable {
				t.Fatalf("probe: error %v, want status UNAVAILABLE", err)
			}
			if _, err := c.Classify(t.Context(), "x"); !errors.Is(err, mlclient.ErrUnavailable) {
				t.Fatalf("after a failed probe: error %v, want ErrUnavailable", err)
			}
			time.Sleep(cooldown - time.Millisecond)
			synctest.Wait()
			if _, err := c.Classify(t.Context(), "x"); !errors.Is(err, mlclient.ErrUnavailable) {
				t.Fatalf("before the second cooldown ends: error %v, want ErrUnavailable", err)
			}
			time.Sleep(time.Millisecond)
			synctest.Wait()
			s.set(false, nil)
			if _, err := c.Classify(t.Context(), "probe"); err != nil {
				t.Fatalf("second probe: %v", err)
			}
		})
	})

	t.Run("other codes and successes keep it closed", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			s := newFailingServer(codes.Unavailable)
			c := dial(t, s.fakeServer, breakerConfig)
			for i, code := range []codes.Code{
				codes.Unavailable, codes.Unavailable, codes.InvalidArgument,
				codes.Unavailable, codes.Unavailable, codes.ResourceExhausted,
				codes.Unavailable, codes.Unavailable,
			} {
				s.mu.Lock()
				s.code = code
				s.mu.Unlock()
				if _, err := c.Classify(t.Context(), "x"); status.Code(err) != code {
					t.Fatalf("call %d: error %v, want status %v", i, err, code)
				}
			}
			if !c.Ready() {
				t.Error("Ready() = false although no three transient failures were consecutive")
			}
		})
	})

	t.Run("opens when the server hangs", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			const callTimeout = 500 * time.Millisecond
			s := newFakeServer()
			s.handle = hang
			c := dial(t, s, func(cfg *mlclient.Config) {
				breakerConfig(cfg)
				cfg.CallTimeout = callTimeout
			})
			for i := range failures {
				o := <-classifyAsync(t.Context(), c, "x")
				if !isDeadline(o.err) || o.elapsed > callTimeout {
					t.Fatalf("call %d: error %v after %v, want deadline exceeded within %v", i, o.err, o.elapsed, callTimeout)
				}
				synctest.Wait()
			}
			if _, err := c.Classify(t.Context(), "x"); !errors.Is(err, mlclient.ErrUnavailable) {
				t.Fatalf("after %d hung RPCs: error %v, want ErrUnavailable", failures, err)
			}
			if c.Ready() {
				t.Error("Ready() = true with the breaker open")
			}
		})
	})

	t.Run("short caller deadlines on a slow healthy server keep it closed", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			s := slowServer(100 * time.Millisecond)
			c := dial(t, s, func(cfg *mlclient.Config) {
				breakerConfig(cfg)
				cfg.CallTimeout = time.Second
			})
			for i := range 10 * failures {
				ctx, cancel := context.WithTimeout(t.Context(), 50*time.Millisecond)
				_, err := c.Classify(ctx, "x")
				cancel()
				if !isDeadline(err) {
					t.Fatalf("call %d with a 50ms deadline: error %v, want deadline exceeded", i, err)
				}
				synctest.Wait()
			}
			if !c.Ready() {
				t.Error("Ready() = false: deadlines shorter than the server's latency opened the breaker")
			}
			if _, err := c.Classify(t.Context(), "x"); err != nil {
				t.Errorf("call with the full budget: %v", err)
			}
		})
	})

	t.Run("budget spent waiting in the client is not counted", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			const callTimeout, calls = 500 * time.Millisecond, 6
			// Each RPC takes 300ms of a 500ms budget, one at a time: the first
			// call is answered, the rest spend their budget behind it.
			s := slowServer(300 * time.Millisecond)
			c := dial(t, s, func(cfg *mlclient.Config) {
				cfg.Breaker = mlclient.BreakerConfig{Failures: 1, Cooldown: cooldown}
				cfg.MaxBatch = 1
				cfg.MaxInFlight = 1
				cfg.CallTimeout = callTimeout
			})
			outs := make([]<-chan outcome, calls)
			for i := range calls {
				outs[i] = classifyAsync(t.Context(), c, "x")
			}
			answered := 0
			for i, out := range outs {
				o := <-out
				switch {
				case o.err == nil:
					answered++
				case !isDeadline(o.err):
					t.Errorf("call %d: error %v, want deadline exceeded", i, o.err)
				}
				if o.elapsed > callTimeout {
					t.Errorf("call %d returned after %v, want at most CallTimeout %v", i, o.elapsed, callTimeout)
				}
			}
			synctest.Wait()
			if answered != 1 {
				t.Errorf("%d calls answered, want 1", answered)
			}
			if !c.Ready() {
				t.Error("Ready() = false: a budget spent in the queue opened the breaker")
			}
			if _, err := c.Classify(t.Context(), "x"); err != nil {
				t.Errorf("call after the overload: %v", err)
			}
		})
	})
}

func TestCloseWaitsForBatchesInFlight(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		gate := make(chan struct{})
		arrived := make(chan struct{}, 1)
		s := newFakeServer()
		s.handle = func(ctx context.Context) error {
			arrived <- struct{}{}
			select {
			case <-gate:
				return nil
			case <-ctx.Done():
				return ctx.Err()
			}
		}
		cfg := baseConfig()
		cfg.MaxBatch = 1
		cfg.MaxInFlight = 1
		cfg.DialOptions = []grpc.DialOption{serve(t, s)}
		c, err := mlclient.Dial(t.Context(), cfg, normalizerVersion)
		if err != nil {
			t.Fatalf("Dial: %v", err)
		}

		inFlight := classifyAsync(t.Context(), c, "in flight")
		<-arrived
		// With MaxInFlight 1 this call waits in the batcher, not on the server.
		waiting := classifyAsync(t.Context(), c, "waiting")
		synctest.Wait()
		closed := make(chan error, 1)
		go func() { closed <- c.Close() }()
		synctest.Wait()
		select {
		case err := <-closed:
			t.Fatalf("Close returned %v with a batch still in flight", err)
		default:
		}

		close(gate)
		if o := <-inFlight; o.err != nil {
			t.Errorf("in-flight call: %v", o.err)
		}
		if o := <-waiting; !errors.Is(o.err, mlclient.ErrClosed) {
			t.Errorf("call not yet sent: error %v, want ErrClosed", o.err)
		}
		if err := <-closed; err != nil {
			t.Errorf("Close: %v", err)
		}
		if _, err := c.Classify(t.Context(), "late"); !errors.Is(err, mlclient.ErrClosed) {
			t.Errorf("Classify after Close: error %v, want ErrClosed", err)
		}
	})
}

func TestBatchSizeMetric(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		s := newFakeServer()
		c := dial(t, s, func(cfg *mlclient.Config) { cfg.MaxBatch = 3 })
		outs := []<-chan outcome{
			classifyAsync(t.Context(), c, "a"),
			classifyAsync(t.Context(), c, "b"),
			classifyAsync(t.Context(), c, "c"),
		}
		for _, out := range outs {
			if o := <-out; o.err != nil {
				t.Fatalf("Classify: %v", o.err)
			}
		}
		const want = `
# HELP chatguard_ml_batch_size Items per ClassifyBatch RPC.
# TYPE chatguard_ml_batch_size histogram
chatguard_ml_batch_size_bucket{le="1"} 0
chatguard_ml_batch_size_bucket{le="2"} 0
chatguard_ml_batch_size_bucket{le="4"} 1
chatguard_ml_batch_size_bucket{le="8"} 1
chatguard_ml_batch_size_bucket{le="16"} 1
chatguard_ml_batch_size_bucket{le="32"} 1
chatguard_ml_batch_size_bucket{le="64"} 1
chatguard_ml_batch_size_bucket{le="+Inf"} 1
chatguard_ml_batch_size_sum 3
chatguard_ml_batch_size_count 1
`
		if err := testutil.CollectAndCompare(c, strings.NewReader(want), "chatguard_ml_batch_size"); err != nil {
			t.Error(err)
		}
	})
}
