package main

import (
	"context"
	"errors"
	"fmt"
	"math"
	"sync"
	"time"

	"github.com/HdrHistogram/hdrhistogram-go"
)

type outcome uint8

const (
	outcomeOK outcome = iota
	// outcomeShed is an answer without a model result: the service's
	// degraded fallback, or the model server refusing a batch.
	outcomeShed
	outcomeError
)

// call sends one prepared request and waits for its answer.
type call func(context.Context) outcome

// target prepares request i. It runs on the dispatcher, the call on a
// goroutine of its own.
type target func(i int) call

type loadConfig struct {
	Rate     float64 // requests per second
	Warmup   time.Duration
	Duration time.Duration // measured window after the warmup
	Timeout  time.Duration // per request
	// OnWindowStart is called once, on the dispatcher, before the first
	// measured request. It must not block.
	OnWindowStart func()
}

// latency holds percentiles in milliseconds.
type latency struct {
	P50  float64 `json:"p50"`
	P90  float64 `json:"p90"`
	P99  float64 `json:"p99"`
	P999 float64 `json:"p999"`
	Max  float64 `json:"max"`
}

// stats covers the requests scheduled inside the measured window.
type stats struct {
	Requests int `json:"requests"`
	Errors   int `json:"errors"`
	Shed     int `json:"shed"`
	// AchievedRPS counts answered requests, shed ones included, over the
	// window stretched to the last answer.
	AchievedRPS float64 `json:"achieved_rps"`
	Latency     latency `json:"latency_ms"`
}

type recorder struct {
	mu       sync.Mutex
	latency  *hdrhistogram.Histogram // microseconds
	outcomes [3]int
	last     time.Time
	err      error
}

func (r *recorder) record(o outcome, scheduled, done time.Time) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.outcomes[o]++
	if done.After(r.last) {
		r.last = done
	}
	if err := r.latency.RecordValue(done.Sub(scheduled).Microseconds()); err != nil {
		r.err = errors.Join(r.err, fmt.Errorf("record latency: %w", err))
	}
}

// run is an open loop: request i is sent at start+i/Rate whether or not
// earlier ones were answered, and its latency runs from that scheduled moment.
// A stall of the server or of the dispatcher is therefore charged to every
// request that was due during it, which corrects for coordinated omission.
// Requests in flight are bounded by Rate*Timeout.
func run(ctx context.Context, cfg loadConfig, next target) (stats, error) {
	if cfg.Rate <= 0 || cfg.Duration <= 0 || cfg.Warmup < 0 || cfg.Timeout <= 0 {
		return stats{}, fmt.Errorf("invalid load config %+v", cfg)
	}
	total := int(math.Round(cfg.Rate * (cfg.Warmup + cfg.Duration).Seconds()))
	warmup := int(math.Round(cfg.Rate * cfg.Warmup.Seconds()))
	if total <= warmup {
		return stats{}, fmt.Errorf("%g rps over %v schedules no request in the measured window", cfg.Rate, cfg.Duration)
	}
	offset := func(i int) time.Duration {
		return time.Duration(math.Round(float64(i) * float64(time.Second) / cfg.Rate))
	}
	rec := &recorder{latency: hdrhistogram.New(1, (10 * time.Minute).Microseconds(), 3)}

	var inFlight sync.WaitGroup
	defer inFlight.Wait()
	start := time.Now()
	due := time.NewTimer(0)
	defer due.Stop()
	for i := range total {
		scheduled := start.Add(offset(i))
		if wait := time.Until(scheduled); wait > 0 {
			due.Reset(wait)
			select {
			case <-due.C:
			case <-ctx.Done():
			}
		}
		if err := ctx.Err(); err != nil {
			return stats{}, fmt.Errorf("run stopped after %d of %d requests: %w", i, total, err)
		}
		if i == warmup && cfg.OnWindowStart != nil {
			cfg.OnWindowStart()
		}
		send := next(i)
		inFlight.Go(func() {
			callCtx, cancel := context.WithTimeout(ctx, cfg.Timeout)
			defer cancel()
			o := send(callCtx)
			if i >= warmup {
				rec.record(o, scheduled, time.Now())
			}
		})
	}
	inFlight.Wait()
	if err := ctx.Err(); err != nil {
		return stats{}, fmt.Errorf("run stopped while waiting for answers: %w", err)
	}
	if rec.err != nil {
		return stats{}, rec.err
	}

	ms := func(microseconds int64) float64 { return float64(microseconds) / 1000 }
	window := max(cfg.Duration, rec.last.Sub(start.Add(offset(warmup))))
	return stats{
		Requests:    total - warmup,
		Errors:      rec.outcomes[outcomeError],
		Shed:        rec.outcomes[outcomeShed],
		AchievedRPS: float64(rec.outcomes[outcomeOK]+rec.outcomes[outcomeShed]) / window.Seconds(),
		Latency: latency{
			P50:  ms(rec.latency.ValueAtQuantile(50)),
			P90:  ms(rec.latency.ValueAtQuantile(90)),
			P99:  ms(rec.latency.ValueAtQuantile(99)),
			P999: ms(rec.latency.ValueAtQuantile(99.9)),
			Max:  ms(rec.latency.Max()),
		},
	}, nil
}
