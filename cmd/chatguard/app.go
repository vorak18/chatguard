package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"os"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/collectors"

	"github.com/vorak18/chatguard/internal/deobfuscator"
	"github.com/vorak18/chatguard/internal/httpapi"
	"github.com/vorak18/chatguard/internal/mlclient"
	"github.com/vorak18/chatguard/internal/moderation"
	"github.com/vorak18/chatguard/internal/policy"
	"github.com/vorak18/chatguard/internal/profanity"
	"github.com/vorak18/chatguard/internal/window"
)

// Batching defaults for ml.server with one worker on the development machine
// (Xeon E5-2670 v2, ONNX on CPU). There a batch of 8 takes 17.9 ms and a batch
// of 32 takes 122 ms, so batches of 8 score 8 / 17.9 ms = 447 texts/s against
// 262 texts/s for 32.
//
// A call at the back of a full queue waits for the mlMaxInFlight batches
// already sent (4 * 8 = 32 texts) and the queue ahead of it:
// (64 + 32) / 447 texts/s = 215 ms. That is under half of the 500 ms
// CallTimeout, so even the last queued call reaches the server with more than
// half of its budget, and its DEADLINE_EXCEEDED still counts for the breaker.
// The former queue of 512 took (512 + 32) / 447 = 1.2 s to drain.
//
// CallTimeout bounds how long a chat line waits for the model before the
// channel fallback applies.
const (
	defaultMLMaxBatch    = 8
	defaultMLMaxWait     = 5 * time.Millisecond
	defaultMLQueue       = 64
	defaultMLCallTimeout = 500 * time.Millisecond
)

// mlMaxInFlight stays below ml.server's one worker plus eight queued batches,
// so the client sheds load before the server answers RESOURCE_EXHAUSTED.
const mlMaxInFlight = 4

func mlConfig(opts options) mlclient.Config {
	return mlclient.Config{
		Addr:        opts.mlAddr,
		MaxBatch:    opts.mlMaxBatch,
		MaxWait:     opts.mlMaxWait,
		QueueSize:   opts.mlQueue,
		MaxInFlight: mlMaxInFlight,
		CallTimeout: opts.mlCallTimeout,
		Breaker:     mlclient.BreakerConfig{Failures: 5, Cooldown: 5 * time.Second},
	}
}

const mlRetryInterval = 2 * time.Second

type app struct {
	handler       http.Handler
	client        *mlclient.Client
	tracker       *window.Tracker
	sweepEvery    time.Duration
	modelID       string
	policyVersion string
}

func newApp(ctx context.Context, opts options, log *slog.Logger) (*app, error) {
	cfg, err := policy.LoadConfig(opts.configPath)
	if err != nil {
		return nil, err
	}
	version, err := policyVersion(opts.configPath, cfg)
	if err != nil {
		return nil, err
	}
	engine, err := policy.New(cfg)
	if err != nil {
		return nil, err
	}
	normalizer, err := deobfuscator.New(deobfuscator.Options{})
	if err != nil {
		return nil, fmt.Errorf("deobfuscator: %w", err)
	}
	dict, err := profanity.New()
	if err != nil {
		return nil, fmt.Errorf("profanity: %w", err)
	}
	tracker, err := window.New(window.Config{
		Horizon:    cfg.Escalation.Horizon,
		MaxEvents:  cfg.Window.MaxEventsPerPlayer,
		MaxPlayers: cfg.Window.MaxPlayers,
		Shards:     cfg.Window.Shards,
	})
	if err != nil {
		return nil, err
	}
	client, err := dialModel(ctx, opts, log)
	if err != nil {
		return nil, err
	}
	if calibrated := cfg.Calibration.ModelID; calibrated != client.ModelID() {
		// Thresholds fitted to one model's score scale misfire on another's.
		log.Warn("thresholds were calibrated for another model",
			"calibrated_for", calibrated, "serving", client.ModelID())
	}

	svc := moderation.New(normalizer, dict, client, engine, tracker, time.Now)
	registry := prometheus.NewRegistry()
	for _, c := range []prometheus.Collector{
		collectors.NewGoCollector(),
		collectors.NewProcessCollector(collectors.ProcessCollectorOpts{}),
		client,
		svc,
	} {
		if err := registry.Register(c); err != nil {
			return nil, errors.Join(fmt.Errorf("register metrics: %w", err), client.Close())
		}
	}
	handler, err := httpapi.New(httpapi.Config{
		Moderator:     svc,
		Ready:         client.Ready,
		Registry:      registry,
		Logger:        log,
		MaxTextBytes:  cfg.Limits.MaxTextBytes,
		PolicyVersion: version,
		ModelID:       client.ModelID(),
	})
	if err != nil {
		return nil, errors.Join(err, client.Close())
	}
	return &app{
		handler:       handler,
		client:        client,
		tracker:       tracker,
		sweepEvery:    cfg.Window.SweepInterval,
		modelID:       client.ModelID(),
		policyVersion: version,
	}, nil
}

// policyVersion names the exact policy file: its format version and the
// first 12 hex digits of its sha256.
func policyVersion(path string, cfg policy.Config) (string, error) {
	raw, err := os.ReadFile(path) // #nosec G304 -- the operator chooses the config path
	if err != nil {
		return "", fmt.Errorf("hash policy %q: %w", path, err)
	}
	sum := sha256.Sum256(raw)
	return fmt.Sprintf("%d:%s", cfg.Version, hex.EncodeToString(sum[:6])), nil
}

// dialModel retries while ml.server is starting: it listens before the model
// is loaded and answers UNAVAILABLE until then. An incompatible model is not
// retried.
func dialModel(ctx context.Context, opts options, log *slog.Logger) (*mlclient.Client, error) {
	ctx, cancel := context.WithTimeout(ctx, opts.mlWait)
	defer cancel()
	for {
		client, err := mlclient.Dial(ctx, mlConfig(opts), deobfuscator.Version)
		if err == nil {
			log.Info("model connected", "model_id", client.ModelID(), "normalizer", deobfuscator.Version)
			return client, nil
		}
		if errors.Is(err, mlclient.ErrNormalizerMismatch) || errors.Is(err, mlclient.ErrMaxBatchTooLarge) {
			return nil, err
		}
		log.Warn("model not ready, retrying", "ml_addr", opts.mlAddr, "error", err, "retry_in", mlRetryInterval)
		retry := time.NewTimer(mlRetryInterval)
		select {
		case <-retry.C:
		case <-ctx.Done():
			retry.Stop()
			return nil, fmt.Errorf("model at %s not ready within %v: %w", opts.mlAddr, opts.mlWait, err)
		}
	}
}

// sweep drops idle players from the window until ctx ends.
func (a *app) sweep(ctx context.Context, log *slog.Logger) {
	ticker := time.NewTicker(a.sweepEvery)
	defer ticker.Stop()
	for {
		select {
		case now := <-ticker.C:
			if removed := a.tracker.Sweep(now); removed > 0 {
				log.Debug("window sweep", "removed_players", removed)
			}
		case <-ctx.Done():
			return
		}
	}
}

func (a *app) close() error { return a.client.Close() }
