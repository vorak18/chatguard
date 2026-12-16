// Command chatguard serves the moderation HTTP API.
//
// Flags, each with an environment variable that sets its default:
//
//	-config            CHATGUARD_CONFIG     policy file (configs/policy.yaml)
//	-listen            CHATGUARD_HTTP_ADDR  HTTP address (:8080)
//	-ml-addr           CHATGUARD_ML_ADDR    ml.server gRPC address (localhost:15051)
//	-log-level         CHATGUARD_LOG_LEVEL  debug, info, warn or error (info)
//	-ml-max-batch      CHATGUARD_ML_MAX_BATCH     texts per ClassifyBatch RPC (8)
//	-ml-max-wait       CHATGUARD_ML_MAX_WAIT      how long a partial batch waits for more texts (5ms)
//	-ml-queue          CHATGUARD_ML_QUEUE         texts waiting for a batch before load is shed (64)
//	-ml-call-timeout   CHATGUARD_ML_CALL_TIMEOUT  model budget of one message, queue included (500ms)
//	-ml-wait                                how long to retry the model at startup (3m)
//	-shutdown-timeout                       grace period for requests after SIGINT/SIGTERM (15s)
//
// The default model port is 15051 because Windows reserves 50000-50159 on the
// development machine for Hyper-V.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"strconv"
	"syscall"
	"time"
)

type options struct {
	configPath      string
	listen          string
	mlAddr          string
	logLevel        string
	mlWait          time.Duration
	shutdownTimeout time.Duration
	mlMaxBatch      int
	mlMaxWait       time.Duration
	mlQueue         int
	mlCallTimeout   time.Duration
}

func parseOptions(args []string, getenv func(string) string) (options, error) {
	envOr := func(key, fallback string) string {
		if v := getenv(key); v != "" {
			return v
		}
		return fallback
	}
	var envErr error
	envInt := func(key string, fallback int) int {
		v := getenv(key)
		if v == "" {
			return fallback
		}
		n, err := strconv.Atoi(v)
		if err != nil {
			envErr = errors.Join(envErr, fmt.Errorf("%s: %w", key, err))
		}
		return n
	}
	envDuration := func(key string, fallback time.Duration) time.Duration {
		v := getenv(key)
		if v == "" {
			return fallback
		}
		d, err := time.ParseDuration(v)
		if err != nil {
			envErr = errors.Join(envErr, fmt.Errorf("%s: %w", key, err))
		}
		return d
	}
	var o options
	fs := flag.NewFlagSet("chatguard", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	fs.StringVar(&o.configPath, "config", envOr("CHATGUARD_CONFIG", "configs/policy.yaml"), "policy file")
	fs.StringVar(&o.listen, "listen", envOr("CHATGUARD_HTTP_ADDR", ":8080"), "HTTP listen address")
	fs.StringVar(&o.mlAddr, "ml-addr", envOr("CHATGUARD_ML_ADDR", "localhost:15051"), "ml.server gRPC address")
	fs.StringVar(&o.logLevel, "log-level", envOr("CHATGUARD_LOG_LEVEL", "info"), "debug, info, warn or error")
	fs.DurationVar(&o.mlWait, "ml-wait", 3*time.Minute, "how long to retry the model at startup")
	fs.DurationVar(&o.shutdownTimeout, "shutdown-timeout", 15*time.Second, "grace period for requests on shutdown")
	fs.IntVar(&o.mlMaxBatch, "ml-max-batch", envInt("CHATGUARD_ML_MAX_BATCH", defaultMLMaxBatch),
		"texts per ClassifyBatch RPC")
	fs.DurationVar(&o.mlMaxWait, "ml-max-wait", envDuration("CHATGUARD_ML_MAX_WAIT", defaultMLMaxWait),
		"how long a partial batch waits for more texts")
	fs.IntVar(&o.mlQueue, "ml-queue", envInt("CHATGUARD_ML_QUEUE", defaultMLQueue),
		"texts waiting for a batch before load is shed")
	fs.DurationVar(&o.mlCallTimeout, "ml-call-timeout", envDuration("CHATGUARD_ML_CALL_TIMEOUT", defaultMLCallTimeout),
		"model budget of one message, queue included")
	if envErr != nil {
		return options{}, fmt.Errorf("environment: %w", envErr)
	}
	if err := fs.Parse(args); err != nil {
		return options{}, fmt.Errorf("parse flags: %w", err)
	}
	switch {
	case o.mlMaxBatch <= 0:
		return options{}, fmt.Errorf("ml max batch must be positive, got %d", o.mlMaxBatch)
	case o.mlMaxWait <= 0:
		return options{}, fmt.Errorf("ml max wait must be positive, got %v", o.mlMaxWait)
	case o.mlQueue <= 0:
		return options{}, fmt.Errorf("ml queue must be positive, got %d", o.mlQueue)
	case o.mlCallTimeout <= 0:
		return options{}, fmt.Errorf("ml call timeout must be positive, got %v", o.mlCallTimeout)
	}
	if fs.NArg() > 0 {
		return options{}, fmt.Errorf("unexpected arguments: %q", fs.Args())
	}
	var level slog.Level
	if err := level.UnmarshalText([]byte(o.logLevel)); err != nil {
		return options{}, fmt.Errorf("log level: %w", err)
	}
	return o, nil
}

func main() {
	if err := run(os.Args[1:], os.Getenv); err != nil {
		fmt.Fprintln(os.Stderr, "chatguard:", err)
		os.Exit(1)
	}
}

func run(args []string, getenv func(string) string) error {
	opts, err := parseOptions(args, getenv)
	if err != nil {
		return err
	}
	var level slog.Level
	if err := level.UnmarshalText([]byte(opts.logLevel)); err != nil {
		return fmt.Errorf("log level: %w", err)
	}
	log := slog.New(slog.NewJSONHandler(os.Stdout, &slog.HandlerOptions{Level: level}))

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	a, err := newApp(ctx, opts, log)
	if err != nil {
		return err
	}
	srv := &http.Server{
		Addr:              opts.listen,
		Handler:           a.handler,
		ReadHeaderTimeout: 5 * time.Second,
		ReadTimeout:       10 * time.Second,
		WriteTimeout:      10 * time.Second,
		IdleTimeout:       2 * time.Minute,
		ErrorLog:          slog.NewLogLogger(log.Handler(), slog.LevelWarn),
	}

	sweepDone := make(chan struct{})
	go func() {
		defer close(sweepDone)
		a.sweep(ctx, log)
	}()
	served := make(chan error, 1)
	go func() { served <- srv.ListenAndServe() }()
	log.Info("serving", "listen", opts.listen, "ml_addr", opts.mlAddr, "model_id", a.modelID,
		"policy_version", a.policyVersion)

	var serveErr error
	select {
	case err := <-served:
		serveErr = fmt.Errorf("http server: %w", err)
		stop()
	case <-ctx.Done():
		log.Info("shutting down", "timeout", opts.shutdownTimeout)
		shutdownCtx, cancel := context.WithTimeout(context.Background(), opts.shutdownTimeout)
		defer cancel()
		if err := srv.Shutdown(shutdownCtx); err != nil {
			serveErr = fmt.Errorf("http shutdown: %w", err)
		}
		if err := <-served; !errors.Is(err, http.ErrServerClosed) {
			serveErr = errors.Join(serveErr, fmt.Errorf("http server: %w", err))
		}
	}
	<-sweepDone
	if err := a.close(); err != nil {
		serveErr = errors.Join(serveErr, err)
	}
	log.Info("stopped")
	return serveErr
}
