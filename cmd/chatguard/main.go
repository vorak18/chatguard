// Command chatguard serves the moderation HTTP API.
//
// Flags, each with an environment variable that sets its default:
//
//	-config            CHATGUARD_CONFIG     policy file (configs/policy.yaml)
//	-listen            CHATGUARD_HTTP_ADDR  HTTP address (:8080)
//	-ml-addr           CHATGUARD_ML_ADDR    ml.server gRPC address (localhost:15051)
//	-log-level         CHATGUARD_LOG_LEVEL  debug, info, warn or error (info)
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
}

func parseOptions(args []string, getenv func(string) string) (options, error) {
	envOr := func(key, fallback string) string {
		if v := getenv(key); v != "" {
			return v
		}
		return fallback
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
	if err := fs.Parse(args); err != nil {
		return options{}, fmt.Errorf("parse flags: %w", err)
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
