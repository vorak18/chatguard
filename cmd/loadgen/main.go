// Command loadgen offers a constant request rate to ml.server over gRPC or to
// the service over HTTP, open loop, and prints one "load" item of the
// benchmark report as JSON.
//
//	loadgen -scenario ml_grpc_direct -addr 127.0.0.1:15051 -batch 8 -rate 100 -texts norm.jsonl
//	loadgen -scenario service_http -url http://127.0.0.1:8080 -rate 100 -texts raw.jsonl
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"

	pb "github.com/vorak18/chatguard/gen/go/chatguard/v1"
)

const (
	scenarioGRPC = "ml_grpc_direct"
	scenarioHTTP = "service_http"
)

type options struct {
	scenario string
	addr     string
	url      string
	texts    string
	modelID  string
	rate     float64
	batch    int
	maxBytes int
	warmup   time.Duration
	duration time.Duration
	timeout  time.Duration
}

type loadResult struct {
	Scenario  string  `json:"scenario"`
	ModelID   string  `json:"model_id,omitempty"`
	TargetRPS float64 `json:"target_rps"`
	DurationS float64 `json:"duration_s"`
	WarmupS   float64 `json:"warmup_s"`
	// MeanBatchSize is items per ClassifyBatch call: fixed in the direct
	// scenario, measured by the service otherwise.
	MeanBatchSize *float64 `json:"mean_batch_size"`
	stats
}

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	err := execute(ctx, os.Args[1:])
	stop()
	if err != nil {
		fmt.Fprintln(os.Stderr, "loadgen:", err)
		os.Exit(1)
	}
}

func parseOptions(args []string) (options, error) {
	var o options
	fs := flag.NewFlagSet("loadgen", flag.ContinueOnError)
	fs.StringVar(&o.scenario, "scenario", "", scenarioGRPC+" or "+scenarioHTTP)
	fs.StringVar(&o.addr, "addr", "127.0.0.1:15051", "ml.server address")
	fs.StringVar(&o.url, "url", "http://127.0.0.1:8080", "service base URL")
	fs.StringVar(&o.texts, "texts", "", "JSONL file with a text field")
	fs.StringVar(&o.modelID, "model-id", "", "recorded in the result")
	fs.Float64Var(&o.rate, "rate", 100, "requests per second")
	fs.IntVar(&o.batch, "batch", 1, "texts per gRPC call")
	fs.IntVar(&o.maxBytes, "max-text-bytes", 1024, "longer texts are left out")
	fs.DurationVar(&o.warmup, "warmup", 10*time.Second, "load before the measured window")
	fs.DurationVar(&o.duration, "duration", 60*time.Second, "measured window")
	fs.DurationVar(&o.timeout, "timeout", 10*time.Second, "per request")
	if err := fs.Parse(args); err != nil {
		return options{}, fmt.Errorf("parse flags: %w", err)
	}
	switch {
	case o.scenario != scenarioGRPC && o.scenario != scenarioHTTP:
		return options{}, fmt.Errorf("-scenario must be %s or %s", scenarioGRPC, scenarioHTTP)
	case o.texts == "":
		return options{}, errors.New("-texts is required")
	case o.batch < 1:
		return options{}, errors.New("-batch must be positive")
	}
	return o, nil
}

func execute(ctx context.Context, args []string) (err error) {
	o, err := parseOptions(args)
	if err != nil {
		return err
	}
	file, err := os.Open(o.texts)
	if err != nil {
		return fmt.Errorf("open texts: %w", err)
	}
	defer file.Close()
	texts, err := readTexts(file, o.maxBytes)
	if err != nil {
		return fmt.Errorf("%s: %w", o.texts, err)
	}

	cfg := loadConfig{Rate: o.rate, Warmup: o.warmup, Duration: o.duration, Timeout: o.timeout}
	result := loadResult{
		Scenario: o.scenario, ModelID: o.modelID, TargetRPS: o.rate,
		DurationS: o.duration.Seconds(), WarmupS: o.warmup.Seconds(),
	}
	if o.scenario == scenarioGRPC {
		conn, err := grpc.NewClient(o.addr, grpc.WithTransportCredentials(insecure.NewCredentials()))
		if err != nil {
			return fmt.Errorf("dial %s: %w", o.addr, err)
		}
		defer func() { err = errors.Join(err, conn.Close()) }()
		if result.stats, err = run(ctx, cfg, grpcTarget(pb.NewToxicityClassifierClient(conn), texts, o.batch)); err != nil {
			return err
		}
		size := float64(o.batch)
		result.MeanBatchSize = &size
	} else if result.stats, result.MeanBatchSize, err = runHTTP(ctx, cfg, o.url, texts); err != nil {
		return err
	}
	if err := json.NewEncoder(os.Stdout).Encode(result); err != nil {
		return fmt.Errorf("write result: %w", err)
	}
	return nil
}

// runHTTP also reads the service's metrics around the measured window: the
// batch sizes go into the result, the causes of degraded answers to the log.
func runHTTP(ctx context.Context, cfg loadConfig, base string, texts []string) (stats, *float64, error) {
	client := newHTTPClient()
	defer client.CloseIdleConnections()
	type scraped struct {
		series map[string]float64
		err    error
	}
	atStart := make(chan scraped, 1)
	cfg.OnWindowStart = func() {
		go func() {
			series, err := scrape(ctx, client, base+"/metrics")
			atStart <- scraped{series, err}
		}()
	}
	measured, err := run(ctx, cfg, httpTarget(client, base, texts))
	if err != nil {
		return stats{}, nil, err
	}
	before := <-atStart
	if before.err != nil {
		return stats{}, nil, before.err
	}
	after, err := scrape(ctx, client, base+"/metrics")
	if err != nil {
		return stats{}, nil, err
	}
	for name, value := range after {
		if strings.HasPrefix(name, "chatguard_degraded_total") && value > before.series[name] {
			slog.Info("degraded answers in the window", "series", name, "count", value-before.series[name])
		}
	}
	return measured, meanBatchSize(before.series, after), nil
}

func scrape(ctx context.Context, client *http.Client, url string) (series map[string]float64, err error) {
	ctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return nil, fmt.Errorf("build metrics request: %w", err)
	}
	resp, err := client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("scrape %s: %w", url, err)
	}
	defer func() { err = errors.Join(err, resp.Body.Close()) }()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("scrape %s: status %d", url, resp.StatusCode)
	}
	return parseMetrics(resp.Body)
}
