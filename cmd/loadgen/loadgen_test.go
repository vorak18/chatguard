package main

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/santhosh-tekuri/jsonschema/v6"
	"go.uber.org/goleak"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/status"
	"google.golang.org/grpc/test/bufconn"

	pb "github.com/vorak18/chatguard/gen/go/chatguard/v1"
)

func TestMain(m *testing.M) {
	goleak.VerifyTestMain(m)
}

func answer(o outcome) call {
	return func(context.Context) outcome { return o }
}

// A server that stops answering for one second in the middle of the run. A
// closed loop would send nothing while it waits, so the pause would touch a
// handful of requests and leave p99 low.
func TestServerPauseShowsInP99(t *testing.T) {
	var gate sync.RWMutex
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if _, err := io.Copy(io.Discard, r.Body); err != nil {
			t.Errorf("read request: %v", err)
		}
		gate.RLock()
		defer gate.RUnlock()
		if _, err := io.WriteString(w, `{"degraded":false}`); err != nil {
			t.Errorf("write response: %v", err)
		}
	}))
	defer srv.Close()
	client := newHTTPClient()
	defer client.CloseIdleConnections()

	var pause sync.WaitGroup
	pause.Add(1)
	go func() {
		defer pause.Done()
		time.Sleep(1500 * time.Millisecond)
		gate.Lock()
		time.Sleep(time.Second)
		gate.Unlock()
	}()

	cfg := loadConfig{Rate: 200, Warmup: 500 * time.Millisecond, Duration: 4 * time.Second, Timeout: 5 * time.Second}
	got, err := run(context.Background(), cfg, httpTarget(client, srv.URL, []string{"привет"}))
	pause.Wait()
	if err != nil {
		t.Fatal(err)
	}
	if got.Requests != 800 || got.Errors != 0 || got.Shed != 0 {
		t.Fatalf("requests %d errors %d shed %d, want 800 0 0", got.Requests, got.Errors, got.Shed)
	}
	if got.Latency.P99 <= 500 {
		t.Errorf("p99 = %.1f ms, want above 500", got.Latency.P99)
	}
	if got.Latency.P50 >= 100 {
		t.Errorf("p50 = %.1f ms, want below 100", got.Latency.P50)
	}
}

func TestLatencyRunsFromTheScheduledMoment(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		// The dispatcher itself stalls once; calls are instant, so only a
		// clock that starts at the scheduled moment can see the stall.
		stall := func(i int) call {
			if i == 100 {
				time.Sleep(300 * time.Millisecond)
			}
			return answer(outcomeOK)
		}
		got, err := run(t.Context(), loadConfig{Rate: 100, Duration: 2 * time.Second, Timeout: time.Second}, stall)
		if err != nil {
			t.Fatal(err)
		}
		if got.Latency.Max < 299 || got.Latency.P90 < 100 {
			t.Errorf("max %.1f ms, p90 %.1f ms: the stall is missing from latency", got.Latency.Max, got.Latency.P90)
		}
	})
}

func TestRequestsDoNotWaitForResponses(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		start := time.Now()
		var sent []time.Duration
		slow := func(int) call {
			sent = append(sent, time.Since(start))
			return func(context.Context) outcome {
				time.Sleep(10 * time.Second)
				return outcomeOK
			}
		}
		got, err := run(t.Context(), loadConfig{Rate: 100, Duration: 2 * time.Second, Timeout: time.Minute}, slow)
		if err != nil {
			t.Fatal(err)
		}
		if len(sent) != 200 {
			t.Fatalf("sent %d requests, want 200", len(sent))
		}
		for i, at := range sent {
			if want := time.Duration(i) * 10 * time.Millisecond; at != want {
				t.Fatalf("request %d sent at %v, want %v", i, at, want)
			}
		}
		// 200 answers over the 11.99 s the last one took to arrive.
		if got.AchievedRPS < 16 || got.AchievedRPS > 17 {
			t.Errorf("achieved %.2f rps, want 200 answers / 11.99 s", got.AchievedRPS)
		}
	})
}

func TestWarmupIsNotMeasured(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		windows := 0
		cfg := loadConfig{
			Rate: 100, Warmup: time.Second, Duration: time.Second, Timeout: time.Minute,
			OnWindowStart: func() { windows++ },
		}
		got, err := run(t.Context(), cfg, func(i int) call {
			return func(context.Context) outcome {
				if i < 100 {
					time.Sleep(5 * time.Second)
					return outcomeError
				}
				return outcomeShed
			}
		})
		if err != nil {
			t.Fatal(err)
		}
		if got.Requests != 100 || got.Errors != 0 || got.Shed != 100 || windows != 1 {
			t.Errorf("requests %d errors %d shed %d windows %d, want 100 0 100 1",
				got.Requests, got.Errors, got.Shed, windows)
		}
		if got.Latency.Max > 1 {
			t.Errorf("max = %.1f ms, warmup leaked into the histogram", got.Latency.Max)
		}
	})
}

func TestCancelledRunReturnsAnError(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), time.Second)
		defer cancel()
		_, err := run(ctx, loadConfig{Rate: 10, Duration: time.Minute, Timeout: time.Second},
			func(int) call { return answer(outcomeOK) })
		if err == nil {
			t.Fatal("want an error: a partial run must not look like a result")
		}
	})
}

func TestHTTPOutcomes(t *testing.T) {
	bodies := []struct {
		name   string
		status int
		body   string
		want   outcome
	}{
		{"model answered", http.StatusOK, `{"degraded":false}`, outcomeOK},
		{"fallback decision", http.StatusOK, `{"degraded":true}`, outcomeShed},
		{"server error", http.StatusInternalServerError, `{"error":"x"}`, outcomeError},
		{"broken body", http.StatusOK, `{`, outcomeError},
	}
	for _, tc := range bodies {
		t.Run(tc.name, func(t *testing.T) {
			var got map[string]any
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if err := json.NewDecoder(r.Body).Decode(&got); err != nil {
					t.Errorf("request body: %v", err)
				}
				w.WriteHeader(tc.status)
				if _, err := io.WriteString(w, tc.body); err != nil {
					t.Errorf("write: %v", err)
				}
			}))
			defer srv.Close()
			client := newHTTPClient()
			defer client.CloseIdleConnections()
			if o := httpTarget(client, srv.URL, []string{"привет"})(0)(context.Background()); o != tc.want {
				t.Errorf("outcome %v, want %v", o, tc.want)
			}
			if got["text"] != "привет" || got["player_id"] == "" || got["channel_hint"] == "" {
				t.Errorf("request %v lacks text, player_id or channel_hint", got)
			}
		})
	}
}

type fakeModel struct {
	pb.UnimplementedToxicityClassifierServer
	code  codes.Code
	items chan []string
}

func (f *fakeModel) ClassifyBatch(_ context.Context, req *pb.ClassifyBatchRequest) (*pb.ClassifyBatchResponse, error) {
	texts := make([]string, len(req.GetItems()))
	for i, item := range req.GetItems() {
		texts[i] = item.GetText()
	}
	f.items <- texts
	if f.code != codes.OK {
		return nil, status.Error(f.code, "no")
	}
	return &pb.ClassifyBatchResponse{}, nil
}

func TestGRPCOutcomes(t *testing.T) {
	cases := []struct {
		code codes.Code
		want outcome
	}{
		{codes.OK, outcomeOK},
		{codes.ResourceExhausted, outcomeShed},
		{codes.DeadlineExceeded, outcomeShed},
		{codes.Unavailable, outcomeError},
		{codes.Internal, outcomeError},
	}
	for _, tc := range cases {
		t.Run(tc.code.String(), func(t *testing.T) {
			model := &fakeModel{code: tc.code, items: make(chan []string, 1)}
			listener := bufconn.Listen(1 << 16)
			server := grpc.NewServer()
			pb.RegisterToxicityClassifierServer(server, model)
			served := make(chan error, 1)
			go func() { served <- server.Serve(listener) }()
			conn, err := grpc.NewClient("passthrough:///bufnet",
				grpc.WithTransportCredentials(insecure.NewCredentials()),
				grpc.WithContextDialer(func(ctx context.Context, _ string) (net.Conn, error) {
					return listener.DialContext(ctx)
				}))
			if err != nil {
				t.Fatal(err)
			}
			defer func() {
				if err := conn.Close(); err != nil {
					t.Error(err)
				}
				server.Stop()
				if err := <-served; err != nil {
					t.Error(err)
				}
			}()

			target := grpcTarget(pb.NewToxicityClassifierClient(conn), []string{"а", "б", "в"}, 2)
			if o := target(1)(context.Background()); o != tc.want {
				t.Errorf("outcome %v, want %v", o, tc.want)
			}
			if texts := <-model.items; len(texts) != 2 || texts[0] != "в" || texts[1] != "а" {
				t.Errorf("batch 1 = %q, want the next two texts in order", texts)
			}
		})
	}
}

func TestResultMatchesTheReportSchema(t *testing.T) {
	raw, err := json.Marshal(loadResult{
		Scenario: "service_http", ModelID: "m", TargetRPS: 100, DurationS: 60, WarmupS: 10,
		stats: stats{Requests: 6000, AchievedRPS: 99.9, Latency: latency{P50: 1, P90: 2, P99: 3, P999: 4, Max: 5}},
	})
	if err != nil {
		t.Fatal(err)
	}
	doc, err := jsonschema.UnmarshalJSON(bytes.NewReader(raw))
	if err != nil {
		t.Fatal(err)
	}
	schema, err := jsonschema.NewCompiler().Compile("../../benchmarks/schema/report.schema.json#/properties/load/items")
	if err != nil {
		t.Fatal(err)
	}
	if err := schema.Validate(doc); err != nil {
		t.Error(err)
	}
}

func TestReadTextsDropsWhatTheServiceRejects(t *testing.T) {
	long := string(bytes.Repeat([]byte("a"), 1025))
	input := `{"text":"one"}` + "\n" + `{"text":"` + long + `"}` + "\n" + `{"text":""}` + "\n" + `{"text":"two"}` + "\n"
	got, err := readTexts(bytes.NewReader([]byte(input)), 1024)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 || got[0] != "one" || got[1] != "two" {
		t.Errorf("texts = %q, want one and two", got)
	}
	if _, err := readTexts(bytes.NewReader([]byte("{")), 1024); err == nil {
		t.Error("want an error for a broken line")
	}
}

func TestMeanBatchSizeComesFromTheServiceHistogram(t *testing.T) {
	before, err := parseMetrics(bytes.NewReader([]byte(
		"# HELP x y\nchatguard_ml_batch_size_sum 10\nchatguard_ml_batch_size_count 10\n")))
	if err != nil {
		t.Fatal(err)
	}
	after, err := parseMetrics(bytes.NewReader([]byte(
		"chatguard_ml_batch_size_sum 110\nchatguard_ml_batch_size_count 30\n" +
			"chatguard_degraded_total{reason=\"overloaded\"} 7\n")))
	if err != nil {
		t.Fatal(err)
	}
	if got := meanBatchSize(before, after); got == nil || *got != 5 {
		t.Errorf("mean batch size = %v, want 100 items / 20 batches", got)
	}
	if got := meanBatchSize(after, after); got != nil {
		t.Errorf("mean batch size = %v without batches, want none", *got)
	}
	if after[`chatguard_degraded_total{reason="overloaded"}`] != 7 {
		t.Errorf("labelled series are lost: %v", after)
	}
}
