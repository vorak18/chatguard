//go:build integration

package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/santhosh-tekuri/jsonschema/v6"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	healthpb "google.golang.org/grpc/health/grpc_health_v1"

	"github.com/vorak18/chatguard/api"
)

// repoRoot is where make and uv run; the test runs in cmd/chatguard.
const repoRoot = "../.."

// newestBaseline returns the newest TF-IDF run under var/models/baseline,
// relative to the repository root.
func newestBaseline(t *testing.T) string {
	t.Helper()
	entries, err := os.ReadDir(filepath.Join(repoRoot, "var", "models", "baseline"))
	if err != nil {
		t.Fatalf("no baseline model (run make train-baseline): %v", err)
	}
	var runs []string
	for _, e := range entries {
		if e.IsDir() {
			runs = append(runs, e.Name())
		}
	}
	if len(runs) == 0 {
		t.Fatal("var/models/baseline has no runs (run make train-baseline)")
	}
	slices.Sort(runs)
	return filepath.ToSlash(filepath.Join("var", "models", "baseline", runs[len(runs)-1]))
}

func freeAddr(t *testing.T) string {
	t.Helper()
	var lc net.ListenConfig
	l, err := lc.Listen(t.Context(), "tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	addr := l.Addr().String()
	if err := l.Close(); err != nil {
		t.Fatal(err)
	}
	return addr
}

// startModelServer runs `uv run python -m ml.server` with the baseline model
// and returns once grpc.health reports SERVING.
func startModelServer(t *testing.T) string {
	t.Helper()
	addr := freeAddr(t)
	ctx, cancel := context.WithCancel(context.Background())
	cmd := exec.CommandContext(ctx, "uv", "run", "python", "-m", "ml.server", // #nosec G204 -- fixed program; the model dir and address come from this test
		"--model-dir", newestBaseline(t), "--backend", "tfidf", "--listen", addr)
	cmd.Dir = repoRoot
	killTree(cmd)
	// Backstop: a descendant that survives the kill must not hang Wait.
	cmd.WaitDelay = 10 * time.Second
	var logs lockedBuffer
	cmd.Stdout, cmd.Stderr = &logs, &logs
	if err := cmd.Start(); err != nil {
		cancel()
		t.Fatalf("start ml.server: %v", err)
	}
	exited := make(chan error, 1)
	go func() { exited <- cmd.Wait() }()
	t.Cleanup(func() {
		cancel()
		err := <-exited
		var exitErr *exec.ExitError
		if err != nil && !errors.As(err, &exitErr) {
			t.Errorf("ml.server: %v", err)
		}
		if t.Failed() {
			t.Logf("ml.server output:\n%s", logs.String())
		}
	})

	waitCtx, stop := context.WithTimeout(t.Context(), 3*time.Minute)
	defer stop()
	conn, err := grpc.NewClient(addr, grpc.WithTransportCredentials(insecure.NewCredentials()))
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := conn.Close(); err != nil {
			t.Error(err)
		}
	}()
	watch, err := healthpb.NewHealthClient(conn).Watch(waitCtx, &healthpb.HealthCheckRequest{}, grpc.WaitForReady(true))
	if err != nil {
		t.Fatalf("health watch: %v", err)
	}
	for {
		resp, err := watch.Recv()
		if err != nil {
			select {
			case err := <-exited:
				t.Fatalf("ml.server exited before SERVING: %v\n%s", err, logs.String())
			default:
			}
			t.Fatalf("health watch: %v", err)
		}
		if resp.GetStatus() == healthpb.HealthCheckResponse_SERVING {
			return addr
		}
	}
}

type integrationReply struct {
	status int
	body   []byte
}

func TestIntegrationModerateThroughHTTP(t *testing.T) {
	if testing.Short() {
		t.Skip("starts the Python model server")
	}
	mlAddr := startModelServer(t)

	opts, err := parseOptions([]string{
		"-config", filepath.Join(repoRoot, "configs", "policy.yaml"),
		"-ml-addr", mlAddr,
		"-ml-wait", "30s",
	}, func(string) string { return "" })
	if err != nil {
		t.Fatal(err)
	}
	a, err := newApp(t.Context(), opts, slog.New(slog.NewJSONHandler(io.Discard, nil)))
	if err != nil {
		t.Fatalf("newApp: %v", err)
	}
	t.Cleanup(func() {
		if err := a.close(); err != nil {
			t.Errorf("close app: %v", err)
		}
	})
	srv := httptest.NewServer(a.handler)
	t.Cleanup(srv.Close)

	texts := []string{
		"привет, как дела", "/me достал ствол", "/do на столе лежит пистолет", "/b кто админ",
		"/vr продам машину", "/ad открылась автомастерская", "/try открыть дверь", "/todo сказал*спокойно",
		"я тебя найду и убью", "ты тупой идиот", "/b ну ты и сука", "/me с.у.к.а",
		"давай встретимся у банка", "/b лаги на сервере", "хорошая погода сегодня", "ты урод",
		"/me улыбается", "пошли в больницу", "/b ты конченый", "ну и бля",
	}
	replies := make([]integrationReply, len(texts))
	var wg sync.WaitGroup
	for i, text := range texts {
		wg.Go(func() {
			body, err := json.Marshal(map[string]string{
				"message_id": fmt.Sprintf("it-%02d", i), "player_id": fmt.Sprintf("player-%d", i%3), "text": text,
			})
			if err != nil {
				t.Error(err)
				return
			}
			req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, srv.URL+"/v1/moderate", bytes.NewReader(body))
			if err != nil {
				t.Error(err)
				return
			}
			resp, err := srv.Client().Do(req)
			if err != nil {
				t.Error(err)
				return
			}
			raw, err := io.ReadAll(resp.Body)
			if closeErr := resp.Body.Close(); closeErr != nil {
				t.Error(closeErr)
			}
			if err != nil {
				t.Error(err)
				return
			}
			replies[i] = integrationReply{status: resp.StatusCode, body: raw}
		})
	}
	wg.Wait()

	schema := compileResponseSchema(t)
	for i, r := range replies {
		if r.status != http.StatusOK {
			t.Errorf("%q: status %d: %s", texts[i], r.status, r.body)
			continue
		}
		doc, err := jsonschema.UnmarshalJSON(bytes.NewReader(r.body))
		if err != nil {
			t.Fatal(err)
		}
		if err := schema.Validate(doc); err != nil {
			t.Errorf("%q: response violates the schema: %v", texts[i], err)
		}
		var v struct {
			Action   string `json:"action"`
			Degraded bool   `json:"degraded"`
			ModelID  string `json:"model_id"`
			Channel  string `json:"channel"`
		}
		if err := json.Unmarshal(r.body, &v); err != nil {
			t.Fatal(err)
		}
		if v.Degraded || !strings.HasPrefix(v.ModelID, "tfidf_linear-") {
			t.Errorf("%q: degraded=%v model_id=%q, want scores from the baseline", texts[i], v.Degraded, v.ModelID)
		}
		if strings.HasPrefix(texts[i], "/me с.у.к.а") && (v.Action != "block" || v.Channel != "rp_command") {
			t.Errorf("%q: %s in %s, want block in rp_command", texts[i], v.Action, v.Channel)
		}
		t.Logf("%-32q %s", texts[i], r.body)
	}

	req, err := http.NewRequestWithContext(t.Context(), http.MethodGet, srv.URL+"/readyz", nil)
	if err != nil {
		t.Fatal(err)
	}
	resp, err := srv.Client().Do(req)
	if err != nil {
		t.Fatal(err)
	}
	if err := resp.Body.Close(); err != nil {
		t.Error(err)
	}
	if resp.StatusCode != http.StatusOK {
		t.Errorf("/readyz status %d, want 200", resp.StatusCode)
	}
}

func compileResponseSchema(t *testing.T) *jsonschema.Schema {
	t.Helper()
	const url = "https://chatguard.local/api/moderation.schema.json"
	doc, err := jsonschema.UnmarshalJSON(bytes.NewReader(api.ModerationSchema()))
	if err != nil {
		t.Fatal(err)
	}
	c := jsonschema.NewCompiler()
	if err := c.AddResource(url, doc); err != nil {
		t.Fatal(err)
	}
	s, err := c.Compile(url + "#/$defs/response")
	if err != nil {
		t.Fatal(err)
	}
	return s
}

// lockedBuffer collects the server output, written by exec's copy goroutine
// while the test may read it.
type lockedBuffer struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (b *lockedBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.Write(p)
}

func (b *lockedBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.String()
}
