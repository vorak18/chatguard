package httpapi_test

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/santhosh-tekuri/jsonschema/v6"
	"go.uber.org/goleak"

	"github.com/vorak18/chatguard/api"
	"github.com/vorak18/chatguard/internal/httpapi"
	"github.com/vorak18/chatguard/internal/moderation"
	"github.com/vorak18/chatguard/internal/policy"
)

func TestMain(m *testing.M) {
	goleak.VerifyTestMain(m)
}

const (
	schemaURL    = "https://chatguard.local/api/moderation.schema.json"
	maxTextBytes = 64
)

func compileSchema(t *testing.T, def string) *jsonschema.Schema {
	t.Helper()
	doc, err := jsonschema.UnmarshalJSON(bytes.NewReader(api.ModerationSchema()))
	if err != nil {
		t.Fatal(err)
	}
	c := jsonschema.NewCompiler()
	if err := c.AddResource(schemaURL, doc); err != nil {
		t.Fatal(err)
	}
	s, err := c.Compile(schemaURL + "#/$defs/" + def)
	if err != nil {
		t.Fatal(err)
	}
	return s
}

// fakeModerator returns verdict, or calls panicWith, and records the messages.
type fakeModerator struct {
	mu        sync.Mutex
	verdict   moderation.Verdict
	err       error
	panicWith any
	got       []moderation.Message
}

func (f *fakeModerator) Moderate(_ context.Context, m moderation.Message) (moderation.Verdict, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.got = append(f.got, m)
	if f.panicWith != nil {
		panic(f.panicWith)
	}
	return f.verdict, f.err
}

func (f *fakeModerator) calls() []moderation.Message {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]moderation.Message(nil), f.got...)
}

type fixture struct {
	srv       *httptest.Server
	moderator *fakeModerator
	registry  *prometheus.Registry
	logs      *syncBuffer
	ready     *readyFlag
}

type syncBuffer struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (b *syncBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.Write(p)
}

func (b *syncBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.String()
}

type readyFlag struct {
	mu    sync.Mutex
	ready bool
}

func (r *readyFlag) get() bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.ready
}

func (r *readyFlag) set(v bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.ready = v
}

func newFixture(t *testing.T) *fixture {
	t.Helper()
	f := &fixture{
		moderator: &fakeModerator{},
		registry:  prometheus.NewRegistry(),
		logs:      &syncBuffer{},
		ready:     &readyFlag{ready: true},
	}
	h, err := httpapi.New(httpapi.Config{
		Moderator:     f.moderator,
		Ready:         f.ready.get,
		Registry:      f.registry,
		Logger:        slog.New(slog.NewJSONHandler(f.logs, nil)),
		MaxTextBytes:  maxTextBytes,
		PolicyVersion: "1+val:abc",
		ModelID:       "rubert_tiny2-test",
	})
	if err != nil {
		t.Fatal(err)
	}
	f.srv = httptest.NewServer(h)
	t.Cleanup(f.srv.Close)
	return f
}

// reply is what a test reads from a response after its body is closed.
type reply struct {
	StatusCode int
	Header     http.Header
}

func (f *fixture) do(t *testing.T, method, path, body string) (reply, []byte) {
	t.Helper()
	req, err := http.NewRequestWithContext(t.Context(), method, f.srv.URL+path, strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := f.srv.Client().Do(req)
	if err != nil {
		t.Fatal(err)
	}
	raw, err := io.ReadAll(resp.Body)
	if closeErr := resp.Body.Close(); closeErr != nil {
		t.Fatal(closeErr)
	}
	if err != nil {
		t.Fatal(err)
	}
	return reply{StatusCode: resp.StatusCode, Header: resp.Header}, raw
}

func validate(t *testing.T, s *jsonschema.Schema, raw []byte) {
	t.Helper()
	doc, err := jsonschema.UnmarshalJSON(bytes.NewReader(raw))
	if err != nil {
		t.Fatalf("response is not JSON: %v\n%s", err, raw)
	}
	if err := s.Validate(doc); err != nil {
		t.Errorf("response violates the schema: %v\n%s", err, raw)
	}
}

func TestModerateAnswersBySchema(t *testing.T) {
	responseSchema := compileSchema(t, "response")
	cases := []struct {
		name    string
		body    string
		verdict moderation.Verdict
		wantMsg moderation.Message
		check   func(t *testing.T, resp map[string]any)
	}{
		{
			name: "ic threat with scores and an alert",
			body: `{"message_id":"m1","player_id":"p1","server_id":"s1","text":"я тебя найду"}`,
			verdict: moderation.Verdict{
				MessageID: "m1", Channel: policy.ChannelIC, Action: policy.ActionAllow, AdminAlert: true,
				Scores:         &policy.Scores{Obscenity: 0.01, Insult: 0.2, Threat: 0.99},
				NormalizedText: "я тебя найду",
				Reasons: []moderation.Reason{{Reason: policy.Reason{
					Code: policy.ReasonLabelThreshold, Label: policy.LabelThreat, Score: 0.99, Threshold: 0.97,
				}}},
			},
			wantMsg: moderation.Message{MessageID: "m1", PlayerID: "p1", ServerID: "s1", Text: "я тебя найду"},
			check: func(t *testing.T, resp map[string]any) {
				t.Helper()
				expect(t, resp, "action", "allow")
				expect(t, resp, "admin_alert", true)
				expect(t, resp, "channel", "ic")
				expect(t, resp, "model_id", "rubert_tiny2-test")
				expect(t, resp, "policy_version", "1+val:abc")
				expect(t, resp, "message_id", "m1")
				reason := resp["reasons"].([]any)[0].(map[string]any)
				expect(t, reason, "label", "threat")
			},
		},
		{
			name: "rp command blocked for profanity carries matches",
			body: `{"player_id":"p1","text":"/me с.у.к.а и бля"}`,
			verdict: moderation.Verdict{
				Channel: policy.ChannelRPCommand, Action: policy.ActionBlock,
				Scores:         &policy.Scores{},
				NormalizedText: "сука и бля",
				Reasons:        []moderation.Reason{{Reason: policy.Reason{Code: policy.ReasonProfanity}, Matches: 2}},
			},
			wantMsg: moderation.Message{PlayerID: "p1", Text: "/me с.у.к.а и бля"},
			check: func(t *testing.T, resp map[string]any) {
				t.Helper()
				expect(t, resp, "action", "block")
				reason := resp["reasons"].([]any)[0].(map[string]any)
				expect(t, reason, "code", "profanity")
				expect(t, reason, "matches", float64(2))
				if _, ok := resp["message_id"]; ok {
					t.Error("message_id present although the request had none")
				}
			},
		},
		{
			name: "degraded ooc verdict has null scores",
			body: `{"player_id":"p1","text":"всем привет","channel_hint":"ooc"}`,
			verdict: moderation.Verdict{
				Channel: policy.ChannelOOC, Action: policy.ActionAllow, Degraded: true,
				NormalizedText: "всем привет",
				Reasons:        []moderation.Reason{{Reason: policy.Reason{Code: policy.ReasonMLUnavailable}}},
			},
			wantMsg: moderation.Message{PlayerID: "p1", Text: "всем привет", ChannelHint: policy.ChannelOOC},
			check: func(t *testing.T, resp map[string]any) {
				t.Helper()
				expect(t, resp, "degraded", true)
				if s, ok := resp["scores"]; !ok || s != nil {
					t.Errorf("scores = %v, want null", s)
				}
				if _, ok := resp["model_id"]; ok {
					t.Error("model_id present on a verdict made without the model")
				}
			},
		},
		{
			name: "serial toxicity carries the window",
			body: `{"player_id":"p1","text":"/b ты тупой"}`,
			verdict: moderation.Verdict{
				Channel: policy.ChannelOOC, Action: policy.ActionBlock, AdminAlert: true,
				Scores: &policy.Scores{Insult: 1},
				Reasons: []moderation.Reason{
					{Reason: policy.Reason{Code: policy.ReasonLabelThreshold, Label: policy.LabelInsult, Score: 1, Threshold: 0.98}},
					{Reason: policy.Reason{Code: policy.ReasonSerialToxicity, ToxicEvents: 4, Window: 3*time.Minute + 500*time.Millisecond}},
				},
			},
			wantMsg: moderation.Message{PlayerID: "p1", Text: "/b ты тупой"},
			check: func(t *testing.T, resp map[string]any) {
				t.Helper()
				reason := resp["reasons"].([]any)[1].(map[string]any)
				expect(t, reason, "toxic_events", float64(4))
				expect(t, reason, "window_seconds", float64(180))
			},
		},
		{
			name: "no reasons is an empty array",
			body: `{"player_id":"p1","text":"привет","channel_hint":"rp_command"}`,
			verdict: moderation.Verdict{
				Channel: policy.ChannelIC, Action: policy.ActionAllow, Scores: &policy.Scores{},
			},
			wantMsg: moderation.Message{PlayerID: "p1", Text: "привет", ChannelHint: policy.ChannelRPCommand},
			check: func(t *testing.T, resp map[string]any) {
				t.Helper()
				if r, ok := resp["reasons"].([]any); !ok || len(r) != 0 {
					t.Errorf("reasons = %v, want []", resp["reasons"])
				}
			},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			f := newFixture(t)
			f.moderator.verdict = tc.verdict
			resp, raw := f.do(t, http.MethodPost, "/v1/moderate", tc.body)
			if resp.StatusCode != http.StatusOK {
				t.Fatalf("status %d, want 200: %s", resp.StatusCode, raw)
			}
			if ct := resp.Header.Get("Content-Type"); ct != "application/json" {
				t.Errorf("Content-Type = %q, want application/json", ct)
			}
			validate(t, responseSchema, raw)
			var body map[string]any
			if err := json.Unmarshal(raw, &body); err != nil {
				t.Fatal(err)
			}
			tc.check(t, body)
			if got := f.moderator.calls(); len(got) != 1 || got[0] != tc.wantMsg {
				t.Errorf("moderator got %+v, want %+v", got, tc.wantMsg)
			}
		})
	}
}

func expect(t *testing.T, obj map[string]any, key string, want any) {
	t.Helper()
	if got, ok := obj[key]; !ok || got != want {
		t.Errorf("%s = %v (present %v), want %v", key, got, ok, want)
	}
}

func TestModerateRejectsInvalidRequests(t *testing.T) {
	cases := []struct {
		name string
		body string
	}{
		{"malformed json", `{"player_id":"p1","text":`},
		{"not an object", `["p1","text"]`},
		{"missing player id", `{"text":"привет"}`},
		{"empty player id", `{"player_id":"","text":"привет"}`},
		{"missing text", `{"player_id":"p1"}`},
		{"empty text", `{"player_id":"p1","text":""}`},
		{"text of a wrong type", `{"player_id":"p1","text":42}`},
		{"unknown field", `{"player_id":"p1","text":"привет","mute":true}`},
		{"unknown channel hint", `{"player_id":"p1","text":"привет","channel_hint":"admin"}`},
		{"player id over 64 characters", `{"player_id":"` + strings.Repeat("п", 65) + `","text":"привет"}`},
		{"trailing data", `{"player_id":"p1","text":"привет"} {}`},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			f := newFixture(t)
			resp, raw := f.do(t, http.MethodPost, "/v1/moderate", tc.body)
			if resp.StatusCode != http.StatusBadRequest {
				t.Errorf("status %d, want 400: %s", resp.StatusCode, raw)
			}
			checkErrorBody(t, raw)
			if n := len(f.moderator.calls()); n != 0 {
				t.Errorf("moderator called %d times for an invalid request", n)
			}
		})
	}
}

func checkErrorBody(t *testing.T, raw []byte) {
	t.Helper()
	var body struct {
		Error string `json:"error"`
	}
	if err := json.Unmarshal(raw, &body); err != nil || body.Error == "" {
		t.Errorf("error body %q, want {\"error\": ...}", raw)
	}
}

func TestModerateTextLimit(t *testing.T) {
	// Cyrillic letters take two bytes: the limit is in bytes, not characters.
	atLimit := strings.Repeat("я", maxTextBytes/2)
	cases := []struct {
		name string
		body string
		want int
	}{
		{"text at the byte limit", `{"player_id":"p1","text":"` + atLimit + `"}`, http.StatusOK},
		{"text one byte over", `{"player_id":"p1","text":"` + atLimit + `a"}`, http.StatusRequestEntityTooLarge},
		{"escaped text over the limit", `{"player_id":"p1","text":"` + strings.Repeat(`я`, maxTextBytes/2+1) + `"}`, http.StatusRequestEntityTooLarge},
		{"body far over any text limit", `{"player_id":"p1","text":"` + strings.Repeat("я", 1<<20) + `"}`, http.StatusRequestEntityTooLarge},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			f := newFixture(t)
			f.moderator.verdict = moderation.Verdict{Scores: &policy.Scores{}}
			resp, raw := f.do(t, http.MethodPost, "/v1/moderate", tc.body)
			if resp.StatusCode != tc.want {
				t.Fatalf("status %d, want %d: %.200s", resp.StatusCode, tc.want, raw)
			}
			if tc.want != http.StatusOK {
				checkErrorBody(t, raw)
				if n := len(f.moderator.calls()); n != 0 {
					t.Errorf("moderator called %d times for an oversized text", n)
				}
			}
		})
	}
}

func TestModerateOnlyAcceptsPost(t *testing.T) {
	f := newFixture(t)
	if resp, _ := f.do(t, http.MethodGet, "/v1/moderate", ""); resp.StatusCode != http.StatusMethodNotAllowed {
		t.Errorf("GET status %d, want 405", resp.StatusCode)
	}
}

func TestModeratorFailures(t *testing.T) {
	cases := []struct {
		name string
		err  error
		want int
	}{
		{"internal error", errors.New("boom"), http.StatusInternalServerError},
		{"caller went away", context.Canceled, http.StatusServiceUnavailable},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			f := newFixture(t)
			f.moderator.err = tc.err
			resp, raw := f.do(t, http.MethodPost, "/v1/moderate", `{"player_id":"p1","text":"привет"}`)
			if resp.StatusCode != tc.want {
				t.Errorf("status %d, want %d", resp.StatusCode, tc.want)
			}
			checkErrorBody(t, raw)
		})
	}
}

func TestPanicIsRecoveredLoggedAndCounted(t *testing.T) {
	f := newFixture(t)
	f.moderator.panicWith = "classifier exploded"
	resp, raw := f.do(t, http.MethodPost, "/v1/moderate", `{"player_id":"p1","text":"привет"}`)
	if resp.StatusCode != http.StatusInternalServerError {
		t.Errorf("status %d, want 500", resp.StatusCode)
	}
	checkErrorBody(t, raw)
	if logs := f.logs.String(); !strings.Contains(logs, "classifier exploded") {
		t.Errorf("panic value not logged: %s", logs)
	}

	const want = `
# HELP chatguard_http_panics_total Panics recovered in HTTP handlers.
# TYPE chatguard_http_panics_total counter
chatguard_http_panics_total 1
`
	if err := testutil.GatherAndCompare(f.registry, strings.NewReader(want), "chatguard_http_panics_total"); err != nil {
		t.Error(err)
	}

	f.moderator.mu.Lock()
	f.moderator.panicWith = nil
	f.moderator.verdict = moderation.Verdict{Scores: &policy.Scores{}}
	f.moderator.mu.Unlock()
	if resp, _ := f.do(t, http.MethodPost, "/v1/moderate", `{"player_id":"p1","text":"привет"}`); resp.StatusCode != http.StatusOK {
		t.Errorf("status after a recovered panic %d, want 200", resp.StatusCode)
	}
}

func TestProbes(t *testing.T) {
	f := newFixture(t)
	if resp, _ := f.do(t, http.MethodGet, "/healthz", ""); resp.StatusCode != http.StatusOK {
		t.Errorf("/healthz status %d, want 200", resp.StatusCode)
	}
	if resp, _ := f.do(t, http.MethodGet, "/readyz", ""); resp.StatusCode != http.StatusOK {
		t.Errorf("/readyz status %d while ready, want 200", resp.StatusCode)
	}
	f.ready.set(false)
	if resp, _ := f.do(t, http.MethodGet, "/readyz", ""); resp.StatusCode != http.StatusServiceUnavailable {
		t.Errorf("/readyz status %d while not ready, want 503", resp.StatusCode)
	}
	f.ready.set(true)

	counter := prometheus.NewCounter(prometheus.CounterOpts{Name: "chatguard_test_total", Help: "Test."})
	f.registry.MustRegister(counter)
	counter.Inc()
	resp, raw := f.do(t, http.MethodGet, "/metrics", "")
	if resp.StatusCode != http.StatusOK || !bytes.Contains(raw, []byte("chatguard_test_total 1")) {
		t.Errorf("/metrics status %d, body lacks the registry's metrics:\n%s", resp.StatusCode, raw)
	}
}

func TestNewRejectsIncompleteConfig(t *testing.T) {
	base := httpapi.Config{
		Moderator: &fakeModerator{}, Ready: func() bool { return true }, Registry: prometheus.NewRegistry(),
		Logger: slog.New(slog.DiscardHandler), MaxTextBytes: 1, PolicyVersion: "1",
	}
	cases := []struct {
		name  string
		tweak func(*httpapi.Config)
	}{
		{"no moderator", func(c *httpapi.Config) { c.Moderator = nil }},
		{"no readiness", func(c *httpapi.Config) { c.Ready = nil }},
		{"no registry", func(c *httpapi.Config) { c.Registry = nil }},
		{"no logger", func(c *httpapi.Config) { c.Logger = nil }},
		{"zero text limit", func(c *httpapi.Config) { c.MaxTextBytes = 0 }},
		{"no policy version", func(c *httpapi.Config) { c.PolicyVersion = "" }},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cfg := base
			tc.tweak(&cfg)
			if _, err := httpapi.New(cfg); err == nil {
				t.Error("New accepted an incomplete config")
			}
		})
	}
}
