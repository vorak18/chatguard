package httpapi

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"runtime/debug"
	"strconv"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/promhttp"
	"github.com/santhosh-tekuri/jsonschema/v6"

	"github.com/vorak18/chatguard/api"
	"github.com/vorak18/chatguard/internal/moderation"
)

const schemaURL = "https://chatguard.local/api/moderation.schema.json"

// Moderator is the moderation boundary; *moderation.Service implements it,
// tests substitute a fake.
type Moderator interface {
	Moderate(ctx context.Context, m moderation.Message) (moderation.Verdict, error)
}

// Config holds what the handlers need. Every field but ModelID is required.
type Config struct {
	Moderator Moderator
	// Ready backs /readyz: the model client is connected and its breaker closed.
	Ready func() bool
	// Registry is served on /metrics and gets the handlers' own metrics.
	Registry      *prometheus.Registry
	Logger        *slog.Logger
	MaxTextBytes  int // limits.max_text_bytes, counted in UTF-8 bytes of the decoded text
	PolicyVersion string
	ModelID       string // reported on verdicts that used the model
}

// Server routes the HTTP API. It is safe for concurrent use.
type Server struct {
	cfg       Config
	request   *jsonschema.Schema
	bodyLimit int64
	panics    prometheus.Counter
	mux       *http.ServeMux
}

// New compiles the request schema and registers the panic counter in
// cfg.Registry.
func New(cfg Config) (*Server, error) {
	switch {
	case cfg.Moderator == nil:
		return nil, errors.New("httpapi: Moderator is required")
	case cfg.Ready == nil:
		return nil, errors.New("httpapi: Ready is required")
	case cfg.Registry == nil:
		return nil, errors.New("httpapi: Registry is required")
	case cfg.Logger == nil:
		return nil, errors.New("httpapi: Logger is required")
	case cfg.MaxTextBytes <= 0:
		return nil, errors.New("httpapi: MaxTextBytes must be positive")
	case cfg.PolicyVersion == "":
		return nil, errors.New("httpapi: PolicyVersion is required")
	}
	request, err := compileRequestSchema()
	if err != nil {
		return nil, err
	}
	s := &Server{
		cfg:     cfg,
		request: request,
		// A JSON escape spells one byte of text in at most six bytes; 4 KiB
		// covers the other fields, which the schema caps at 64 characters.
		bodyLimit: 6*int64(cfg.MaxTextBytes) + 4096,
		panics: prometheus.NewCounter(prometheus.CounterOpts{
			Name: "chatguard_http_panics_total",
			Help: "Panics recovered in HTTP handlers.",
		}),
		mux: http.NewServeMux(),
	}
	if err := cfg.Registry.Register(s.panics); err != nil {
		return nil, fmt.Errorf("httpapi: register metrics: %w", err)
	}
	s.mux.HandleFunc("POST /v1/moderate", s.moderate)
	s.mux.HandleFunc("GET /healthz", func(w http.ResponseWriter, _ *http.Request) { s.writeText(w, http.StatusOK, "ok") })
	s.mux.HandleFunc("GET /readyz", s.readyz)
	s.mux.Handle("GET /metrics", promhttp.HandlerFor(cfg.Registry, promhttp.HandlerOpts{}))
	return s, nil
}

func compileRequestSchema() (*jsonschema.Schema, error) {
	doc, err := jsonschema.UnmarshalJSON(bytes.NewReader(api.ModerationSchema()))
	if err != nil {
		return nil, fmt.Errorf("httpapi: parse schema: %w", err)
	}
	c := jsonschema.NewCompiler()
	if err := c.AddResource(schemaURL, doc); err != nil {
		return nil, fmt.Errorf("httpapi: load schema: %w", err)
	}
	s, err := c.Compile(schemaURL + "#/$defs/request")
	if err != nil {
		return nil, fmt.Errorf("httpapi: compile request schema: %w", err)
	}
	return s, nil
}

// ServeHTTP recovers a panicking handler: the request gets 500, the panic is
// logged with its stack and counted, and the server keeps serving.
func (s *Server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	defer func() {
		v := recover()
		if v == nil {
			return
		}
		if err, ok := v.(error); ok && errors.Is(err, http.ErrAbortHandler) {
			panic(v)
		}
		s.panics.Inc()
		s.cfg.Logger.Error("handler panic", "method", r.Method, "path", r.URL.Path,
			"panic", fmt.Sprint(v), "stack", string(debug.Stack()))
		s.writeError(w, http.StatusInternalServerError, "internal error")
	}()
	s.mux.ServeHTTP(w, r)
}

type request struct {
	MessageID   string `json:"message_id"`
	PlayerID    string `json:"player_id"`
	ServerID    string `json:"server_id"`
	Text        string `json:"text"`
	ChannelHint string `json:"channel_hint"`
}

type response struct {
	MessageID      string   `json:"message_id,omitempty"`
	Action         string   `json:"action"`
	AdminAlert     bool     `json:"admin_alert"`
	Channel        string   `json:"channel"`
	Reasons        []reason `json:"reasons"`
	Scores         *scores  `json:"scores"`
	NormalizedText string   `json:"normalized_text"`
	Degraded       bool     `json:"degraded"`
	ModelID        string   `json:"model_id,omitempty"`
	PolicyVersion  string   `json:"policy_version"`
}

type scores struct {
	Obscenity json.Number `json:"obscenity"`
	Insult    json.Number `json:"insult"`
	Threat    json.Number `json:"threat"`
}

type reason struct {
	Code          string      `json:"code"`
	Label         string      `json:"label,omitempty"`
	Score         json.Number `json:"score,omitempty"`
	Threshold     json.Number `json:"threshold,omitempty"`
	ToxicEvents   *int        `json:"toxic_events,omitempty"`
	WindowSeconds *int64      `json:"window_seconds,omitempty"`
	Matches       int         `json:"matches,omitempty"`
}

func (s *Server) moderate(w http.ResponseWriter, r *http.Request) {
	raw, err := io.ReadAll(http.MaxBytesReader(w, r.Body, s.bodyLimit))
	if err != nil {
		var tooLarge *http.MaxBytesError
		if errors.As(err, &tooLarge) {
			s.writeError(w, http.StatusRequestEntityTooLarge, fmt.Sprintf("body over %d bytes", tooLarge.Limit))
			return
		}
		s.writeError(w, http.StatusBadRequest, "read body: "+err.Error())
		return
	}
	doc, err := jsonschema.UnmarshalJSON(bytes.NewReader(raw))
	if err != nil {
		s.writeError(w, http.StatusBadRequest, "malformed JSON: "+err.Error())
		return
	}
	if err := s.request.Validate(doc); err != nil {
		s.writeError(w, http.StatusBadRequest, "request violates the schema: "+err.Error())
		return
	}
	var req request
	if err := json.Unmarshal(raw, &req); err != nil {
		s.writeError(w, http.StatusBadRequest, "malformed request: "+err.Error())
		return
	}
	if len(req.Text) > s.cfg.MaxTextBytes {
		s.writeError(w, http.StatusRequestEntityTooLarge,
			fmt.Sprintf("text is %d bytes, limit %d", len(req.Text), s.cfg.MaxTextBytes))
		return
	}

	msg := moderation.Message{MessageID: req.MessageID, PlayerID: req.PlayerID, ServerID: req.ServerID, Text: req.Text}
	if req.ChannelHint != "" {
		// The schema has already restricted the hint to known names.
		msg.ChannelHint, _ = moderation.ChannelByName(req.ChannelHint)
	}
	v, err := s.cfg.Moderator.Moderate(r.Context(), msg)
	switch {
	case errors.Is(err, context.Canceled), errors.Is(err, context.DeadlineExceeded):
		s.writeError(w, http.StatusServiceUnavailable, "request ended before a decision")
		return
	case err != nil:
		s.cfg.Logger.Error("moderate", "message_id", req.MessageID, "error", err)
		s.writeError(w, http.StatusInternalServerError, "internal error")
		return
	}
	s.writeJSON(w, http.StatusOK, s.response(v))
}

func (s *Server) response(v moderation.Verdict) response {
	resp := response{
		MessageID:      v.MessageID,
		Action:         v.Action.String(),
		AdminAlert:     v.AdminAlert,
		Channel:        v.Channel.String(),
		Reasons:        make([]reason, len(v.Reasons)),
		NormalizedText: v.NormalizedText,
		Degraded:       v.Degraded,
		PolicyVersion:  s.cfg.PolicyVersion,
	}
	if v.Scores != nil {
		resp.Scores = &scores{
			Obscenity: probability(v.Scores.Obscenity),
			Insult:    probability(v.Scores.Insult),
			Threat:    probability(v.Scores.Threat),
		}
		resp.ModelID = s.cfg.ModelID
	}
	for i, r := range v.Reasons {
		out := reason{Code: string(r.Code), Matches: r.Matches}
		// Each code carries its own fields, as the schema documents them.
		switch out.Code {
		case "label_threshold":
			out.Label, out.Score, out.Threshold = r.Label.String(), probability(r.Score), probability(r.Threshold)
		case "serial_toxicity":
			events, seconds := r.ToxicEvents, int64(r.Window.Seconds())
			out.ToxicEvents, out.WindowSeconds = &events, &seconds
		}
		resp.Reasons[i] = out
	}
	return resp
}

// probability writes a float32 in its shortest decimal form, so 0.99 is
// written as 0.99 and not as 0.9900000095367432.
func probability(p float32) json.Number {
	return json.Number(strconv.FormatFloat(float64(p), 'g', -1, 32))
}

func (s *Server) readyz(w http.ResponseWriter, _ *http.Request) {
	if !s.cfg.Ready() {
		s.writeText(w, http.StatusServiceUnavailable, "not ready")
		return
	}
	s.writeText(w, http.StatusOK, "ready")
}

func (s *Server) writeError(w http.ResponseWriter, code int, msg string) {
	s.writeJSON(w, code, struct {
		Error string `json:"error"`
	}{msg})
}

func (s *Server) writeJSON(w http.ResponseWriter, code int, body any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	if err := json.NewEncoder(w).Encode(body); err != nil {
		s.cfg.Logger.Warn("write response", "error", err)
	}
}

func (s *Server) writeText(w http.ResponseWriter, code int, msg string) {
	w.Header().Set("Content-Type", "text/plain; charset=utf-8")
	w.WriteHeader(code)
	if _, err := io.WriteString(w, msg+"\n"); err != nil {
		s.cfg.Logger.Warn("write response", "error", err)
	}
}
