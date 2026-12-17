package moderation

import (
	"context"
	"errors"
	"fmt"
	"strconv"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/prometheus/client_golang/prometheus"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"

	"github.com/vorak18/chatguard/internal/deobfuscator"
	"github.com/vorak18/chatguard/internal/mlclient"
	"github.com/vorak18/chatguard/internal/policy"
	"github.com/vorak18/chatguard/internal/profanity"
	"github.com/vorak18/chatguard/internal/window"
)

// Classifier is the model boundary; *mlclient.Client implements it, tests
// substitute a fake.
type Classifier interface {
	Classify(ctx context.Context, text string) (mlclient.Prediction, error)
}

// Message is one chat line as the game server sent it.
type Message struct {
	MessageID, PlayerID, ServerID, Text string
	// ChannelHint applies when Text has no command prefix.
	ChannelHint policy.Channel
}

// Reason is a policy reason plus what only this package knows.
type Reason struct {
	policy.Reason
	// Matches is the number of profane tokens; set on ReasonProfanity only.
	Matches int
}

// Verdict is the outcome of one message.
type Verdict struct {
	MessageID  string
	Channel    policy.Channel
	Action     policy.Action
	AdminAlert bool
	Degraded   bool
	Reasons    []Reason
	// Scores is nil when the decision was made without the model.
	Scores         *policy.Scores
	NormalizedText string
}

// Service runs the moderation pipeline. It is safe for concurrent use and
// implements prometheus.Collector for its own metrics.
type Service struct {
	normalizer *deobfuscator.Normalizer
	profanity  *profanity.Detector
	classifier Classifier
	engine     *policy.Engine
	window     *window.Tracker
	now        func() time.Time

	duration  *prometheus.HistogramVec
	decisions *prometheus.CounterVec
	degraded  *prometheus.CounterVec
}

// New wires the pipeline. now is read at the start and at the end of each
// message; the window records the message at its start time.
func New(n *deobfuscator.Normalizer, p *profanity.Detector, c Classifier, e *policy.Engine, w *window.Tracker, now func() time.Time) *Service {
	return &Service{
		normalizer: n,
		profanity:  p,
		classifier: c,
		engine:     e,
		window:     w,
		now:        now,
		duration: prometheus.NewHistogramVec(prometheus.HistogramOpts{
			Name:    "chatguard_request_duration_seconds",
			Help:    "Time to moderate one message, by channel and action.",
			Buckets: []float64{.001, .0025, .005, .01, .025, .05, .1, .25, .5, 1},
		}, []string{"channel", "action"}),
		decisions: prometheus.NewCounterVec(prometheus.CounterOpts{
			Name: "chatguard_decisions_total",
			Help: "Moderation decisions by channel, action and admin alert.",
		}, []string{"channel", "action", "admin_alert"}),
		degraded: prometheus.NewCounterVec(prometheus.CounterOpts{
			Name: "chatguard_degraded_total",
			Help: "Decisions made without model scores, by cause.",
		}, []string{"reason"}),
	}
}

// Moderate decides on one message and records it in the player's window.
// The model failing is not an error: the verdict is degraded. The error is
// non-nil only when ctx ended, and then nothing is recorded.
func (s *Service) Moderate(ctx context.Context, m Message) (Verdict, error) {
	start := s.now()
	channel, body := policy.ParseChannel(m.Text, m.ChannelHint)
	normalized := s.normalizer.Normalize(body).Text
	profane := s.profanity.Find(normalized)

	pred, mlErr := s.classify(ctx, normalized)
	if err := ctx.Err(); err != nil {
		return Verdict{}, fmt.Errorf("moderate message %q: %w", m.MessageID, err)
	}
	scores := policy.Scores(pred)
	decision := s.engine.Decide(channel, scores, len(profane) > 0, mlErr)

	stats := s.window.Record(m.PlayerID, decision.Toxic, start)
	// Escalating a clean message would alert admins on every message of a
	// player while the window still holds old toxic events.
	if decision.Toxic {
		decision = s.engine.Escalate(decision, policy.History{ToxicEvents: stats.ToxicEvents, Span: stats.Span})
	}

	v := Verdict{
		MessageID:      m.MessageID,
		Channel:        channel,
		Action:         decision.Action,
		AdminAlert:     decision.AdminAlert,
		Degraded:       decision.Degraded,
		Reasons:        make([]Reason, len(decision.Reasons)),
		NormalizedText: normalized,
	}
	for i, r := range decision.Reasons {
		v.Reasons[i] = Reason{Reason: r}
		if r.Code == policy.ReasonProfanity {
			v.Reasons[i].Matches = len(profane)
		}
	}
	if !decision.Degraded {
		v.Scores = &scores
	} else {
		s.degraded.WithLabelValues(degradedCause(mlErr)).Inc()
	}

	labels := []string{channel.String(), decision.Action.String()}
	s.decisions.WithLabelValues(append(labels, strconv.FormatBool(decision.AdminAlert))...).Inc()
	s.duration.WithLabelValues(labels...).Observe(s.now().Sub(start).Seconds())
	return v, nil
}

// classify scores text with the model. NFKC can make a message many times
// longer than it was typed (one U+FDFA becomes 18 letters), so a text the
// model refuses as too long is scored in two halves and each label takes the
// higher score: a refusal would let the message through degraded.
func (s *Service) classify(ctx context.Context, text string) (mlclient.Prediction, error) {
	pred, err := s.classifier.Classify(ctx, text)
	if !errors.Is(err, mlclient.ErrTextTooLong) {
		return pred, err
	}
	left, right := splitNearMiddle(text)
	if left == "" || right == "" {
		return pred, err
	}
	var (
		wg    sync.WaitGroup
		preds [2]mlclient.Prediction
		errs  [2]error
	)
	for i, part := range [2]string{left, right} {
		wg.Go(func() { preds[i], errs[i] = s.classify(ctx, part) })
	}
	wg.Wait()
	if err := errors.Join(errs[0], errs[1]); err != nil {
		return mlclient.Prediction{}, err
	}
	return mlclient.Prediction{
		Obscenity: max(preds[0].Obscenity, preds[1].Obscenity),
		Insult:    max(preds[0].Insult, preds[1].Insult),
		Threat:    max(preds[0].Threat, preds[1].Threat),
	}, nil
}

// splitNearMiddle cuts text at the inner space closest to its middle, or at
// the rune boundary at or before the middle when there is none. A part is
// empty only when text is a single rune.
func splitNearMiddle(text string) (string, string) {
	mid := len(text) / 2
	dist := func(i int) int { return max(i-mid, mid-i) }
	cut := 0
	for i := 1; i < len(text)-1; i++ {
		if text[i] == ' ' && (cut == 0 || dist(i) < dist(cut)) {
			cut = i
		}
	}
	if cut > 0 {
		return text[:cut], text[cut+1:]
	}
	for mid > 0 && !utf8.RuneStart(text[mid]) {
		mid--
	}
	return text[:mid], text[mid:]
}

// degradedCause names why a decision went without the model. A nil error
// here means the model answered with NaN, which policy refuses to read.
func degradedCause(err error) string {
	switch {
	case err == nil:
		return "invalid_scores"
	case errors.Is(err, mlclient.ErrOverloaded):
		return "overloaded"
	case errors.Is(err, mlclient.ErrUnavailable):
		return "circuit_open"
	case errors.Is(err, mlclient.ErrClosed):
		return "client_closed"
	case errors.Is(err, mlclient.ErrTextTooLong), errors.Is(err, mlclient.ErrInvalidText):
		return "rejected_text"
	case errors.Is(err, context.DeadlineExceeded), status.Code(err) == codes.DeadlineExceeded:
		return "deadline"
	default:
		return "rpc_error"
	}
}

// ChannelByName maps an HTTP API channel name to its channel.
func ChannelByName(name string) (policy.Channel, bool) {
	for _, ch := range []policy.Channel{policy.ChannelIC, policy.ChannelOOC, policy.ChannelRPCommand} {
		if ch.String() == name {
			return ch, true
		}
	}
	return policy.ChannelIC, false
}

// Describe implements prometheus.Collector.
func (s *Service) Describe(ch chan<- *prometheus.Desc) {
	s.duration.Describe(ch)
	s.decisions.Describe(ch)
	s.degraded.Describe(ch)
}

// Collect implements prometheus.Collector.
func (s *Service) Collect(ch chan<- prometheus.Metric) {
	s.duration.Collect(ch)
	s.decisions.Collect(ch)
	s.degraded.Collect(ch)
}
