package moderation_test

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus/testutil"
	"go.uber.org/goleak"

	"github.com/vorak18/chatguard/internal/deobfuscator"
	"github.com/vorak18/chatguard/internal/mlclient"
	"github.com/vorak18/chatguard/internal/moderation"
	"github.com/vorak18/chatguard/internal/policy"
	"github.com/vorak18/chatguard/internal/profanity"
	"github.com/vorak18/chatguard/internal/window"
)

func TestMain(m *testing.M) {
	goleak.VerifyTestMain(m)
}

// fakeClassifier answers every call with the prediction and error set last and
// records the texts it was given.
type fakeClassifier struct {
	mu    sync.Mutex
	pred  mlclient.Prediction
	err   error
	texts []string
}

func (f *fakeClassifier) Classify(_ context.Context, text string) (mlclient.Prediction, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.texts = append(f.texts, text)
	return f.pred, f.err
}

func (f *fakeClassifier) set(pred mlclient.Prediction, err error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.pred, f.err = pred, err
}

// clock moves one second per message so that a scenario stays inside the
// escalation horizon.
type clock struct {
	mu  sync.Mutex
	now time.Time
}

func (c *clock) read() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.now
}

func (c *clock) advance(d time.Duration) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.now = c.now.Add(d)
}

type fixture struct {
	svc        *moderation.Service
	classifier *fakeClassifier
	clock      *clock
	cfg        policy.Config
}

func newFixture(t *testing.T) *fixture {
	t.Helper()
	f := newFixtureWith(t, &fakeClassifier{})
	return f
}

// newFixtureWith builds the service around c; f.classifier is set only when c
// is a *fakeClassifier.
func newFixtureWith(t *testing.T, c moderation.Classifier) *fixture {
	t.Helper()
	cfg, err := policy.LoadConfig("../../configs/policy.yaml")
	if err != nil {
		t.Fatal(err)
	}
	engine, err := policy.New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	norm, err := deobfuscator.New(deobfuscator.Options{})
	if err != nil {
		t.Fatal(err)
	}
	dict, err := profanity.New()
	if err != nil {
		t.Fatal(err)
	}
	tracker, err := window.New(window.Config{
		Horizon:    cfg.Escalation.Horizon,
		MaxEvents:  cfg.Window.MaxEventsPerPlayer,
		MaxPlayers: cfg.Window.MaxPlayers,
		Shards:     cfg.Window.Shards,
	})
	if err != nil {
		t.Fatal(err)
	}
	f := &fixture{
		clock: &clock{now: time.Date(2026, 12, 16, 12, 0, 0, 0, time.UTC)},
		cfg:   cfg,
	}
	f.classifier, _ = c.(*fakeClassifier)
	f.svc = moderation.New(norm, dict, c, engine, tracker, f.clock.read)
	return f
}

var (
	clean     = mlclient.Prediction{}
	insult    = mlclient.Prediction{Insult: 1}
	threat    = mlclient.Prediction{Threat: 1}
	obscenity = mlclient.Prediction{Obscenity: 1}
)

type want struct {
	channel    policy.Channel
	action     policy.Action
	adminAlert bool
	degraded   bool
	reasons    []policy.ReasonCode
	matches    int // Matches of the profanity reason
}

type step struct {
	player string
	text   string
	hint   policy.Channel
	pred   mlclient.Prediction
	mlErr  error
	want   want
}

func repeat(n int, s step) []step {
	steps := make([]step, n)
	for i := range steps {
		steps[i] = s
	}
	return steps
}

func codes(rs ...policy.ReasonCode) []policy.ReasonCode { return rs }

func TestModerateScenarios(t *testing.T) {
	const toxicEvents = 4 // escalation.toxic_events in configs/policy.yaml

	icInsult := step{player: "p1", text: "ты тупой", pred: insult,
		want: want{channel: policy.ChannelIC, action: policy.ActionAllow}}
	icClean := step{player: "p1", text: "привет, как дела", pred: clean,
		want: want{channel: policy.ChannelIC, action: policy.ActionAllow}}
	icSerial := icInsult
	icSerial.want.adminAlert = true
	icSerial.want.reasons = codes(policy.ReasonSerialToxicity)

	oocInsult := step{player: "p1", text: "/b ты тупой", pred: insult,
		want: want{channel: policy.ChannelOOC, action: policy.ActionBlock, reasons: codes(policy.ReasonLabelThreshold)}}
	oocSerial := oocInsult
	oocSerial.want.adminAlert = true
	oocSerial.want.reasons = codes(policy.ReasonLabelThreshold, policy.ReasonSerialToxicity)

	icSwear := step{player: "p1", text: "ну ты и сука", pred: clean,
		want: want{channel: policy.ChannelIC, action: policy.ActionAllow}}

	scenarios := []struct {
		name  string
		steps []step
	}{
		{
			name:  "four toxic messages then a clean one: the clean one raises no alert",
			steps: slices.Concat(repeat(toxicEvents-1, icInsult), []step{icSerial, icClean}),
		},
		{
			name: "rp command with obfuscated swear is blocked for profanity",
			steps: []step{{player: "p1", text: "/me с.у.к.а", pred: clean, want: want{
				channel: policy.ChannelRPCommand, action: policy.ActionBlock,
				reasons: codes(policy.ReasonProfanity), matches: 1,
			}}},
		},
		{
			name:  "swearing in ic is allowed without a profanity reason",
			steps: []step{icSwear},
		},
		{
			name: "threat in ic is allowed with an admin alert",
			steps: []step{{player: "p1", text: "я тебя найду", pred: threat, want: want{
				channel: policy.ChannelIC, action: policy.ActionAllow, adminAlert: true,
				reasons: codes(policy.ReasonLabelThreshold),
			}}},
		},
		{
			name: "high obscenity in ic is allowed with an admin alert",
			steps: []step{{player: "p1", text: "текст", pred: obscenity, want: want{
				channel: policy.ChannelIC, action: policy.ActionAllow, adminAlert: true,
				reasons: codes(policy.ReasonLabelThreshold),
			}}},
		},
		{
			name: "ooc swear with the model unavailable is blocked",
			steps: []step{{player: "p1", text: "/b ну ты и сука", mlErr: mlclient.ErrUnavailable, want: want{
				channel: policy.ChannelOOC, action: policy.ActionBlock, degraded: true,
				reasons: codes(policy.ReasonProfanity, policy.ReasonMLUnavailable), matches: 1,
			}}},
		},
		{
			name: "ooc masked swear with the model unavailable is blocked",
			steps: []step{{player: "p1", text: "/b х*й знает", mlErr: mlclient.ErrUnavailable, want: want{
				channel: policy.ChannelOOC, action: policy.ActionBlock, degraded: true,
				reasons: codes(policy.ReasonProfanity, policy.ReasonMLUnavailable), matches: 1,
			}}},
		},
		{
			name: "ooc without swearing with the model unavailable is allowed degraded",
			steps: []step{{player: "p1", text: "/b всем привет", mlErr: mlclient.ErrUnavailable, want: want{
				channel: policy.ChannelOOC, action: policy.ActionAllow, degraded: true,
				reasons: codes(policy.ReasonMLUnavailable),
			}}},
		},
		{
			name: "ooc with an overloaded client is allowed degraded",
			steps: []step{{player: "p1", text: "/b всем привет", mlErr: mlclient.ErrOverloaded, want: want{
				channel: policy.ChannelOOC, action: policy.ActionAllow, degraded: true,
				reasons: codes(policy.ReasonMLUnavailable),
			}}},
		},
		{
			name: "rp command with the model unavailable is blocked",
			steps: []step{{player: "p1", text: "/me улыбается", mlErr: mlclient.ErrUnavailable, want: want{
				channel: policy.ChannelRPCommand, action: policy.ActionBlock, degraded: true,
				reasons: codes(policy.ReasonMLUnavailable),
			}}},
		},
		{
			name: "channel hint applies to text without a command",
			steps: []step{{player: "p1", text: "ну ты и сука", hint: policy.ChannelOOC, pred: clean, want: want{
				channel: policy.ChannelOOC, action: policy.ActionBlock,
				reasons: codes(policy.ReasonProfanity), matches: 1,
			}}},
		},
		{
			name:  "serial insults in ooc add serial toxicity to the block",
			steps: append(repeat(toxicEvents-1, oocInsult), oocSerial),
		},
		{
			name:  "swearing does not count toward serial toxicity",
			steps: repeat(toxicEvents+1, icSwear),
		},
		{
			name: "windows are kept per player",
			steps: append(repeat(toxicEvents-1, icInsult), step{
				player: "p2", text: "ты тупой", pred: insult,
				want: want{channel: policy.ChannelIC, action: policy.ActionAllow},
			}),
		},
	}

	for _, sc := range scenarios {
		t.Run(sc.name, func(t *testing.T) {
			f := newFixture(t)
			if got := f.cfg.Escalation.ToxicEvents; got != toxicEvents {
				t.Fatalf("configs/policy.yaml escalation.toxic_events = %d, scenarios assume %d", got, toxicEvents)
			}
			for i, s := range sc.steps {
				f.clock.advance(time.Second)
				f.classifier.set(s.pred, s.mlErr)
				v, err := f.svc.Moderate(t.Context(), moderation.Message{
					MessageID: "m", PlayerID: s.player, ServerID: "s1", Text: s.text, ChannelHint: s.hint,
				})
				if err != nil {
					t.Fatalf("step %d %q: %v", i, s.text, err)
				}
				checkVerdict(t, i, s, v)
			}
		})
	}
}

func checkVerdict(t *testing.T, i int, s step, v moderation.Verdict) {
	t.Helper()
	w := s.want
	if v.Channel != w.channel || v.Action != w.action || v.AdminAlert != w.adminAlert || v.Degraded != w.degraded {
		t.Errorf("step %d %q: channel=%v action=%v admin_alert=%v degraded=%v, want %v %v %v %v",
			i, s.text, v.Channel, v.Action, v.AdminAlert, v.Degraded, w.channel, w.action, w.adminAlert, w.degraded)
	}
	var got []policy.ReasonCode
	matches := 0
	for _, r := range v.Reasons {
		got = append(got, r.Code)
		if r.Code == policy.ReasonProfanity {
			matches = r.Matches
		} else if r.Matches != 0 {
			t.Errorf("step %d: reason %s carries matches=%d", i, r.Code, r.Matches)
		}
	}
	slices.Sort(got)
	wantCodes := slices.Sorted(slices.Values(w.reasons))
	if !slices.Equal(got, wantCodes) {
		t.Errorf("step %d %q: reasons %v, want %v", i, s.text, got, wantCodes)
	}
	if matches != w.matches {
		t.Errorf("step %d %q: profanity matches %d, want %d", i, s.text, matches, w.matches)
	}
	switch {
	case w.degraded && v.Scores != nil:
		t.Errorf("step %d: degraded verdict carries scores %+v", i, *v.Scores)
	case !w.degraded && v.Scores == nil:
		t.Errorf("step %d: verdict without scores", i)
	case !w.degraded && *v.Scores != policy.Scores(s.pred):
		t.Errorf("step %d: scores %+v, want %+v", i, *v.Scores, s.pred)
	}
}

func TestClassifierSeesNormalizedBody(t *testing.T) {
	f := newFixture(t)
	v, err := f.svc.Moderate(t.Context(), moderation.Message{PlayerID: "p1", Text: "/me с.у.к.а"})
	if err != nil {
		t.Fatal(err)
	}
	if v.NormalizedText != "сука" {
		t.Errorf("NormalizedText = %q, want %q", v.NormalizedText, "сука")
	}
	if !slices.Equal(f.classifier.texts, []string{"сука"}) {
		t.Errorf("classifier got %q, want the normalized body without the command", f.classifier.texts)
	}
}

// limitedClassifier refuses texts over maxBytes as mlclient does and scores
// threat 1 for a text containing marker.
type limitedClassifier struct {
	maxBytes int
	marker   string

	mu    sync.Mutex
	sizes []int
}

func (c *limitedClassifier) Classify(_ context.Context, text string) (mlclient.Prediction, error) {
	c.mu.Lock()
	c.sizes = append(c.sizes, len(text))
	c.mu.Unlock()
	if len(text) > c.maxBytes {
		return mlclient.Prediction{}, fmt.Errorf("%w: %d > %d bytes", mlclient.ErrTextTooLong, len(text), c.maxBytes)
	}
	if strings.Contains(text, c.marker) {
		return threat, nil
	}
	return clean, nil
}

// NFKC turns one U+FDFA (3 bytes) into 18 letters (33 bytes), so a message
// within the HTTP limit can come out of the normalizer longer than the model
// takes. The refusal must not turn into a degraded pass.
func TestMessageGrownPastModelLimitIsStillScored(t *testing.T) {
	const modelLimit = 4096
	ligatures := strings.Repeat("\uFDFA", 330)
	flagged := codes(policy.ReasonLabelThreshold)
	cases := []struct {
		name string
		step step
	}{
		{"threat before the filler in ooc", step{text: "/b ты сдохнешь " + ligatures, pred: threat,
			want: want{channel: policy.ChannelOOC, action: policy.ActionBlock, reasons: flagged}}},
		{"threat after the filler in ooc", step{text: "/b " + ligatures + " ты сдохнешь", pred: threat,
			want: want{channel: policy.ChannelOOC, action: policy.ActionBlock, reasons: flagged}}},
		{"threat beside a filler without spaces", step{text: "/b ты сдохнешь " + strings.Repeat("\u3316", 330), pred: threat,
			want: want{channel: policy.ChannelOOC, action: policy.ActionBlock, reasons: flagged}}},
		{"threat in rp command", step{text: "/me " + ligatures + " ты сдохнешь", pred: threat,
			want: want{channel: policy.ChannelRPCommand, action: policy.ActionBlock, reasons: flagged}}},
		{"threat in ic alerts", step{text: "ты сдохнешь " + ligatures, pred: threat,
			want: want{channel: policy.ChannelIC, action: policy.ActionAllow, adminAlert: true, reasons: flagged}}},
		{"clean message passes scored", step{text: "/b привет " + ligatures, pred: clean,
			want: want{channel: policy.ChannelOOC, action: policy.ActionAllow}}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if n := len(tc.step.text); n > 1024 {
				t.Fatalf("message is %d bytes, want it within the HTTP limit of 1024", n)
			}
			model := &limitedClassifier{maxBytes: modelLimit, marker: "сдохнешь"}
			f := newFixtureWith(t, model)
			v, err := f.svc.Moderate(t.Context(), moderation.Message{PlayerID: "p1", Text: tc.step.text})
			if err != nil {
				t.Fatal(err)
			}
			if len(v.NormalizedText) <= modelLimit {
				t.Fatalf("normalized text is %d bytes, want it over the model limit %d", len(v.NormalizedText), modelLimit)
			}
			checkVerdict(t, 0, tc.step, v)
		})
	}
}

func TestModerateKeepsMessageID(t *testing.T) {
	f := newFixture(t)
	v, err := f.svc.Moderate(t.Context(), moderation.Message{MessageID: "msg-7", PlayerID: "p1", Text: "привет"})
	if err != nil {
		t.Fatal(err)
	}
	if v.MessageID != "msg-7" {
		t.Errorf("MessageID = %q, want msg-7", v.MessageID)
	}
}

func TestModerateReturnsErrorWhenCallerIsGone(t *testing.T) {
	f := newFixture(t)
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	f.classifier.set(clean, context.Canceled)
	if _, err := f.svc.Moderate(ctx, moderation.Message{PlayerID: "p1", Text: "привет"}); !errors.Is(err, context.Canceled) {
		t.Errorf("Moderate error = %v, want context.Canceled", err)
	}
}

func TestChannelByName(t *testing.T) {
	cases := []struct {
		name string
		want policy.Channel
		ok   bool
	}{
		{"ic", policy.ChannelIC, true},
		{"ooc", policy.ChannelOOC, true},
		{"rp_command", policy.ChannelRPCommand, true},
		{"", policy.ChannelIC, false},
		{"OOC", policy.ChannelIC, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, ok := moderation.ChannelByName(tc.name)
			if got != tc.want || ok != tc.ok {
				t.Errorf("ChannelByName(%q) = (%v, %v), want (%v, %v)", tc.name, got, ok, tc.want, tc.ok)
			}
		})
	}
}

func TestMetrics(t *testing.T) {
	f := newFixture(t)
	messages := []struct {
		text string
		err  error
	}{
		{"/b всем привет", nil},
		{"/b всем привет", mlclient.ErrOverloaded},
		{"/me улыбается", mlclient.ErrUnavailable},
		{"/me улыбается", mlclient.ErrUnavailable},
	}
	for _, m := range messages {
		f.classifier.set(clean, m.err)
		if _, err := f.svc.Moderate(t.Context(), moderation.Message{PlayerID: "p1", Text: m.text}); err != nil {
			t.Fatal(err)
		}
	}

	const want = `
# HELP chatguard_decisions_total Moderation decisions by channel, action and admin alert.
# TYPE chatguard_decisions_total counter
chatguard_decisions_total{action="allow",admin_alert="false",channel="ooc"} 2
chatguard_decisions_total{action="block",admin_alert="false",channel="rp_command"} 2
# HELP chatguard_degraded_total Decisions made without model scores, by cause.
# TYPE chatguard_degraded_total counter
chatguard_degraded_total{reason="circuit_open"} 2
chatguard_degraded_total{reason="overloaded"} 1
`
	err := testutil.CollectAndCompare(f.svc, strings.NewReader(want), "chatguard_decisions_total", "chatguard_degraded_total")
	if err != nil {
		t.Error(err)
	}
	if n := testutil.CollectAndCount(f.svc, "chatguard_request_duration_seconds"); n != 2 {
		t.Errorf("request duration series = %d, want 2 (ooc/allow, rp_command/block)", n)
	}
}
