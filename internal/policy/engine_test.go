package policy_test

import (
	"errors"
	"math"
	"slices"
	"testing"
	"time"

	"github.com/vorak18/chatguard/internal/policy"
)

func TestDecideReportsEveryFiredLabel(t *testing.T) {
	engine := newEngine(t)

	d := engine.Decide(policy.ChannelOOC, policy.Scores{Obscenity: 0.9, Insult: 0.1, Threat: 0.6}, true, nil)

	want := []policy.Reason{
		{Code: policy.ReasonLabelThreshold, Label: policy.LabelObscenity, Score: 0.9, Threshold: 0.50},
		{Code: policy.ReasonLabelThreshold, Label: policy.LabelThreat, Score: 0.6, Threshold: 0.60},
		{Code: policy.ReasonProfanity},
	}
	if !slices.Equal(d.Reasons, want) {
		t.Errorf("reasons = %+v, want %+v", d.Reasons, want)
	}
}

func TestEscalateReportsHistory(t *testing.T) {
	engine := newEngine(t)

	d := engine.Escalate(policy.Decision{}, policy.History{ToxicEvents: 6, Span: 90 * time.Second})

	want := []policy.Reason{{Code: policy.ReasonSerialToxicity, ToxicEvents: 6, Window: 90 * time.Second}}
	if !slices.Equal(d.Reasons, want) {
		t.Errorf("reasons = %+v, want %+v", d.Reasons, want)
	}
}

func TestEscalateNeverChangesAction(t *testing.T) {
	engine := newEngine(t)
	for _, action := range []policy.Action{policy.ActionAllow, policy.ActionBlock} {
		t.Run(action.String(), func(t *testing.T) {
			got := engine.Escalate(policy.Decision{Action: action}, policy.History{ToxicEvents: 1000})

			if got.Action != action {
				t.Errorf("action = %s, want %s", got.Action, action)
			}
			if !got.AdminAlert {
				t.Error("admin_alert = false, want true")
			}
		})
	}
}

func TestEscalateLeavesInputUntouched(t *testing.T) {
	engine := newEngine(t)
	reasons := make([]policy.Reason, 1, 4)
	reasons[0] = policy.Reason{Code: policy.ReasonProfanity}

	engine.Escalate(policy.Decision{Reasons: reasons}, policy.History{ToxicEvents: 4})

	for _, spare := range reasons[len(reasons):cap(reasons)] {
		if spare != (policy.Reason{}) {
			t.Errorf("Escalate wrote into the caller's backing array: %+v", spare)
		}
	}
}

func TestDecideFailsClosedOnUnknownChannel(t *testing.T) {
	engine := newEngine(t)
	unknown := policy.Channel(200)

	if d := engine.Decide(unknown, policy.Scores{}, false, errors.New("model down")); d.Action != policy.ActionBlock {
		t.Errorf("model down: action = %s, want block", d.Action)
	}
	if d := engine.Decide(unknown, policy.Scores{Insult: 0.35}, false, nil); d.Action != policy.ActionBlock {
		t.Errorf("rp_command insult threshold: action = %s, want block", d.Action)
	}
}

// NaN compares false with every threshold and must not read as NORMAL.
func TestDecideTreatsNaNScoresAsModelFailure(t *testing.T) {
	engine := newEngine(t)
	nan := float32(math.NaN())
	tests := []struct {
		channel policy.Channel
		want    policy.Action
	}{
		{policy.ChannelRPCommand, policy.ActionBlock},
		{policy.ChannelOOC, policy.ActionAllow},
		{policy.ChannelIC, policy.ActionAllow},
	}
	for _, tt := range tests {
		for _, scores := range []policy.Scores{{Obscenity: nan}, {Insult: nan}, {Threat: nan}} {
			d := engine.Decide(tt.channel, scores, false, nil)

			if d.Action != tt.want || !d.Degraded || d.Toxic {
				t.Errorf("%s %+v: %+v, want degraded %s", tt.channel, scores, d, tt.want)
			}
		}
	}
}

func TestEngineKeepsThresholdsAfterConfigMutation(t *testing.T) {
	cfg := validConfig(t)
	engine, err := policy.New(cfg)
	if err != nil {
		t.Fatalf("New: %v", err)
	}

	*cfg.Channels.RPCommand.Thresholds.Insult = 0.99

	if d := engine.Decide(policy.ChannelRPCommand, policy.Scores{Insult: 0.5}, false, nil); d.Action != policy.ActionBlock {
		t.Errorf("action = %s, want block", d.Action)
	}
}

func TestNames(t *testing.T) {
	got := []string{
		policy.ChannelIC.String(), policy.ChannelOOC.String(), policy.ChannelRPCommand.String(),
		policy.LabelObscenity.String(), policy.LabelInsult.String(), policy.LabelThreat.String(),
		policy.ActionAllow.String(), policy.ActionBlock.String(),
	}
	want := []string{"ic", "ooc", "rp_command", "obscenity", "insult", "threat", "allow", "block"}
	if !slices.Equal(got, want) {
		t.Errorf("names = %v, want %v from api/moderation.schema.json", got, want)
	}
}
