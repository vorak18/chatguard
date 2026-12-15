package policy_test

import (
	"errors"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/vorak18/chatguard/internal/policy"
)

func validConfig(t testing.TB) policy.Config {
	t.Helper()
	cfg, err := policy.LoadConfig(goldenConfig)
	if err != nil {
		t.Fatalf("LoadConfig: %v", err)
	}
	return cfg
}

func prob(p float32) *float32 { return &p }

// violations splits the joined validation error so a test can tell which
// invariants were reported and that no others were.
func violations(t testing.TB, err error) []error {
	t.Helper()
	var joined interface{ Unwrap() []error }
	if !errors.As(err, &joined) {
		t.Fatalf("error does not list violations: %v", err)
	}
	return joined.Unwrap()
}

func TestValidateInvariants(t *testing.T) {
	tests := []struct {
		invariant string
		name      string
		mutate    func(*policy.Config)
	}{
		{"version", "unknown schema version", func(c *policy.Config) { c.Version = 2 }},
		{"calibration.source_required", "empty source", func(c *policy.Config) { c.Calibration.Source = "" }},
		{"limits.max_text_bytes_positive", "zero limit", func(c *policy.Config) { c.Limits.MaxTextBytes = 0 }},

		{"rp_command.prefixes", "prefix removed", func(c *policy.Config) { c.Channels.RPCommand.Prefixes = []string{"/me", "/do", "/try"} }},
		{"rp_command.thresholds_required", "no obscenity threshold", func(c *policy.Config) { c.Channels.RPCommand.Thresholds.Obscenity = nil }},
		{"rp_command.thresholds_required", "no insult threshold", func(c *policy.Config) { c.Channels.RPCommand.Thresholds.Insult = nil }},
		{"rp_command.thresholds_required", "no threat threshold", func(c *policy.Config) { c.Channels.RPCommand.Thresholds.Threat = nil }},
		{"rp_command.on_toxic_block", "alert instead of block", func(c *policy.Config) { c.Channels.RPCommand.OnToxic = "alert" }},
		{"rp_command.on_ml_unavailable_block", "fail open", func(c *policy.Config) { c.Channels.RPCommand.OnMLUnavailable = "allow_degraded" }},
		{"rp_command.profanity_block", "profanity allowed", func(c *policy.Config) { c.Channels.RPCommand.Profanity = "allow" }},
		{"rp_command.thresholds_not_above_ooc", "obscenity laxer than ooc", func(c *policy.Config) { c.Channels.RPCommand.Thresholds.Obscenity = prob(0.51) }},
		{"rp_command.thresholds_not_above_ooc", "insult laxer than ooc", func(c *policy.Config) { c.Channels.RPCommand.Thresholds.Insult = prob(0.56) }},
		{"rp_command.thresholds_not_above_ooc", "threat laxer than ooc", func(c *policy.Config) { c.Channels.RPCommand.Thresholds.Threat = prob(0.61) }},

		{"ooc.prefixes", "rp prefix moved to ooc", func(c *policy.Config) { c.Channels.OOC.Prefixes = []string{"/b", "/vr", "/ad", "/me"} }},
		{"ooc.thresholds_required", "no insult threshold", func(c *policy.Config) { c.Channels.OOC.Thresholds.Insult = nil }},
		{"ooc.on_toxic_block", "alert instead of block", func(c *policy.Config) { c.Channels.OOC.OnToxic = "alert" }},
		{"ooc.on_ml_unavailable_allow_degraded", "value the engine would ignore", func(c *policy.Config) { c.Channels.OOC.OnMLUnavailable = "block" }},
		{"ooc.profanity_block", "profanity allowed", func(c *policy.Config) { c.Channels.OOC.Profanity = "allow" }},

		{"ic.no_prefixes", "command mapped to ic", func(c *policy.Config) { c.Channels.IC.Prefixes = []string{"/s"} }},
		{"ic.thresholds_required", "no threat threshold", func(c *policy.Config) { c.Channels.IC.Thresholds.Threat = nil }},
		{"ic.thresholds_required", "no obscenity threshold", func(c *policy.Config) { c.Channels.IC.Thresholds.Obscenity = nil }},
		{"ic.insult_unset", "insult threshold set", func(c *policy.Config) { c.Channels.IC.Thresholds.Insult = prob(0.9) }},
		{"ic.on_toxic_alert", "block in ic", func(c *policy.Config) { c.Channels.IC.OnToxic = "block" }},
		{"ic.on_ml_unavailable_allow_degraded", "block on model failure", func(c *policy.Config) { c.Channels.IC.OnMLUnavailable = "block" }},
		{"ic.profanity_allow", "profanity blocked", func(c *policy.Config) { c.Channels.IC.Profanity = "block" }},

		{"unknown_command_channel_ooc", "unknown commands treated as ic", func(c *policy.Config) { c.UnknownCommandChannel = "ic" }},

		{"escalation.action_alert", "automute", func(c *policy.Config) { c.Escalation.Action = "mute" }},
		{"escalation.thresholds_required", "no obscenity threshold", func(c *policy.Config) { c.Escalation.Thresholds.Obscenity = nil }},
		{"escalation.toxic_events_positive", "zero events", func(c *policy.Config) { c.Escalation.ToxicEvents = 0 }},
		{"escalation.horizon_positive", "empty window", func(c *policy.Config) { c.Escalation.Horizon = 0 }},
		{"window.max_events_cover_toxic_events", "buffer too small to escalate", func(c *policy.Config) { c.Window.MaxEventsPerPlayer = 3 }},
		{"window.sweep_interval_positive", "no sweeping", func(c *policy.Config) { c.Window.SweepInterval = -time.Second }},

		{"thresholds_in_unit_interval", "zero", func(c *policy.Config) { c.Escalation.Thresholds.Insult = prob(0) }},
		{"thresholds_in_unit_interval", "one", func(c *policy.Config) { c.Channels.OOC.Thresholds.Insult = prob(1) }},
		{"thresholds_in_unit_interval", "negative", func(c *policy.Config) { c.Channels.RPCommand.Thresholds.Threat = prob(-0.1) }},
		{"thresholds_in_unit_interval", "not a number", func(c *policy.Config) { c.Channels.IC.Thresholds.Threat = prob(float32(math.NaN())) }},
	}

	for _, tt := range tests {
		t.Run(tt.invariant+" "+tt.name, func(t *testing.T) {
			cfg := validConfig(t)
			tt.mutate(&cfg)

			err := cfg.Validate()

			if err == nil {
				t.Fatalf("Validate accepted a config that breaks %s", tt.invariant)
			}
			got := violations(t, err)
			if len(got) != 1 || !strings.Contains(got[0].Error(), tt.invariant+":") {
				t.Errorf("violations = %q, want only %s", got, tt.invariant)
			}
			if _, err := policy.New(cfg); err == nil {
				t.Errorf("New accepted a config that breaks %s", tt.invariant)
			}
		})
	}
}

func TestValidateListsEveryViolation(t *testing.T) {
	cfg := validConfig(t)
	cfg.Channels.RPCommand.Profanity = "allow"
	cfg.Channels.IC.OnToxic = "block"
	cfg.Escalation.Action = "mute"

	err := cfg.Validate()

	if err == nil {
		t.Fatal("Validate accepted a broken config")
	}
	if got := violations(t, err); len(got) != 3 {
		t.Fatalf("violations = %q, want 3", got)
	}
	for _, invariant := range []string{"rp_command.profanity_block", "ic.on_toxic_alert", "escalation.action_alert"} {
		if !strings.Contains(err.Error(), invariant) {
			t.Errorf("error does not name %s: %v", invariant, err)
		}
	}
}

func TestRepoConfig(t *testing.T) {
	cfg, err := policy.LoadConfig("../../configs/policy.yaml")
	if err != nil {
		t.Fatalf("LoadConfig: %v", err)
	}
	if cfg.Escalation.Horizon != 10*time.Minute {
		t.Errorf("horizon = %v, want 10m", cfg.Escalation.Horizon)
	}
	if cfg.Window.SweepInterval != time.Minute {
		t.Errorf("sweep_interval = %v, want 1m", cfg.Window.SweepInterval)
	}
}

func TestLoadConfigRejects(t *testing.T) {
	golden, err := os.ReadFile(goldenConfig)
	if err != nil {
		t.Fatalf("read golden config: %v", err)
	}
	tests := []struct {
		name     string
		old, new string
		want     string
	}{
		{"unknown key", "action: alert", "action: alert\n  mute_after: 3", "mute_after"},
		{"misspelled threshold", "obscenity: 0.80", "obsenity: 0.80", "obsenity"},
		{"duration without unit", "horizon: 10m", "horizon: 600", "600"},
		{"broken invariant", "on_toxic: alert", "on_toxic: block", "ic.on_toxic_alert"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			raw := strings.Replace(string(golden), tt.old, tt.new, 1)
			if raw == string(golden) {
				t.Fatalf("fixture does not contain %q", tt.old)
			}
			file, err := os.CreateTemp(t.TempDir(), "policy-*.yaml")
			if err != nil {
				t.Fatalf("create config: %v", err)
			}
			_, writeErr := file.WriteString(raw)
			if err := errors.Join(writeErr, file.Close()); err != nil {
				t.Fatalf("write config: %v", err)
			}

			_, err = policy.LoadConfig(file.Name())

			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("LoadConfig error = %v, want it to mention %q", err, tt.want)
			}
			if !strings.Contains(err.Error(), filepath.Base(file.Name())) {
				t.Errorf("error does not name the file: %v", err)
			}
		})
	}
}

func TestLoadConfigMissingFile(t *testing.T) {
	_, err := policy.LoadConfig(filepath.Join(t.TempDir(), "absent.yaml"))

	if !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("LoadConfig error = %v, want os.ErrNotExist", err)
	}
}
