package policy

import (
	"bytes"
	"errors"
	"fmt"
	"os"
	"slices"
	"strings"
	"time"

	"gopkg.in/yaml.v3"
)

const (
	configVersion = 1

	onToxicBlock = "block"
	onToxicAlert = "alert"

	fallbackBlock = "block"
	fallbackAllow = "allow_degraded"

	profanityBlock = "block"
	profanityAllow = "allow"
)

// Config mirrors configs/policy.yaml. The window section is applied by the
// caller; it is validated here only against the escalation rule.
type Config struct {
	Version     int         `yaml:"version"`
	Calibration Calibration `yaml:"calibration"`
	Limits      Limits      `yaml:"limits"`
	Channels    Channels    `yaml:"channels"`
	// UnknownCommandChannel documents what ParseChannel does; only "ooc" is valid.
	UnknownCommandChannel string     `yaml:"unknown_command_channel"`
	Escalation            Escalation `yaml:"escalation"`
	Window                Window     `yaml:"window"`
}

// Calibration records where the thresholds came from.
type Calibration struct {
	Source         string             `yaml:"source"`
	ModelID        string             `yaml:"model_id"`
	ValSplitSHA256 string             `yaml:"val_split_sha256"`
	Targets        CalibrationTargets `yaml:"targets"`
}

// CalibrationTargets are the false positive rates calibration aims for.
type CalibrationTargets struct {
	RPCommand  CalibrationTarget `yaml:"rp_command"`
	OOC        CalibrationTarget `yaml:"ooc"`
	IC         CalibrationTarget `yaml:"ic"`
	Escalation CalibrationTarget `yaml:"escalation"`
}

// CalibrationTarget is the target of one threshold set.
type CalibrationTarget struct {
	FPR float32 `yaml:"fpr"`
}

// Limits bound what the service accepts.
type Limits struct {
	MaxTextBytes int `yaml:"max_text_bytes"`
}

// Channels holds the settings of each channel.
type Channels struct {
	RPCommand ChannelConfig `yaml:"rp_command"`
	OOC       ChannelConfig `yaml:"ooc"`
	IC        ChannelConfig `yaml:"ic"`
}

// ChannelConfig describes one channel. Everything but Thresholds is fixed by
// the business rules and only checked by Validate.
type ChannelConfig struct {
	Prefixes        []string   `yaml:"prefixes"`
	Thresholds      Thresholds `yaml:"thresholds"`
	OnToxic         string     `yaml:"on_toxic"`
	OnMLUnavailable string     `yaml:"on_ml_unavailable"`
	Profanity       string     `yaml:"profanity"`
}

// Thresholds are label probabilities in (0, 1); a score at or above one fires
// the label. A nil threshold disables the label.
type Thresholds struct {
	Obscenity *float32 `yaml:"obscenity"`
	Insult    *float32 `yaml:"insult"`
	Threat    *float32 `yaml:"threat"`
}

// Escalation configures the alert on serial toxicity.
type Escalation struct {
	Thresholds  Thresholds    `yaml:"thresholds"`
	Horizon     time.Duration `yaml:"horizon"`
	ToxicEvents int           `yaml:"toxic_events"`
	Action      string        `yaml:"action"`
}

// Window sizes the per-player history.
type Window struct {
	MaxEventsPerPlayer int           `yaml:"max_events_per_player"`
	MaxPlayers         int           `yaml:"max_players"`
	Shards             int           `yaml:"shards"`
	SweepInterval      time.Duration `yaml:"sweep_interval"`
}

// LoadConfig reads and validates a policy file. Unknown keys are errors.
func LoadConfig(path string) (Config, error) {
	raw, err := os.ReadFile(path) // #nosec G304 -- the operator chooses the config path
	if err != nil {
		return Config{}, fmt.Errorf("load policy %q: %w", path, err)
	}

	dec := yaml.NewDecoder(bytes.NewReader(raw))
	dec.KnownFields(true)
	var cfg Config
	if err := dec.Decode(&cfg); err != nil {
		return Config{}, fmt.Errorf("load policy %q: %w", path, err)
	}
	if err := cfg.Validate(); err != nil {
		return Config{}, fmt.Errorf("load policy %q: %w", path, err)
	}
	return cfg, nil
}

// violationList collects broken invariants so one run reports all of them.
type violationList []error

func (v *violationList) require(ok bool, invariant, rule string) {
	if !ok {
		*v = append(*v, fmt.Errorf("policy: %s: %s", invariant, rule))
	}
}

// Validate rejects a config that weakens or contradicts the business rules.
// The error joins every violation, each naming its invariant.
func (c Config) Validate() error {
	var v violationList

	v.require(c.Version == configVersion, "version", "must be 1")
	v.require(c.Calibration.Source != "", "calibration.source_required", "must not be empty")
	v.require(c.Limits.MaxTextBytes > 0, "limits.max_text_bytes_positive", "must be positive")

	rp, ooc, ic := c.Channels.RPCommand, c.Channels.OOC, c.Channels.IC

	v.require(samePrefixes(rp.Prefixes, rpCommandPrefixes()), "rp_command.prefixes",
		"must be exactly "+strings.Join(rpCommandPrefixes(), " "))
	v.require(rp.Thresholds.complete(), "rp_command.thresholds_required",
		"obscenity, insult and threat must be set")
	v.require(rp.OnToxic == onToxicBlock, "rp_command.on_toxic_block", "on_toxic must be block")
	v.require(rp.OnMLUnavailable == fallbackBlock, "rp_command.on_ml_unavailable_block",
		"on_ml_unavailable must be block")
	v.require(rp.Profanity == profanityBlock, "rp_command.profanity_block", "profanity must be block")
	v.require(rp.Thresholds.notAbove(ooc.Thresholds), "rp_command.thresholds_not_above_ooc",
		"no threshold may exceed the ooc one for the same label")

	v.require(samePrefixes(ooc.Prefixes, oocPrefixes()), "ooc.prefixes",
		"must be exactly "+strings.Join(oocPrefixes(), " "))
	v.require(ooc.Thresholds.complete(), "ooc.thresholds_required",
		"obscenity, insult and threat must be set")
	v.require(ooc.OnToxic == onToxicBlock, "ooc.on_toxic_block", "on_toxic must be block")
	v.require(ooc.OnMLUnavailable == fallbackAllow, "ooc.on_ml_unavailable_allow_degraded",
		"on_ml_unavailable must be allow_degraded")
	v.require(ooc.Profanity == profanityBlock, "ooc.profanity_block", "profanity must be block")

	v.require(len(ic.Prefixes) == 0, "ic.no_prefixes", "no command opens ic chat")
	v.require(ic.Thresholds.Obscenity != nil && ic.Thresholds.Threat != nil, "ic.thresholds_required",
		"obscenity and threat must be set")
	v.require(ic.Thresholds.Insult == nil, "ic.insult_unset", "insults are part of character speech")
	v.require(ic.OnToxic == onToxicAlert, "ic.on_toxic_alert", "on_toxic must be alert; ic is never blocked")
	v.require(ic.OnMLUnavailable == fallbackAllow, "ic.on_ml_unavailable_allow_degraded",
		"on_ml_unavailable must be allow_degraded")
	v.require(ic.Profanity == profanityAllow, "ic.profanity_allow", "profanity must be allow")

	v.require(c.UnknownCommandChannel == ChannelOOC.String(), "unknown_command_channel_ooc", "must be ooc")

	esc := c.Escalation
	v.require(esc.Action == onToxicAlert, "escalation.action_alert", "action must be alert; there is no automute")
	v.require(esc.Thresholds.complete(), "escalation.thresholds_required",
		"obscenity, insult and threat must be set")
	v.require(esc.ToxicEvents > 0, "escalation.toxic_events_positive", "must be positive")
	v.require(esc.Horizon > 0, "escalation.horizon_positive", "must be positive")
	v.require(c.Window.MaxEventsPerPlayer >= esc.ToxicEvents, "window.max_events_cover_toxic_events",
		"a smaller buffer can never reach escalation.toxic_events")
	v.require(c.Window.SweepInterval > 0, "window.sweep_interval_positive", "must be positive")

	for _, set := range []struct {
		section    string
		thresholds Thresholds
	}{
		{"rp_command", rp.Thresholds},
		{"ooc", ooc.Thresholds},
		{"ic", ic.Thresholds},
		{"escalation", esc.Thresholds},
	} {
		v.require(set.thresholds.inUnitInterval(), "thresholds_in_unit_interval",
			set.section+" thresholds must be in (0, 1)")
	}

	return errors.Join(v...)
}

func samePrefixes(got, want []string) bool {
	return slices.Equal(slices.Sorted(slices.Values(got)), slices.Sorted(slices.Values(want)))
}

func (t Thresholds) complete() bool {
	return t.Obscenity != nil && t.Insult != nil && t.Threat != nil
}

// notAbove reports whether no label set in both is laxer in t than in limit.
func (t Thresholds) notAbove(limit Thresholds) bool {
	le := func(a, b *float32) bool { return a == nil || b == nil || *a <= *b }
	return le(t.Obscenity, limit.Obscenity) && le(t.Insult, limit.Insult) && le(t.Threat, limit.Threat)
}

func (t Thresholds) inUnitInterval() bool {
	for _, p := range []*float32{t.Obscenity, t.Insult, t.Threat} {
		// Written as a negation so that NaN is rejected too.
		if p != nil && !(*p > 0 && *p < 1) {
			return false
		}
	}
	return true
}
