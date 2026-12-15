package policy

import (
	"math"
	"slices"
)

type labelThreshold struct {
	label Label
	min   float32
}

// Engine applies the business rules with the thresholds of one config. It is
// immutable and safe for concurrent use.
type Engine struct {
	rpCommand   []labelThreshold
	ooc         []labelThreshold
	ic          []labelThreshold
	escalation  []labelThreshold
	toxicEvents int
}

// New validates cfg and copies its thresholds, so later changes to cfg do not
// reach the engine.
func New(cfg Config) (*Engine, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	return &Engine{
		rpCommand:   cfg.Channels.RPCommand.Thresholds.list(),
		ooc:         cfg.Channels.OOC.Thresholds.list(),
		ic:          cfg.Channels.IC.Thresholds.list(),
		escalation:  cfg.Escalation.Thresholds.list(),
		toxicEvents: cfg.Escalation.ToxicEvents,
	}, nil
}

func (t Thresholds) list() []labelThreshold {
	var set []labelThreshold
	add := func(label Label, p *float32) {
		if p != nil {
			set = append(set, labelThreshold{label: label, min: *p})
		}
	}
	add(LabelObscenity, t.Obscenity)
	add(LabelInsult, t.Insult)
	add(LabelThreat, t.Threat)
	return set
}

// Decide returns the verdict of the channel rules for one message. A non-nil
// mlErr means s is meaningless: the decision is degraded and relies on profane
// alone. A channel outside the known three is treated as rp_command.
func (e *Engine) Decide(ch Channel, s Scores, profane bool, mlErr error) Decision {
	var d Decision
	// NaN compares false with every threshold and would read as NORMAL, so it
	// counts as a model failure.
	scored := mlErr == nil && !s.hasNaN()
	if scored {
		for _, t := range e.channelThresholds(ch) {
			if score := s.of(t.label); score >= t.min {
				d.Reasons = append(d.Reasons, Reason{
					Code: ReasonLabelThreshold, Label: t.label, Score: score, Threshold: t.min,
				})
			}
		}
		d.Toxic = slices.ContainsFunc(e.escalation, func(t labelThreshold) bool { return s.of(t.label) >= t.min })
	}
	fired := len(d.Reasons) > 0

	if ch == ChannelIC {
		d.AdminAlert = fired
	} else {
		if profane {
			d.Reasons = append(d.Reasons, Reason{Code: ReasonProfanity})
		}
		if fired || profane {
			d.Action = ActionBlock
		}
	}

	if !scored {
		d.Degraded = true
		d.Reasons = append(d.Reasons, Reason{Code: ReasonMLUnavailable})
		if ch != ChannelIC && ch != ChannelOOC {
			d.Action = ActionBlock
		}
	}
	return d
}

// Escalate raises an admin alert when the player's window holds enough toxic
// messages. It never changes the action.
func (e *Engine) Escalate(d Decision, h History) Decision {
	if h.ToxicEvents < e.toxicEvents {
		return d
	}
	d.AdminAlert = true
	d.Reasons = append(slices.Clip(d.Reasons), Reason{
		Code: ReasonSerialToxicity, ToxicEvents: h.ToxicEvents, Window: h.Span,
	})
	return d
}

func (e *Engine) channelThresholds(ch Channel) []labelThreshold {
	switch ch {
	case ChannelIC:
		return e.ic
	case ChannelOOC:
		return e.ooc
	default:
		return e.rpCommand
	}
}

func (s Scores) of(label Label) float32 {
	switch label {
	case LabelObscenity:
		return s.Obscenity
	case LabelInsult:
		return s.Insult
	default:
		return s.Threat
	}
}

func (s Scores) hasNaN() bool {
	return math.IsNaN(float64(s.Obscenity)) || math.IsNaN(float64(s.Insult)) || math.IsNaN(float64(s.Threat))
}
