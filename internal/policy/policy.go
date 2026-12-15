package policy

import "time"

// Channel is the kind of chat a message was sent to.
type Channel uint8

// Channels in the order of rising strictness.
const (
	ChannelIC Channel = iota
	ChannelOOC
	ChannelRPCommand
)

// String returns the channel name used in policy.yaml and the HTTP API.
func (c Channel) String() string {
	switch c {
	case ChannelIC:
		return "ic"
	case ChannelOOC:
		return "ooc"
	default:
		return "rp_command"
	}
}

// Label is a toxic class of the model. NORMAL is the absence of all three.
type Label uint8

// Labels scored by the model. LabelObscenity is sexual violence, not swearing.
const (
	LabelObscenity Label = iota
	LabelInsult
	LabelThreat
)

// String returns the label name used in the HTTP API.
func (l Label) String() string {
	switch l {
	case LabelObscenity:
		return "obscenity"
	case LabelInsult:
		return "insult"
	default:
		return "threat"
	}
}

// Scores are the independent label probabilities of one message.
type Scores struct{ Obscenity, Insult, Threat float32 }

// Action is what the game server does with the message.
type Action uint8

// Actions. There is deliberately no mute.
const (
	ActionAllow Action = iota
	ActionBlock
)

// String returns the action name used in the HTTP API.
func (a Action) String() string {
	if a == ActionAllow {
		return "allow"
	}
	return "block"
}

// ReasonCode names why a decision was made, as in the HTTP API.
type ReasonCode string

// Reason codes.
const (
	ReasonLabelThreshold ReasonCode = "label_threshold"
	ReasonProfanity      ReasonCode = "profanity"
	ReasonSerialToxicity ReasonCode = "serial_toxicity"
	ReasonMLUnavailable  ReasonCode = "ml_unavailable"
)

// Reason explains one part of a decision. Label, Score and Threshold are set
// for ReasonLabelThreshold; ToxicEvents and Window for ReasonSerialToxicity.
type Reason struct {
	Code        ReasonCode
	Label       Label
	Score       float32
	Threshold   float32
	ToxicEvents int
	Window      time.Duration
}

// Decision is the verdict on one message.
type Decision struct {
	Action     Action
	AdminAlert bool // shown to online admins only; never a mute
	// Toxic marks a label at or above its escalation threshold. Profanity does
	// not count. The caller records it in the player's window.
	Toxic    bool
	Degraded bool // made without model scores
	Reasons  []Reason
}

// History is the player's recent record, including the current message.
type History struct {
	ToxicEvents int
	Span        time.Duration // from the oldest counted message to this one
}
