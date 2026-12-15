package policy_test

import (
	"bufio"
	"encoding/json"
	"errors"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/vorak18/chatguard/internal/policy"
)

const goldenConfig = "testdata/golden/policy.yaml"

type decisionCase struct {
	Name    string `json:"name"`
	Channel string `json:"channel"`
	Scores  struct {
		Obscenity float32 `json:"obscenity"`
		Insult    float32 `json:"insult"`
		Threat    float32 `json:"threat"`
	} `json:"scores"`
	Profane bool `json:"profane"`
	MLError bool `json:"ml_error"`
	History struct {
		ToxicEvents int `json:"toxic_events"`
	} `json:"history"`
	Want struct {
		Action      string   `json:"action"`
		AdminAlert  bool     `json:"admin_alert"`
		Toxic       bool     `json:"toxic"`
		Degraded    bool     `json:"degraded"`
		ReasonCodes []string `json:"reason_codes"`
	} `json:"want"`
}

func channelByName(t testing.TB, name string) policy.Channel {
	t.Helper()
	switch name {
	case "ic":
		return policy.ChannelIC
	case "ooc":
		return policy.ChannelOOC
	case "rp_command":
		return policy.ChannelRPCommand
	}
	t.Fatalf("unknown channel %q", name)
	return 0
}

func newEngine(t testing.TB) *policy.Engine {
	t.Helper()
	cfg, err := policy.LoadConfig(goldenConfig)
	if err != nil {
		t.Fatalf("LoadConfig: %v", err)
	}
	engine, err := policy.New(cfg)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	return engine
}

func loadDecisionCases(t testing.TB) []decisionCase {
	t.Helper()
	file, err := os.Open("testdata/golden/decisions.jsonl")
	if err != nil {
		t.Fatalf("open golden table: %v", err)
	}
	defer file.Close()

	var cases []decisionCase
	lines := bufio.NewScanner(file)
	for lines.Scan() {
		dec := json.NewDecoder(strings.NewReader(lines.Text()))
		dec.DisallowUnknownFields()
		var c decisionCase
		if err := dec.Decode(&c); err != nil {
			t.Fatalf("decode %q: %v", lines.Text(), err)
		}
		cases = append(cases, c)
	}
	if err := lines.Err(); err != nil {
		t.Fatalf("read golden table: %v", err)
	}
	return cases
}

func TestDecisionsGolden(t *testing.T) {
	engine := newEngine(t)
	cases := loadDecisionCases(t)
	if len(cases) < 100 {
		t.Fatalf("golden table: got %d rows, want at least 100", len(cases))
	}
	for _, c := range cases {
		t.Run(c.Name, func(t *testing.T) {
			var mlErr error
			if c.MLError {
				mlErr = errors.New("model down")
			}
			scores := policy.Scores{Obscenity: c.Scores.Obscenity, Insult: c.Scores.Insult, Threat: c.Scores.Threat}

			decision := engine.Decide(channelByName(t, c.Channel), scores, c.Profane, mlErr)
			got := engine.Escalate(decision, policy.History{ToxicEvents: c.History.ToxicEvents})

			if got.Action.String() != c.Want.Action {
				t.Errorf("action = %s, want %s", got.Action, c.Want.Action)
			}
			if got.AdminAlert != c.Want.AdminAlert {
				t.Errorf("admin_alert = %t, want %t", got.AdminAlert, c.Want.AdminAlert)
			}
			if got.Toxic != c.Want.Toxic {
				t.Errorf("toxic = %t, want %t", got.Toxic, c.Want.Toxic)
			}
			if got.Degraded != c.Want.Degraded {
				t.Errorf("degraded = %t, want %t", got.Degraded, c.Want.Degraded)
			}
			// The order of reasons is not a business rule.
			codes := make([]string, 0, len(got.Reasons))
			for _, r := range got.Reasons {
				codes = append(codes, string(r.Code))
			}
			slices.Sort(codes)
			if !slices.Equal(codes, c.Want.ReasonCodes) {
				t.Errorf("reason codes = %v, want %v", codes, c.Want.ReasonCodes)
			}
		})
	}
}
