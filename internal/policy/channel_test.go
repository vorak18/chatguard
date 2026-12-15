package policy_test

import (
	"strings"
	"testing"

	"github.com/vorak18/chatguard/internal/policy"
)

func TestParseChannel(t *testing.T) {
	const (
		ic  = policy.ChannelIC
		ooc = policy.ChannelOOC
		rp  = policy.ChannelRPCommand
	)
	tests := []struct {
		name     string
		text     string
		hint     policy.Channel
		want     policy.Channel
		wantBody string
	}{
		{"me", "/me достал ствол", ic, rp, "достал ствол"},
		{"do", "/do На столе лежит нож", ic, rp, "На столе лежит нож"},
		{"try", "/try открыть замок", ic, rp, "открыть замок"},
		{"todo keeps the whole body", "/todo Привет*помахав рукой", ic, rp, "Привет*помахав рукой"},
		{"b", "/b афк 5 минут", ic, ooc, "афк 5 минут"},
		{"vr", "/vr кто на смене", ic, ooc, "кто на смене"},
		{"ad", "/ad Куплю дом", ic, ooc, "Куплю дом"},
		{"upper case command", "/ME улыбнулся", ic, rp, "улыбнулся"},
		{"mixed case command", "/Vr тут", ic, ooc, "тут"},
		{"command without body", "/me", ic, rp, ""},
		{"space around command", "  /me   улыбнулся  ", ic, rp, "улыбнулся"},
		{"tab after command", "/me\tулыбнулся", ic, rp, "улыбнулся"},
		{"newline after command", "/do\nна столе нож", ic, rp, "на столе нож"},
		{"prefix beats rp hint", "/b привет", rp, ooc, "привет"},
		{"prefix beats ic hint", "/me привет", ic, rp, "привет"},

		{"longer word is another command", "/meow привет", ic, ooc, "/meow привет"},
		{"glued body is another command", "/meпривет", rp, ooc, "/meпривет"},
		{"cyrillic look-alike is another command", "/mе привет", ic, ooc, "/mе привет"},
		// The unknown word stays in the body, or its text would never be checked.
		{"unknown command keeps its text", "/идинахуй", ic, ooc, "/идинахуй"},
		{"lone slash", "/ привет", ic, ooc, "/ привет"},

		{"plain text keeps ic hint", "привет", ic, ic, "привет"},
		{"plain text keeps rp hint", "улыбнулся", rp, rp, "улыбнулся"},
		{"plain text is not trimmed", "  привет  ", ooc, ooc, "  привет  "},
		{"slash in the middle", "напиши /me привет", ic, ic, "напиши /me привет"},
		{"command without slash", "me привет", ic, ic, "me привет"},
		{"empty", "", ooc, ooc, ""},
		{"spaces only", "   ", ic, ic, "   "},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ch, body := policy.ParseChannel(tt.text, tt.hint)

			if ch != tt.want || body != tt.wantBody {
				t.Errorf("ParseChannel(%q, %s) = %s, %q; want %s, %q", tt.text, tt.hint, ch, body, tt.want, tt.wantBody)
			}
		})
	}
}

func FuzzParseChannel(f *testing.F) {
	for _, seed := range []string{"/me достал ствол", "/meow", "  /B x", "привет", "/", "", "/todo a*b", "/\xff"} {
		f.Add(seed, uint8(0))
	}
	f.Fuzz(func(t *testing.T, text string, rawHint uint8) {
		hint := policy.Channel(rawHint % 3)

		ch, body := policy.ParseChannel(text, hint)

		if !strings.Contains(text, body) {
			t.Fatalf("body %q is not a part of %q", body, text)
		}
		if !strings.HasPrefix(strings.TrimSpace(text), "/") {
			if ch != hint || body != text {
				t.Fatalf("text without a command changed: %s, %q", ch, body)
			}
			return
		}
		if ch != policy.ChannelRPCommand && ch != policy.ChannelOOC {
			t.Fatalf("command %q resolved to %s", text, ch)
		}
	})
}
