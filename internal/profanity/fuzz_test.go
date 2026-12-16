package profanity_test

import (
	"strings"
	"testing"
)

func FuzzFind(f *testing.F) {
	d := newDetector(f)
	for _, c := range loadProfaneCases(f) {
		f.Add(c.In)
	}
	for _, p := range goldenLines(f, "*.txt") {
		f.Add(p)
	}
	f.Add("\xff\xfe")
	f.Add("ъъъ ъ")
	f.Add("х*ъ#й **ъ* в*")
	unmask := strings.NewReplacer("*", " ", "#", " ")

	f.Fuzz(func(t *testing.T, in string) {
		got := d.Find(in)
		if got != nil && len(got) == 0 {
			t.Fatalf("Find(%q) returned an empty non-nil slice", in)
		}
		// Reading "*" as a mask must not hide a word that was found when it
		// only separated words.
		if got == nil && d.Find(unmask.Replace(in)) != nil {
			t.Fatalf("Find(%q) misses a word it finds without the masks", in)
		}
		rest := in
		for _, tok := range got {
			if tok == "" {
				t.Fatalf("Find(%q) returned an empty token", in)
			}
			idx := strings.Index(rest, tok)
			if idx < 0 {
				t.Fatalf("token %q of Find(%q) is missing or out of order", tok, in)
			}
			rest = rest[idx+len(tok):]
		}
	})
}
