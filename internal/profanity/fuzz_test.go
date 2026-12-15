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
	for _, p := range readLines(f, "clean_phrases.txt") {
		f.Add(p)
	}
	f.Add("\xff\xfe")
	f.Add("ъъъ ъ")

	f.Fuzz(func(t *testing.T, in string) {
		got := d.Find(in)
		if got != nil && len(got) == 0 {
			t.Fatalf("Find(%q) returned an empty non-nil slice", in)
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
