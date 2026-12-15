package deobfuscator_test

import (
	"testing"
	"unicode/utf8"

	"github.com/vorak18/chatguard/internal/deobfuscator"
)

func FuzzNormalizeIdempotent(f *testing.F) {
	n, err := deobfuscator.New(deobfuscator.Options{})
	if err != nil {
		f.Fatalf("New: %v", err)
	}
	for _, c := range loadCases(f) {
		f.Add(c.In)
	}
	for _, line := range loadCleanCorpus(f) {
		f.Add(line)
	}
	f.Add("\xff\xfe")
	f.Add("п́́̆р")
	f.Add("а б в-г-д-е")

	f.Fuzz(func(t *testing.T, in string) {
		once := n.Normalize(in)
		if !utf8.ValidString(once.Text) {
			t.Fatalf("invalid UTF-8 for %q: %q", in, once.Text)
		}
		if twice := n.Normalize(once.Text).Text; twice != once.Text {
			t.Fatalf("not idempotent for %q: first %q, second %q", in, once.Text, twice)
		}
		if once.Changed && len(once.Stages) == 0 {
			t.Fatalf("Changed without stages for %q", in)
		}
	})
}
