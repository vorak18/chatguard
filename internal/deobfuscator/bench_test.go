package deobfuscator_test

import (
	"testing"

	"github.com/vorak18/chatguard/internal/deobfuscator"
)

// BenchmarkNormalize reports the cost of one clean chat message: each
// iteration normalizes the next line of the clean corpus.
func BenchmarkNormalize(b *testing.B) {
	n := newNormalizer(b, deobfuscator.Options{})
	lines := loadCleanCorpus(b)
	b.ReportAllocs()
	i := 0
	for b.Loop() {
		n.Normalize(lines[i%len(lines)])
		i++
	}
}
