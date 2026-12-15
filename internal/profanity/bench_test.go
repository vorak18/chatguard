package profanity_test

import "testing"

// BenchmarkFind reports the cost of one clean chat message: each iteration
// scans the next line of the clean corpus, which holds many root look-alikes.
func BenchmarkFind(b *testing.B) {
	d := newDetector(b)
	lines := goldenLines(b, "*.txt")
	b.ReportAllocs()
	i := 0
	for b.Loop() {
		d.Find(lines[i%len(lines)])
		i++
	}
}
