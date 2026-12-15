//go:build perf

package deobfuscator_test

import (
	"testing"
	"time"
)

// maxNormalizePerMessage is the acceptance budget for one chat message.
// Run without -race: the race detector slows the code several times.
const maxNormalizePerMessage = 20 * time.Microsecond

func TestPerf(t *testing.T) {
	res := testing.Benchmark(BenchmarkNormalize)
	if res.N == 0 {
		t.Fatal("BenchmarkNormalize failed")
	}
	perMessage := time.Duration(res.NsPerOp())
	t.Logf("Normalize: %v per message, %d B/op, %d allocs/op over %d messages",
		perMessage, res.AllocedBytesPerOp(), res.AllocsPerOp(), res.N)
	if perMessage > maxNormalizePerMessage {
		t.Errorf("Normalize takes %v per message, budget %v", perMessage, maxNormalizePerMessage)
	}
}
