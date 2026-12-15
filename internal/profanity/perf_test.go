//go:build perf

package profanity_test

import (
	"testing"
	"time"
)

// maxFindPerMessage is the acceptance budget for one chat message.
// Run without -race: the race detector slows the code several times.
const maxFindPerMessage = 5 * time.Microsecond

func TestPerf(t *testing.T) {
	res := testing.Benchmark(BenchmarkFind)
	if res.N == 0 {
		t.Fatal("BenchmarkFind failed")
	}
	perMessage := time.Duration(res.NsPerOp())
	t.Logf("Find: %v per message, %d B/op, %d allocs/op over %d messages",
		perMessage, res.AllocedBytesPerOp(), res.AllocsPerOp(), res.N)
	if perMessage > maxFindPerMessage {
		t.Errorf("Find takes %v per message, budget %v", perMessage, maxFindPerMessage)
	}
}
