//go:build perf

package window_test

import (
	"runtime"
	"testing"
	"time"
)

// maxRecordPerMessage is the acceptance budget at eight parallel callers.
// Run without -race: the race detector slows the code several times.
const maxRecordPerMessage = 2 * time.Microsecond

func TestPerf(t *testing.T) {
	previous := runtime.GOMAXPROCS(8)
	defer runtime.GOMAXPROCS(previous)

	res := testing.Benchmark(BenchmarkRecordParallel)
	if res.N == 0 {
		t.Fatal("BenchmarkRecordParallel failed")
	}
	perMessage := time.Duration(res.NsPerOp())
	t.Logf("Record: %v per message, %d B/op, %d allocs/op over %d messages at GOMAXPROCS=8",
		perMessage, res.AllocedBytesPerOp(), res.AllocsPerOp(), res.N)
	if perMessage > maxRecordPerMessage {
		t.Errorf("Record takes %v per message, budget %v", perMessage, maxRecordPerMessage)
	}
}
