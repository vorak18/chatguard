package window_test

import (
	"strconv"
	"sync/atomic"
	"testing"
	"time"

	"github.com/vorak18/chatguard/internal/window"
)

// BenchmarkRecordParallel measures the steady state of a busy server: the
// limits of configs/policy.yaml, 10k online players and full ring buffers.
func BenchmarkRecordParallel(b *testing.B) {
	const players = 10_000
	cfg := window.Config{Horizon: horizon, MaxEvents: 32, MaxPlayers: 200_000, Shards: 64}
	tracker := newTracker(b, cfg)
	ids := make([]string, players)
	for i := range ids {
		ids[i] = "player-" + strconv.Itoa(i)
	}
	for range cfg.MaxEvents {
		for _, id := range ids {
			tracker.Record(id, false, start())
		}
	}

	var workers atomic.Int64
	b.ReportAllocs()
	b.ResetTimer()
	b.RunParallel(func(pb *testing.PB) {
		// Workers walk the players from different points to spread over shards.
		i := int(workers.Add(1)) * 997
		for n := 0; pb.Next(); n++ {
			i++
			tracker.Record(ids[i%players], n%8 == 0, start().Add(time.Duration(n)*time.Millisecond))
		}
	})
}
