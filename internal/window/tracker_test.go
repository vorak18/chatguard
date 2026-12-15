package window_test

import (
	"strconv"
	"sync"
	"testing"
	"time"

	"github.com/vorak18/chatguard/internal/window"
)

const horizon = 10 * time.Minute

func start() time.Time { return time.Date(2026, 1, 1, 12, 0, 0, 0, time.UTC) }

func newTracker(t testing.TB, cfg window.Config) *window.Tracker {
	t.Helper()
	tracker, err := window.New(cfg)
	if err != nil {
		t.Fatalf("New(%+v): %v", cfg, err)
	}
	return tracker
}

func defaults() window.Config {
	return window.Config{Horizon: horizon, MaxEvents: 32, MaxPlayers: 1000, Shards: 4}
}

// lru has one shard, so the eviction order is observable.
func lru(players int) window.Config {
	return window.Config{Horizon: horizon, MaxEvents: 8, MaxPlayers: players, Shards: 1}
}

func TestNewRejects(t *testing.T) {
	tests := []struct {
		name   string
		mutate func(*window.Config)
	}{
		{"zero horizon", func(c *window.Config) { c.Horizon = 0 }},
		{"negative horizon", func(c *window.Config) { c.Horizon = -time.Second }},
		{"no events", func(c *window.Config) { c.MaxEvents = 0 }},
		{"no players", func(c *window.Config) { c.MaxPlayers = 0 }},
		{"no shards", func(c *window.Config) { c.Shards = 0 }},
		{"fewer players than shards", func(c *window.Config) { c.MaxPlayers = 3 }},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := defaults()
			tt.mutate(&cfg)

			if _, err := window.New(cfg); err == nil {
				t.Fatalf("New(%+v) succeeded", cfg)
			}
		})
	}
}

func TestRecordCountsTheCurrentMessage(t *testing.T) {
	tracker := newTracker(t, defaults())

	got := tracker.Record("p1", true, start())

	if want := (window.Stats{Messages: 1, ToxicEvents: 1}); got != want {
		t.Errorf("stats = %+v, want %+v", got, want)
	}
}

func TestRecordHorizonBoundary(t *testing.T) {
	tests := []struct {
		name string
		age  time.Duration
		want window.Stats
	}{
		{"just inside", horizon - time.Nanosecond, window.Stats{Messages: 2, ToxicEvents: 1, Span: horizon - time.Nanosecond}},
		{"exactly on the horizon", horizon, window.Stats{Messages: 1}},
		{"older", horizon + time.Nanosecond, window.Stats{Messages: 1}},
		{"same instant", 0, window.Stats{Messages: 2, ToxicEvents: 1}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tracker := newTracker(t, defaults())
			tracker.Record("p1", true, start())

			got := tracker.Record("p1", false, start().Add(tt.age))

			if got != tt.want {
				t.Errorf("stats = %+v, want %+v", got, tt.want)
			}
		})
	}
}

// Concurrent requests can reach the tracker out of timestamp order.
func TestRecordIgnoresLaterEvents(t *testing.T) {
	tracker := newTracker(t, defaults())
	tracker.Record("p1", true, start().Add(time.Second))

	got := tracker.Record("p1", false, start())

	if want := (window.Stats{Messages: 1}); got != want {
		t.Errorf("stats = %+v, want %+v", got, want)
	}
}

func TestRecordRingOverflow(t *testing.T) {
	cfg := defaults()
	cfg.MaxEvents = 4
	tracker := newTracker(t, cfg)
	for i := range 4 {
		tracker.Record("p1", true, start().Add(time.Duration(i)*time.Second))
	}

	var got window.Stats
	for i := 4; i < 7; i++ {
		got = tracker.Record("p1", false, start().Add(time.Duration(i)*time.Second))
	}

	// Slots hold seconds 3, 4, 5 and 6; only the first of them is toxic.
	if want := (window.Stats{Messages: 4, ToxicEvents: 1, Span: 3 * time.Second}); got != want {
		t.Errorf("stats = %+v, want %+v", got, want)
	}
}

func TestPlayersAreIndependent(t *testing.T) {
	tracker := newTracker(t, defaults())
	tracker.Record("p1", true, start())

	got := tracker.Record("p2", false, start())

	if want := (window.Stats{Messages: 1}); got != want {
		t.Errorf("stats = %+v, want %+v", got, want)
	}
}

func TestEvictsTheLeastRecentPlayer(t *testing.T) {
	tracker := newTracker(t, lru(2))
	tracker.Record("p1", true, start())
	tracker.Record("p2", true, start().Add(1*time.Second))
	tracker.Record("p1", true, start().Add(2*time.Second))
	tracker.Record("p3", true, start().Add(3*time.Second))

	if got := tracker.Record("p1", false, start().Add(4*time.Second)); got.ToxicEvents != 2 {
		t.Errorf("p1 toxic events = %d, want 2: it wrote after p2", got.ToxicEvents)
	}
	if got := tracker.Record("p2", false, start().Add(5*time.Second)); got.Messages != 1 {
		t.Errorf("p2 messages = %d, want 1: it was the least recent", got.Messages)
	}
}

func TestMaxPlayersIsACeiling(t *testing.T) {
	const ceiling = 10_000
	tracker := newTracker(t, window.Config{Horizon: horizon, MaxEvents: 32, MaxPlayers: ceiling, Shards: 64})

	for i := range 1_000_000 {
		tracker.Record(strconv.Itoa(i), false, start())
	}

	// Sweeping past the horizon removes, and so counts, every stored player.
	stored := tracker.Sweep(start().Add(2 * horizon))
	if stored > ceiling {
		t.Errorf("stored players = %d, want at most %d", stored, ceiling)
	}
	// A shard that lost players to an uneven hash would show up here.
	if stored < ceiling*9/10 {
		t.Errorf("stored players = %d, the hash leaves most of the ceiling unused", stored)
	}
}

func TestCeilingWithUnevenShards(t *testing.T) {
	tracker := newTracker(t, window.Config{Horizon: horizon, MaxEvents: 2, MaxPlayers: 10, Shards: 4})
	for i := range 1000 {
		tracker.Record(strconv.Itoa(i), false, start())
	}

	if stored := tracker.Sweep(start().Add(2 * horizon)); stored != 10 {
		t.Errorf("stored players = %d, want 10", stored)
	}
}

func TestSweep(t *testing.T) {
	tracker := newTracker(t, defaults())
	tracker.Record("stale", true, start())
	tracker.Record("edge", true, start().Add(time.Minute))
	tracker.Record("fresh", true, start().Add(time.Minute+time.Nanosecond))
	tracker.Record("returned", true, start())
	tracker.Record("returned", true, start().Add(5*time.Minute))
	now := start().Add(time.Minute + horizon)

	if removed := tracker.Sweep(now); removed != 2 {
		t.Errorf("removed = %d, want stale and edge", removed)
	}
	if removed := tracker.Sweep(now); removed != 0 {
		t.Errorf("second sweep removed = %d, want 0", removed)
	}
	for _, id := range []string{"fresh", "returned"} {
		if got := tracker.Record(id, false, now); got.Messages != 2 {
			t.Errorf("%s messages = %d, want 2", id, got.Messages)
		}
	}
}

func TestSweepKeepsPlayerWithLaterEventRecordedFirst(t *testing.T) {
	tracker := newTracker(t, defaults())
	tracker.Record("p1", true, start().Add(time.Minute))
	tracker.Record("p1", true, start())

	if removed := tracker.Sweep(start().Add(horizon)); removed != 0 {
		t.Errorf("removed = %d, want 0", removed)
	}
}

func TestSweptPlayerFreesItsSlot(t *testing.T) {
	tracker := newTracker(t, lru(2))
	// "kept" is recorded first, so it is the next to be evicted if the sweep
	// does not free the slot of "old".
	tracker.Record("kept", true, start().Add(horizon))
	tracker.Record("old", true, start())
	tracker.Sweep(start().Add(horizon))

	tracker.Record("new", true, start().Add(horizon))

	if got := tracker.Record("kept", false, start().Add(horizon)); got.Messages != 2 {
		t.Errorf("kept messages = %d, want 2: the swept player left room", got.Messages)
	}
}

func TestConcurrentUse(t *testing.T) {
	const (
		workers  = 64
		messages = 500
	)
	cfg := window.Config{Horizon: horizon, MaxEvents: 16, MaxPlayers: 64, Shards: 8}
	tracker := newTracker(t, cfg)

	var wg sync.WaitGroup
	for w := range workers {
		wg.Go(func() {
			for i := range messages {
				at := start().Add(time.Duration(i) * time.Second)
				id := strconv.Itoa((w + i) % 100)
				got := tracker.Record(id, i%3 == 0, at)
				if got.Messages < 1 || got.Messages > cfg.MaxEvents || got.ToxicEvents > got.Messages ||
					got.Span < 0 || got.Span >= horizon {
					t.Errorf("stats out of bounds: %+v", got)
					return
				}
				if i%100 == 0 {
					tracker.Sweep(at)
				}
			}
		})
	}
	wg.Wait()

	if stored := tracker.Sweep(start().Add(24 * time.Hour)); stored > cfg.MaxPlayers {
		t.Errorf("stored players = %d, want at most %d", stored, cfg.MaxPlayers)
	}
}

// Every toxic message of one player must be counted when recorded in parallel.
func TestConcurrentRecordLosesNothing(t *testing.T) {
	const workers = 64
	cfg := defaults()
	cfg.MaxEvents = workers + 1
	tracker := newTracker(t, cfg)

	var wg sync.WaitGroup
	for range workers {
		wg.Go(func() { tracker.Record("p1", true, start()) })
	}
	wg.Wait()

	if got := tracker.Record("p1", false, start()); got.ToxicEvents != workers {
		t.Errorf("toxic events = %d, want %d", got.ToxicEvents, workers)
	}
}
