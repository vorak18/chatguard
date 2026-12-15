package window

import (
	"container/list"
	"errors"
	"fmt"
	"sync"
	"time"
)

// Config sizes a Tracker.
type Config struct {
	Horizon    time.Duration // how long an event counts
	MaxEvents  int           // ring buffer size per player
	MaxPlayers int           // hard ceiling on stored players, at least Shards
	Shards     int           // independently locked parts
}

// Stats describes the events of one player in (at-Horizon, at], including the
// one just recorded.
type Stats struct {
	Messages    int
	ToxicEvents int
	Span        time.Duration // from the oldest counted event to at
}

// Tracker is safe for concurrent use. Events are expected in nearly
// non-decreasing time: eviction follows the order of Record calls, which under
// concurrency differs from timestamp order by the request latency.
type Tracker struct {
	horizon   time.Duration
	maxEvents int
	shards    []shard
}

type shard struct {
	mu       sync.Mutex
	players  map[string]*list.Element // values of recent, keyed by player id
	recent   *list.List               // *player, most recently recorded first
	capacity int
}

type event struct {
	at    int64 // Unix nanoseconds, a third of the size of time.Time
	toxic bool
}

type player struct {
	id     string
	events []event // grows to maxEvents, then works as a ring
	oldest int     // slot to overwrite once the ring is full
	latest int64
}

// New returns an empty tracker.
func New(cfg Config) (*Tracker, error) {
	switch {
	case cfg.Horizon <= 0:
		return nil, errors.New("window: horizon must be positive")
	case cfg.MaxEvents <= 0:
		return nil, errors.New("window: max events must be positive")
	case cfg.Shards <= 0:
		return nil, errors.New("window: shards must be positive")
	case cfg.MaxPlayers < cfg.Shards:
		return nil, fmt.Errorf("window: max players %d is less than %d shards", cfg.MaxPlayers, cfg.Shards)
	}
	t := &Tracker{horizon: cfg.Horizon, maxEvents: cfg.MaxEvents, shards: make([]shard, cfg.Shards)}
	for i := range t.shards {
		capacity := cfg.MaxPlayers / cfg.Shards
		// The remainder goes one by one so the capacities add up to MaxPlayers.
		if i < cfg.MaxPlayers%cfg.Shards {
			capacity++
		}
		t.shards[i] = shard{players: make(map[string]*list.Element), recent: list.New(), capacity: capacity}
	}
	return t, nil
}

// Record stores one message of the player and returns the window ending at at.
// A player new to a full shard evicts the one recorded least recently.
func (t *Tracker) Record(playerID string, toxic bool, at time.Time) Stats {
	now := at.UnixNano()
	s := t.shardFor(playerID)
	s.mu.Lock()
	defer s.mu.Unlock()

	p := s.touch(playerID)
	p.add(event{at: now, toxic: toxic}, t.maxEvents)
	return p.stats(now, t.horizon)
}

// Sweep removes players without events newer than now-Horizon and returns how
// many were removed.
func (t *Tracker) Sweep(now time.Time) int {
	cutoff := now.Add(-t.horizon).UnixNano()
	removed := 0
	for i := range t.shards {
		removed += t.shards[i].sweep(cutoff)
	}
	return removed
}

func (t *Tracker) shardFor(playerID string) *shard {
	// FNV-1a written out: hash/fnv would allocate on every message.
	hash := uint64(14695981039346656037)
	for i := range len(playerID) {
		hash ^= uint64(playerID[i])
		hash *= 1099511628211
	}
	return &t.shards[hash%uint64(len(t.shards))]
}

// touch returns the player, creating it if needed, and marks it as the most
// recently recorded. The caller holds s.mu.
func (s *shard) touch(id string) *player {
	if element, ok := s.players[id]; ok {
		s.recent.MoveToFront(element)
		return element.Value.(*player)
	}
	if len(s.players) == s.capacity {
		s.remove(s.recent.Back())
	}
	p := &player{id: id}
	s.players[id] = s.recent.PushFront(p)
	return p
}

func (s *shard) remove(element *list.Element) {
	delete(s.players, s.recent.Remove(element).(*player).id)
}

func (s *shard) sweep(cutoff int64) int {
	s.mu.Lock()
	defer s.mu.Unlock()

	removed := 0
	// The whole list is walked: out of order timestamps rule out stopping at
	// the first live player.
	for element := s.recent.Back(); element != nil; {
		newer := element.Prev()
		if element.Value.(*player).latest <= cutoff {
			s.remove(element)
			removed++
		}
		element = newer
	}
	return removed
}

func (p *player) add(e event, maxEvents int) {
	if len(p.events) == 0 || e.at > p.latest {
		p.latest = e.at
	}
	if len(p.events) < maxEvents {
		p.events = append(p.events, e)
		return
	}
	p.events[p.oldest] = e
	p.oldest = (p.oldest + 1) % maxEvents
}

func (p *player) stats(now int64, horizon time.Duration) Stats {
	var stats Stats
	first := now
	for _, e := range p.events {
		// An age of exactly horizon is already outside the window.
		if age := time.Duration(now - e.at); age < 0 || age >= horizon {
			continue
		}
		stats.Messages++
		if e.toxic {
			stats.ToxicEvents++
		}
		first = min(first, e.at)
	}
	stats.Span = time.Duration(now - first)
	return stats
}
