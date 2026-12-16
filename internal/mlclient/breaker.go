package mlclient

import (
	"sync"
	"time"
)

type breakerState uint8

const (
	breakerClosed breakerState = iota
	breakerOpen
	// breakerHalfOpen lets one probe through; the probe's RPC decides.
	breakerHalfOpen
)

// breaker counts consecutive transient RPC failures. It reads no clock: the
// cooldown is a timer, so it follows the fake clock of synctest too.
type breaker struct {
	failures int
	cooldown time.Duration

	mu          sync.Mutex
	state       breakerState
	consecutive int
	probing     bool // half-open and the probe has not finished
	timer       *time.Timer
	stopped     bool
}

func newBreaker(cfg BreakerConfig) *breaker {
	return &breaker{failures: cfg.Failures, cooldown: cfg.Cooldown}
}

// admit reports whether a call may proceed and whether it is the probe.
func (b *breaker) admit() (ok, probe bool) {
	b.mu.Lock()
	defer b.mu.Unlock()
	switch b.state {
	case breakerClosed:
		return true, false
	case breakerHalfOpen:
		if b.probing {
			return false, false
		}
		b.probing = true
		return true, true
	default:
		return false, false
	}
}

// record takes the outcome of one RPC. Outside the closed state only the
// probe's outcome counts: batches queued before the breaker opened still
// finish, and their results say nothing about the server after the cooldown.
func (b *breaker) record(transientFailure, probe bool) {
	b.mu.Lock()
	defer b.mu.Unlock()
	switch b.state {
	case breakerClosed:
		if !transientFailure {
			b.consecutive = 0
			return
		}
		b.consecutive++
		if b.consecutive >= b.failures {
			b.openLocked()
		}
	case breakerHalfOpen:
		if !probe {
			return
		}
		b.probing = false
		if transientFailure {
			b.openLocked()
			return
		}
		b.state = breakerClosed
		b.consecutive = 0
	case breakerOpen:
	}
}

// abandonProbe frees the probe slot when the probe call was cancelled before
// its batch was sent, so the next call can probe instead.
func (b *breaker) abandonProbe() {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.state == breakerHalfOpen {
		b.probing = false
	}
}

func (b *breaker) closed() bool {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.state == breakerClosed
}

func (b *breaker) openLocked() {
	b.state = breakerOpen
	b.consecutive = 0
	if b.stopped {
		return
	}
	b.timer = time.AfterFunc(b.cooldown, b.halfOpen)
}

func (b *breaker) halfOpen() {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.state == breakerOpen {
		b.state = breakerHalfOpen
		b.probing = false
	}
}

// stop cancels a pending cooldown so that no timer outlives the client.
func (b *breaker) stop() {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.stopped = true
	if b.timer != nil {
		b.timer.Stop()
	}
}
