// Package mlclient calls the ToxicityClassifier over gRPC. Concurrent Classify
// calls are grouped into micro-batches; the queue in front of the batcher is
// bounded and refuses work at once when full, and a circuit breaker stops
// traffic to a server that keeps timing out or refusing connections. It knows
// nothing about thresholds or channels.
package mlclient
