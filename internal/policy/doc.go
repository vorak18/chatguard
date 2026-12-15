// Package policy turns class probabilities and the profanity flag into a
// moderation decision for a chat channel. The business rules are fixed in code
// and enforced on the config by Validate; only thresholds are tunable. The
// package keeps no history and never calls the model.
package policy
