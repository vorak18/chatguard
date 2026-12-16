// Package moderation is the composition root of one moderation request: it
// runs the deobfuscator, the profanity dictionary and the classifier, lets the
// policy decide and records the result in the player's window. Thresholds and
// rules stay in policy.
package moderation
