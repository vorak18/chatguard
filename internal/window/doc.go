// Package window keeps a bounded recent history of messages per player, used
// to detect serial toxicity. It stores timestamps and one flag, makes no
// decisions and reads no clock: time comes from the arguments.
package window
