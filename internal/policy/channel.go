package policy

import (
	"slices"
	"strings"
	"unicode"
)

// Command prefixes decide which business rule applies, so the config may only
// repeat them; Validate rejects any other set.
func rpCommandPrefixes() []string { return []string{"/me", "/do", "/try", "/todo"} }

func oocPrefixes() []string { return []string{"/b", "/vr", "/ad"} }

// ParseChannel resolves the channel of a raw chat line and returns the text to
// check. A known command prefix wins over hint and is cut from the body. An
// unknown command is OOC and stays in the body. Any other text is returned as
// is with hint.
func ParseChannel(text string, hint Channel) (Channel, string) {
	line := strings.TrimSpace(text)
	if !strings.HasPrefix(line, "/") {
		return hint, text
	}
	command, body := line, ""
	if end := strings.IndexFunc(line, unicode.IsSpace); end >= 0 {
		command, body = line[:end], strings.TrimSpace(line[end:])
	}
	command = strings.ToLower(command)
	switch {
	case slices.Contains(rpCommandPrefixes(), command):
		return ChannelRPCommand, body
	case slices.Contains(oocPrefixes(), command):
		return ChannelOOC, body
	default:
		// Cutting an unrecognized first word would let a swear word typed as a
		// command pass unchecked.
		return ChannelOOC, line
	}
}
