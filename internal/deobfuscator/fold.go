package deobfuscator

import (
	"strings"
	"unicode"

	"golang.org/x/text/unicode/norm"
)

// fold is lower(NFKC(s)). The second NFKC pass covers the rare lowercase
// mappings that yield a non-normalized sequence.
func fold(s string) string {
	s = strings.ToValidUTF8(s, "�")
	s = norm.NFKC.String(s)
	s = strings.ToLower(s)
	return norm.NFKC.String(s)
}

// invisibleFillers are letters or symbols that render as blank space.
// Unicode categories do not cover them.
var invisibleFillers = map[rune]struct{}{
	'ᅟ': {}, // hangul choseong filler
	'ᅠ': {}, // hangul jungseong filler, the NFKC image of U+3164
	'ㅤ': {}, // hangul filler
	'ﾠ': {}, // halfwidth hangul filler
	'⠀': {}, // braille blank
}

// isInvisible reports whether r is a format character, a combining mark or a
// blank filler. Combining marks are removed globally: the chat is Russian,
// and a precomposed й or ё survives NFKC before this stage runs.
func isInvisible(r rune) bool {
	if unicode.In(r, unicode.Cf, unicode.Mn, unicode.Me) {
		return true
	}
	_, ok := invisibleFillers[r]
	return ok
}

func stripInvisible(s string) string {
	return strings.Map(func(r rune) rune {
		if isInvisible(r) {
			return -1
		}
		return r
	}, s)
}
