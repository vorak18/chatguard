package deobfuscator

import (
	"bufio"
	"slices"
	"strings"
	"unicode"
)

// stem is a fragment of a word that is spelled with a doubled letter.
type stem []rune

// parseStems indexes the embedded stem list by every doubled letter in a stem.
func parseStems(list string) map[rune][]stem {
	index := make(map[rune][]stem)
	sc := bufio.NewScanner(strings.NewReader(list))
	for sc.Scan() {
		runes := []rune(strings.TrimSpace(sc.Text()))
		for i := 0; i+1 < len(runes); i++ {
			if runes[i] == runes[i+1] {
				index[runes[i]] = append(index[runes[i]], runes)
			}
		}
	}
	return index
}

// collapseRepeats shortens runs of three or more identical letters. A run
// becomes two letters when that spelling occurs in a known word, otherwise
// one. Digits and punctuation are left alone.
func (n *Normalizer) collapseRepeats(rs []rune) ([]rune, bool) {
	out := make([]rune, 0, len(rs))
	changed := false
	pos := 0
	for start, end := nextWord(rs, 0); start < len(rs); start, end = nextWord(rs, end) {
		out = append(out, rs[pos:start]...)
		pos = end
		word := rs[start:end]
		if !hasLongRun(word) || n.isProtected(word) {
			out = append(out, word...)
			continue
		}
		out = append(out, n.collapseWord(word)...)
		changed = true
	}
	out = append(out, rs[pos:]...)
	return out, changed
}

func hasLongRun(word []rune) bool {
	for i := 0; i+2 < len(word); i++ {
		if unicode.IsLetter(word[i]) && word[i] == word[i+1] && word[i] == word[i+2] {
			return true
		}
	}
	return false
}

func (n *Normalizer) collapseWord(word []rune) []rune {
	base := make([]rune, 0, len(word))
	var longRuns []int
	for i := 0; i < len(word); {
		j := i + 1
		for j < len(word) && word[j] == word[i] {
			j++
		}
		if j-i >= 3 && unicode.IsLetter(word[i]) {
			longRuns = append(longRuns, len(base))
			base = append(base, word[i])
		} else {
			base = append(base, word[i:j]...)
		}
		i = j
	}

	out := make([]rune, 0, len(base)+len(longRuns))
	prev := 0
	for _, p := range longRuns {
		out = append(out, base[prev:p+1]...)
		if n.doubledInKnownWord(base, p) {
			out = append(out, base[p])
		}
		prev = p + 1
	}
	return append(out, base[prev:]...)
}

// doubledInKnownWord reports whether doubling base[p] yields a spelling that
// contains a known stem across the doubled pair.
func (n *Normalizer) doubledInKnownWord(base []rune, p int) bool {
	candidate := slices.Insert(slices.Clone(base), p, base[p])
	for _, st := range n.doubled[base[p]] {
		lo := max(0, p+2-len(st))
		hi := min(p, len(candidate)-len(st))
		for s := lo; s <= hi; s++ {
			if slices.Equal(candidate[s:s+len(st)], st) {
				return true
			}
		}
	}
	return false
}
