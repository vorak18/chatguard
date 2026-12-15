package deobfuscator

import (
	"strings"
	"unicode"
)

const (
	joinSeparators = " .-_*,/|·•"
	// A chain of three single letters made only of one-letter Russian words
	// ("а я в") is ordinary text; such a chain is joined from four letters.
	minJoinFragments         = 3
	minJoinFunctionFragments = 4
	functionLetters          = "авикосуя"
)

// joinFragments merges chains of single Cyrillic letters that share one
// separator character: "п р и в е т", "п-р-и-в-е-т". The text around a chain
// is kept, including the separator that follows its last letter.
func joinFragments(rs []rune) ([]rune, bool) {
	out := make([]rune, 0, len(rs))
	changed := false
	for i := 0; i < len(rs); {
		last, count := fragmentChain(rs, i)
		if !shouldJoin(rs, i, last, count) {
			out = append(out, rs[i])
			i++
			continue
		}
		for k := i; k <= last; k += 2 {
			out = append(out, rs[k])
		}
		changed = true
		i = last + 1
	}
	return out, changed
}

// fragmentChain returns the index of the last letter and the number of
// letters of the chain that starts at i. count is 0 when rs[i] is not a
// single-letter token.
func fragmentChain(rs []rune, i int) (last, count int) {
	if !isFragment(rs, i) {
		return i, 0
	}
	last, count = i, 1
	if i+1 >= len(rs) || !strings.ContainsRune(joinSeparators, rs[i+1]) {
		return last, count
	}
	sep := rs[i+1]
	for last+2 < len(rs) && rs[last+1] == sep && isFragment(rs, last+2) {
		last += 2
		count++
	}
	return last, count
}

func isFragment(rs []rune, i int) bool {
	if !isCyrillic(rs[i]) || !unicode.IsLetter(rs[i]) {
		return false
	}
	return (i == 0 || !isWordRune(rs[i-1])) && (i+1 == len(rs) || !isWordRune(rs[i+1]))
}

func shouldJoin(rs []rune, first, last, count int) bool {
	if count < minJoinFragments {
		return false
	}
	if count >= minJoinFunctionFragments {
		return true
	}
	for k := first; k <= last; k += 2 {
		if !strings.ContainsRune(functionLetters, rs[k]) {
			return true
		}
	}
	return false
}
