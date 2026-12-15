package deobfuscator

import (
	"slices"
	"unicode"
)

// confusables maps Latin and Greek letters that are drawn like a Cyrillic
// letter. The target is chosen by lowercase shape of the uppercase glyph:
// H looks like Н, B like В.
var confusables = map[rune]rune{
	'a': 'а', 'b': 'в', 'c': 'с', 'e': 'е', 'h': 'н', 'k': 'к',
	'm': 'м', 'o': 'о', 'p': 'р', 't': 'т', 'x': 'х', 'y': 'у',
	'ο': 'о', // omicron
	'α': 'а', // alpha
	'ρ': 'р', // rho
	'ε': 'е', // epsilon
	'κ': 'к', // kappa
	'τ': 'т', // tau
	'χ': 'х', // chi
	'υ': 'у', // upsilon
	'β': 'в', // beta
}

// mixedConfusables maps letters whose lowercase glyph alone resembles a
// Cyrillic letter. They are trusted only next to Cyrillic letters in the same
// word: a fully Latin "noob" or "none" is English.
//
// u is deliberately absent although "сuка" is a known spelling: the golden
// case homo_unmapped_latin_letter_blocks_word requires "прuвет" to be kept.
var mixedConfusables = map[rune]rune{
	'n': 'п',
}

// leetCyrillic maps digits and symbols used as letters. They are replaced
// only between two letters, so "3-й" and "50к" stay intact.
var leetCyrillic = map[rune]rune{
	'0': 'о', '3': 'з', '4': 'ч', '6': 'б', '@': 'а', '$': 'с',
}

// minLeetTailLetters is how many letters must follow a leading leet symbol.
// Numerals with a case ending ("6ой", "3его") and colloquial nouns ("3шка",
// "6ка") have at most three; "6лять" and "0чень" have four.
const minLeetTailLetters = 4

// leadsLetters reports whether word is one leet symbol followed only by
// letters, enough of them to rule out a numeral with an ending.
func leadsLetters(word []rune) bool {
	tail := word[1:]
	return len(tail) >= minLeetTailLetters && !slices.ContainsFunc(tail, func(r rune) bool { return !unicode.IsLetter(r) })
}

// minForeignWordLen keeps short English words and RP abbreviations ("cop",
// "pc") out of the fully-Latin rewrite.
const minForeignWordLen = 4

// mapHomoglyphs rewrites rs in place and reports whether anything changed.
//
// A word that already contains a Cyrillic letter is mapped when every other
// letter in it is confusable. A word without Cyrillic is mapped only when it
// is made entirely of confusable letters, is at least minForeignWordLen long
// and Cyrillic words outnumber such foreign words in the text. The counts
// are word counts so that later stages cannot flip the decision and break
// idempotence.
func (n *Normalizer) mapHomoglyphs(rs []rune) bool {
	cyrillicWords, foreignWords := 0, 0
	for start, end := nextWord(rs, 0); start < len(rs); start, end = nextWord(rs, end) {
		switch word := rs[start:end]; {
		case slices.ContainsFunc(word, isCyrillic):
			cyrillicWords++
		case slices.ContainsFunc(word, unicode.IsLetter):
			foreignWords++
		}
	}
	cyrillicContext := cyrillicWords > foreignWords

	changed := false
	for start, end := nextWord(rs, 0); start < len(rs); start, end = nextWord(rs, end) {
		word := rs[start:end]
		switch {
		case slices.ContainsFunc(word, isCyrillic):
			changed = n.mapMixedWord(word) || changed
		case cyrillicContext:
			changed = n.mapForeignWord(word) || changed
		}
	}
	return changed
}

func (n *Normalizer) mapMixedWord(word []rune) bool {
	mappable := false
	for _, r := range word {
		if _, ok := mixedLetter(r); ok {
			mappable = true
			continue
		}
		if unicode.IsLetter(r) && !isCyrillic(r) {
			return false
		}
		if _, ok := leetCyrillic[r]; ok {
			mappable = true
		}
	}
	if !mappable {
		return false
	}

	mapped := slices.Clone(word)
	for i, r := range word {
		if to, ok := mixedLetter(r); ok {
			mapped[i] = to
			continue
		}
		to, ok := leetCyrillic[r]
		if !ok {
			continue
		}
		if i > 0 && i < len(word)-1 && unicode.IsLetter(word[i-1]) && unicode.IsLetter(word[i+1]) {
			mapped[i] = to
		}
	}
	// The leading symbol is judged on the mapped tail: judging it on the
	// input would leave "0рн0аа" for a second Normalize to finish.
	if to, ok := leetCyrillic[word[0]]; ok && leadsLetters(mapped) {
		mapped[0] = to
	}
	if slices.Equal(mapped, word) || n.isProtected(word) {
		return false
	}
	copy(word, mapped)
	return true
}

func (n *Normalizer) mapForeignWord(word []rune) bool {
	if len(word) < minForeignWordLen {
		return false
	}
	for _, r := range word {
		if _, ok := confusables[r]; !ok {
			return false
		}
	}
	if n.isProtected(word) {
		return false
	}
	for i, r := range word {
		word[i] = confusables[r]
	}
	return true
}

// mixedLetter returns the Cyrillic letter that r stands for inside a word
// that already contains Cyrillic.
func mixedLetter(r rune) (rune, bool) {
	if to, ok := confusables[r]; ok {
		return to, true
	}
	to, ok := mixedConfusables[r]
	return to, ok
}
