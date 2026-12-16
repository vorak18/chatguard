package profanity

import (
	"slices"
	"strings"
)

// minMaskedLetters keeps "а*б" out: one letter around a mask is arithmetic or
// a wildcard rather than a censored word.
const minMaskedLetters = 2

func isMask(r rune) bool { return r == '*' || r == '#' }

// maskedWord is a run being matched against the dictionary. filled starts as a
// copy of written, and a match replaces masks with the letters it needs. Masks
// it leaves alone stay as they are and equal no letter, so an exception only
// applies when the match itself forces its spelling: "бл*ха" is clean because
// no root ends at the mask, "с*бе" because the only root that fits spells
// "себе".
type maskedWord struct {
	written []rune
	filled  []rune
}

// isMaskedObscene reports whether some filling of the masks, one letter each,
// makes run obscene by the rule isObscene applies. run neither starts nor ends
// with a mask.
func (d *Detector) isMaskedObscene(run string) bool {
	written := []rune(run)
	masks := 0
	for _, r := range written {
		if isMask(r) {
			masks++
		}
	}
	if len(written)-masks < minMaskedLetters || masks*2 > len(written) {
		return false
	}
	w := maskedWord{written: written, filled: slices.Clone(written)}
	if d.matchMasked(w, 0, maxPrefixes) {
		return true
	}
	// The "въ" prefix of isObscene: its hard sign is written or masked.
	if written[0] != 'в' || (written[1] != 'ъ' && !w.masksHardSign(1)) {
		return false
	}
	w.filled[1] = 'ъ'
	return d.matchMasked(w, 2, maxPrefixes-1)
}

// matchMasked is startsWithRoot over w from pos, with the exception check made
// on each candidate spelling.
func (d *Detector) matchMasked(w maskedWord, pos, prefixBudget int) bool {
	for _, root := range d.roots {
		end, ok := w.spell(pos, root)
		if ok && !d.isException(string(w.filled)) {
			return true
		}
		w.restore(pos, end)
	}
	// A hard sign hides only after a prefix: "под*ебал" is "подъебал".
	if pos > 0 && w.masksHardSign(pos) {
		w.filled[pos] = 'ъ'
		if d.matchMasked(w, pos+1, prefixBudget) {
			return true
		}
		w.restore(pos, pos+1)
	}
	if prefixBudget == 0 {
		return false
	}
	for _, prefix := range prefixes {
		end, ok := w.spell(pos, prefix)
		if ok && end < len(w.written) && d.matchMasked(w, end, prefixBudget-1) {
			return true
		}
		w.restore(pos, end)
	}
	return false
}

// spell fills w from pos so that it reads as part, skipping written hard signs
// as isObscene does. end is where matching stopped, also on failure.
func (w maskedWord) spell(pos int, part string) (end int, ok bool) {
	for _, want := range part {
		for pos < len(w.written) && w.written[pos] == 'ъ' {
			pos++
		}
		if pos == len(w.written) || (w.written[pos] != want && !isMask(w.written[pos])) {
			return pos, false
		}
		// "ё" is a spelling of "е", so a mask is read as "е". Otherwise "с*бе"
		// would read as "сёбе" and slip past the "себе" exception.
		if isMask(w.written[pos]) && want == 'ё' {
			w.filled[pos] = 'е'
		} else {
			w.filled[pos] = want
		}
		pos++
	}
	return pos, true
}

func (w maskedWord) restore(from, to int) {
	copy(w.filled[from:to], w.written[from:to])
}

// masksHardSign reports whether the mask at pos can stand for "ъ", which
// Russian writes only before an iotated vowel.
func (w maskedWord) masksHardSign(pos int) bool {
	return pos+1 < len(w.written) && isMask(w.written[pos]) && strings.ContainsRune("еёюя", w.written[pos+1])
}
