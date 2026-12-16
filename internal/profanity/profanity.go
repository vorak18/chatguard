package profanity

import (
	_ "embed"
	"errors"
	"strings"
	"unicode"
)

//go:embed roots.txt
var rootsList string

//go:embed exceptions.txt
var exceptionsList string

// prefixes may stand before a root: "за"+"ебал", "на"+"хуй". Two of them are
// stripped at most, which covers "недо"+"ебал" and "по"+"за"+"ебал".
var prefixes = []string{
	"по", "за", "на", "вы", "от", "при", "раз", "рас", "у", "до", "об",
	"пере", "недо", "о", "с", "под", "про", "ни", "не", "из", "ис", "вз",
	"пре", "над", "пред", "обо", "ото", "со",
}

const maxPrefixes = 2

// Detector is immutable and safe for concurrent use.
type Detector struct {
	roots      []string
	exceptions []string
}

// New builds a Detector from the embedded dictionaries.
func New() (*Detector, error) {
	d := &Detector{
		roots:      splitLines(rootsList),
		exceptions: splitLines(exceptionsList),
	}
	if len(d.roots) == 0 {
		return nil, errors.New("profanity: embedded root list is empty")
	}
	return d, nil
}

func splitLines(list string) []string {
	var out []string
	for line := range strings.SplitSeq(list, "\n") {
		if line = strings.TrimSpace(line); line != "" {
			out = append(out, line)
		}
	}
	return out
}

// Find returns the obscene tokens of text in order of appearance, or nil.
// text must already be normalized: lowercase, homoglyphs mapped, letters
// joined and repeats collapsed. A token is a maximal run of letters, or a
// run of letters with mask characters between them ("с*ка") when the whole
// run reads as an obscene word; see the package documentation on masks.
//
// A token is obscene when it starts with a root after at most two prefixes
// are dropped, and it does not start with an exception. Hard signs are
// removed before roots are matched, so "съебаться" is found; "въ" is also
// accepted as a prefix, so "въебать" is found. Exceptions are
// compared with the token as written: "себя" is clean, "съебаться" is not.
// Roots match only at the token start, so "рубля" and "употреблять" are
// clean.
func (d *Detector) Find(text string) []string {
	var found []string
	for run := range strings.FieldsFuncSeq(text, func(r rune) bool { return !unicode.IsLetter(r) && !isMask(r) }) {
		// A mask stands between letters; at the edge it is markdown, an RP
		// action or a footnote.
		run = strings.TrimFunc(run, isMask)
		if !strings.ContainsFunc(run, isMask) {
			if d.isObscene(run) {
				found = append(found, run)
			}
			continue
		}
		if d.isMaskedObscene(run) {
			found = append(found, run)
			continue
		}
		// "*" also separates words ("привет*ебать"), so reading it as a mask
		// must not hide a word that stands on its own.
		for part := range strings.FieldsFuncSeq(run, isMask) {
			if d.isObscene(part) {
				found = append(found, part)
			}
		}
	}
	return found
}

func (d *Detector) isException(token string) bool {
	for _, exception := range d.exceptions {
		if strings.HasPrefix(token, exception) {
			return true
		}
	}
	return false
}

func (d *Detector) isObscene(token string) bool {
	if d.isException(token) {
		return false
	}
	if d.startsWithRoot(strings.ReplaceAll(token, "ъ", ""), maxPrefixes) {
		return true
	}
	// "въ" is the one prefix that needs its hard sign: once the sign is
	// dropped, a bare "в" prefix would turn "веб" and "вебинар" into "еб".
	rest, ok := strings.CutPrefix(token, "въ")
	return ok && d.startsWithRoot(strings.ReplaceAll(rest, "ъ", ""), maxPrefixes-1)
}

func (d *Detector) startsWithRoot(word string, prefixBudget int) bool {
	for _, root := range d.roots {
		if strings.HasPrefix(word, root) {
			return true
		}
	}
	if prefixBudget == 0 {
		return false
	}
	for _, prefix := range prefixes {
		rest, ok := strings.CutPrefix(word, prefix)
		if ok && rest != "" && d.startsWithRoot(rest, prefixBudget-1) {
			return true
		}
	}
	return false
}
