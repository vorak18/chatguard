// Package deobfuscator turns chat text into the canonical form that the
// profanity dictionary and the toxicity model are trained on.
package deobfuscator

import (
	_ "embed"
	"fmt"
	"slices"
	"strings"
	"unicode"
)

// Version identifies the normalizer behavior. It is stored in the model
// manifest and compared by mlclient.Dial; bump it on any output change.
const Version = "deobf/1"

// Stage is one step of the pipeline.
type Stage uint8

// Stages of the pipeline. Join, homoglyph and repeat run in a loop, join
// first, so Result.Stages may list StageJoin before StageHomoglyph.
const (
	StageNFKC Stage = iota
	StageInvisible
	StageHomoglyph
	StageJoin
	StageRepeat
)

// Result is the output of Normalize.
type Result struct {
	Text string
	// Changed reports whether Text differs from lower(NFKC(input)). A text
	// altered only by StageNFKC is not Changed.
	Changed bool
	// Stages lists the stages that altered the text, in application order.
	Stages []Stage
}

// Options configures a Normalizer.
type Options struct {
	// Protected terms are matched case-insensitively against whole words and
	// are exempt from homoglyph mapping and repeat collapsing. They are added
	// to the built-in list of RP terms.
	Protected []string
}

// Normalizer is immutable after New and safe for concurrent use.
type Normalizer struct {
	protected map[string]struct{}
	// doubled maps a letter to the stems that contain it twice in a row.
	doubled map[rune][]stem
}

//go:embed doubled.txt
var doubledStems string

// defaultProtected holds RP and server terms that look like homoglyph or
// repeat targets: three-letter Latin words made of confusable letters and
// abbreviations the model must see verbatim.
var defaultProtected = []string{
	"dm", "pg", "sk", "tk", "rk", "mg", "cr", "kos", "db", "ic", "ooc", "rp",
	"gps", "id", "pm", "hp", "fps", "ip", "pc", "ok", "vip", "www", "ems",
	"lspd", "lssd", "fbi", "gta",
}

// New builds a Normalizer. It fails when a protected term is empty or
// contains whitespace.
func New(opts Options) (*Normalizer, error) {
	n := &Normalizer{
		protected: make(map[string]struct{}, len(defaultProtected)+len(opts.Protected)),
		doubled:   parseStems(doubledStems),
	}
	for _, term := range defaultProtected {
		n.protected[term] = struct{}{}
	}
	for _, term := range opts.Protected {
		if term == "" || strings.ContainsFunc(term, unicode.IsSpace) {
			return nil, fmt.Errorf("deobfuscator: invalid protected term %q", term)
		}
		n.protected[strings.ToLower(term)] = struct{}{}
	}
	return n, nil
}

// Normalize applies NFKC, lowercasing, removal of invisible characters,
// homoglyph mapping, joining of spelled-out letters and repeat collapsing.
// Invalid UTF-8 is replaced by U+FFFD. Normalize(Normalize(x).Text).Text
// equals Normalize(x).Text.
func (n *Normalizer) Normalize(text string) Result {
	var stages []Stage

	folded := fold(text)
	if folded != text {
		stages = append(stages, StageNFKC)
	}

	current := folded
	if stripped := stripInvisible(current); stripped != current {
		current = fold(stripped)
		stages = append(stages, StageInvisible)
	}

	runes := []rune(current)
	// Join precedes homoglyph mapping because a spelled-out word may be made
	// of Latin look-alikes ("x.y.й"), and only the joined word is mixed.
	// Collapsing a repeat can leave a single-letter word that a join then
	// absorbs, and a join can build a new repeat or a new mixed word. Join
	// and repeat only shorten the text, so the loop ends; running it to a
	// fixed point keeps Normalize idempotent.
	for {
		joined, joinedOK := joinFragments(runes)
		if joinedOK {
			runes = joined
			stages = addStage(stages, StageJoin)
		}
		if n.mapHomoglyphs(runes) {
			stages = addStage(stages, StageHomoglyph)
		}
		collapsed, collapsedOK := n.collapseRepeats(runes)
		if collapsedOK {
			runes = collapsed
			stages = addStage(stages, StageRepeat)
		}
		if !joinedOK && !collapsedOK {
			break
		}
	}

	out := string(runes)
	return Result{Text: out, Changed: out != folded, Stages: stages}
}

func addStage(stages []Stage, s Stage) []Stage {
	if slices.Contains(stages, s) {
		return stages
	}
	return append(stages, s)
}

func (n *Normalizer) isProtected(word []rune) bool {
	_, ok := n.protected[string(word)]
	return ok
}

// isWordRune reports whether r can be part of a token for the word-level
// stages. '@' and '$' are included because leetspeak uses them as letters.
func isWordRune(r rune) bool {
	return unicode.IsLetter(r) || unicode.IsDigit(r) || r == '@' || r == '$'
}

func isCyrillic(r rune) bool {
	return unicode.Is(unicode.Cyrillic, r)
}

// nextWord returns the bounds of the first word at or after from. It
// returns start == len(rs) when none is left.
func nextWord(rs []rune, from int) (start, end int) {
	start = from
	for start < len(rs) && !isWordRune(rs[start]) {
		start++
	}
	end = start
	for end < len(rs) && isWordRune(rs[end]) {
		end++
	}
	return start, end
}
