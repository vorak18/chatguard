package deobfuscator_test

import (
	"encoding/json"
	"io/fs"
	"os"
	"slices"
	"strings"
	"sync"
	"testing"
	"unicode"
	"unicode/utf8"

	"github.com/vorak18/chatguard/internal/deobfuscator"
)

var stageNames = map[deobfuscator.Stage]string{
	deobfuscator.StageNFKC:      "nfkc",
	deobfuscator.StageInvisible: "invisible",
	deobfuscator.StageHomoglyph: "homoglyph",
	deobfuscator.StageJoin:      "join",
	deobfuscator.StageRepeat:    "repeat",
}

type goldenCase struct {
	Name   string   `json:"name"`
	In     string   `json:"in"`
	Want   string   `json:"want"`
	Stages []string `json:"stages"`
}

func newNormalizer(t testing.TB, opts deobfuscator.Options) *deobfuscator.Normalizer {
	t.Helper()
	n, err := deobfuscator.New(opts)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	return n
}

// goldenLines returns the lines of every golden file matching pattern, so a
// new corpus file is picked up without touching the frozen ones.
func goldenLines(t testing.TB, pattern string) []string {
	t.Helper()
	golden := os.DirFS("testdata/golden")
	paths, err := fs.Glob(golden, pattern)
	if err != nil {
		t.Fatalf("glob %s: %v", pattern, err)
	}
	if len(paths) == 0 {
		t.Fatalf("no golden files match %s", pattern)
	}
	var lines []string
	for _, path := range paths {
		raw, err := fs.ReadFile(golden, path)
		if err != nil {
			t.Fatalf("read %s: %v", path, err)
		}
		lines = append(lines, strings.Split(strings.TrimRight(string(raw), "\n"), "\n")...)
	}
	return lines
}

func loadCases(t testing.TB) []goldenCase {
	t.Helper()
	var cases []goldenCase
	for _, line := range goldenLines(t, "*.jsonl") {
		var c goldenCase
		if err := json.Unmarshal([]byte(line), &c); err != nil {
			t.Fatalf("decode %q: %v", line, err)
		}
		cases = append(cases, c)
	}
	if len(cases) < 150 {
		t.Fatalf("golden cases: got %d, want at least 150", len(cases))
	}
	return cases
}

func loadCleanCorpus(t testing.TB) []string {
	t.Helper()
	lines := goldenLines(t, "*.txt")
	if len(lines) < 400 {
		t.Fatalf("clean corpus: got %d lines, want at least 400", len(lines))
	}
	return lines
}

func stageList(stages []deobfuscator.Stage) []string {
	names := make([]string, 0, len(stages))
	for _, s := range stages {
		names = append(names, stageNames[s])
	}
	return names
}

func TestVersion(t *testing.T) {
	if deobfuscator.Version != "deobf/1" {
		t.Fatalf("Version = %q, want deobf/1", deobfuscator.Version)
	}
}

func TestNewRejectsInvalidProtectedTerms(t *testing.T) {
	for _, term := range []string{"", "dm pg", " dm", "dm\t"} {
		if _, err := deobfuscator.New(deobfuscator.Options{Protected: []string{term}}); err == nil {
			t.Errorf("New with protected term %q: want error", term)
		}
	}
}

func TestNormalizeGolden(t *testing.T) {
	n := newNormalizer(t, deobfuscator.Options{})
	for _, c := range loadCases(t) {
		t.Run(c.Name, func(t *testing.T) {
			got := n.Normalize(c.In)
			if got.Text != c.Want {
				t.Errorf("Text = %q, want %q", got.Text, c.Want)
			}
			if gotStages := stageList(got.Stages); !slices.Equal(gotStages, c.Stages) && (len(gotStages) != 0 || len(c.Stages) != 0) {
				t.Errorf("Stages = %v, want %v", gotStages, c.Stages)
			}
			wantChanged := slices.ContainsFunc(c.Stages, func(s string) bool { return s != "nfkc" })
			if got.Changed != wantChanged {
				t.Errorf("Changed = %v, want %v", got.Changed, wantChanged)
			}
		})
	}
}

func TestNormalizeIdempotentOnGolden(t *testing.T) {
	n := newNormalizer(t, deobfuscator.Options{})
	inputs := slices.Clone(loadCleanCorpus(t))
	for _, c := range loadCases(t) {
		inputs = append(inputs, c.In, c.Want)
	}
	for _, in := range inputs {
		once := n.Normalize(in).Text
		if twice := n.Normalize(once).Text; twice != once {
			t.Errorf("not idempotent for %q: first %q, second %q", in, once, twice)
		}
	}
}

func TestCleanCorpusChangedShare(t *testing.T) {
	n := newNormalizer(t, deobfuscator.Options{})
	lines := loadCleanCorpus(t)
	var changed []string
	for _, line := range lines {
		if n.Normalize(line).Changed {
			changed = append(changed, line)
		}
	}
	if limit := len(lines) / 100; len(changed) > limit {
		t.Errorf("changed %d of %d clean lines (limit %d): %q", len(changed), len(lines), limit, changed)
	}
}

// protectedTerms repeats the built-in list so that dropping a term from the
// implementation fails a test.
var protectedTerms = []string{
	"dm", "pg", "sk", "tk", "rk", "mg", "cr", "kos", "db", "ic", "ooc", "rp",
	"gps", "id", "pm", "hp", "fps", "ip", "pc", "ok", "vip", "www", "ems",
	"lspd", "lssd", "fbi", "gta",
}

func words(s string) []string {
	return strings.FieldsFunc(strings.ToLower(s), func(r rune) bool { return !unicode.IsLetter(r) && !unicode.IsDigit(r) })
}

func TestCleanCorpusKeepsProtectedTerms(t *testing.T) {
	n := newNormalizer(t, deobfuscator.Options{})
	lines := loadCleanCorpus(t)
	for _, term := range protectedTerms {
		seen := 0
		for _, line := range lines {
			if !slices.Contains(words(line), term) {
				continue
			}
			seen++
			if got := n.Normalize(line).Text; !slices.Contains(words(got), term) {
				t.Errorf("Normalize(%q) = %q, lost protected term %q", line, got, term)
			}
		}
		if seen == 0 {
			t.Errorf("clean corpus has no line with protected term %q", term)
		}
	}
}

// TestGoldenCoversStagePairs keeps the case set honest: every stage and
// every pair of stages has to be exercised by at least one case.
func TestGoldenCoversStagePairs(t *testing.T) {
	seen := make(map[[2]string]bool)
	for _, c := range loadCases(t) {
		for _, a := range c.Stages {
			for _, b := range c.Stages {
				seen[[2]string{a, b}] = true
			}
		}
	}
	names := []string{"nfkc", "invisible", "homoglyph", "join", "repeat"}
	for i, a := range names {
		for _, b := range names[i:] {
			if !seen[[2]string{a, b}] {
				t.Errorf("no golden case combines stages %s and %s", a, b)
			}
		}
	}
}

func TestProtectedTermsSurvive(t *testing.T) {
	n := newNormalizer(t, deobfuscator.Options{})
	for _, term := range protectedTerms {
		for _, tmpl := range []string{"это был %s в центре", "%s, я так не договаривался", "ты что, %s? я же не нарушал"} {
			in := strings.Replace(tmpl, "%s", term, 1)
			if got := n.Normalize(in).Text; got != in {
				t.Errorf("Normalize(%q) = %q, want unchanged", in, got)
			}
		}
	}
}

func TestCustomProtectedTerm(t *testing.T) {
	const in = "я люблю mama"
	plain := newNormalizer(t, deobfuscator.Options{})
	if got := plain.Normalize(in).Text; got == in {
		t.Fatalf("without protection %q must be rewritten, got it unchanged", in)
	}
	guarded := newNormalizer(t, deobfuscator.Options{Protected: []string{"MAMA"}})
	if got := guarded.Normalize(in).Text; got != in {
		t.Errorf("protected term was rewritten: %q", got)
	}
}

func TestInvalidUTF8(t *testing.T) {
	n := newNormalizer(t, deobfuscator.Options{})
	got := n.Normalize("при\xff\xfeвет")
	if !utf8.ValidString(got.Text) {
		t.Fatalf("output is not valid UTF-8: %q", got.Text)
	}
	if want := "при�вет"; got.Text != want {
		t.Errorf("Text = %q, want %q", got.Text, want)
	}
	if again := n.Normalize(got.Text).Text; again != got.Text {
		t.Errorf("not idempotent: %q then %q", got.Text, again)
	}
}

func TestNormalizeConcurrent(t *testing.T) {
	n := newNormalizer(t, deobfuscator.Options{})
	cases := loadCases(t)
	var wg sync.WaitGroup
	for range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range 20 {
				for _, c := range cases {
					if got := n.Normalize(c.In).Text; got != c.Want {
						t.Errorf("%s: Text = %q, want %q", c.Name, got, c.Want)
						return
					}
				}
			}
		}()
	}
	wg.Wait()
}
