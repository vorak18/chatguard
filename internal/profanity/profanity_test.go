package profanity_test

import (
	"encoding/json"
	"io/fs"
	"os"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/vorak18/chatguard/internal/profanity"
)

type profaneCase struct {
	Name string   `json:"name"`
	In   string   `json:"in"`
	Want []string `json:"want"`
}

func newDetector(t testing.TB) *profanity.Detector {
	t.Helper()
	d, err := profanity.New()
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	return d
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

func loadProfaneCases(t testing.TB) []profaneCase {
	t.Helper()
	var cases []profaneCase
	for _, line := range goldenLines(t, "*.jsonl") {
		var c profaneCase
		if err := json.Unmarshal([]byte(line), &c); err != nil {
			t.Fatalf("decode %q: %v", line, err)
		}
		cases = append(cases, c)
	}
	return cases
}

func TestFindGolden(t *testing.T) {
	d := newDetector(t)
	cases := loadProfaneCases(t)
	profane := 0
	for _, c := range cases {
		if len(c.Want) > 0 {
			profane++
		}
	}
	if profane < 150 {
		t.Fatalf("golden cases with obscene tokens: got %d, want at least 150", profane)
	}
	for _, c := range cases {
		t.Run(c.Name, func(t *testing.T) {
			got := d.Find(c.In)
			if len(c.Want) == 0 {
				if got != nil {
					t.Errorf("Find(%q) = %q, want nil", c.In, got)
				}
				return
			}
			if !slices.Equal(got, c.Want) {
				t.Errorf("Find(%q) = %q, want %q", c.In, got, c.Want)
			}
		})
	}
}

func TestCleanCorpusIsNotProfane(t *testing.T) {
	d := newDetector(t)
	lines := goldenLines(t, "*.txt")
	if len(lines) < 300 {
		t.Fatalf("clean corpus: got %d lines, want at least 300", len(lines))
	}
	for _, line := range lines {
		if got := d.Find(line); got != nil {
			t.Errorf("Find(%q) = %q, want nil", line, got)
		}
	}
}

// The thresholds above are met by the older corpora alone, so the masked ones
// need their own floor.
func TestMaskedCorpusSize(t *testing.T) {
	if n := len(goldenLines(t, "profane_masked.jsonl")); n < 50 {
		t.Errorf("masked obscene cases: got %d, want at least 50", n)
	}
	if n := len(goldenLines(t, "clean_masked.txt")); n < 60 {
		t.Errorf("masked clean lines: got %d, want at least 60", n)
	}
}

// TestCleanCorpusContainsRoots keeps the clean corpus a Scunthorpe test:
// without words that carry a root inside or at the start, zero false
// positives would prove nothing.
func TestCleanCorpusContainsRoots(t *testing.T) {
	raw, err := os.ReadFile("roots.txt")
	if err != nil {
		t.Fatalf("read roots: %v", err)
	}
	roots := strings.Fields(string(raw))
	withRoot := 0
	for _, line := range goldenLines(t, "*.txt") {
		if slices.ContainsFunc(roots, func(root string) bool { return strings.Contains(line, root) }) {
			withRoot++
		}
	}
	if withRoot < 60 {
		t.Errorf("clean lines containing a root: got %d, want at least 60", withRoot)
	}
}

func TestFindConcurrent(t *testing.T) {
	d := newDetector(t)
	cases := loadProfaneCases(t)
	var wg sync.WaitGroup
	for range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range 20 {
				for _, c := range cases {
					if got := d.Find(c.In); len(got) != len(c.Want) {
						t.Errorf("%s: Find(%q) = %q, want %q", c.Name, c.In, got, c.Want)
						return
					}
				}
			}
		}()
	}
	wg.Wait()
}
