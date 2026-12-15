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

func readLines(t testing.TB, path string) []string {
	t.Helper()
	raw, err := fs.ReadFile(os.DirFS("testdata/golden"), path)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	return strings.Split(strings.TrimRight(string(raw), "\n"), "\n")
}

func loadProfaneCases(t testing.TB) []profaneCase {
	t.Helper()
	var cases []profaneCase
	for _, line := range readLines(t, "profane.jsonl") {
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
	if len(cases) < 60 {
		t.Fatalf("golden cases: got %d, want at least 60", len(cases))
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

func TestCleanWordsAreNotProfane(t *testing.T) {
	d := newDetector(t)
	words := readLines(t, "clean_words.txt")
	if len(words) < 60 {
		t.Fatalf("clean words: got %d, want at least 60", len(words))
	}
	for _, w := range words {
		if got := d.Find(w); got != nil {
			t.Errorf("Find(%q) = %q, want nil", w, got)
		}
	}
}

func TestCleanPhrasesAreNotProfane(t *testing.T) {
	d := newDetector(t)
	phrases := readLines(t, "clean_phrases.txt")
	if len(phrases) < 30 {
		t.Fatalf("clean phrases: got %d, want at least 30", len(phrases))
	}
	for _, p := range phrases {
		if got := d.Find(p); got != nil {
			t.Errorf("Find(%q) = %q, want nil", p, got)
		}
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
