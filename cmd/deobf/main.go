// Command deobf reads JSONL records {"id","text"} from stdin and writes
// {"id","text","changed"} to stdout, normalized by the same
// deobfuscator.Normalizer the service uses, so training data and benchmarks
// see the text the model sees in production.
//
// Flags:
//
//	--version       print deobfuscator.Version and exit
//	--profanity     add "profanity": the dictionary tokens, [] when none
//	--no-normalize  skip Normalize; text is only lowercased, changed is false
//
// Records are processed one at a time and output is flushed whenever stdin
// has no buffered input, so the command can serve a line-by-line pipe. A
// malformed record stops the run with its 1-based line number and exit
// status 1; records before it are already written.
package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"
	"strings"

	"github.com/vorak18/chatguard/internal/deobfuscator"
	"github.com/vorak18/chatguard/internal/profanity"
)

const usage = "usage: deobf [--version] [--profanity] [--no-normalize] < in.jsonl > out.jsonl"

var (
	errMissingID   = errors.New("missing id")
	errMissingText = errors.New("missing text")
)

// lineError carries the 1-based input line of a malformed record.
type lineError struct {
	line int
	err  error
}

func (e *lineError) Error() string { return fmt.Sprintf("line %d: %v", e.line, e.err) }

func (e *lineError) Unwrap() error { return e.err }

type options struct {
	version     bool
	profanity   bool
	noNormalize bool
}

type record struct {
	ID   json.RawMessage `json:"id"`
	Text *string         `json:"text"`
}

type result struct {
	ID      json.RawMessage `json:"id"`
	Text    string          `json:"text"`
	Changed bool            `json:"changed"`
	// A pointer so that --profanity on clean text yields [] and its absence
	// yields no field at all.
	Profanity *[]string `json:"profanity,omitempty"`
}

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	err := run(ctx, os.Stdin, os.Stdout, os.Args[1:])
	stop()
	if err != nil {
		fmt.Fprintln(os.Stderr, "deobf:", err)
		os.Exit(1)
	}
}

func parseFlags(args []string) (options, error) {
	var opts options
	fs := flag.NewFlagSet("deobf", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	fs.BoolVar(&opts.version, "version", false, "print the normalizer version and exit")
	fs.BoolVar(&opts.profanity, "profanity", false, "add dictionary tokens to each record")
	fs.BoolVar(&opts.noNormalize, "no-normalize", false, "only lowercase the text")
	if err := fs.Parse(args); err != nil {
		return options{}, fmt.Errorf("%w\n%s", err, usage)
	}
	if fs.NArg() > 0 {
		return options{}, fmt.Errorf("unexpected argument %q\n%s", fs.Arg(0), usage)
	}
	return opts, nil
}

func run(ctx context.Context, in io.Reader, out io.Writer, args []string) error {
	opts, err := parseFlags(args)
	if err != nil {
		return err
	}
	if opts.version {
		if _, err := fmt.Fprintln(out, deobfuscator.Version); err != nil {
			return fmt.Errorf("write version: %w", err)
		}
		return nil
	}

	normalizer, err := deobfuscator.New(deobfuscator.Options{})
	if err != nil {
		return fmt.Errorf("build normalizer: %w", err)
	}
	var detector *profanity.Detector
	if opts.profanity {
		if detector, err = profanity.New(); err != nil {
			return fmt.Errorf("build profanity detector: %w", err)
		}
	}

	w := bufio.NewWriter(out)
	err = process(ctx, bufio.NewReader(in), w, opts, normalizer, detector)
	if flushErr := w.Flush(); flushErr != nil {
		return errors.Join(err, fmt.Errorf("write output: %w", flushErr))
	}
	return err
}

func process(ctx context.Context, r *bufio.Reader, w *bufio.Writer, opts options, n *deobfuscator.Normalizer, d *profanity.Detector) error {
	enc := json.NewEncoder(w)
	enc.SetEscapeHTML(false)
	for lineNo := 1; ; lineNo++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		line, readErr := r.ReadBytes('\n')
		if readErr != nil && !errors.Is(readErr, io.EOF) {
			return fmt.Errorf("read line %d: %w", lineNo, readErr)
		}
		if line = bytes.TrimRight(line, "\r\n"); len(line) > 0 {
			res, err := convert(line, opts, n, d)
			if err != nil {
				return &lineError{line: lineNo, err: err}
			}
			if err := enc.Encode(res); err != nil {
				return fmt.Errorf("write line %d: %w", lineNo, err)
			}
		}
		if readErr != nil {
			return nil
		}
		if r.Buffered() == 0 {
			if err := w.Flush(); err != nil {
				return fmt.Errorf("write output: %w", err)
			}
		}
	}
}

func convert(line []byte, opts options, n *deobfuscator.Normalizer, d *profanity.Detector) (result, error) {
	var rec record
	if err := json.Unmarshal(line, &rec); err != nil {
		return result{}, err
	}
	if len(rec.ID) == 0 || bytes.Equal(rec.ID, []byte("null")) {
		return result{}, errMissingID
	}
	if rec.Text == nil {
		return result{}, errMissingText
	}

	res := result{ID: rec.ID}
	if opts.noNormalize {
		res.Text = strings.ToLower(*rec.Text)
	} else {
		norm := n.Normalize(*rec.Text)
		res.Text, res.Changed = norm.Text, norm.Changed
	}
	if d != nil {
		found := d.Find(res.Text)
		if found == nil {
			found = []string{}
		}
		res.Profanity = &found
	}
	return res, nil
}
