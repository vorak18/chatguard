package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"strings"
	"testing"

	"github.com/vorak18/chatguard/internal/deobfuscator"
)

func runString(t *testing.T, ctx context.Context, in string, args ...string) (string, error) {
	t.Helper()
	var out bytes.Buffer
	err := run(ctx, strings.NewReader(in), &out, args)
	return out.String(), err
}

func TestRunOutput(t *testing.T) {
	tests := []struct {
		name string
		args []string
		in   string
		want string
	}{
		{
			name: "normalizes text and reports changed",
			in:   `{"id":1,"text":"пpивeт"}` + "\n" + `{"id":"b","text":"привет"}` + "\n",
			want: `{"id":1,"text":"привет","changed":true}` + "\n" + `{"id":"b","text":"привет","changed":false}` + "\n",
		},
		{
			name: "nfkc only is not changed",
			in:   `{"id":1,"text":"ПРИВЕТ"}` + "\n",
			want: `{"id":1,"text":"привет","changed":false}` + "\n",
		},
		{
			name: "id of any json type is passed through",
			in:   `{"id":{"shard":3,"row":7},"text":"ок"}` + "\n",
			want: `{"id":{"shard":3,"row":7},"text":"ок","changed":false}` + "\n",
		},
		{
			name: "unknown input fields are ignored",
			in:   `{"id":1,"text":"ок","label":"NORMAL"}` + "\n",
			want: `{"id":1,"text":"ок","changed":false}` + "\n",
		},
		{
			name: "profanity lists tokens of normalized text",
			args: []string{"--profanity"},
			in:   `{"id":1,"text":"ты x.y.й и 6лять"}` + "\n",
			want: `{"id":1,"text":"ты хуй и блять","changed":true,"profanity":["хуй","блять"]}` + "\n",
		},
		{
			name: "profanity is an empty array for clean text",
			args: []string{"--profanity"},
			in:   `{"id":1,"text":"привет"}` + "\n",
			want: `{"id":1,"text":"привет","changed":false,"profanity":[]}` + "\n",
		},
		{
			name: "no-normalize gives lowercased raw text to the dictionary",
			args: []string{"--profanity", "--no-normalize"},
			in:   `{"id":1,"text":"X.Y.Й"}` + "\n" + `{"id":2,"text":"ХУЙ"}` + "\n",
			want: `{"id":1,"text":"x.y.й","changed":false,"profanity":[]}` + "\n" +
				`{"id":2,"text":"хуй","changed":false,"profanity":["хуй"]}` + "\n",
		},
		{
			name: "no-normalize without profanity only lowercases",
			args: []string{"--no-normalize"},
			in:   `{"id":1,"text":"ПpИBET"}` + "\n",
			want: `{"id":1,"text":"пpиbet","changed":false}` + "\n",
		},
		{
			name: "blank lines are skipped",
			in:   "\n" + `{"id":1,"text":"ок"}` + "\n\n",
			want: `{"id":1,"text":"ок","changed":false}` + "\n",
		},
		{
			name: "crlf line endings",
			in:   `{"id":1,"text":"ок"}` + "\r\n" + `{"id":2,"text":"да"}` + "\r\n",
			want: `{"id":1,"text":"ок","changed":false}` + "\n" + `{"id":2,"text":"да","changed":false}` + "\n",
		},
		{
			name: "last line without newline",
			in:   `{"id":1,"text":"ок"}`,
			want: `{"id":1,"text":"ок","changed":false}` + "\n",
		},
		{
			name: "html characters are not escaped",
			in:   `{"id":1,"text":"<b> & </b>"}` + "\n",
			want: `{"id":1,"text":"<b> & </b>","changed":false}` + "\n",
		},
		{
			name: "empty input gives empty output",
			in:   "",
			want: "",
		},
		{
			name: "version ignores stdin",
			args: []string{"--version"},
			in:   "not json",
			want: deobfuscator.Version + "\n",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := runString(t, context.Background(), tt.in, tt.args...)
			if err != nil {
				t.Fatalf("run: %v", err)
			}
			if got != tt.want {
				t.Errorf("output\n got: %s\nwant: %s", got, tt.want)
			}
		})
	}
}

func TestRunInputErrors(t *testing.T) {
	const good = `{"id":1,"text":"ок"}` + "\n"
	tests := []struct {
		name        string
		in          string
		wantLine    int
		wantErr     error
		wantWritten int
	}{
		{name: "broken json on second line", in: good + `{"id":2,"text":` + "\n" + good, wantLine: 2, wantWritten: 1},
		{name: "trailing garbage after object", in: `{"id":1,"text":"ок"} x` + "\n", wantLine: 1},
		{name: "array instead of object", in: good + good + `[1,2]` + "\n", wantLine: 3, wantWritten: 2},
		{name: "missing text", in: `{"id":1}` + "\n", wantLine: 1, wantErr: errMissingText},
		{name: "text is not a string", in: `{"id":1,"text":5}` + "\n", wantLine: 1},
		{name: "missing id", in: good + `{"text":"ок"}` + "\n", wantLine: 2, wantErr: errMissingID, wantWritten: 1},
		{name: "null id", in: `{"id":null,"text":"ок"}` + "\n", wantLine: 1, wantErr: errMissingID},
		{name: "blank lines still count", in: "\n\n" + `{"id":1}` + "\n", wantLine: 3, wantErr: errMissingText},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			out, err := runString(t, context.Background(), tt.in)
			var lineErr *lineError
			if !errors.As(err, &lineErr) {
				t.Fatalf("run error = %v, want a *lineError", err)
			}
			if lineErr.line != tt.wantLine {
				t.Errorf("error line = %d, want %d (%v)", lineErr.line, tt.wantLine, err)
			}
			if tt.wantErr != nil && !errors.Is(err, tt.wantErr) {
				t.Errorf("error = %v, want %v", err, tt.wantErr)
			}
			if want := strings.Repeat(`{"id":1,"text":"ок","changed":false}`+"\n", tt.wantWritten); out != want {
				t.Errorf("lines before the error must be written:\n got: %s\nwant: %s", out, want)
			}
		})
	}
}

func TestRunFlagErrors(t *testing.T) {
	for _, args := range [][]string{{"--unknown"}, {"input.jsonl"}, {"--profanity=maybe"}} {
		t.Run(strings.Join(args, " "), func(t *testing.T) {
			out, err := runString(t, context.Background(), `{"id":1,"text":"ок"}`+"\n", args...)
			if err == nil {
				t.Fatal("run: want error")
			}
			if out != "" {
				t.Errorf("output = %q, want none", out)
			}
		})
	}
}

func TestRunCanceledContext(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, err := runString(t, ctx, `{"id":1,"text":"ок"}`+"\n")
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("run error = %v, want context.Canceled", err)
	}
}

// chunkReader hands out one chunk per Read and records how much output was
// written before each chunk after the first was requested.
type chunkReader struct {
	chunks  []string
	out     *bytes.Buffer
	written []int
}

func (r *chunkReader) Read(p []byte) (int, error) {
	if len(r.chunks) == 0 {
		return 0, io.EOF
	}
	r.written = append(r.written, r.out.Len())
	n := copy(p, r.chunks[0])
	r.chunks = r.chunks[1:]
	return n, nil
}

func TestRunStreamsBeforeInputEnds(t *testing.T) {
	var out bytes.Buffer
	in := &chunkReader{
		chunks: []string{`{"id":1,"text":"ок"}` + "\n", `{"id":2,"text":"да"}` + "\n"},
		out:    &out,
	}
	if err := run(context.Background(), in, &out, nil); err != nil {
		t.Fatalf("run: %v", err)
	}
	if len(in.written) < 2 || in.written[1] == 0 {
		t.Fatalf("output before second read = %v, want the first line flushed", in.written)
	}
	var first map[string]any
	if err := json.Unmarshal(out.Bytes()[:in.written[1]], &first); err != nil {
		t.Fatalf("first flushed record is not one JSON object: %v", err)
	}
}
