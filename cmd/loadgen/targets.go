package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"strconv"
	"strings"
	"sync/atomic"

	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"

	pb "github.com/vorak18/chatguard/gen/go/chatguard/v1"
)

const (
	players        = 5000
	loggedFailures = 5
)

// failureLog shows the first failures of a run; all of them are counted in
// the result.
type failureLog struct{ seen atomic.Int64 }

func (f *failureLog) add(err error) {
	if f.seen.Add(1) <= loggedFailures {
		slog.Warn("request failed", "error", err)
	}
}

func newHTTPClient() *http.Client {
	// Every connection the open loop needed once is kept: reconnecting at a
	// high rate runs Windows out of ephemeral ports.
	return &http.Client{Transport: &http.Transport{MaxIdleConnsPerHost: 1 << 14}}
}

// httpTarget posts texts in turn to base+"/v1/moderate", rotating players and
// channels.
func httpTarget(client *http.Client, base string, texts []string) target {
	channels := [...]string{"ic", "ooc", "rp_command"}
	failures := &failureLog{}
	return func(i int) call {
		body, err := json.Marshal(map[string]string{
			"message_id":   strconv.Itoa(i),
			"player_id":    "p" + strconv.Itoa(i%players),
			"server_id":    "loadgen",
			"channel_hint": channels[i%len(channels)],
			"text":         texts[i%len(texts)],
		})
		return func(ctx context.Context) outcome {
			if err != nil {
				failures.add(fmt.Errorf("encode request %d: %w", i, err))
				return outcomeError
			}
			degraded, err := post(ctx, client, base+"/v1/moderate", body)
			switch {
			case err != nil:
				failures.add(err)
				return outcomeError
			case degraded:
				return outcomeShed
			default:
				return outcomeOK
			}
		}
	}
}

func post(ctx context.Context, client *http.Client, url string, body []byte) (degraded bool, err error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		return false, fmt.Errorf("build request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := client.Do(req)
	if err != nil {
		return false, fmt.Errorf("post: %w", err)
	}
	defer func() { err = errors.Join(err, resp.Body.Close()) }()
	// Read to the end so the connection is reused.
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return false, fmt.Errorf("read response: %w", err)
	}
	if resp.StatusCode != http.StatusOK {
		return false, fmt.Errorf("status %d: %s", resp.StatusCode, raw)
	}
	var verdict struct {
		Degraded bool `json:"degraded"`
	}
	if err := json.Unmarshal(raw, &verdict); err != nil {
		return false, fmt.Errorf("decode response: %w", err)
	}
	return verdict.Degraded, nil
}

// grpcTarget sends ClassifyBatch calls of batch texts each, continuing through
// texts from one call to the next.
func grpcTarget(stub pb.ToxicityClassifierClient, texts []string, batch int) target {
	failures := &failureLog{}
	return func(i int) call {
		items := make([]*pb.Item, batch)
		for k := range items {
			items[k] = &pb.Item{Id: strconv.Itoa(k), Text: texts[(i*batch+k)%len(texts)]}
		}
		return func(ctx context.Context) outcome {
			_, err := stub.ClassifyBatch(ctx, &pb.ClassifyBatchRequest{Items: items})
			if err == nil {
				return outcomeOK
			}
			// The service turns both into a degraded answer: a full queue,
			// and a deadline the server cannot meet.
			if code := status.Code(err); code == codes.ResourceExhausted || code == codes.DeadlineExceeded {
				return outcomeShed
			}
			failures.add(err)
			return outcomeError
		}
	}
}

// readTexts reads the "text" of JSONL records and leaves out the empty ones
// and those over maxBytes, which the receiver would refuse.
func readTexts(r io.Reader, maxBytes int) ([]string, error) {
	var texts []string
	lines := bufio.NewScanner(r)
	lines.Buffer(nil, 1<<20)
	for n := 1; lines.Scan(); n++ {
		var record struct {
			Text string `json:"text"`
		}
		if err := json.Unmarshal(lines.Bytes(), &record); err != nil {
			return nil, fmt.Errorf("line %d: %w", n, err)
		}
		if record.Text != "" && len(record.Text) <= maxBytes {
			texts = append(texts, record.Text)
		}
	}
	if err := lines.Err(); err != nil {
		return nil, fmt.Errorf("read texts: %w", err)
	}
	if len(texts) == 0 {
		return nil, errors.New("no usable texts")
	}
	return texts, nil
}

// parseMetrics reads the Prometheus text format into series name, labels
// included, to value.
func parseMetrics(r io.Reader) (map[string]float64, error) {
	series := map[string]float64{}
	lines := bufio.NewScanner(r)
	for lines.Scan() {
		line := lines.Text()
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		cut := strings.LastIndexByte(line, ' ')
		if cut < 0 {
			return nil, fmt.Errorf("metrics line %q has no value", line)
		}
		value, err := strconv.ParseFloat(line[cut+1:], 64)
		if err != nil {
			return nil, fmt.Errorf("metrics line %q: %w", line, err)
		}
		series[line[:cut]] = value
	}
	if err := lines.Err(); err != nil {
		return nil, fmt.Errorf("read metrics: %w", err)
	}
	return series, nil
}

// meanBatchSize is nil when no batch was sent between the two scrapes.
func meanBatchSize(before, after map[string]float64) *float64 {
	batches := after["chatguard_ml_batch_size_count"] - before["chatguard_ml_batch_size_count"]
	if batches <= 0 {
		return nil
	}
	mean := (after["chatguard_ml_batch_size_sum"] - before["chatguard_ml_batch_size_sum"]) / batches
	return &mean
}
