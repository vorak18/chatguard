package main

import (
	"strings"
	"testing"
	"time"

	"go.uber.org/goleak"
)

func TestMain(m *testing.M) {
	goleak.VerifyTestMain(m)
}

func TestParseOptions(t *testing.T) {
	defaults := options{
		configPath:      "configs/policy.yaml",
		listen:          ":8080",
		mlAddr:          "localhost:15051",
		logLevel:        "info",
		mlWait:          3 * time.Minute,
		shutdownTimeout: 15 * time.Second,
		mlMaxBatch:      8,
		mlMaxWait:       5 * time.Millisecond,
		mlQueue:         64,
		mlCallTimeout:   500 * time.Millisecond,
	}
	env := map[string]string{
		"CHATGUARD_CONFIG":          "/etc/chatguard/policy.yaml",
		"CHATGUARD_HTTP_ADDR":       ":9090",
		"CHATGUARD_ML_ADDR":         "ml:15051",
		"CHATGUARD_LOG_LEVEL":       "debug",
		"CHATGUARD_ML_MAX_BATCH":    "16",
		"CHATGUARD_ML_MAX_WAIT":     "2ms",
		"CHATGUARD_ML_QUEUE":        "128",
		"CHATGUARD_ML_CALL_TIMEOUT": "300ms",
	}
	cases := []struct {
		name string
		args []string
		env  map[string]string
		want options
	}{
		{name: "defaults", want: defaults},
		{
			name: "environment overrides defaults",
			env:  env,
			want: options{
				configPath: "/etc/chatguard/policy.yaml", listen: ":9090", mlAddr: "ml:15051", logLevel: "debug",
				mlWait: defaults.mlWait, shutdownTimeout: defaults.shutdownTimeout,
				mlMaxBatch: 16, mlMaxWait: 2 * time.Millisecond, mlQueue: 128, mlCallTimeout: 300 * time.Millisecond,
			},
		},
		{
			name: "flags override environment",
			args: []string{"-config", "c.yaml", "-listen", "127.0.0.1:8081", "-ml-addr", "127.0.0.1:1", "-log-level", "warn",
				"-ml-wait", "5s", "-shutdown-timeout", "1s",
				"-ml-max-batch", "4", "-ml-max-wait", "1ms", "-ml-queue", "32", "-ml-call-timeout", "250ms"},
			env: env,
			want: options{
				configPath: "c.yaml", listen: "127.0.0.1:8081", mlAddr: "127.0.0.1:1", logLevel: "warn",
				mlWait: 5 * time.Second, shutdownTimeout: time.Second,
				mlMaxBatch: 4, mlMaxWait: time.Millisecond, mlQueue: 32, mlCallTimeout: 250 * time.Millisecond,
			},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := parseOptions(tc.args, func(k string) string { return tc.env[k] })
			if err != nil {
				t.Fatal(err)
			}
			if got != tc.want {
				t.Errorf("parseOptions = %+v, want %+v", got, tc.want)
			}
		})
	}

	for _, args := range [][]string{
		{"-unknown"}, {"-ml-wait", "soon"}, {"-log-level", "loud"}, {"extra"},
		{"-ml-max-batch", "0"}, {"-ml-max-wait", "0s"}, {"-ml-queue", "-1"}, {"-ml-call-timeout", "0s"},
	} {
		t.Run("rejects "+strings.Join(args, " "), func(t *testing.T) {
			if _, err := parseOptions(args, func(string) string { return "" }); err == nil {
				t.Errorf("parseOptions(%q) accepted bad input", args)
			}
		})
	}

	for key, value := range map[string]string{
		"CHATGUARD_ML_MAX_BATCH":    "eight",
		"CHATGUARD_ML_MAX_WAIT":     "5",
		"CHATGUARD_ML_QUEUE":        "many",
		"CHATGUARD_ML_CALL_TIMEOUT": "soon",
	} {
		t.Run("rejects "+key+"="+value, func(t *testing.T) {
			if _, err := parseOptions(nil, func(k string) string { return map[string]string{key: value}[k] }); err == nil {
				t.Errorf("parseOptions accepted %s=%q", key, value)
			}
		})
	}
}

func TestMLConfigTakesBatchingFromOptions(t *testing.T) {
	opts := options{
		mlAddr: "ml:15051", mlMaxBatch: 4, mlMaxWait: time.Millisecond, mlQueue: 32, mlCallTimeout: 250 * time.Millisecond,
	}
	cfg := mlConfig(opts)
	if cfg.Addr != opts.mlAddr || cfg.MaxBatch != opts.mlMaxBatch || cfg.MaxWait != opts.mlMaxWait ||
		cfg.QueueSize != opts.mlQueue || cfg.CallTimeout != opts.mlCallTimeout {
		t.Errorf("mlConfig = %+v, want the address and batching of %+v", cfg, opts)
	}
}
