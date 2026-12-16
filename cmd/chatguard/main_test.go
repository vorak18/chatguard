package main

import (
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
	}
	env := map[string]string{
		"CHATGUARD_CONFIG":    "/etc/chatguard/policy.yaml",
		"CHATGUARD_HTTP_ADDR": ":9090",
		"CHATGUARD_ML_ADDR":   "ml:15051",
		"CHATGUARD_LOG_LEVEL": "debug",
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
			},
		},
		{
			name: "flags override environment",
			args: []string{"-config", "c.yaml", "-listen", "127.0.0.1:8081", "-ml-addr", "127.0.0.1:1", "-log-level", "warn",
				"-ml-wait", "5s", "-shutdown-timeout", "1s"},
			env: env,
			want: options{
				configPath: "c.yaml", listen: "127.0.0.1:8081", mlAddr: "127.0.0.1:1", logLevel: "warn",
				mlWait: 5 * time.Second, shutdownTimeout: time.Second,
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

	for _, args := range [][]string{{"-unknown"}, {"-ml-wait", "soon"}, {"-log-level", "loud"}, {"extra"}} {
		t.Run("rejects "+args[0], func(t *testing.T) {
			if _, err := parseOptions(args, func(string) string { return "" }); err == nil {
				t.Errorf("parseOptions(%q) accepted bad input", args)
			}
		})
	}
}
