//go:build integration && windows

package main

import (
	"context"
	"os/exec"
	"strconv"
	"time"
)

// killTree makes cancelling cmd end its descendants too. `uv run` starts the
// venv launcher, which starts the real interpreter; killing uv alone leaves
// the interpreter holding the output pipe, and Wait never returns.
func killTree(cmd *exec.Cmd) {
	cmd.Cancel = func() error {
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		pid := strconv.Itoa(cmd.Process.Pid)
		return exec.CommandContext(ctx, "taskkill", "/T", "/F", "/PID", pid).Run() // #nosec G204 -- fixed program, numeric pid
	}
}
