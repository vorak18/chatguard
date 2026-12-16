//go:build integration && !windows

package main

import (
	"os/exec"
	"syscall"
)

// killTree makes cancelling cmd signal its whole process group: `uv run`
// keeps the interpreter as a child, and SIGTERM lets ml.server stop cleanly.
func killTree(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	cmd.Cancel = func() error {
		return syscall.Kill(-cmd.Process.Pid, syscall.SIGTERM)
	}
}
