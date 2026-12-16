// Package api embeds the HTTP contract so that the service and its tests
// validate against the same bytes that are committed.
package api

import (
	"bytes"
	_ "embed"
)

//go:embed moderation.schema.json
var moderationSchema []byte

// ModerationSchema returns a copy of api/moderation.schema.json. Its $id is
// https://chatguard.local/api/moderation.schema.json; the request and
// response live under #/$defs/request and #/$defs/response.
func ModerationSchema() []byte { return bytes.Clone(moderationSchema) }
