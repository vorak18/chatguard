// Package httpapi serves POST /v1/moderate for the game server, together
// with /healthz, /readyz and /metrics. Requests and responses follow
// api/moderation.schema.json; decisions come from the moderation service.
package httpapi
