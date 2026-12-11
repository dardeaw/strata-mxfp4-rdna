# Configuring Agent Clients

Strata serves OpenAI-, Anthropic-, and Responses-compatible HTTP APIs from
one endpoint (see [TERMINAL_LAUNCH.md](TERMINAL_LAUNCH.md) and
[AI_SETUP.md](AI_SETUP.md)). Coding-agent harnesses — OpenCode, DSH, Codex,
Claude Code-style clients, and custom agents — all talk to the same server.
Most agent quality problems (looping tool calls, rambling until the token
limit) trace back to the client, not the model: a client that pins its own
sampling values silently overrides the model-card presets below.

## Golden rules

1. **Omit sampling fields you do not specifically need.** Do not pin
   `temperature`, `top_p`, `top_k`, `presence_penalty`,
   `frequency_penalty`, or `repetition_penalty` in the client (model
   options, agent settings, or per-request bodies) unless you have tested
   the exact combination. The server applies the model card's preset per
   model and per thinking mode automatically.
2. **Explicit values always win, including zero.** A client that sends
   `presence_penalty: 0` on every request disables the non-thinking
   anti-repetition preset below. This is the single most common cause of
   "the model loops forever when thinking is off".
3. **Keep the thinking effort consistent within a conversation.** Changing
   effort mid-conversation can change the rendered prompt and force a full
   re-prefill; pick the effort per session, not per turn.
4. **Guard loops at the client too.** Presets, the engine's within-reply
   repeat recovery, and the server's repeated-history washing (below)
   reduce loops, but a harness-level repeat guard (block or warn when the
   same tool call repeats) is the reliable last line of defense.

## Endpoint, authentication, and model discovery

- OpenAI-compatible clients: use the printed server address plus `/v1`
  (for example `http://127.0.0.1:8081/v1`).
- Anthropic-compatible clients: use the server root; the client adds
  `/v1/messages`.
- `strata connect` prints ready-made settings for supported tools and can
  check a live tool call (`strata connect opencode --check`).
- Authentication follows the run config's `api_key` when enabled; send it
  as the bearer token (OpenAI/Responses) or `x-api-key` (Anthropic).
- Discover served model ids with `GET /v1/models` and use the exact `id`
  strings in client configuration.

## Thinking control

Per request, thinking is controlled by `reasoning_effort`
(`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max` on Chat and
Responses), `output_config.effort` / `thinking` on Messages, or
`chat_template_kwargs.enable_thinking`. `none` / `false` / `disabled` are
equivalent. When the client sends nothing, the run config's defaults apply
(for example `"reasoning_effort": "none"` in the serve config starts every
session with thinking off, while the user can still raise it per session).
Qwen4 effort words map onto the template's levels (`high` requests are
served at the template's `xhigh`); `reasoning_budget_tokens` caps thinking
tokens per request. Some harnesses translate a UI "thinking off" selection
into *omitting* the effort field — fine as long as the server default is
also off.

## Sampling presets (what you get when you omit everything)

Model-card defaults for the Qwen family (`serve/server_parts/http_api.py`):

| Model / mode | Temperature | Top-p | Top-k | Presence penalty |
| --- | --- | --- | --- | --- |
| Qwen4-35B / Flash-Next, thinking | 1.0 | 0.95 | 20 | 0 |
| Qwen4-35B / Flash-Next, thinking off | 0.7 | 0.8 | 20 | **1.5** |
| Qwen3.6-35B, thinking or off | 1.0 / 0.7 | 0.95 / 0.8 | 20 | 1.5 |

Precedence: explicit request value > shared Chat settings > run-config
`sampling` block > model card. The thinking-off presence penalty of 1.5 is
deliberate: without a reasoning phase the model has no self-correction
pass, so already-generated tokens are pushed down to break repetition
attractors. (Greedy requests — `temperature: 0` — intentionally do not
inherit card penalties.)

Strata has further within-reply protection: repeated-token and repeated-
reasoning detection ends or resumes a degenerating reply with temperature
and presence penalty raised (at least 1.0 / 1.5), without touching the
client's `top_p`/`top_k`. That covers loops *inside* one generation; the
next section covers loops baked into the *history*.

## Repeated-history washing

When a request arrives whose history already contains a repetition loop —
the same assistant tool call and its identical result repeated many times —
the Python serve layer collapses each consecutive run to its first
occurrence and appends a note to the kept tool result ("Repeated
consecutively N more time(s) ... omitted by the server to break a
repetition loop"). A verbatim two-step cycle (A-B-A-B) collapses the same
way. Signatures ignore per-call ids, argument key order, `description`
labels, and trailing whitespace. Only *consecutive* exact repeats collapse;
non-consecutive repeats, system/developer turns, and image messages are
never collapsed, and a run reaching the end of the history keeps its last
unit/cycle so generation framing is unchanged.

This runs in `encode_prompt`, before template rendering, so Chat,
Messages, Responses, and token counting all see the same washed history.
It rewrites only the prompt the engine receives; the client's stored
history is unchanged. Disable with `STRATA_DEDUP_REPEATED_HISTORY=0` in
the server environment.

This is a rescue mechanism, not a license to loop: a session whose history
is already polluted works better restarted fresh than continued.

## Client recipes

### OpenCode

Point a provider at the server and declare the model id exactly as
`/v1/models` reports it. Leave sampling out of the model `options` so the
model-card presets apply; expose reasoning efforts so the UI thinking
toggle maps onto `reasoning_effort`:

```jsonc
{
  "provider": {
    "strata": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Strata",
      "options": {
        "baseURL": "http://<host>:8081/v1",
        "apiKey": "<key-if-auth-enabled>"
      },
      "models": {
        "qwen4-35b-a3b-mxfp4": {
          "id": "qwen4-35b-a3b-mxfp4",
          "tool_call": true,
          "reasoning": true,
          "capabilities": {
            "reasoning": {
              "supported": true,
              "effort": ["low", "high", "xhigh"]
            }
          }
          // No "options" block: temperature/top_p/presence presets apply.
        }
      }
    }
  }
}
```

### DSH (Cordis harness)

Declare the provider in the patch layer (`cordis.patch.yml`) with the wire
effort mapping; an empty `off` omits the effort so the server default
applies, and the provider-level `reasoning` sets the level new sessions
start at:

```yaml
strata:
  displayName: Strata Qwen4-35B (local :8081)
  api: openai-completions
  baseURL: http://127.0.0.1:8081/v1
  apiKeyEnv: STRATA_API_KEY
  reasoning: off
  models:
    - id: qwen4-35b-a3b-mxfp4
      name: Strata Qwen4-35B-A3B MXFP4 (262K)
      contextWindow: 262144
      maxTokens: 8192
      reasoningEfforts:
        off:
        low: low
        medium: medium
        high: xhigh
        max: xhigh
      input: [text, image]
```

DSH ships an advisory repeat guard
(`@deepseek-ai/dsh-repeat-tool-reminder`) that injects a warning after N
consecutive identical calls; it never blocks. For non-thinking local
models, pair it with a blocking guard if your harness offers one, and
escalate the reminder thresholds instead of the defaults so a stubborn
loop keeps getting fresh warnings:

```yaml
- id: repeat-tool-reminder
  name: '@deepseek-ai/dsh-repeat-tool-reminder'
  config:
    thresholds: [2, 3, 5, 8, 12, 20, 35, 60, 100]
```

### Generic agents

| Set | Omit (let the server decide) |
| --- | --- |
| `model` (exact id from `/v1/models`) | `temperature`, `top_p`, `top_k` |
| base URL, bearer key if auth is on | `presence_penalty`, `frequency_penalty` |
| `reasoning_effort` mapping for your thinking UI | `repetition_penalty`, `penalty_last_n` |
| `tools`, `tool_choice` as needed | `max_tokens` beyond what your UX requires |

## Deploying a release (operators)

1. Merge to `main` and tag `vX.Y.Z` (see CHANGELOG.md for the format).
2. On the production host, run the host-local deploy script —
   deliberately not in this repo, since it contains host paths:
   `~/strata-prod-config/deploy-prod.sh --help` first, then
   `deploy-prod.sh --tag vX.Y.Z --yes`. It builds the engine only when
   `engine/` changed, flips a versioned binary symlink
   (`~/strata-prod-bin/current`), checks out the tag, restarts the
   service, and verifies (models endpoint, sanity chat, dedup smoke).
   `--status` shows what is deployed; `--rollback` flips back.
3. Never edit the production checkout in place: commit, tag, deploy.

## Troubleshooting loops

1. **Check for pinned sampling in the client.** A model entry or agent
   template that sends `presence_penalty: 0` or a low fixed `temperature`
   with thinking off defeats the preset. Remove the pin and retry.
2. **Check the thinking signal.** Confirm your harness's "thinking off"
   actually resolves to non-thinking on the server (`/v1/models` reports
   the model's default effort).
3. **Reset polluted sessions.** Once a history contains many identical
   call+result pairs, start a new session even though the server collapses
   consecutive repeats — the client still stores and replays the full
   history, and non-consecutive repeats survive.
4. **Add a client-side repeat guard.** Warn or block after a small number
   (2–4) of consecutive identical tool calls. Advisory reminders alone are
   ignored by some non-thinking models.
5. **Verify with a replay.** Send the looping history once with sampling
   fields removed and compare `usage.prompt_tokens` before/after; the
   server-side washing should show up as a large drop with no other
   requests affected.
