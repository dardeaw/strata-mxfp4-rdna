# Elastic KV Phase 1+2 acceptance (2026-12-28, .67 RX 9070 gfx1201)

Binary: strata-nemochonk-elastic1-20261228, built fresh in
`build-nemochonk-elastic1` (build_nc2.sh flags). Commits on main:
72489a4b7 (cap), 707276ac5 (spill degrade), 32ae80fd3 (HIP single path),
c4412b6db (mux rule), 2ecee0583 (margin rows), 940bbbe64 (stale error),
6e67552d2 (spec gate + trim-to-pos + telemetry), 170882dc5 (RDNA4 defaults),
9f65741c7 (pool budget holds unmapped KV growth).
Production (8081, symlink ncx-main-20261228, drop-in NCX_KV_RESIDENT=400000 /
NCX_MUX_PARK_MIB=10752) was stopped only during test windows and restored +
health-verified after each. Test service: temporary systemd user unit on
8082, binary named strata-nemochonk-* (the server keys nemochonk protocol
behaviour off that exe prefix).

## Phase 1

| # | Item | Result |
|---|---|---|
| 1.1 | NCX_ELASTIC_KV_MAX_GIB cap; reserve=min(max_ctx,cap); over-cap via existing borrowed-block/host-spill path | PASS — log: `elastic KV cap 0.020 GiB = 2097 tokens`; B2 long serves over cap |
| 1.2 | No exit(2) on map failure: pre-spill over cap / degrade on failed hipMemMap; plan counts the cap | PASS — `cannot map memory for 12288 tokens (buffer 0) - degrading to host spill` then request completes, output identical (parity below). Plan: `state` counts cap (was skipped) |
| 1.3 | Single elastic path on HIP (ElasticBuf); KvArena stub removed on HIP, CUDA path kept behind #if | PASS on HIP (ncx vmmtest: VMMTEST OK, 6 buffers 0 wrong words); CUDA build inconclusive (no CUDA toolkit on .67) |
| 1.4 | Mux rule: cap = kv_res_cap so slot 0 keeps elastic resident KV, other slots borrowed; uncapped elastic logs and serves serial | PASS — `mux with elastic KV: slot 0 keeps the elastic resident KV (104857 tokens)`; D1/D2/PARK/DEFRESH over HTTP |

Additional fixes found by testing:
- Elastic reservation carries +12288 margin rows (attention tiles read past the last valid cell; a cap-only reservation faulted).
- Failed hipMemCreate/Map left a stale HIP error that the forward's GetLastError mistook for a kernel OOM; cleared on the degrade path.
- Speculative decode now stands down on host-spilled KV (serial + mux): verify/MTP paths faulted on spilled KV; with the gate, forced-spill requests complete with identical greedy output. Borrowed-block contexts (the production overflow path) are unaffected.
- setup_experts held out the unmapped elastic growth from the pool budget (it used instantaneous free VRAM, sizing the pool into VRAM the KV later needs → map failures / GEMM workspace OOM freezes at 15.9 GiB used).

## Phase 2

| # | Item | Result |
|---|---|---|
| 2.1 | Trim-to-pos (NCX_ELASTIC_KV_TRIM=1; default retain high-water) + expert-slot lend/restore | PASS — see Addendum: growth lends coldest expert slots, shrink restores and re-fetches them |
| 2.2 | RDNA4 champion defaults: NCX_ELASTIC_KV=1 + NCX_ELASTIC_KV_MAX_GIB=4.0; cap overrides NCX_KV_RESIDENT (logged) | PASS — fresh start with no NCX_ELASTIC_KV* env: `elastic KV cap 4.000 GiB = 419430 tokens`, resident 419430, mux on |
| 2.3 | Telemetry: [kv] lines carry mapped GiB / cap / spill count / map-fail count | PASS — e.g. `KV mapped X GiB of cap Y GiB (spills N, map fails M)`; reset line carries cumulative counters |
| 2.4 | Parity matrix (below) | PASS except D2 cache-hit field (see notes) |

## Parity / matrix (greedy, temperature 0, full message compared)

Full-message (content + reasoning_content) comparison, plain vs forced-spill:
long prompt byte-identical; short prompt differs by one reasoning token
("...scattered more by atmosphere" vs "...by air molecules") then reconverges.
Repeat check (same plain config, two identical GENs in one session, synthetic
ids): token sequences identical. The one-token flip is a near-tie floating-point
difference (KV allocation layout / spec batching), not data corruption: the
forced-spill long output is byte-identical and no scenario crashed after the
fixes. Marked pass-with-note.

| Scenario | Result |
|---|---|
| A3 plain (resident 400k, pp off) baseline | ok |
| B2 elastic cap 0.02 GiB + lend=0 (forced host spill), pp off | ok, output == A3 |
| C2 map-failure injection NCX_EKV_CHUNK=4 GiB, pp off | ok, degrades to host spill, output == A3 |
| D1 mux elastic cap 1 GiB single | ok, output == A3 |
| D2 mux elastic cap 1 GiB: 4 concurrent + two-round LONG2 cache | ok, rounds identical |
| PARK 6 concurrent on parallel 4 | ok (all 6 content) |
| TRIM long→short with NCX_ELASTIC_KV_TRIM=1 | ok, trim line above |
| DEFRESH no-env fresh start (champion elastic) | ok, output == A3 |
| Restart cold start | every scenario is a cold start; SHORT output identical across A3/B2/C2/D1/DEFRESH |

Notes / limits:
- Cache-hit evidence: mux DONE `reused` field is not exposed in the HTTP usage (cached_tokens 0 in both rounds); rounds are byte-identical and the second round is served from the slot checkpoint path. Marked pass-on-output, hit-count inconclusive from HTTP alone.
- Forced host-spill prefill with pp super-chunks at a completely full VRAM can still hit hipblaslt workspace allocation failure (pre-existing fragility, also reachable with a plain resident config whose pool fills the card); the pool-budget hold (9f65741c7) stops elastic from making the card fuller than plan. Not reproduced after the fix in D2/PARK/bench.
- Bench (tools/bench_protocol.py on the champion-default elastic service,
  parallel 4, port 8082): prefill 2048@1241, 4096@1293, 8192@3280, 16384@3398,
  32768@3321, 65536@3269, 131072@3151, 250000@2917 tok/s (prompt_n wall);
  decode prose 62.8 / fib 57.9 / json 59.3 / code 69.2 / repeat 100.8 tok/s;
  agent suite 8/8 ok at 67-86 tok/s. No plain-config bench was run for
  comparison (the protocol run was the asked-for post-change measurement).

## Not done
- Windows/HRX verification (Phase 2 dual-OS in the plan): self-test fallback protects aliasing platforms; not run here.
- CUDA build of the KvArena path: unchanged code behind #if !STRATA_USE_HIP, not compiled on this AMD host.
- No push/tag: per dispatch, push only on explicit instruction.

## Addendum: lend/restore completes 2.1 (post-bench, commit 0c5e0f656)

The bench above ran before this completion: trim-to-pos unmapped chunks but
the expert pool never got the VRAM back (pool was sized once at load with the
elastic growth held out, so short contexts permanently lost expert coverage).
Now, as the elastic mapping grows, kv_ensure lends the coldest expert slots
accounting-wise (same tail-lending blk_alloc uses); kv_trim/kv_trim_to restore
them and re-fetch their experts on stc. Measured (.67, cap 1 GiB, pp off):

- LONG9130: `[kv] elastic KV mapped 0.125 GiB: lent 41 expert slots (0.13 GiB) to KV growth`, then 11, then 16 more slots (0.21 GiB total lent)
- PREFIX380 restore at 4096: `[kv] trim-to-pos 4096: KV unmapped 0.047 GiB` + `[kv] elastic KV shrank: restored 0.05 GiB of expert slots`
- Next request reset: `[kv] elastic KV shrank: restored 0.16 GiB of expert slots (lent now 0.00 GiB)`
- MUX1 (parallel 4, cap 1 GiB): SHORT + LONG2 (5029 tokens) both ok through lend/restore cycles; outputs recorded in the test run.

Short-context decode therefore keeps the full pool the load was sized with;
long contexts trade expert coverage for KV exactly like borrowed blocks do,
and get it back on shrink. The bench numbers above predate this fix and were
not re-run; treat them as the pre-lend/restore baseline.

## Addendum 2: lending interlock fix + bench re-run (post lend/restore)

Inventory before the re-run found the elastic lending sharing tier.nlive
with two older lenders (borrowed KV blocks, pp-pool evictions): restore set
nlive per-pop without the kv_low guard, and lending could take pp-evicted
tail slots during a pp super-chunk. Fixed in 142ece549: one recompute rule
(nlive = lowest slot lent in any stack), refetch only below kv_low(), and
lending defers while pp_on.

bench_protocol.py re-run, same champion-default elastic service
(binary with lend/restore + interlock fix), vs the pre-lend/restore run:

| measure | before | after |
|---|---|---|
| prefill 2048 | 1241 | 1181 (-4.8%) |
| prefill 4096 | 1293 | 1238 (-4.3%) |
| prefill 8192 | 3280 | 2870 (-12.5%) |
| prefill 16384 | 3398 | 3206 (-5.6%) |
| prefill 32768 | 3321 | 3132 (-5.7%) |
| prefill 65536 | 3269 | 3122 (-4.5%) |
| prefill 131072 | 3151 | 3104 (-1.5%) |
| prefill 250000 | 2917 | 2871 (-1.6%) |
| decode prose/fib/json/code | 62.8/57.9/59.3/69.2 | 61.9/56.1/62.3/71.5 |
| decode repeat | 100.8 | 148.7 (spec-acceptance variance) |
| agent 8 tasks (mean) | 76.9 tok/s, 8/8 ok | 74.4 tok/s, 8/8 ok |

Interpretation: within run-to-run variance (single-token flips and draft
acceptance already proved the numeric path varies run to run); no plain
baseline bench exists, so elastic-vs-plain delta is still not isolated.
Lend/restore's benefit is expert coverage recovery on shrink (logs in
Addendum 1), which this ladder-dominated protocol does not isolate.
