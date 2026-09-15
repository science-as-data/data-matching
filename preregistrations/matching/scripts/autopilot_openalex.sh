#!/bin/bash
# Multi-day autopilot for the OpenAlex match-batch crawl.
#
# OpenAlex now enforces a daily $ budget (resets at 00:00 UTC). When the
# budget is exhausted, every subsequent request returns HTTP 429; the
# orchestrator's per-source try/except swallows these into empty results,
# and the checkpoint then falsely flags the pre-reg as "done" so --resume
# skips it. So this wrapper:
#   1. Sleeps until 00:05 UTC.
#   2. Runs match-batch --resume.
#   3. A watchdog tails the chunk log; if it sees a 429 burst, it kills
#      the python process before too many pre-regs get falsely-completed.
#   4. Repeats until checkpoint size == total pre-reg count.
#   5. When AEA RCT is done, chains into AsPredicted (Postgres-fed).

set -u
cd "$(dirname "$0")/.."

ts()  { date -u +%FT%TZ; }
log() { echo "[$(ts)] $*"; }

next_reset_epoch() {
    # epoch seconds at next 00:05 UTC (today's if before, else tomorrow's)
    local now today
    now=$(date -u +%s)
    today=$(date -u -d "$(date -u +%F) 00:05" +%s)
    if [ "$now" -lt "$today" ]; then echo "$today"; else echo $((today + 86400)); fi
}

wait_for_reset() {
    local target now secs
    target=$(next_reset_epoch)
    now=$(date -u +%s)
    secs=$((target - now))
    log "Sleeping ${secs}s (~$((secs/3600))h $(( (secs%3600)/60))m) until 00:05 UTC"
    sleep "$secs"
}

# Run one match-batch chunk with a 429 watchdog. Returns 0 if the python
# process exited on its own, 1 if the watchdog killed it.
run_chunk() {
    local platform=$1 outdir=$2
    shift 2
    local extra=("$@")
    local chunklog="$outdir/chunk_$(date -u +%Y%m%dT%H%M%S).log"
    mkdir -p "$outdir"

    log "Starting $platform chunk -> $chunklog"
    (
        source .venv/bin/activate
        export OPENALEX_EMAIL=sim.santoni@gmail.com
        exec python -u main.py match-batch \
            --platform "$platform" \
            --source openalex \
            --output "$outdir" \
            --max-concurrent-preregs 8 \
            "${extra[@]}"
    ) >"$chunklog" 2>&1 &
    local pyid=$!
    log "python pid=$pyid"

    local prev=0 burst_threshold=100
    while kill -0 "$pyid" 2>/dev/null; do
        sleep 60
        local now=$(grep -c "429" "$chunklog" 2>/dev/null || echo 0)
        local delta=$((now - prev))
        if [ "$delta" -gt "$burst_threshold" ]; then
            log "Saw $delta 429s in 60s -- budget exhausted, killing pid=$pyid"
            kill -TERM "$pyid" 2>/dev/null
            sleep 5
            kill -KILL "$pyid" 2>/dev/null
            wait "$pyid" 2>/dev/null
            return 1
        fi
        prev=$now
    done
    wait "$pyid" 2>/dev/null
    log "python pid=$pyid exited cleanly"
    return 0
}

checkpoint_count() {
    local fp=$1
    if [ -f "$fp" ]; then
        python3 -c "import json; print(len(json.load(open('$fp'))))" 2>/dev/null || echo 0
    else
        echo 0
    fi
}

# --- AEA RCT loop -----------------------------------------------------------
TOTAL_AEA=11746
AEA_OUT=data/run_aea_full
AEA_CP="$AEA_OUT/match_checkpoint_aea-rct.json"

while true; do
    done=$(checkpoint_count "$AEA_CP")
    log "AEA RCT: $done / $TOTAL_AEA done"
    if [ "$done" -ge "$TOTAL_AEA" ]; then
        log "AEA RCT complete"
        break
    fi
    wait_for_reset
    run_chunk aea-rct "$AEA_OUT" \
        --input data/aea_rct_full.jsonl \
        --resume
done

# --- AsPredicted loop -------------------------------------------------------
TOTAL_ASP=25436
ASP_OUT=data/run_aspredicted_full
ASP_CP="$ASP_OUT/match_checkpoint_aspredicted.json"

while true; do
    done=$(checkpoint_count "$ASP_CP")
    log "AsPredicted: $done / $TOTAL_ASP done"
    if [ "$done" -ge "$TOTAL_ASP" ]; then
        log "AsPredicted complete"
        break
    fi
    wait_for_reset
    run_chunk aspredicted "$ASP_OUT" \
        --prereg-dsn postgresql:///aspredicted \
        --resume
done

log "AUTOPILOT DONE: AEA RCT + AsPredicted both at full coverage"
