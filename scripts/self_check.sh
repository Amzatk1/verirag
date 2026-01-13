#!/usr/bin/env bash
set -u

# VeriRAG Self-Check Runner
# Runs: build, ask, eval, eval --no-repair, eval --no-nli
# Then validates the latest run folder each time using scripts/validate_report.py

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR" || exit 1

PYTHON_BIN="${PYTHON_BIN:-python}"
CONFIG="${CONFIG:-configs/default.yaml}"
QUERIES="${QUERIES:-data/eval/eval_set.jsonl}"
ASK_QUERY="${ASK_QUERY:-According to the document, what causes hallucinations?}"

RUNS_ROOT="data/processed/runs"
LATEST_PTR="$RUNS_ROOT/LATEST.txt"
SELF_CHECK_OUT="data/processed/self_check"
LOG_DIR="$SELF_CHECK_OUT/logs"
REPORT_JSON="$SELF_CHECK_OUT/self_check_report.json"

mkdir -p "$LOG_DIR"
mkdir -p "$RUNS_ROOT"
mkdir -p "$SELF_CHECK_OUT"

timestamp() { date -u +"%Y-%m-%d_%H%M%S"; }

say() { printf "\n\033[1m%s\033[0m\n" "$1"; }
ok()  { printf "✅ %s\n" "$1"; }
bad() { printf "❌ %s\n" "$1"; }

# Run a command and capture output + exit code without killing the script
run_cmd() {
  local name="$1"; shift
  local log_file="$LOG_DIR/${name}_$(timestamp).log"

  say "RUN: $name"
  echo "\$ $*" | tee "$log_file"

  set +e
  "$@" 2>&1 | tee -a "$log_file"
  local code=${PIPESTATUS[0]}
  set -e

  echo "$code" > "${log_file}.exitcode"
  if [ "$code" -eq 0 ]; then
    ok "$name completed (exit 0)"
  else
    bad "$name failed (exit $code) — see $log_file"
  fi
  return "$code"
}

get_latest_run_dir() {
  if [ ! -f "$LATEST_PTR" ]; then
    echo ""
    return 1
  fi
  cat "$LATEST_PTR" | tr -d '\r\n'
}

validate_run_dir() {
  local run_dir="$1"
  local label="$2"

  if [ -z "$run_dir" ]; then
    bad "Validation skipped: run_dir is empty for $label"
    return 1
  fi
  if [ ! -d "$run_dir" ]; then
    bad "Validation failed: run_dir does not exist: $run_dir ($label)"
    return 1
  fi

  say "VALIDATE: $label"
  run_cmd "validate_${label}" "$PYTHON_BIN" "scripts/validate_report.py" \
    --run-dir "$run_dir" \
    --config "$CONFIG" \
    --queries "$QUERIES" \
    --out "$SELF_CHECK_OUT/${label}_validation.json"
}

set -e

say "VeriRAG SELF CHECK"
echo "Repo: $ROOT_DIR"
echo "Python: $($PYTHON_BIN --version 2>/dev/null || true)"
echo "Config: $CONFIG"
echo "Queries: $QUERIES"
echo "Ask Query: $ASK_QUERY"

# Pre-flight checks
if [ ! -f "$CONFIG" ]; then
  bad "Missing config file: $CONFIG"
  exit 2
fi
if [ ! -f "$QUERIES" ]; then
  bad "Missing eval queries file: $QUERIES"
  exit 2
fi

# Build
BUILD_OK=0
run_cmd "build" "$PYTHON_BIN" -m src.cli build --config "$CONFIG" || BUILD_OK=$?

# Ask
ASK_OK=0
run_cmd "ask" "$PYTHON_BIN" -m src.cli ask "$ASK_QUERY" --config "$CONFIG" || ASK_OK=$?

# Eval (full)
EVAL_OK=0
run_cmd "eval" "$PYTHON_BIN" -m src.cli eval --config "$CONFIG" --queries "$QUERIES" || EVAL_OK=$?
RUN_DIR_1="$(get_latest_run_dir)"
validate_run_dir "$RUN_DIR_1" "eval_full" || true

# Eval ablation: no-repair
EVAL_NR_OK=0
run_cmd "eval_no_repair" "$PYTHON_BIN" -m src.cli eval --config "$CONFIG" --queries "$QUERIES" --no-repair || EVAL_NR_OK=$?
RUN_DIR_2="$(get_latest_run_dir)"
validate_run_dir "$RUN_DIR_2" "eval_no_repair" || true

# Eval ablation: no-nli
EVAL_NN_OK=0
run_cmd "eval_no_nli" "$PYTHON_BIN" -m src.cli eval --config "$CONFIG" --queries "$QUERIES" --no-nli || EVAL_NN_OK=$?
RUN_DIR_3="$(get_latest_run_dir)"
validate_run_dir "$RUN_DIR_3" "eval_no_nli" || true

# Summarize
say "SUMMARY"
echo "build exit:        $BUILD_OK"
echo "ask exit:          $ASK_OK"
echo "eval exit:         $EVAL_OK"
echo "eval --no-repair:  $EVAL_NR_OK"
echo "eval --no-nli:     $EVAL_NN_OK"
echo "LATEST (final):    $(get_latest_run_dir)"

# Build a combined JSON report (no external deps)
run_cmd "self_check_report" "$PYTHON_BIN" - <<PY
import json, os, glob

out_dir = "$SELF_CHECK_OUT"
log_dir = "$LOG_DIR"
report_path = "$REPORT_JSON"

def read_file(path, default=""):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception:
        return default

def last_exitcode(prefix):
    # find newest *.exitcode for the prefix
    matches = sorted(glob.glob(os.path.join(log_dir, f"{prefix}_*.log.exitcode")))
    if not matches: return None
    try:
        return int(read_file(matches[-1]).strip() or "0")
    except Exception:
        return None

def newest_log(prefix):
    matches = sorted(glob.glob(os.path.join(log_dir, f"{prefix}_*.log")))
    return matches[-1] if matches else None

report = {
    "repo_root": os.getcwd(),
    "config": "$CONFIG",
    "queries": "$QUERIES",
    "ask_query": "$ASK_QUERY",
    "commands": {
        "build": {"exit_code": last_exitcode("build"), "log": newest_log("build")},
        "ask": {"exit_code": last_exitcode("ask"), "log": newest_log("ask")},
        "eval": {"exit_code": last_exitcode("eval"), "log": newest_log("eval")},
        "eval_no_repair": {"exit_code": last_exitcode("eval_no_repair"), "log": newest_log("eval_no_repair")},
        "eval_no_nli": {"exit_code": last_exitcode("eval_no_nli"), "log": newest_log("eval_no_nli")},
    },
    "latest_run_dir": read_file("$LATEST_PTR").strip() if os.path.exists("$LATEST_PTR") else None,
    "validation_outputs": {
        "eval_full": os.path.join(out_dir, "eval_full_validation.json"),
        "eval_no_repair": os.path.join(out_dir, "eval_no_repair_validation.json"),
        "eval_no_nli": os.path.join(out_dir, "eval_no_nli_validation.json"),
    },
}

# Determine overall status (strict)
def is_ok(cmd):
    return report["commands"][cmd]["exit_code"] == 0

overall = "PASS" if all(is_ok(c) for c in ["build","ask","eval","eval_no_repair","eval_no_nli"]) else "PARTIAL_PASS"
report["overall_status"] = overall

os.makedirs(os.path.dirname(report_path), exist_ok=True)
with open(report_path, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)

print("Wrote:", report_path)
print("Overall:", overall)
PY

say "DONE"
ok "Self-check artifacts written to: $SELF_CHECK_OUT"
ok "Combined report: $REPORT_JSON"
