#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
ENV_FILE="${ENV_FILE:-.env}"
PYTHONPATH_VALUE="$ROOT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python interpreter not found: $PYTHON_BIN" >&2
  echo "Expected a project virtualenv at .venv/" >&2
  exit 1
fi

mkdir -p results/reports

extra_args=()
has_env_file=false
has_problem_selector=false
has_output=false

for arg in "$@"; do
  if [[ "$arg" == "--env-file" ]]; then
    has_env_file=true
  fi
  if [[ "$arg" == "--example" || "$arg" == "--equation" ]]; then
    has_problem_selector=true
  fi
  if [[ "$arg" == "--output" ]]; then
    has_output=true
  fi
done

if [[ "$has_env_file" == false ]]; then
  extra_args+=(--env-file "$ENV_FILE")
fi

if [[ "$#" -eq 0 ]]; then
  exec env PYTHONPATH="$PYTHONPATH_VALUE" "$PYTHON_BIN" -m ai_emp solve \
    --example fisher \
    --output results/reports/fisher_report.tex \
    "${extra_args[@]}"
fi

default_args=()

if [[ "$has_problem_selector" == false ]]; then
  default_args+=(--example fisher)
fi

if [[ "$has_output" == false ]]; then
  default_args+=(--output results/reports/fisher_report.tex)
fi

cmd=("$PYTHON_BIN" -m ai_emp solve)

if [[ ${#default_args[@]} -gt 0 ]]; then
  cmd+=("${default_args[@]}")
fi

if [[ ${#extra_args[@]} -gt 0 ]]; then
  cmd+=("${extra_args[@]}")
fi

cmd+=("$@")

exec env PYTHONPATH="$PYTHONPATH_VALUE" "${cmd[@]}"
