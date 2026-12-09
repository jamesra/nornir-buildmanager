#!/usr/bin/env bash
# Shared helpers for TEM*.sh pipeline wrappers. Sourced by entry scripts; not for direct invocation.

# print_script_usage SCRIPT: print SCRIPT's leading comment block (after the #! line, up to the first line that is
# not a comment) without the '#', then the options every script shares.
print_script_usage() {
  awk 'NR == 1 && /^#!/ { next } { sub(/\r$/, "") } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "$1"
  cat <<'EOF'

Every script also accepts:
  -h, --help                  print this text and exit; nothing is run
  -computational-library      same as -computational_library
nornir-build's own options: nornir-build --help; one stage's flags: nornir-build help <Pipeline>.
EOF
}

# preprocess_script_args ARGS...: with -h or --help anywhere in ARGS, print the calling script's usage and exit 0.
# Otherwise set TEM_ARGS to ARGS with flag aliases replaced (-computational-library -> -computational_library, James,
# q001276). Call it before any argument is validated, then: set -- ${TEM_ARGS[@]+"${TEM_ARGS[@]}"}
# A -h meant for nornir-build is not passed on (James, q001275); run nornir-build --help for that.
preprocess_script_args() {
  local arg
  for arg in "$@"; do
    if [[ "$arg" == "-h" || "$arg" == "--help" ]]; then
      print_script_usage "${BASH_SOURCE[1]}"
      exit 0
    fi
  done
  TEM_ARGS=()
  for arg in "$@"; do
    case "$arg" in
      -computational-library) TEM_ARGS+=(-computational_library) ;;
      *) TEM_ARGS+=("$arg") ;;
    esac
  done
}

# split_sections_args ARGS...: set SECTIONS_ARGS to the -Sections <list> (or -Sections=<list>) in ARGS and
# OTHER_ARGS to the rest, in order. The build scripts pass SECTIONS_ARGS to every step of their chain, so one
# -Sections scopes the whole build (James, q001274); the rest stay nornir-build global options. Steps that cover the
# whole volume (CreateVikingXML, MosaicReport) accept -Sections and ignore it.
split_sections_args() {
  SECTIONS_ARGS=()
  OTHER_ARGS=()
  while [[ $# -gt 0 ]]; do
    case "$1" in
      -Sections)
        SECTIONS_ARGS+=("$1")
        shift
        if [[ $# -gt 0 ]]; then
          SECTIONS_ARGS+=("$1")
          shift
        fi
        ;;
      -Sections=*)
        SECTIONS_ARGS+=("$1")
        shift
        ;;
      *)
        OTHER_ARGS+=("$1")
        shift
        ;;
    esac
  done
}

prompt_path() {
  local label="$1"
  local default="${2:-}"
  local value=""

  if [[ -n "$default" ]]; then
    read -r -p "${label} [${default}]: " value
    value="${value:-$default}"
  else
    read -r -p "${label}: " value
  fi

  # Expand leading ~ and trim surrounding whitespace
  value="${value#"${value%%[![:space:]]*}"}"
  value="${value%"${value##*[![:space:]]}"}"
  if [[ "$value" == ~* ]]; then
    value="${value/#\~/$HOME}"
  fi
  printf '%s\n' "$value"
}

resolve_python() {
  if [[ -n "${NORNIR_BUILD_PYTHON:-}" ]]; then
    printf '%s\n' "$NORNIR_BUILD_PYTHON"
    return
  fi
  if command -v python3 >/dev/null 2>&1; then
    command -v python3
    return
  fi
  if command -v python >/dev/null 2>&1; then
    command -v python
    return
  fi
  echo "error: no python3/python on PATH; set NORNIR_BUILD_PYTHON" >&2
  exit 1
}

export_nornir_tem_env() {
  export NORNIR_HEADLESS="${NORNIR_HEADLESS:-1}"
  export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
  export NORNIR_MQTT_HOST="${NORNIR_MQTT_HOST:-host.docker.internal}"
  export NORNIR_MQTT_PORT="${NORNIR_MQTT_PORT:-1883}"
  export NORNIR_MQTT_ENABLE="${NORNIR_MQTT_ENABLE:-1}"
}

require_existing_dir() {
  local label="$1"
  local path="$2"
  if [[ -z "$path" ]]; then
    echo "error: ${label} is required" >&2
    exit 1
  fi
  if [[ ! -d "$path" ]]; then
    echo "error: ${label} does not exist: $path" >&2
    exit 1
  fi
}

resolve_volume_dir() {
  local volume_dir="${1:-${VOLUME_DIR:-}}"
  if [[ -z "$volume_dir" ]]; then
    volume_dir="$(prompt_path "Volume folder")"
  fi
  require_existing_dir "volume folder" "$volume_dir"
  printf '%s\n' "$volume_dir"
}

default_computational_library() {
  # cupy only when it imports and sees a GPU; nornir:prod (CPU image) and GPU-less hosts get numpy.
  local py="$1"
  if "$py" -c "import cupy, sys; sys.exit(0 if cupy.cuda.runtime.getDeviceCount() > 0 else 1)" >/dev/null 2>&1; then
    printf 'cupy\n'
  else
    printf 'numpy\n'
  fi
}

tem_script() {
  # Path of sibling TEM script $2 in folder $1: TEMBuildLegacy.sh in the repo, TEMBuildLegacy in the image
  # (nornir-docker/prod/Dockerfile installs TEM*.sh without the extension).
  local dir="$1"
  local name="$2"
  if [[ -f "$dir/$name.sh" ]]; then
    printf '%s\n' "$dir/$name.sh"
  else
    printf '%s\n' "$dir/$name"
  fi
}

# is_capture_dir DIR: true when DIR holds SerialEM capture files (.idoc or .mrc) within two folder levels.
is_capture_dir() {
  [[ -d "$1" ]] && [[ -n "$(find "$1" -maxdepth 2 -type f \( -iname '*.idoc' -o -iname '*.mrc' \) -print -quit 2>/dev/null)" ]]
}

# volume_then_capture FIRST SECOND: set VOLUME_DIR and IMPORT_DIR from the scripts' positional folders.
# The order is <volume> <capture>, as nornir-build takes them (James, q001254). The old <capture> <volume>
# order is still accepted when the folders show it: the first holds .idoc/.mrc files and the second does not.
# Then a one-line deprecation note is printed and the two are swapped. A VolumeData.xml in a folder decides
# nothing: a capture folder can carry one (nornir-testdata RC2_4Square), which swapped a correct call (Docs RC).
volume_then_capture() {
  local first="$1" second="$2"
  if [[ -n "$first" && -n "$second" ]] && is_capture_dir "$first" && ! is_capture_dir "$second" \
      && ! [[ -f "$first/VolumeData.xml" ]]; then
    echo "note: <capture> <volume> order is deprecated; use <volume> <capture> (as nornir-build). Using volume $second, capture $first." >&2
    VOLUME_DIR="$second"
    IMPORT_DIR="$first"
  else
    VOLUME_DIR="${first:-$VOLUME_DIR}"
    IMPORT_DIR="${second:-$IMPORT_DIR}"
  fi
}
