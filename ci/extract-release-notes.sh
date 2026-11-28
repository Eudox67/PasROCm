#!/usr/bin/env bash
#
# Extract one release's curated section from docs/releases.md.
#
#   ci/extract-release-notes.sh v0.2.0 --out /tmp/curated.md
#   ci/extract-release-notes.sh v0.2.0-rc.1      # falls back to v0.2.0's section
#
# docs/releases.md is the only hand-written part of a release's notes; the rest
# is generated from the package manifests. The release workflow runs this in its
# plan job, so a tag whose release has no curated section fails in seconds
# instead of after the build matrix, and the publish job prepends the result to
# the generated asset tables.
#
# A pre-release tag (v0.1.0-rc.1) falls back to its base version's section: an rc
# publishes the same bytes under a name that says "not final", so it shares the
# release it rehearses.
#
# Exit codes: 0 ok, 1 no section (the message names the heading to add), 2 usage.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FILE="$ROOT/docs/releases.md"
TAG=""
OUT=""

usage() {
    cat <<'EOF'
usage: ci/extract-release-notes.sh <tag> [--file <path>] [--out <path>]

  <tag>     the release tag, e.g. v0.2.0 or v0.2.0-rc.1
  --file    curated notes file (default: docs/releases.md)
  --out     write the section here instead of stdout
EOF
}

die() {
    local message="$1" code="${2:-1}"
    echo "extract-release-notes: $message" >&2
    exit "$code"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --file) [[ $# -ge 2 ]] || die '--file needs a path' 2
                FILE="$2"; shift 2 ;;
        --out)  [[ $# -ge 2 ]] || die '--out needs a path' 2
                OUT="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        -*) die "unknown option '$1'" 2 ;;
        *)  TAG="$1"; shift ;;
    esac
done

[[ -n "$TAG" ]] || { usage >&2; exit 2; }
[[ -f "$FILE" ]] || die "cannot read $FILE"

# An -rc.N tag rehearses the release it names, so it shares that section.
BASE="$TAG"
if [[ "$TAG" =~ -(rc|beta|alpha)\.[0-9]+$ ]]; then
    BASE="${TAG%-*}"
fi

# Body of "## <heading>", up to the next "## " heading. Command substitution
# strips the trailing newline; the caller adds one back.
section() {
    awk -v want="$1" '
        /^##[ \t]/ {
            heading = substr($0, 3)
            gsub(/^[ \t]+|[ \t]+$/, "", heading)
            if (started) exit
            if (heading == want) { started = 1; next }
        }
        started { body = body $0 "\n" }
        END { printf "%s", body }
    ' "$FILE"
}

headings=("$TAG")
[[ "$BASE" != "$TAG" ]] && headings+=("$BASE")

for heading in "${headings[@]}"; do
    # Leading blank lines are structural, not content: the heading already
    # separates the section from what precedes it.
    body="$(section "$heading" | sed -e '/./,$!d')"
    # Whitespace-only counts as absent: an empty heading is not a release note.
    if [[ -n "${body//[[:space:]]/}" ]]; then
        if [[ -n "$OUT" ]]; then
            mkdir -p "$(dirname "$OUT")"
            printf '%s\n' "$body" > "$OUT"
        else
            printf '%s\n' "$body"
        fi
        echo "== curated notes: ## $heading ($(printf '%s\n' "$body" | wc -l) lines)" >&2
        exit 0
    fi
done

cat >&2 <<EOF
extract-release-notes: no curated section for $TAG in ${FILE#"$ROOT"/}.
  add '## ${headings[0]}' there, or rename '## Unreleased' to it, in the commit
  that bumps VERSION and carries the tag.
EOF
exit 1
