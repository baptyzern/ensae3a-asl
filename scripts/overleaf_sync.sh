#!/usr/bin/env bash
# =============================================================================
#  Two-way synchronisation between this repository and the Overleaf project.
#
#  The repository holds code and outputs that have no place on Overleaf. Only
#  the report and the decks are mirrored: the files selected by .overleafinclude
#  plus every figure or table they reference. Paths are preserved, so a figure
#  produced by the code in output/figures/... is the very file the report
#  compiles against, on both sides. Nothing is ever duplicated.
#
#  Usage:
#     scripts/overleaf_sync.sh status        what would be mirrored, and whether
#                                          the Overleaf project has moved
#     scripts/overleaf_sync.sh pull          bring web edits back into the repo
#     scripts/overleaf_sync.sh push [-y]     send the committed paper to Overleaf
#
#  Invariants enforced below:
#     - the selection is read from the working tree, so "status" answers even
#       before anything is committed, but a push is refused while any mirrored
#       file carries an uncommitted change: what sits on Overleaf therefore
#       always corresponds to an identifiable commit of this repository;
#     - a push is refused while the Overleaf project holds edits that have not
#       been pulled, so web edits can never be silently overwritten.
#
#  Ignored files are never mirrored, so a compilation artefact or a local
#  CLAUDE.md cannot reach Overleaf by accident.
#
#  The local branch "overleaf-mirror" records what the Overleaf project holds.
#  It is bookkeeping only: never check it out, never merge it into main.
# =============================================================================

set -euo pipefail

REMOTE="overleaf"
REMOTE_BRANCH="main"
MIRROR_REF="refs/heads/overleaf-mirror"
MANIFEST=".overleafinclude"
MAX_RESOLVE_ROUNDS=5   # depth of the \input chain followed when collecting assets

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT"

TMPDIR_SYNC="$(mktemp -d)"
trap 'rm -rf "$TMPDIR_SYNC"' EXIT
ALL_FILES="$TMPDIR_SYNC/all"

die()      { printf '\033[31merror:\033[0m %s\n' "$*" >&2; exit 1; }
info()     { printf '%s\n' "$*"; }
warn_now() { printf '\033[33mwarning:\033[0m %s\n' "$*" >&2; }

# Warnings raised while scanning the LaTeX sources are buffered rather than
# printed: the scan is repeated until it reaches a fixed point, so printing on
# the spot would repeat every message once per round.
warn() { printf '\033[33mwarning:\033[0m %s\n' "$*" >> "$TMPDIR_SYNC/warnings"; }

# -----------------------------------------------------------------------------
#  Every file the repository holds, committed or not, minus the ignored ones.
#  Membership is tested against this list rather than with one git call per
#  candidate path.
# -----------------------------------------------------------------------------
index_repo_files() {
    git ls-files --cached --others --exclude-standard | sort -u > "$ALL_FILES"
}

is_repo_file() { grep -Fxq -e "$1" "$ALL_FILES"; }

# -----------------------------------------------------------------------------
#  Manifest -> list of files (one per line, sorted, unique)
# -----------------------------------------------------------------------------
manifest_files() {
    [ -f "$MANIFEST" ] || die "$MANIFEST is missing"

    local specs=() line
    # "|| [ -n ... ]" keeps a last line that has no trailing newline
    while IFS= read -r line || [ -n "$line" ]; do
        line="${line%%#*}"                       # strip comments
        line="$(printf '%s' "$line" | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//')"
        [ -n "$line" ] || continue
        case "$line" in
            !*) specs+=(":(exclude)${line#!}") ;;  # "!foo" -> git exclude pathspec
            *)  specs+=("$line") ;;
        esac
    done < "$MANIFEST"

    [ ${#specs[@]} -gt 0 ] || die "$MANIFEST selects nothing"
    git ls-files --cached --others --exclude-standard -- "${specs[@]}" | sort -u
}

# -----------------------------------------------------------------------------
#  Assets referenced from the mirrored .tex files.
#
#  Comments are stripped first, otherwise a commented-out \includegraphics
#  would drag a figure along.
# -----------------------------------------------------------------------------
referenced_assets() {
    local tex_list="$1" out="$TMPDIR_SYNC/refs" f dir targets target base resolved ext
    : > "$out"

    while IFS= read -r f; do
        case "$f" in *.tex) ;; *) continue ;; esac
        [ -f "$f" ] || continue
        dir="$(dirname "$f")"; if [ "$dir" = "." ]; then dir=""; fi

        # Pull out the braced argument of the inclusion commands. \graphicspath
        # is deliberately not supported: every path in this project is written
        # relative to the project root. "|| true" keeps a file without any
        # inclusion from failing the script.
        targets="$(sed -E 's/(^|[^\\])%.*/\1/' "$f" \
            | grep -oE '\\(includegraphics|includepdf|input|include)[[:space:]]*(\[[^]]*\])?\{[^}]*\}' \
            | sed -E 's/.*\{([^}]*)\}/\1/' || true)"
        [ -n "$targets" ] || continue

        while IFS= read -r target; do
            target="${target#./}"
            [ -n "$target" ] || continue
            # Overleaf refuses to read outside the project root.
            case "$target" in
                ../*|*/../*) warn "path escaping the project root, ignored: $target (in $f)"
                             continue ;;
            esac

            # LaTeX looks up the project root first, then the directory of the
            # including file; the extension may be omitted in either case.
            resolved=""
            for base in "$target" "${dir:+$dir/}$target"; do
                for ext in "" .tex .pdf .png .jpg .jpeg .eps; do
                    if is_repo_file "${base}${ext}"; then
                        resolved="${base}${ext}"
                        break 2
                    fi
                done
            done

            if [ -n "$resolved" ]; then
                printf '%s\n' "$resolved" >> "$out"
            else
                warn "referenced but absent from the repository, missing on Overleaf: $target (in $f)"
            fi
        done <<EOF
$targets
EOF
    done < "$tex_list"

    sort -u "$out"
}

# -----------------------------------------------------------------------------
#  Full mirror content: manifest + referenced assets, resolved to a fixed point
#  so that a table \input'ing a figure brings that figure along.
# -----------------------------------------------------------------------------
mirror_files() {
    local cur="$TMPDIR_SYNC/files" nxt="$TMPDIR_SYNC/files.next" i
    index_repo_files
    manifest_files > "$cur"

    for ((i = 0; i < MAX_RESOLVE_ROUNDS; i++)); do
        : > "$TMPDIR_SYNC/warnings"        # only the last round is reported
        { cat "$cur"; referenced_assets "$cur"; } | sort -u > "$nxt"
        if cmp -s "$cur" "$nxt"; then break; fi
        mv "$nxt" "$cur"
    done

    if [ -s "$TMPDIR_SYNC/warnings" ]; then sort -u "$TMPDIR_SYNC/warnings" >&2; fi
    cat "$cur"
}

# -----------------------------------------------------------------------------
#  Guards
# -----------------------------------------------------------------------------
# Nothing is synchronised while the mirrored files carry uncommitted changes:
# push would ignore them, pull would overwrite them.
require_clean_mirror() {
    local files="$1" dirty
    [ -s "$files" ] || die "the mirror is empty; check $MANIFEST"
    dirty="$(tr '\n' '\0' < "$files" | xargs -0 git status --porcelain -- 2>/dev/null || true)"
    if [ -n "$dirty" ]; then
        printf '%s\n' "$dirty" >&2
        die "the files above are not committed; commit them first"
    fi
}

mirror_ref_commit() { git rev-parse -q --verify "$MIRROR_REF" || true; }

# Initialise the bookkeeping branch on the Overleaf tip the first time round.
ensure_mirror_ref() {
    if [ -z "$(mirror_ref_commit)" ]; then
        git rev-parse -q --verify "$REMOTE/$REMOTE_BRANCH" >/dev/null \
            || die "no $REMOTE/$REMOTE_BRANCH; run: git fetch $REMOTE"
        git update-ref "$MIRROR_REF" "$(git rev-parse "$REMOTE/$REMOTE_BRANCH")"
        info "bookkeeping branch overleaf-mirror created on $REMOTE/$REMOTE_BRANCH"
    fi
}

remote_moved() {
    [ "$(git rev-parse "$REMOTE/$REMOTE_BRANCH")" != "$(mirror_ref_commit)" ]
}

# -----------------------------------------------------------------------------
#  Build the commit holding the mirror content, on top of the Overleaf tip.
#  A temporary index is used so the working tree is never touched. Blobs are
#  taken from the repository index, which require_clean_mirror has just proved
#  identical to HEAD for every mirrored file.
# -----------------------------------------------------------------------------
build_mirror_commit() {
    local files="$1" idx="$TMPDIR_SYNC/index" tree parent
    rm -f "$idx"

    tr '\n' '\0' < "$files" \
        | xargs -0 git ls-files -s -z -- \
        | GIT_INDEX_FILE="$idx" git update-index -z --index-info

    tree="$(GIT_INDEX_FILE="$idx" git write-tree)"
    parent="$(mirror_ref_commit)"

    if [ "$tree" = "$(git rev-parse "$parent^{tree}")" ]; then
        return 1   # nothing changed
    fi

    git commit-tree "$tree" -p "$parent" \
        -m "sync from $(git rev-parse --short HEAD): $(git log -1 --format=%s HEAD)"
}

# -----------------------------------------------------------------------------
#  Commands
# -----------------------------------------------------------------------------
cmd_status() {
    local files="$TMPDIR_SYNC/list" n bytes
    mirror_files > "$files"
    n="$(wc -l < "$files" | tr -d ' ')"
    bytes="$(while IFS= read -r f; do wc -c < "$f"; done < "$files" \
             | awk '{s+=$1} END {printf "%.1f", s/1048576}')"

    info "mirrored to Overleaf: $n files, ${bytes} MB"
    info ""
    sed 's/^/  /' "$files"
    info ""

    git fetch --quiet "$REMOTE" || warn_now "could not reach $REMOTE"
    ensure_mirror_ref
    if remote_moved; then
        info "the Overleaf project has been edited on the web -- run: $0 pull"
        git diff --stat "$(mirror_ref_commit)" "$REMOTE/$REMOTE_BRANCH" | sed 's/^/  /'
    else
        info "the Overleaf project is in step with the last push"
    fi
}

cmd_pull() {
    local files="$TMPDIR_SYNC/list" remote_tip previous
    mirror_files > "$files"
    require_clean_mirror "$files"

    git fetch "$REMOTE"
    ensure_mirror_ref
    remote_tip="$(git rev-parse "$REMOTE/$REMOTE_BRANCH")"
    previous="$(mirror_ref_commit)"

    if ! remote_moved; then
        info "nothing new on Overleaf"
        return 0
    fi

    info "changes coming from Overleaf:"
    git diff --stat "$previous" "$remote_tip" | sed 's/^/  /'

    # Restore every path held by the Overleaf project. Paths are shared, so
    # this lands the web edits exactly where the repository keeps them.
    # A file dropped on Overleaf is deliberately left in place here: the next
    # push puts it back, which is the recoverable way round.
    git checkout "$remote_tip" -- .
    git update-ref "$MIRROR_REF" "$remote_tip"

    if git diff --name-status "$previous" "$remote_tip" | grep -q '^D'; then
        info ""
        info "note: files dropped on the Overleaf side are kept here and will"
        info "      be restored by the next push."
    fi

    info ""
    info "web edits staged. Review them, then commit:"
    info "    git status"
    info "    git commit -m \"picking up the Overleaf edits\""
}

cmd_push() {
    local assume_yes="${1:-no}" files="$TMPDIR_SYNC/list" commit parent reply
    mirror_files > "$files"
    require_clean_mirror "$files"

    git fetch "$REMOTE"
    ensure_mirror_ref

    if remote_moved; then
        git diff --stat "$(mirror_ref_commit)" "$REMOTE/$REMOTE_BRANCH" | sed 's/^/  /' >&2
        die "the Overleaf project holds edits that are not in the repository; run: $0 pull"
    fi

    parent="$(mirror_ref_commit)"
    if ! commit="$(build_mirror_commit "$files")"; then
        info "the Overleaf project is already up to date"
        return 0
    fi

    info "about to send to Overleaf:"
    git diff --stat "$parent" "$commit" | sed 's/^/  /'

    if [ "$assume_yes" != "yes" ]; then
        printf 'push? [y/N] '
        read -r reply
        case "$reply" in [yY]*) ;; *) info "aborted"; return 1 ;; esac
    fi

    git push "$REMOTE" "$commit:$REMOTE_BRANCH"
    git update-ref "$MIRROR_REF" "$commit"
    info "Overleaf updated from $(git rev-parse --short HEAD)"
}

# -----------------------------------------------------------------------------
case "${1:-status}" in
    status) cmd_status ;;
    pull)   cmd_pull ;;
    push)   case "${2:-}" in -y|--yes) cmd_push yes ;; *) cmd_push no ;; esac ;;
    *)      die "usage: $0 {status|pull|push [-y]}" ;;
esac
