#!/usr/bin/env python3
"""Extract one release's curated section from docs/releases.md.

    python3 ci/extract-release-notes.py v0.2.0 --out /tmp/curated.md

docs/releases.md is the only hand-written part of a release's notes; the rest is
generated from the package manifests. The release workflow runs this in its plan
job, so a tag whose release has no curated section fails in seconds instead of
after the build matrix, and the publish job prepends the result to the generated
asset tables.

A pre-release tag (v0.1.0-rc.1) falls back to its base version's section: an rc
publishes the same bytes under a name that says "not final", so it shares the
release it rehearses.

Exit codes: 0 ok, 1 no section (the message names the heading to add), 2 usage.
"""
import argparse
import pathlib
import re
import sys

SECTIONS = "docs/releases.md"


def find_section(text: str, heading: str):
    """Body of the "## <heading>" section, up to the next "## " heading."""
    match = re.search(r"^##\s+%s\s*$" % re.escape(heading), text, re.MULTILINE)
    if match is None:
        return None
    start = match.end()
    following = re.search(r"^##\s+", text[start:], re.MULTILINE)
    end = start + following.start() if following else len(text)
    return text[start:end].strip()


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("tag", help="release tag, e.g. v0.2.0 or v0.2.0-rc.1")
    parser.add_argument("--file", default=SECTIONS, help="curated notes file")
    parser.add_argument("--out", help="write here instead of stdout")
    args = parser.parse_args(argv)

    base = re.sub(r"-(rc|beta|alpha)\.[0-9]+$", "", args.tag)
    wanted = [args.tag] if base == args.tag else [args.tag, base]

    try:
        text = pathlib.Path(args.file).read_text(encoding="utf-8")
    except OSError as exc:
        print("release-notes: cannot read %s: %s" % (args.file, exc), file=sys.stderr)
        return 1

    for heading in wanted:
        body = find_section(text, heading)
        if not body:
            continue
        if args.out:
            pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            pathlib.Path(args.out).write_text(body + "\n", encoding="utf-8")
        else:
            print(body)
        print("release-notes: ## %s (%d lines)" % (heading, body.count("\n") + 1),
              file=sys.stderr)
        return 0

    print(
        "release-notes: no curated section for %s in %s.\n"
        "  add '## %s' there, or rename '## Unreleased' to it, in the commit that\n"
        "  bumps VERSION and carries the tag." % (args.tag, args.file, wanted[0]),
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
