"""A version cannot be released without its section in CHANGELOG.md."""
import os
import re

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")


def test_the_current_version_has_a_changelog_section():
    version = re.search(r'^version = "([^"]+)"', open(os.path.join(ROOT, "Cargo.toml")).read(), re.M).group(1)
    sections = re.findall(r"^## (\S+)(?: - (\d{4}-\d{2}-\d{2}))?$", open(os.path.join(ROOT, "CHANGELOG.md")).read(), re.M)
    names = [name for name, _ in sections]
    assert names[0] == "Unreleased" and version in names, f"add a '## {version} - date' section to CHANGELOG.md"
    released = [name for name in names if name != "Unreleased"]
    assert released == sorted(released, key=lambda v: [int(p) for p in v.split(".")], reverse=True), "newest first"
    assert all(date for name, date in sections if name != "Unreleased"), "every released version has its date"
