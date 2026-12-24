"""MkDocs hook: serve the repository's own Markdown (README, docs/, CLAIMS, ...) as site pages.

Most pages are files elsewhere in the repository (see PAGES; guide/ is docs/), so their
relative links are written for GitHub. This
hook rewrites each relative link against the file's real location: a link to a file that is
also part of the site becomes a link to that page or asset, and a link to anything else
(headers, sources, receipts, LICENSE) becomes an absolute GitHub link. Markdown links and the
href/src attributes of the README's raw HTML header are both rewritten. It also points
"Edit this page" at the real file.
"""

from __future__ import annotations

import os
import posixpath
import re

from mkdocs.structure.files import File

REPO = "https://github.com/skelf-labs/gpuabi"
ROOT = os.path.realpath(os.path.join(os.path.dirname(__file__), ".."))

# Site path -> repository file or folder it is served from. The files stay where they are
# (one source each); on_files adds them to the build, so documentation/docs/ holds only
# the pages written for the site.
PAGES = {
    "changelog.md": "CHANGELOG.md",
    "claims.md": "CLAIMS.md",
    "code-of-conduct.md": "CODE_OF_CONDUCT.md",
    "contributing.md": "CONTRIBUTING.md",
    "guide": "docs",
    "index.md": "README.md",
    "security.md": "SECURITY.md",
}


def on_files(files, config, **kwargs):
    for dest, src in PAGES.items():
        real = os.path.join(ROOT, src)
        if os.path.isdir(real):
            for dirpath, _, names in os.walk(real):
                for name in sorted(names):
                    path = os.path.join(dirpath, name)
                    sub = os.path.relpath(path, real).replace(os.sep, "/")
                    files.append(File.generated(config, f"{dest}/{sub}", abs_src_path=path))
        else:
            files.append(File.generated(config, dest, abs_src_path=real))
    return files

# Markdown inline links and images: [text](target) / ![alt](target), target without spaces.
LINK = re.compile(r"(!?\[[^\]]*\]\()([^)\s]+)(\))")
# href="..." / src="..." in raw HTML.
ATTR = re.compile(r"""(\b(?:href|src)=")([^"]+)(")""")


def _repo_path(file) -> str:
    return os.path.relpath(os.path.realpath(file.abs_src_path), ROOT).replace(os.sep, "/")


def on_page_markdown(markdown, page, config, files):
    src = _repo_path(page.file)
    page.edit_url = f"{REPO}/edit/main/{src}"

    # repo path of every site file -> that file
    site = {_repo_path(f): f for f in files if f.abs_src_path}
    here = page.file.src_uri
    here_url = page.file.url

    def resolve(target: str):
        if re.match(r"^[a-z][a-z0-9+.-]*:", target, re.I) or target.startswith(("#", "/")):
            return None
        path, _, anchor = target.partition("#")
        resolved = posixpath.normpath(posixpath.join(posixpath.dirname(src), path)).rstrip("/")
        if resolved.startswith(".."):
            return None
        return resolved, (f"#{anchor}" if anchor else "")

    def github(resolved: str, frag: str, image: bool) -> str:
        if image:
            return f"{REPO}/raw/main/{resolved}"
        kind = "tree" if os.path.isdir(os.path.join(ROOT, resolved)) else "blob"
        return f"{REPO}/{kind}/main/{resolved}{frag}"

    def rewrite_md(m: re.Match) -> str:
        r = resolve(m.group(2))
        if r is None:
            return m.group(0)
        resolved, frag = r
        if resolved in site:
            # MkDocs turns a relative .md link into the page URL itself.
            rel = posixpath.relpath(site[resolved].src_uri, posixpath.dirname(here) or ".")
            return f"{m.group(1)}{rel}{frag}{m.group(3)}"
        return f"{m.group(1)}{github(resolved, frag, m.group(1).startswith('!'))}{m.group(3)}"

    def rewrite_attr(m: re.Match) -> str:
        r = resolve(m.group(2))
        if r is None:
            return m.group(0)
        resolved, frag = r
        if resolved in site:
            # Raw HTML is not touched by MkDocs, so link to the built URL.
            base = here_url if here_url.endswith("/") or not here_url else posixpath.dirname(here_url)
            rel = posixpath.relpath(site[resolved].url or ".", base or ".")
            if site[resolved].url.endswith("/") and not rel.endswith("/"):
                rel += "/"
            return f"{m.group(1)}{rel}{frag}{m.group(3)}"
        return f"{m.group(1)}{github(resolved, frag, m.group(1).startswith('src'))}{m.group(3)}"

    # Leave fenced code blocks untouched.
    parts = re.split(r"(^```.*?^```[^\n]*$)", markdown, flags=re.M | re.S)
    return "".join(
        p if p.startswith("```") else ATTR.sub(rewrite_attr, LINK.sub(rewrite_md, p))
        for p in parts
    )
