"""MkDocs hooks.

Docs pages for notebooks are symlinks into ``notebooks/`` with different names
(e.g. ``chronos-3/quickstart.ipynb -> notebooks/chronos-3-quickstart.ipynb``).
Notebooks link to each other by their ``notebooks/`` file names so the links
work on GitHub. This hook rewrites those links to the corresponding docs pages,
and links to notebooks that are not part of the site to GitHub.
"""

import os
import re

GITHUB_NOTEBOOKS_URL = "https://github.com/amazon-science/chronos-forecasting/blob/main/notebooks/"

# href="name.ipynb" or href="name.ipynb#anchor", relative file names only
_NOTEBOOK_HREF = re.compile(r'href="([\w.-]+\.ipynb)(#[^"]*)?"')

_pages_by_notebook = {}


def on_files(files, config):
    _pages_by_notebook.clear()
    for file in files:
        if file.src_uri.endswith(".ipynb") and file.abs_src_path and os.path.islink(file.abs_src_path):
            _pages_by_notebook[os.path.basename(os.path.realpath(file.abs_src_path))] = file
    return files


def on_page_content(html, page, config, files):
    if not page.file.src_uri.endswith(".ipynb"):
        return html

    def replace(match):
        name, anchor = match.group(1), match.group(2) or ""
        target = _pages_by_notebook.get(name)
        if target is not None:
            url = target.url_relative_to(page.file)
        else:
            url = GITHUB_NOTEBOOKS_URL + name
        return f'href="{url}{anchor}"'

    return _NOTEBOOK_HREF.sub(replace, html)
