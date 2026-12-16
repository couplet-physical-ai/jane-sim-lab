"""chaos v2 stage layers: a wrapper .usda that sublayers the episode stage and adds prims under /World/Chaos.

    from learning.chaos.v2.stage import write_layer
    stage = write_layer(stage, out_dir, "hand", prims_usda)      # -> the wrapper's path (relative like ``stage``)

``stage`` is the episode stage (randomize.server_spec's ``stage``: relative to the cwd, i.e. the repo root in
batch.server_for, or absolute); the wrapper is written into ``out_dir`` as ``<stem>__<tag>.usda``. It copies the
episode stage's layer metadata (customLayerData incl. the camera exposure renderSettings that serve_lab applies from
the ROOT layer, defaultPrim, metersPerUnit, upAxis, kilogramsPerUnit), sublayers the episode stage (path relative to
the wrapper, so its own relative asset paths keep resolving) and adds

    over "World" { def Xform "Chaos" { <prims_usda> } }

Wrappers chain: a second family can wrap the first wrapper (its prims add to the same /World/Chaos scope). Pure text
(no pxr): the episode stages are .usda text; a binary stage (.usdc / .usd crate) falls back to pxr for the metadata.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

COPY_KEYS = ("customLayerData", "defaultPrim", "metersPerUnit", "upAxis", "kilogramsPerUnit")


def _match_close(s: str, i: int) -> int:
    """Index of the bracket closing s[i] ('(' '[' '{'), skipping strings, @asset@ paths and comments."""
    pairs = {"(": ")", "[": "]", "{": "}"}
    stack = [pairs[s[i]]]
    j = i + 1
    n = len(s)
    while j < n:
        c = s[j]
        if c == "#":  # comment to end of line
            k = s.find("\n", j)
            j = n if k < 0 else k
        elif c in "\"'":
            if s.startswith(c * 3, j):
                k = s.find(c * 3, j + 3)
                j = (n if k < 0 else k + 3) - 1
            else:
                k = j + 1
                while k < n and s[k] != c:
                    k += 2 if s[k] == "\\" else 1
                j = k
        elif c == "@":
            if s.startswith("@@@", j):
                k = s.find("@@@", j + 3)
                j = (n if k < 0 else k + 3) - 1
            else:
                k = s.find("@", j + 1)
                j = n if k < 0 else k
        elif c in pairs:
            stack.append(pairs[c])
        elif c in ")]}":
            if not stack or c != stack[-1]:
                raise ValueError(f"unbalanced {c!r} at {j}")
            stack.pop()
            if not stack:
                return j
        j += 1
    raise ValueError("unterminated bracket")


def header_entries(text: str) -> dict[str, str]:
    """Top-level layer metadata of a .usda text: key -> raw text of the whole entry (``key = value``)."""
    if not text.startswith("#usda"):
        raise ValueError("not a usda text layer")
    i = text.find("\n") + 1
    while i < len(text) and text[i] in " \t\r\n":
        i += 1
    if i >= len(text) or text[i] != "(":
        return {}
    end = _match_close(text, i)
    body = text[i + 1:end]
    out: dict[str, str] = {}
    j, n = 0, len(body)
    key_re = re.compile(r"\s*(?:(?:dictionary|string|double|float|int|bool|token)\s+)?(\"[^\"]*\"|[A-Za-z_][\w:]*)\s*=\s*")
    while j < n:
        while j < n and body[j] in " \t\r\n":
            j += 1
        if j >= n:
            break
        if body[j] == "#":
            k = body.find("\n", j)
            j = n if k < 0 else k + 1
            continue
        m = key_re.match(body, j)
        if not m:  # a bare string = the layer doc shorthand
            if body[j] in "\"'":
                k = _skip_value(body, j)
                out.setdefault("doc", body[j:k])
                j = k
                continue
            raise ValueError(f"cannot parse layer metadata near {body[j:j + 40]!r}")
        key = m.group(1).strip('"')
        k = _skip_value(body, m.end())
        out[key] = body[j:k].strip()
        j = k
    return out


def _skip_value(s: str, j: int) -> int:
    """End index (exclusive) of the metadata value starting at s[j]."""
    n = len(s)
    if s[j] in "([{":
        return _match_close(s, j) + 1
    if s[j] in "\"'":
        q = s[j] * 3 if s.startswith(s[j] * 3, j) else s[j]
        k = s.find(q, j + len(q))
        if len(q) == 1:
            k = j + 1
            while k < n and s[k] != q:
                k += 2 if s[k] == "\\" else 1
            return k + 1
        return k + 3
    if s[j] == "@":
        k = s.find("@", j + 1)
        return k + 1
    k = j
    while k < n and s[k] not in "\r\n":
        k += 1
    return k


def _meta_pxr(path: Path) -> dict[str, str]:
    from pxr import Sdf  # noqa: PLC0415

    lay = Sdf.Layer.FindOrOpen(str(path))
    txt = lay.ExportToString()
    return header_entries(txt)


def layer_meta(stage_path: Path) -> dict[str, str]:
    raw = stage_path.read_bytes()[:8]
    if raw.startswith(b"#usda"):
        ents = header_entries(stage_path.read_text())
    else:
        ents = _meta_pxr(stage_path)
    return {k: ents[k] for k in COPY_KEYS if k in ents}


def write_layer(stage: str, out_dir: str, tag: str, prims_usda: str, doc: str = "") -> str:
    """Write the wrapper; returns its path (relative to the cwd when ``stage`` was relative, else absolute)."""
    sp = Path(stage)
    sp_abs = sp if sp.is_absolute() else Path.cwd() / sp
    od = Path(out_dir)
    od_abs = od if od.is_absolute() else Path.cwd() / od
    od_abs.mkdir(parents=True, exist_ok=True)
    meta = layer_meta(sp_abs)
    rel = os.path.relpath(sp_abs.resolve(), od_abs.resolve())
    name = f"{sp_abs.stem}__{tag}.usda"
    out = od_abs / name
    doc = doc or f"chaos v2 stage layer '{tag}' over {sp_abs.name} (learning/chaos/v2/stage.py)"
    head = "".join(f"    {meta[k]}\n" for k in COPY_KEYS if k in meta)
    text = (f"#usda 1.0\n(\n{head}    doc = \"\"\"{doc}\"\"\"\n    subLayers = [\n        @{rel}@\n    ]\n)\n\n"
            f"over \"World\"\n{{\n    def Xform \"Chaos\"\n    {{\n{prims_usda.rstrip()}\n    }}\n}}\n")
    out.write_text(text)
    if sp.is_absolute():
        return str(out)
    return os.path.relpath(out, Path.cwd())
