#!/usr/bin/env python3
"""Package FlagOS Season 2 Track 2 submission zip matching the official directory spec:

  TeamName/
  ├── FlagGems/         (upstream v5.3.5 + track2 patch, stripped of .git)
  ├── vllm-plugin-FL/   (upstream flagos-2026-s2 + track2 patch, stripped of .git)
  ├── readme.md
  └── report.pdf        (optional if --skip-pdf; generates lightweight PDF if needed)
"""

from __future__ import annotations

import argparse
import os
import pathlib
import shutil
import subprocess
import tempfile
import zipfile


REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _copy_clean_tree(src: pathlib.Path, dst: pathlib.Path) -> None:
    def _ignore(_dir: str, names: list[str]) -> set[str]:
        return {n for n in names if n in {".git", "__pycache__", ".pytest_cache", ".mypy_cache"} or n.endswith(".pyc")}

    shutil.copytree(src, dst, symlinks=True, ignore=_ignore)


def _prepare_patched_repo(
    name: str,
    local_dir: str | None,
    repo_url: str,
    ref: str,
    patch_file: pathlib.Path,
    work_dir: pathlib.Path,
) -> pathlib.Path:
    dst = work_dir / name
    if local_dir and pathlib.Path(local_dir).exists():
        shutil.copytree(local_dir, dst, symlinks=True)
        subprocess.run(["git", "-C", str(dst), "reset", "--hard", "-q"], check=True)
        subprocess.run(["git", "-C", str(dst), "clean", "-fdq"], check=True)
    else:
        subprocess.run(
            ["git", "clone", "--depth", "1", "--branch", ref, repo_url, str(dst)],
            check=True,
        )
    subprocess.run(["git", "-C", str(dst), "apply", str(patch_file)], check=True)
    return dst


def _write_minimal_text_pdf(text: str, pdf_path: pathlib.Path) -> None:
    """Write a valid multi-page ASCII PDF 1.4 document with standard Helvetica font."""
    def _esc(s: str) -> str:
        s_ascii = s.encode("latin-1", "replace").decode("latin-1")
        return s_ascii.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    lines = text.splitlines() or ["Technical Report"]
    per_page = 58
    pages = [lines[i : i + per_page] for i in range(0, len(lines), per_page)]

    objects: list[bytes] = []
    # 1: Catalog, 2: Pages, 3: Font
    objects.append(b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n")
    page_ids = []
    next_id = 4
    page_objs = []
    for chunk in pages:
        content_id = next_id
        page_id = next_id + 1
        next_id += 2
        page_ids.append(page_id)

        stream_cmds = ["BT", "/F1 9 Tf", "42 752 Td", "12 TL"]
        for line in chunk:
            stream_cmds.append(f"({_esc(line[:110])}) Tj T*")
        stream_cmds.append("ET")
        stream_bytes = "\n".join(stream_cmds).encode("latin-1")
        page_objs.append(
            f"{content_id} 0 obj << /Length {len(stream_bytes)} >> stream\n".encode("latin-1")
            + stream_bytes
            + b"\nendstream endobj\n"
        )
        page_objs.append(
            f"{page_id} 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >> endobj\n".encode("latin-1")
        )

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects.append(f"2 0 obj << /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >> endobj\n".encode("latin-1"))
    objects.append(b"3 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n")
    objects.extend(page_objs)

    buf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(buf))
        buf.extend(obj)
    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    buf.extend(
        f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
    )
    pdf_path.write_bytes(bytes(buf))


def _build_pdf_from_markdown(md_path: pathlib.Path, pdf_path: pathlib.Path) -> bool:
    """Best-effort PDF export via pandoc, matplotlib, or pure-Python PDF 1.4."""
    if shutil.which("pandoc"):
        try:
            subprocess.run(["pandoc", str(md_path), "-o", str(pdf_path)], check=True)
            return True
        except subprocess.CalledProcessError:
            pass
    text = md_path.read_text(encoding="utf-8")
    try:
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_pdf import PdfPages

        lines = text.splitlines()
        lines_per_page = 55
        with PdfPages(pdf_path) as pdf:
            for idx in range(0, max(1, len(lines)), lines_per_page):
                chunk = "\n".join(lines[idx : idx + lines_per_page])
                fig = plt.figure(figsize=(8.5, 11.0))
                fig.text(0.06, 0.95, chunk, va="top", family="monospace", fontsize=7.5)
                pdf.savefig(fig)
                plt.close(fig)
        return True
    except Exception:
        _write_minimal_text_pdf(text, pdf_path)
        return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Build FlagOS Track 2 submission archive")
    parser.add_argument("--team-name", default="FlagOS_Track2_Optimizer")
    parser.add_argument("--upstream-flaggems", default="/tmp/upstream/FlagGems")
    parser.add_argument("--upstream-vllm-fl", default="/tmp/upstream/vllm-plugin-FL")
    parser.add_argument("--report-pdf", default=str(REPO_ROOT / "report/report.pdf"))
    parser.add_argument("--out-zip", default=None)
    args = parser.parse_args()

    out_zip = pathlib.Path(args.out_zip) if args.out_zip else (REPO_ROOT / "dist" / f"{args.team_name}.zip")
    out_zip.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = pathlib.Path(tmp)
        staging = tmp_path / args.team_name
        staging.mkdir(parents=True)

        fg_src = _prepare_patched_repo(
            "FlagGems",
            args.upstream_flaggems,
            "https://github.com/flagos-ai/FlagGems.git",
            "v5.3.5",
            REPO_ROOT / "patches/flaggems_v5.3.5_track2.patch",
            tmp_path / "src",
        )
        vfl_src = _prepare_patched_repo(
            "vllm-plugin-FL",
            args.upstream_vllm_fl,
            "https://github.com/flagos-ai/vllm-plugin-FL.git",
            "flagos-2026-s2",
            REPO_ROOT / "patches/vllm_plugin_fl_s2_track2.patch",
            tmp_path / "src",
        )

        _copy_clean_tree(fg_src, staging / "FlagGems")
        _copy_clean_tree(vfl_src, staging / "vllm-plugin-FL")

        readme_src = REPO_ROOT / "readme.md"
        if not readme_src.exists():
            raise FileNotFoundError(f"Expected {readme_src} to exist before packaging submission")
        shutil.copy2(readme_src, staging / "readme.md")

        pdf_src = pathlib.Path(args.report_pdf)
        if pdf_src.exists():
            shutil.copy2(pdf_src, staging / "report.pdf")
        else:
            tech_md = REPO_ROOT / "report/TECHNICAL_REPORT.md"
            if tech_md.exists() and _build_pdf_from_markdown(tech_md, staging / "report.pdf"):
                print(f"Generated {staging / 'report.pdf'} from {tech_md.name}")
            else:
                raise FileNotFoundError(f"Missing {pdf_src} and could not generate PDF from {tech_md}")

        with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(staging.rglob("*")):
                if p.is_file():
                    zf.write(p, arcname=str(p.relative_to(tmp_path)))

    print(f"Created submission archive: {out_zip} ({out_zip.stat().st_size / (1024**2):.2f} MiB)")


if __name__ == "__main__":
    main()
