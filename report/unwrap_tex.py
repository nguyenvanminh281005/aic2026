#!/usr/bin/env python3
"""
unwrap_tex.py  —  Join soft-wrapped prose lines in LaTeX files.

Rules:
  • Empty lines (paragraph breaks) are preserved as-is.
  • Lines that START a new logical block are flushed then kept alone:
      - Comments  (%)
      - Section commands  (\section, \subsection, \paragraph, …)
      - Block commands  (\begin, \end, \newpage, \clearpage, \phantomsection, …)
      - List items  (\item)
      - Math delimiters  (\[, \])
      - TikZ drawing commands  (\draw, \node, \coordinate, …)
      - Table rules  (\toprule, \midrule, \bottomrule)
      - Header / footer commands  (\fancyhead, \fancyfoot)
      - \label, \caption, \placeholder
  • Inside "preserve" environments the content is left completely unchanged:
      tikzpicture, equation, align, align*, tabularx, table, figure,
      center (only the tikz inside), verbatim, lstlisting, minipage.
  • If the CURRENT accumulated line ends with \\ (forced newline), flush it.
  • Everything else is prose → joined with a single space onto the running line.
"""

import re, sys
from pathlib import Path

# Environments whose bodies are left byte-for-byte unchanged
PRESERVE_ENVS = {
    'tikzpicture', 'equation', 'equation*',
    'align', 'align*', 'alignat', 'alignat*',
    'tabularx', 'tabular', 'table', 'table*',
    'figure', 'figure*',
    'verbatim', 'lstlisting',
    'minipage',
}

# Regex patterns for lines that are always standalone
STANDALONE_PATTERNS = [
    re.compile(r'^\s*$'),                                   # empty / whitespace-only
    re.compile(r'^\s*%'),                                   # comment
    re.compile(r'^\s*\\(section|subsection|subsubsection|paragraph|subparagraph)\b'),
    re.compile(r'^\s*\\(newpage|clearpage|vspace|hspace|medskip|bigskip|smallskip)\b'),
    re.compile(r'^\s*\\(begin|end)\b'),
    re.compile(r'^\s*\\item\b'),
    re.compile(r'^\s*\\\[$'),                               # opening \[
    re.compile(r'^\s*\\\]$'),                               # closing \]
    re.compile(r'^\s*\\(draw|node|coordinate|path|clip|fill|shade)\b'),  # TikZ
    re.compile(r'^\s*\\(toprule|midrule|bottomrule|hline)\b'),
    re.compile(r'^\s*\\(fancyhead|fancyfoot|fancyhf|lhead|rhead|chead|lfoot|rfoot|cfoot)\b'),
    re.compile(r'^\s*\\(phantomsection|label|caption|includegraphics|placeholder)\b'),
    re.compile(r'^\s*\\(bibliographystyle|bibliography)\b'),
    re.compile(r'^\s*\\(maketitle|tableofcontents)\b'),
    re.compile(r'^\s*\{\\'),                                # block openers like {\footnotesize
    re.compile(r'^\s*\}'),                                  # bare closing brace
    re.compile(r'^\s*\\\\$'),                               # bare \\
]

def is_standalone(line: str) -> bool:
    return any(p.match(line) for p in STANDALONE_PATTERNS)

def unwrap(text: str) -> str:
    lines = text.split('\n')
    result: list[str] = []
    current: str | None = None   # accumulated prose line
    env_stack: list[str] = []    # stack of open environments
    in_math = False               # inside \[ ... \]

    def flush():
        nonlocal current
        if current is not None:
            result.append(current)
            current = None

    for raw_line in lines:
        stripped = raw_line.strip()

        # ── track \[ math mode ──────────────────────────────────────────
        if stripped == r'\[':
            in_math = True
            flush()
            result.append(raw_line)
            continue
        if stripped == r'\]':
            in_math = False
            flush()
            result.append(raw_line)
            continue

        # ── track environments ───────────────────────────────────────────
        begin_m = re.match(r'\\begin\{(\w+\*?)\}', stripped)
        end_m   = re.match(r'\\end\{(\w+\*?)\}', stripped)
        if begin_m:
            env_stack.append(begin_m.group(1))
        if end_m and env_stack:
            env_stack.pop()

        in_preserve = in_math or any(e in PRESERVE_ENVS for e in env_stack)

        # ── inside a preserved environment → keep verbatim ──────────────
        if in_preserve:
            flush()
            result.append(raw_line)
            continue

        # ── standalone line → flush current, then keep as-is ────────────
        if is_standalone(raw_line):
            flush()
            result.append(raw_line)
            continue

        # ── if current ends with \\ flush before joining ─────────────────
        if current is not None and current.rstrip().endswith(r'\\'):
            flush()

        # ── prose → join onto current ────────────────────────────────────
        if current is None:
            current = raw_line.rstrip()
        else:
            current = current.rstrip() + ' ' + stripped

    flush()

    # Normalise: collapse runs of >2 empty lines to 1
    out: list[str] = []
    blank_run = 0
    for ln in result:
        if ln.strip() == '':
            blank_run += 1
            if blank_run <= 1:
                out.append(ln)
        else:
            blank_run = 0
            out.append(ln)

    return '\n'.join(out)


def process_file(path: Path):
    original = path.read_text(encoding='utf-8')
    rewritten = unwrap(original)
    if rewritten != original:
        path.write_text(rewritten, encoding='utf-8')
        print(f'  unwrapped: {path.name}')
    else:
        print(f'  no change: {path.name}')


if __name__ == '__main__':
    targets = [Path(p) for p in sys.argv[1:]] if len(sys.argv) > 1 else []
    if not targets:
        print('Usage: unwrap_tex.py file1.tex [file2.tex ...]')
        sys.exit(1)
    for p in targets:
        process_file(p)
