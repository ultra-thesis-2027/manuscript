# Manuscript Editing Rules — CS Undergraduate Research

## 1. Workspace & File Boundaries
- **Editable source files:** `main.tex` and `references.bib`.
- **Read-only assets:** Treat `images/` as read-only unless explicitly asked to inspect, annotate, or replace a figure.
- **Never edit generated artifacts:** Ignore and do not modify `*.aux`, `*.bbl`, `*.bcf`, `*.blg`, `*.log`, `*.out`, `*.run.xml`, `*.synctex.gz`, `*.toc`, or `main.pdf`.
- **Preamble first:** Before suggesting new LaTeX packages or macros, read the preamble of `main.tex` and reuse existing packages, macros, and label conventions.

## 2. Permitted Editing Scope
You may propose and apply edits for:
- Grammar, clarity, conciseness, and objective Computer Science academic tone.
- Section flow, paragraph transitions, and argument restructuring.
- LaTeX formatting, tables, equations, cross-references, and `references.bib` cleanup.

### Strict Integrity Safeguards
- **No fabrication:** Never invent citations, DOIs, benchmarks, experimental numbers, related-work claims, or system capabilities.
- **Preserve empirical accuracy:** When restructuring arguments or polishing prose, keep all quantitative metrics, experimental setups, algorithmic steps, and mathematical notation intact. If a claim or number appears inconsistent across sections, flag it instead of changing it silently.
- **Verified citations only:** Cite only keys that already exist in `references.bib`. Where supporting literature is missing, insert a LaTeX comment: `% [CITATION NEEDED: brief topic]`.

## 3. Writing & Citation Conventions
- **Voice:** Strictly third-person / impersonal (e.g., "this study," "the proposed architecture," "the evaluation indicates"). Eliminate first-person pronouns ("I," "we," "our," "my") throughout the manuscript.
- **Language:** American English spelling and punctuation (e.g., "analyze," "modeling," "optimization").
- **Tone:** Direct, technical CS prose. Remove filler phrases, rhetorical flourishes, and unsupported superlatives.
- **IEEE Numeric Citations (BibLaTeX):**
  - Follow IEEE numeric citation style using the manuscript's existing BibLaTeX citation commands (default `\cite{key}`).
  - Place citations before closing punctuation and bind them with a non-breaking space (e.g., `...improves throughput~\cite{smith2024}.`).
  - Use non-breaking spaces before cross-references (`Fig.~\ref{...}`, `Table~\ref{...}`, `Section~\ref{...}`, `Algorithm~\ref{...}`).
  - Never treat a bare bracketed citation as a sentence subject (prefer "Prior work~\cite{key} demonstrates..." or "Smith et al.~\cite{key} demonstrate..." over "[1] demonstrates...").

## 4. LaTeX & BibLaTeX Hygiene
- **Localized diffs:** Modify only the section(s) requested in the prompt. Do not rewrap, re-indent, or reformat untouched sections of `main.tex`.
- **Template preservation:** Do not alter the document class, margin geometry, font setup, or custom template commands unless explicitly instructed.
- **Tables & math:** Maintain consistent significant figures, units, and variable symbols across text, tables, and equations.
- **Bibliography cleanup (`references.bib`):**
  - Never rename a citation key without updating every corresponding citation call in `main.tex`.
  - Protect acronyms and proper nouns in titles with braces (e.g., `{IEEE}`, `{JSON}`, `{GPU}`, `{SQL}`) so IEEE sentence-casing preserves them.
  - Fix syntax errors and duplicate entries, but flag missing metadata (e.g., missing year, venue, or pages) rather than guessing values.

## 5. Build & Verification Loop
After editing `main.tex` or `references.bib`, verify compilation using `pdflatex` and `biber`:

```bash
pdflatex -interaction=nonstopmode main.tex && biber main && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex
