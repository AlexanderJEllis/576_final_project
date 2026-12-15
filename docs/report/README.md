# The final report

`final_project_writeup.tex` is the paper. Everything else in this directory
supports it.

It is complete except for the title, the group roles section, and one garbled
sentence, all listed below. The text came from the group's Word draft; the
figures and the one table are the repository's own.

## Building it

You do not have to install anything. On Overleaf, make a project and upload:

- `final_project_writeup.tex`, and set it as the main document
- `ieeeconf.cls` (see below)
- six figures, flat in the project root:
  `figures/fig1_motivation.png`, `figures/fig3_shared_vs_individual.pdf`,
  `figures/fig4_protein_substitution.pdf`, `figures/fig5_domain_swap.pdf`,
  `../figures/fig0_model.pdf`

Then Recompile. You do not need `IEEEtran.cls` there; Overleaf already has it.

If you have MacTeX or TeX Live locally, `./build.sh` does the same thing and
leaves the PDF in `build/`. It prints the page count and warns about the two
mistakes that compile without erroring: a figure reference pointing at nothing,
and text running past the margin.

## It is at the page limit

**6 pages, and 6 is the maximum.** Anything added now has to displace something
else. `./build.sh` prints the count on every build; check it before you push.

The right column of the last page is where the roles section will go, and there
is about half a column free there. That is the budget.

## What is left to write

`\section*{Group Members Roles}` is empty. The rubric wants a detailed
account of what each person contributed.

## Figures and the table

Five figures and one table, which clears the rubric's minimum of three, with at
least one in each of Background, Experimentation and Results.

| number | file | where it comes from |
|---|---|---|
| Fig. 1 | `figures/fig1_motivation.png` | hand drawn, source `fig1_motivation.svg` |
| Fig. 2 | `../figures/fig0_model.pdf` | `scripts/plot_figures.py` |
| Fig. 3 | `figures/fig3_shared_vs_individual.pdf` | `../re_plot/replot.py` |
| Fig. 4 | `figures/fig4_protein_substitution.pdf` | `../re_plot/replot.py` |
| Fig. 5 | `figures/fig5_domain_swap.pdf` | `../re_plot/replot.py` |
| Table 1 | — | typed into the document, from `../figures/fig1_architecture.tsv` |

The fusion ablation is Table 1, not a figure. `../figures/fig1_architecture.pdf`
plots the same numbers and is no longer used by the report; note that despite
its name it is the ablation, not an architecture diagram. The diagram is
`fig0_model.pdf`.

Figures 3 to 5 are rendered from `../re_plot/` with `--no-titles`, because the
caption already names the figure and the title drawn into the artwork would
repeat it. To regenerate them:

```bash
cd ../re_plot
MPLCONFIGDIR=/tmp/bindtrack-mpl python replot.py \
    --no-titles --formats pdf --outdir ../report/figures --overwrite
```

That also writes `plot_metadata.json` and `plotted_data/` into the output
directory; both are already tracked under `../re_plot/`, so delete the copies.
The script re-checks the source hashes and every plotted value as it runs.

Fig. 1 is the one figure no script generates. Its editable source is
`figures/fig1_motivation.svg`; the PNG the document includes is an export of it.
To change a label, edit the SVG as text or open it in a vector editor, re-export
the PNG over the old one at the same size, and commit both so they do not drift
apart.

One figure is drawn but unused: `../figures/fig5_attention.pdf`, the attention
mass on DBD residues. There is no room for it at 6 pages.

## The other files

- `experimentation_and_results.tex` — not part of the build. A longer, earlier
  draft of the Experimentation and Results sections, with the negative results
  the rubric rewards and more detail than the paper has room for. Worth reading
  before cutting anything.
- `ieeeconf.cls` — the IEEE Signal Processing Society conference class. It is not
  in TeX Live and not on CTAN; it ships only inside their Overleaf template,
  which is why it is committed here.
- `IEEEtran.cls` — the official IEEE class that `ieeeconf.cls` wraps.
- `final_project_writeup.pdf` — a built copy, tracked so the group can read the
  paper without a LaTeX install. It is a snapshot, not a build product: it goes
  stale the moment the `.tex` changes, and git cannot diff it. Whoever changes
  the `.tex` should run `./build.sh`, copy `build/final_project_writeup.pdf`
  over it, and commit both together.
- `build/` — build output. Not tracked.
- The `.docx` drafts are untracked and not in the repository. The `.tex` is now
  ahead of them; do not migrate from Word again without checking what would be
  overwritten.

There is no `refs.bib` and no BibTeX step. The six references are written out
in a `thebibliography` block at the bottom of the document, so there is nothing
to install or upload for them.
