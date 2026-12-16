# Rebuild the paper and portable study

Run from the repository root on Python 3.14 and Node.js 24. The browser build supplies the exact Fira Sans and Fira Code fonts for the paper. No system fonts or online assets are needed at render time. Use a fresh Python environment so these optional tools stay separate from the application.

```sh
python -m pip install -r scripts/paper/requirements.txt
npm --prefix web ci --ignore-scripts
npm --prefix web run study
npm --prefix web run intraday
python -m scripts.paper
python -m scripts.paper --check docs/intraday-study.pdf
python -m unittest scripts.paper.test_compare
python scripts/package_intraday.py --check docs/VolatilityLab-Intraday.zip --site artifacts/review
```

`artifacts/intraday-study.html` links to the two local builds `intraday-study.pdf` and `industry-study.html` beside it. For distribution, use the ZIP or the site so the relative links use the published filenames. Both include the original released industry study.

- The first render writes `artifacts/intraday-study.pdf`. It requires six prospective issues and twelve complete settlements by default. The optional `--draft` flag permits layout work while collecting the pilot. That render labels the cover and retains blank cells for unobserved results. Its PDF keywords also mark it as a draft, so the release packager rejects it even when the ledger is complete.
- A fresh render must recover the full text in extraction order. The page count, bookmarks, layout bounds, metadata, font mappings, embedded glyphs, character widths, link actions and destinations, page drawing commands and extracted text are checked. PDF stream compression alone can differ across systems. The comparison tests accept an equivalent rewrite and reject changes to page geometry, font metrics, glyphs, links or the forecast checkpoint. Review rendered pages as well.
- The package verifier compares the **contents** of the distributed ZIP against the newly built HTML, the published PDF, the prior industry study and the project licence. It checks filenames, permissions and dates. The paper embeds the forecast chain’s final hash in its PDF keywords. The packager requires the same checkpoint in the receipts, the paper and the explorer. A different ZIP compressor may produce different bytes. The optional `--site` argument writes a new directory and refuses an existing one.
- Run the [statistical verification](../../research/intraday/README.md) separately. Rebuilding the report alone cannot verify the underlying market data.

## Local review of a new release

Before publishing, verify a fresh paper, render every page, inspect the site at desktop and phone widths, and test the exported files offline. These commands leave existing release files untouched.

```sh
(cd web && npx --no playwright install chromium)
node web/build/previewIntraday.mjs
python scripts/package_intraday.py --pdf artifacts/intraday-study.pdf --preview artifacts/intraday-study.png --site artifacts/site
python scripts/package_intraday.py --pdf artifacts/intraday-study.pdf --check artifacts/VolatilityLab-Intraday.zip
(cd web && node e2e/intraday.mjs ../artifacts/site/index.html)
```

The default ZIP is `artifacts/VolatilityLab-Intraday.zip`. Extract it before opening `VolatilityLab-Intraday.html` to keep the relative PDF and industry links intact. The browser does not need a network connection to inspect the measurements. Source links and external timestamps need internet access.

The static host serves the contents of `artifacts/site`. Its `SHA256SUMS` covers every payload except the manifest itself. The host needs no backend, credentials, market feeds, repository checkout or data cache.
