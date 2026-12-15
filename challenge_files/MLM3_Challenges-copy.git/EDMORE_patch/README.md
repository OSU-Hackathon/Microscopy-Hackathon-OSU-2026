# EDMORE patch: challenge 2.4 kit (column reverse engineering)

`0001-Challenge-2.4-kit-column-reverse-engineering-hidden-.patch` adds the folder
`challenges/column-reverse-engineering/` to [EDMORE](https://github.com/ben-mengz/EDMORE), the Microscopy Hackathon 3
desktop app. The same commit is open as pull request
[ben-mengz/EDMORE#2](https://github.com/ben-mengz/EDMORE/pull/2) (branch `challenge-column-reverse-engineering`).

What it adds:

- `column_oracle/`: a Titan 300 column whose as-built geometry is hidden per level and seed (the same code as
  `mlm3/column_oracle` here). Participants drive every lens and deflector and get camera images only.
- Levels L1-L3, an HTTP server and client, scoring, a Cramér-Rao identifiability analysis with reference results.
- A quickstart, a starter notebook, tests, and links from EDMORE's README and `docs/problems-to-solve.md`.

Apply it to an EDMORE checkout (made at commit `a477c59`, "Microscopy Hackathon 3: Titan 300 TEM twin by default"):

```sh
cd EDMORE
git am /path/to/MLM3_Challenges/EDMORE_patch/0001-Challenge-2.4-kit-column-reverse-engineering-hidden-.patch
```

This patch is historical: the kit is now in EDMORE's main branch (`challenges/column-reverse-engineering`). Like all of EDMORE, emtwin included, it is under the Apache License 2.0.
