# Release records

The code is maintained in `src/dianshi_rxndb/`. This directory records where the
published source came from and how the release was checked.

- `provenance.json`: upstream source identifiers, current paths and checksums,
  renamed and removed files, and release-specific additions.
- `environment-tested.json`: software versions observed during verification.
- `verification.json`: checks performed and their results, including the earlier
  packaging checks and the current repository cleanup.
- `SHA256SUMS`: checksums of the repository files at this release.

Check the file list from the repository root:

```bash
sha256sum -c docs/release/SHA256SUMS
```

The verification environment describes the release checks. It is separate from
the historical environment used to produce the database. The current regression
tests use simulated external services; they do not rerun the manuscript's
extraction experiments.
