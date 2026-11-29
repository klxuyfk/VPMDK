# Contributing

Please open an issue for bugs, documentation errors, or feature requests.

For bug reports, include:

- VPMDK version or commit
- command used
- relevant input files or a minimal reproducer
- traceback or warning output
- expected behavior

Pull requests should include a short description, relevant tests, and any
documentation updates needed for changed behavior.

## Documentation

Install the documentation dependencies and build the site with strict link checks.

```sh
python -m pip install -r requirements-docs.txt
python -m mkdocs build --strict
```

Run `python -m mkdocs serve` for a local preview. The GitHub Actions workflow
builds documentation changes in pull requests and deploys from `main` once the
repository's Pages publishing source is set to GitHub Actions.
