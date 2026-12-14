# Contributing

Issues and pull requests are welcome: bug reports, files that do not load, viewer problems on a specific
device, or ideas that fit the goal of the project (showing scans on the web without revealing the site).

- **Never attach real survey data** to an issue or a pull request, even "just a small piece": scans of
  client sites are usually confidential. Reproduce problems with `scanveil demo` or with synthetic points,
  and describe the source file (format, number of scans, colours or not, size) instead.
- Run the tests before opening a pull request:

  ```bash
  python -m unittest discover -s tests
  ```

- Keep the viewer dependency-free and buildless: one ES module that works when copied next to a page.
- Keep the layered format backwards compatible, or bump `FORMAT_VERSION` in both `format.py` and the viewer.
