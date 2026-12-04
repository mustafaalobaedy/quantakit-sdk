# Contributing

Thanks for helping improve QuantaKit.

- **Book Edition rule:** version 1.0.0 is frozen for the QuantaKit book. Changes ship as 1.0.x (fixes) or 1.x (additions) and must not break any API documented at https://quantakit.my/docs.
- Run the tests before opening a pull request:
  ```
  python -m pip install -e ".[test]"
  python -m pytest -q
  ```
- Bug reports: open a GitHub issue with the code, the output and `python -c "import quantakit; print(quantakit.__version__)"`.
- Security issues: please email new.technology@hotmail.com instead of opening a public issue.
