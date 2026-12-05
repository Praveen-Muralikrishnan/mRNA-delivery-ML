# Package tutorials

Install `python -m pip install -e ".[all,tutorials]"`, then launch `python -m jupyterlab` from the repository root and select the installed environment. Run notebooks 01–04 independently. All examples use synthetic fixtures, temporary outputs and the public package API. Saved notebooks have no outputs.

For a headless execution check: `python scripts/check_tutorials.py`. This executes every code cell as Python; it does not test Jupyter rendering.
