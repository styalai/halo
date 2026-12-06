"""Keep the entry project out of Halo's own test run.

The project carries its own suite, which needs MuJoCo and a GPU box that Halo's image
does not promise. Run `pytest tests` here for Halo, and `pytest projects/so101-pointing/tests`
inside the project.
"""

collect_ignore_glob = ["*"]
