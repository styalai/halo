"""The lab's own tools.

A regular package, so inserting the lab root on `sys.path` wins over any other
`tools` on it: the Halo image ships one in site-packages, which shadowed this
directory and made every `from tools.answer_formats import ...` fail.
"""
