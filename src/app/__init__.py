"""Member 6 application layer: CLI command handlers and the app shell.

This package owns the *rails*, not the models. The command handlers dispatch
to the task modules written by Members 1-5 and to the shared inference loader
(``src/inference/loader.py``). They save and load artifacts; they never train
inside the prediction or app paths.
"""
