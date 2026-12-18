"""Reading an input set and turning it into the model's observation tables.

One loader runs the files (``dataset.load_dataset``, GitHub issue #79): the readers in ``io``, the manifest that
records every file with its SHA-256, the validation report, the experimental ``conditions`` of an input set (issue
#82), the baseline times each fold change is taken against (``baselines``), the orphan-TF fallbacks
(``tf_orphans``), and the prepared arrays the objective reads on every evaluation (``cache``).
"""
