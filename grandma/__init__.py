"""GRANDMA: Gene Reconciliation Algorithms for Nested Detection of Multiple Allopolyploidizations.

Command line:  grandma -s species.tre -g gene_trees.tre -o out/
Python:        from grandma import main; main([...], return_results=True)
"""

__version__ = "2.7.1"

__all__ = ["__version__", "main"]


def main(args_list=None, return_results=False):
    """Run GRANDMA with a list of command-line arguments (see grandma.main.main)."""
    from .main import main as _main
    return _main(args_list, return_results)
