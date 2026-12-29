"""Load PSO and localization results saved by standalone scripts.

Pickle records a class by its module and name. For example, a run that
defined MOVNDPSO in the entry script saved it as __main__.MOVNDPSO.
When a different script loads the result, __main__ refers to that script,
which may have no MOVNDPSO class. The caller can point these lookups to
indoor_positioning.placement_opt.pso instead.
"""
import pickle


class RenameUnpickler(pickle.Unpickler):
    """Optionally redirect references to __main__ while unpickling."""

    def __init__(self, file, main_module=None):
        super().__init__(file)
        self.main_module = main_module

    def find_class(self, module, name):
        # Pickle calls this hook for both classes and functions. Keep the
        # recorded module for everything imported by the original script.
        if module == "__main__" and self.main_module is not None:
            module = self.main_module
        return super().find_class(module, name)


def load_pickle(path, main_module=None):
    """Load a pickle file.

    main_module specifies where to find classes saved under __main__,
    e.g. 'indoor_positioning.amcl.kld_amcl' for localization results.
    If None, use the standard pickle behavior.
    """
    with open(path, "rb") as f:
        return RenameUnpickler(f, main_module).load()
