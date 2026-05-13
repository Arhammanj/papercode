from contextlib import contextmanager


_current_experiment = None


def set_experiment(name):
    global _current_experiment
    _current_experiment = name


@contextmanager
def start_run():
    yield None


def log_param(key, value):
    return None


def log_params(params):
    return None


def log_metric(key, value):
    return None