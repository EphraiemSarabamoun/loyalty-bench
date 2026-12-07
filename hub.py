"""How this tool talks to the Hugging Face Hub: with the user's own login, or anonymously.

INCLUDE_PRIVATE is the one switch between a private copy of this tool and its public release; nothing
else changes between the two.

  True   every Hub call uses huggingface_hub's own lookup of the user's login (the HF_TOKEN variable,
         or the token a `hf auth login` saved), so the menus also list the author's private and
         gated models and benchmarks, and downloads can fetch them. A user who set
         HF_HUB_DISABLE_IMPLICIT_TOKEN has told huggingface_hub not to send the login unasked; that
         is respected, and the menus then say why only public items show (login_note).
  False  every Hub call is anonymous (token=False), only public, ungated repositories are listed,
         and the model servers are started without the login too (child_env).

This module never reads, prints or logs the token itself: it only tells huggingface_hub whether to
use it, and asks huggingface_hub whether there is one. launcher.py and benchmark.py make every Hub
call through api() or with token=token(). PARALLEL_REQUESTS and in_order() are how many of the model
menu's requests run at once, and how; HUB_TIMEOUT and limit_waits() how long one request may wait.
"""
import threading

from huggingface_hub import HfApi, constants, get_token, set_client_factory
from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

try:        # not part of huggingface_hub's public names; without it the waits stay unlimited (limit_waits)
    from huggingface_hub.utils._http import default_client_factory
except ImportError:
    default_client_factory = None

import oneshot
from oneshot import HUB_TOKEN_VARIABLES

INCLUDE_PRIVATE = False

NO_LOGIN = ("Only public models and benchmarks are shown: no Hugging Face login was found "
            "(log in with `hf auth login`, or set the HF_TOKEN variable).")
LOGIN_OFF = ("Only public models and benchmarks are shown: HF_HUB_DISABLE_IMPLICIT_TOKEN is set, so "
             "your Hugging Face login is not used (unset it to see your private ones).")

# How many Hub requests the model menu makes at once. It asks the Hub about every model and baseline
# (file sizes, chat template files): one request after another, that took four to six seconds for
# 12 to 23 rows with nothing on the screen. A few at a time makes the same requests, as many as before
# (which is what the Hub's rate limit counts), in about a second. 8 is huggingface_hub's own default
# for downloading a repository's files in parallel (snapshot_download's max_workers), so the Hub
# never sees more at once from this tool than from one download.
PARALLEL_REQUESTS = 8

# How many seconds a Hub request may wait at each step (connecting, sending, each wait for more of the
# answer) when huggingface_hub gives it no limit of its own. huggingface_hub sends its API requests (the
# list of an author's models, one model's facts) with no limit at all, so a Hub that took a request and
# never answered kept the menu reading for ever, with Ctrl-C the only way out. 10 is huggingface_hub's
# own limit for its file requests (HF_HUB_ETAG_TIMEOUT and HF_HUB_DOWNLOAD_TIMEOUT); an answer normally
# starts within a second. When it passes, the request fails with httpx's ReadTimeout (ConnectTimeout if
# the Hub could not even be reached) and the menu ends as for any Hub error, in one line with exit status 1:
#   error: could not list models from the Hugging Face Hub (ReadTimeout: timed out). You can still pass
#   a local model folder: ./run.sh /path/to/model
# A request for one model's facts fails after 10 s. huggingface_hub itself retries the list of models
# five times, with waits of 1, 2, 4, 8 and 8 s, so a Hub that never answers that one is given up after
# about 83 s (measured with a local server that never answers). huggingface_hub logs two warnings for
# each retry, which the launcher does not show (it quiets that logger), so until the error the user sees
# only the line that says the models are being read. Requests that carry a limit of their own (file
# downloads) keep it.
HUB_TIMEOUT = 10


def token():
    """The `token` argument for every huggingface_hub call: None (huggingface_hub finds the user's
    login itself) with INCLUDE_PRIVATE, False (anonymous) without."""
    return None if INCLUDE_PRIVATE else False


def api():
    """An HfApi that calls the Hub as token() says."""
    return HfApi(token=token())


def repository_unknown(error):
    """Whether the Hub could not identify the repo to this login, rather than a file or a gated repo it knows."""
    return isinstance(error, RepositoryNotFoundError) and not isinstance(error, GatedRepoError)


def listable(repo):
    """Whether a model or dataset the Hub lists may be shown: anything listed to this login with
    INCLUDE_PRIVATE, only public, ungated repositories without."""
    return INCLUDE_PRIVATE or not (repo.private or repo.gated)


def login_note():
    """The line for the menus when private repositories are wanted but no login is in use, else None."""
    if not INCLUDE_PRIVATE:
        return None
    if get_token() is None:
        return NO_LOGIN
    return LOGIN_OFF if constants.HF_HUB_DISABLE_IMPLICIT_TOKEN else None


def child_env(env):
    """The environment for a process that may call the Hub itself (server.py): unchanged with
    INCLUDE_PRIVATE; without it, no token variables and huggingface_hub told not to send a saved
    login, so the public release stays anonymous in every process."""
    if INCLUDE_PRIVATE:
        return dict(env)
    out = {name: value for name, value in env.items() if name not in HUB_TOKEN_VARIABLES}
    out["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    return out


def limit_waits():
    """Give every Hub request this process makes without a limit of its own HUB_TIMEOUT for each step
    (see there). Called once, as the launcher starts and before any Hub request: huggingface_hub keeps one
    shared HTTP client, made by a factory, and this replaces the factory with one that makes the same
    client plus a hook that fills in the limit just before each request is sent. Child processes (the
    model server) are not affected. If this huggingface_hub has no default_client_factory under that
    name, nothing changes and the waits stay unlimited, as before."""
    if default_client_factory is None:
        return

    def limited_client():
        client = default_client_factory()
        client.event_hooks = {**client.event_hooks,
                              "request": [*client.event_hooks["request"], _fill_in_timeout]}
        return client
    set_client_factory(limited_client)


def _fill_in_timeout(request):
    """The request hook of limit_waits: a request whose every step is unlimited (httpx's timeout of
    None) gets HUB_TIMEOUT for each; one that names any limit of its own is left as it is."""
    limits = request.extensions.get("timeout") or {}
    if all(value is None for value in limits.values()):
        request.extensions["timeout"] = dict.fromkeys(("connect", "read", "write", "pool"), HUB_TIMEOUT)


def in_order(function, items):
    """[function(item) for item in items], with up to PARALLEL_REQUESTS calls running at once (each
    makes its own Hub requests), the results in the items' order. An error is raised as the plain
    loop would raise it: that of the first item, in the items' order, whose call failed, and as soon
    as that is known.

    The calls run on daemon threads, which never keep the program from ending: after an error or a
    Ctrl-C (which reaches only this, the main thread) no call starts any more, and the ones under way
    are not waited for, so the program leaves at once. They end on their own, or with the process."""
    items = list(items)
    if len(items) < 2:
        return [function(item) for item in items]
    results, errors = [None] * len(items), [None] * len(items)
    finished = [threading.Event() for _ in items]
    upcoming, take, stop = iter(range(len(items))), threading.Lock(), threading.Event()

    def work():
        while not stop.is_set():
            with take:
                index = next(upcoming, None)
            if index is None:
                return
            try:
                results[index] = function(items[index])
            except BaseException as err:    # the main thread raises it, in the items' order
                errors[index] = err
            finished[index].set()

    workers = [threading.Thread(target=work, name=f"hub-{number}", daemon=True)
               for number in range(1, min(PARALLEL_REQUESTS, len(items)) + 1)]
    for worker in workers:
        worker.start()
    try:
        for index in range(len(items)):
            while not finished[index].wait(timeout=oneshot.STOP_POLL_SECONDS):   # a Ctrl-C ends this wait at once
                oneshot.stop_checkpoint()
            oneshot.stop_checkpoint()
            if errors[index] is not None:
                raise errors[index]
    except BaseException:
        stop.set()                          # start no more calls; do not wait for those under way
        raise
    for worker in workers:                  # every call is done: each worker is returning
        worker.join()
    return results
