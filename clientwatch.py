"""Notice that an HTTP client has gone away while nothing is being written to it.

A failed write is one way to notice a client that left, but a request can go a long time with
nothing to write: fanout.py waits while a backend reads a long prompt, which on a CPU can take
minutes, server.py holds back a reply to a request with tools that may still turn into a tool
call, and a model that reasons before it answers can reason for thousands of tokens before a reply
sent whole is written. During such a wait watch_client watches the request's socket and cancels the
request when the client closes it. Both fanout.py and server.py use it, so the rule for "the client
left" lives here once.

What a cancel stops, and when. server.py watches requests with tools, and a reply sent whole by a
model that reasons before it answers; for any other request (a streamed reply of such a model without
tools included, which writes its reasoning as it comes) a stream stops at its first write that fails,
and a reply sent whole runs to its end. A client that only shut its sending side looks like one that
left (watch_client), so it is taken as gone only on the requests server.py watches. A cancelled
reply stops at its next generated token, never during the prompt read, so a client that leaves while a
long prompt is read still costs the whole read.
fanout.py closes its backend connection at once, and the backend's server.py then stops the same way,
at its next token.

It uses poll, not select: select can watch only descriptors below 1024 (FD_SETSIZE) and raises
ValueError for any other, which this watch would read as a client that left, cancelling a live
request in a process that holds many files or connections.
Standard library only.
"""
import select
import socket

WATCH_INTERVAL_SECONDS = 0.2   # how often the watch checks whether its request has ended
WATCHED_EVENTS = select.POLLIN | select.POLLPRI   # poll reports POLLHUP, POLLERR and POLLNVAL without asking


def watch_client(client, cancel, finished):
    """Call cancel.cancel("the client disconnected") once the client's socket closes, until `finished` is set.

    `client` is the request's socket, `cancel` any object with a cancel(reason) method, and `finished`
    a threading.Event the request sets when it ends, before its socket is closed. A socket that turns
    readable and has no data (or is reset) is taken as closed by the client: one that only shut its
    sending side and still reads (socat's default, nc -N) looks the same and is taken as gone too,
    since telling them apart would need a write. Readable with data would be
    a pipelined request: that client is still there, so the watch ends and a failed write remains the
    signal. The socket is registered afresh at every check, so one closed under the watch (its
    fileno() is then -1) ends it the way an error does, as select did.
    """
    while not finished.is_set():
        try:
            poller = select.poll()
            poller.register(client, WATCHED_EVENTS)
            if not poller.poll(round(WATCH_INTERVAL_SECONDS * 1000)):
                continue
            if client.recv(1, socket.MSG_PEEK):
                return
        except (OSError, ValueError):   # reset by the client, or closed under us once the request ended
            pass
        if not finished.is_set():
            cancel.cancel("the client disconnected")
        return
