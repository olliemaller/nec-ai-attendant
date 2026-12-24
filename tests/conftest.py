import ipaddress
import socket
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ---- no test may reach a network ----
class Blocked(ConnectionRefusedError):
    """An OSError, as a server that isn't there gives; no_network fails the test even when the code copes with it."""


ATTEMPTS: list[str] = []
_real = {name: getattr(socket, name) for name in ("getaddrinfo", "gethostbyname", "gethostbyname_ex", "gethostbyaddr")}
_connect, _connect_ex, _sendto = socket.socket.connect, socket.socket.connect_ex, socket.socket.sendto


def _check(host, lookup=False):
    host = host.decode() if isinstance(host, bytes) else host
    if host in (None, "", "localhost"):
        return
    try:
        ip = ipaddress.ip_address(host.partition("%")[0])
        if lookup or ip.is_loopback or ip.is_unspecified:  # looking up an address sends nothing
            return
    except ValueError:
        if host.endswith(".invalid"):  # reserved: the answer is always no, so no need to ask
            raise socket.gaierror(socket.EAI_NONAME, "no such host") from None
    ATTEMPTS.append(host)
    raise Blocked(f"a test tried to reach {host}")


def getaddrinfo(host, *args, **kw):
    _check(host, lookup=True)
    return _real["getaddrinfo"](host, *args, **kw)


def _name_lookup(name):
    def look_up(host):
        _check(host, lookup=name != "gethostbyaddr")
        return _real[name](host)
    return look_up


def _check_socket(sock, address):
    if sock.family in (socket.AF_INET, socket.AF_INET6):
        _check(address[0])


def connect(sock, address):
    _check_socket(sock, address)
    return _connect(sock, address)


def connect_ex(sock, address):
    _check_socket(sock, address)
    return _connect_ex(sock, address)


def sendto(sock, data, *args):
    _check_socket(sock, args[-1])
    return _sendto(sock, data, *args)


# From here on, not only during a test: imports and threads that outlive their test are covered too.
socket.getaddrinfo = getaddrinfo
for _name in ("gethostbyname", "gethostbyname_ex", "gethostbyaddr"):
    setattr(socket, _name, _name_lookup(_name))
socket.socket.connect, socket.socket.connect_ex, socket.socket.sendto = connect, connect_ex, sendto


@pytest.fixture(autouse=True)
def no_network():
    yield
    tried = ATTEMPTS[:]
    ATTEMPTS.clear()
    assert not tried, f"tried to reach {', '.join(tried)}: tests must stay on this computer"
