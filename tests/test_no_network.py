"""No test may reach a network: the default ha_url could be a real Home Assistant."""
import asyncio
import socket

import conftest
import pytest


def test_only_this_computer_can_be_reached():
    # First that the block is in place, so that this test can't send anything either.
    assert socket.getaddrinfo is conftest.getaddrinfo and socket.socket.connect is conftest.connect
    assert socket.socket.sendto is conftest.sendto

    async def go(host):
        await asyncio.open_connection(host, 8123)

    for host in ("homeassistant.local", "192.0.2.1"):
        with pytest.raises(conftest.Blocked, match=host):
            socket.create_connection((host, 8123), 1)
        with pytest.raises(conftest.Blocked, match=host):
            asyncio.run(go(host))
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp, pytest.raises(conftest.Blocked, match="192.0.2.1"):
        udp.sendto(b"x", ("192.0.2.1", 9))
    assert len(conftest.ATTEMPTS) == 5
    conftest.ATTEMPTS.clear()  # else this test fails for them

    with socket.create_server(("127.0.0.1", 0)) as server:
        socket.create_connection(("localhost", server.getsockname()[1]), 1).close()
