__cosmos_pending_token = object()


def __cosmos_pending_read(begin, poll):
    request_id = begin()
    while True:
        ready, value = poll(request_id)
        if ready:
            return value
        yield __cosmos_pending_token


def __cosmos_radio_recv(channel):
    return __cosmos_pending_read(
        lambda: __cosmos_host.begin_radio_recv(channel),
        __cosmos_host.poll_radio_recv,
    )


def __cosmos_disk_read(addr):
    return __cosmos_pending_read(
        lambda: __cosmos_host.begin_disk_read(addr),
        __cosmos_host.poll_disk_read,
    )
