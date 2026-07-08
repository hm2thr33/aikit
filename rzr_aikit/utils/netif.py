"""Detection of the network interface that carries the default route."""

ROUTE_PATH = "/proc/net/route"
_RTF_GATEWAY = 0x2


def get_default_ifname(route_path: str = ROUTE_PATH) -> str | None:
    """Return the interface of the default route, or None if not found."""
    try:
        with open(route_path) as route_file:
            lines = route_file.readlines()[1:]
    except OSError:
        return None
    for line in lines:
        fields = line.split()
        try:
            if fields[1] == "00000000" and int(fields[3], 16) & _RTF_GATEWAY:
                return fields[0]
        except (IndexError, ValueError):
            continue
    return None


def resolve_ifname(ifname: str | None) -> str:
    """Resolve the --ifname option: explicit value, else autodetect, else eth0."""
    if ifname is not None:
        return ifname
    detected = get_default_ifname()
    if detected:
        print(f"--ifname not specified, auto-detected default-route interface: {detected}")
        return detected
    print("--ifname not specified and no default route found, falling back to eth0")
    return "eth0"
