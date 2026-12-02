"""Windows libusb discovery and deterministic python-can gs_usb shutdown."""
import threading

_bootstrap_lock = threading.Lock()
_shutdown_lock = threading.RLock()
_backend = None

def bootstrap_libusb():
    global _backend
    with _bootstrap_lock:
        import usb.backend.libusb1 as libusb1
        from libusb_package import find_library
        if _backend is None:
            _backend = libusb1.get_backend(find_library=find_library)
            if _backend is None:
                raise RuntimeError('libusb backend unavailable')
        backend = _backend
        libusb1.get_backend = lambda find_library=None: backend
        return backend

def patch_gs_usb_shutdown():
    from can import BusABC
    from can.interfaces.gs_usb import GsUsbBus
    import usb.util
    with _shutdown_lock:
        if getattr(GsUsbBus, '_real_nero_safe_shutdown', False):
            return
        def shutdown(bus):
            with _shutdown_lock:
                if getattr(bus, '_real_nero_disposed', False):
                    return
                device = getattr(bus, 'gs_usb', None)
                if device is not None:
                    if not getattr(bus, '_real_nero_stop_attempted', False):
                        bus._real_nero_stop_attempted = True
                        try:
                            device.stop()
                        except Exception:
                            # Still attempt to release the USB interface.
                            pass
                    # Do not mark disposed when release raises; permit a retry.
                    usb.util.dispose_resources(device.gs_usb)
                try:
                    BusABC.shutdown(bus)
                except AttributeError:
                    # python-can can invoke shutdown after a partial constructor.
                    bus._is_shutdown = True
                bus._real_nero_disposed = True
        GsUsbBus.shutdown = shutdown
        GsUsbBus._real_nero_safe_shutdown = True

def scan_gs_usb_devices():
    import usb.core
    backend = bootstrap_libusb()
    return [{'vid': d.idVendor, 'pid': d.idProduct, 'bus': d.bus, 'address': d.address}
            for d in usb.core.find(find_all=True, idVendor=0x1D50,
                                   idProduct=0x606F, backend=backend)]
