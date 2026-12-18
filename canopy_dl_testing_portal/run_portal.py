import socket
import time
import threading
import webbrowser
import uvicorn


def is_port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def find_available_port(start_port: int = 8001, max_attempts: int = 10) -> int:
    for port in range(start_port, start_port + max_attempts):
        if not is_port_in_use(port):
            return port
    return start_port


def open_browser(port: int):
    time.sleep(1.2)
    url = f"http://127.0.0.1:{port}"
    print(f"\n[DL TESTING PORTAL READY] Opening {url} ...\n")
    webbrowser.open(url)


if __name__ == "__main__":
    print("=" * 65)
    print("  Canopy DL Testing Studio - Dedicated Model Testing UI")
    print("  Supports: Model 1 (Attention-Deformable Mask R-CNN) & Baseline")
    print("=" * 65)

    selected_port = find_available_port(8001)
    threading.Thread(target=open_browser, args=(selected_port,), daemon=True).start()
    uvicorn.run("backend.app:app", host="127.0.0.1", port=selected_port, reload=False)
