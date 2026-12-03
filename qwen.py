"""Optional local Qwen backend using llama.cpp's loopback HTTP server."""
import atexit
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class Qwen:
    def __init__(self, root, port=None):
        folder = root / "local-assistant"
        self.weights = folder / "qwen.gguf"
        self.executable = shutil.which("llama-server") or next(
            (str(p) for p in (folder / "llama-server.exe", folder / "llama-server") if p.is_file()), None)
        self.port = port
        self.external = port is not None
        self.process = None
        atexit.register(self.close)

    @property
    def available(self):
        return self.external or bool(self.weights.is_file() and self.executable)

    def close(self):
        if self.process and self.process.poll() is None:
            self.process.terminate()
            self.process.wait()

    def start(self):
        if self.external or (self.process and self.process.poll() is None):
            return
        if not self.available:
            raise RuntimeError("Install the local Qwen weights and llama-server to use Qwen.")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        self.process = subprocess.Popen(
            [self.executable, "-m", str(self.weights), "--host", "127.0.0.1", "--port", str(self.port), "-c", "8192", "-np", "1"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        for _ in range(240):
            if self.process.poll() is not None:
                break
            try:
                with urlopen(f"http://127.0.0.1:{self.port}/health", timeout=1) as r:
                    if r.status == 200:
                        return
            except (OSError, URLError):
                time.sleep(0.25)
        self.close()
        raise RuntimeError("The local Qwen runtime did not start.")

    def answer(self, prompt, history):
        self.start()
        messages = []
        for question, reply in history:
            messages.extend([{"role":"user", "content":question}, {"role":"assistant", "content":reply}])
        messages.append({"role":"user", "content":prompt})
        while True:
            body = json.dumps({"messages":messages, "max_tokens":256, "temperature":0.2}).encode()
            request = Request(f"http://127.0.0.1:{self.port}/v1/chat/completions", body, {"Content-Type":"application/json"})
            try:
                with urlopen(request, timeout=180) as response:
                    return json.load(response)["choices"][0]["message"]["content"].strip()
            except HTTPError as error:
                detail = error.read().decode(errors="replace").lower()
                if "context" in detail and len(messages) > 1:
                    del messages[:2]
                    continue
                if "context" in detail:
                    raise ValueError("This message exceeds Qwen's context window.") from error
                raise RuntimeError("Qwen could not generate a reply.") from error
            except OSError as error:
                raise RuntimeError("The local Qwen runtime is unavailable.") from error
