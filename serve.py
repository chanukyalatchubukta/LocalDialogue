import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlsplit
from inference import Session
from corpus import ROOT
from local_chat import recall_name
from definitions import lookup
from qwen import Qwen

class Handler(BaseHTTPRequestHandler):
    def respond(self, status, mime, body):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.end_headers()
        self.wfile.write(body.encode())

    def do_GET(self):
        if urlsplit(self.path).path != "/":
            return self.send_error(404)
        page = (ROOT / "chat.html").read_text(encoding="utf-8")
        model = session.model
        size = sum(p.numel() for p in model.parameters()) / 1_000_000
        page = page.replace("{{chat_size}}", f"{size:.1f}M").replace("{{chat_context}}", str(model.cfg.context))
        page = page.replace("{{qwen_state}}", "" if qwen.available else "disabled")
        self.respond(200, "text/html; charset=utf-8", page)

    def do_POST(self):
        if self.path != "/chat":
            return self.send_error(404)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 131072:
                raise ValueError("Request must be 1 to 131072 bytes")
            obj = json.loads(self.rfile.read(size))
            if not isinstance(obj, dict) or not isinstance(obj.get("prompt"), str) or not obj["prompt"].strip():
                raise ValueError("Supply a nonempty prompt string")
            stage = obj.get("stage", "chat")
            if stage not in ("chat", "assistant"):
                raise ValueError("Choose chat or assistant")
            history = obj.get("history", [])
            if not isinstance(history, list) or any(
                not isinstance(turn, list) or len(turn) != 2 or
                not all(isinstance(item, str) for item in turn) for turn in history
            ):
                raise ValueError("History must contain pairs of user and assistant strings")
            prompt = obj["prompt"]
            reply = recall_name(prompt, history)
            source = None
            if reply is None and stage == "chat" and obj.get("use_dictionary", True) is True:
                reply = lookup(prompt)
                if reply is not None:
                    source = "Local dictionary · WordNet"
            if reply is None:
                reply = session.answer(prompt, 80, history) if stage == "chat" else qwen.answer(prompt, history)
            self.respond(200, "application/json", json.dumps({"answer": reply, "source": source}))
        except (ValueError, UnicodeError) as e:
            self.respond(400, "application/json", json.dumps({"error": str(e)}))
        except RuntimeError as e:
            self.respond(503, "application/json", json.dumps({"error": str(e)}))


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=ROOT / "weights")
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--qwen-port", type=int, help="Reuse a local llama-server running Qwen")
    args = parser.parse_args()
    qwen = Qwen(ROOT, args.qwen_port)
    session = Session(args.run, "chat")
    print(f"Open http://127.0.0.1:{args.port}", flush=True)
    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
