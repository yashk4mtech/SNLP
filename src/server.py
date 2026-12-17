"""Minimal web server for the demo UI. Uses only the Python standard library."""
import json
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

from .pipeline import ROOT
from .preprocessing import preprocess


class Handler(SimpleHTTPRequestHandler):
    pipeline = None

    def log_message(self, *args):
        pass

    def _json(self, data, status=HTTPStatus.OK):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/results":
            path = ROOT / "results" / "results.json"
            if path.exists():
                self._json(json.loads(path.read_text()))
            else:
                self._json({"error": "Run: python main.py evaluate"}, HTTPStatus.NOT_FOUND)
        else:
            super().do_GET()

    def do_POST(self):
        try:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            text = str(body["text"])
            tau = float(body.get("tau", 0.15))
        except (ValueError, KeyError, TypeError):
            return self._json({"error": "Invalid request"}, HTTPStatus.BAD_REQUEST)
        if self.path == "/api/analyze":
            self._json(self.pipeline.analyze(text, tau))
        elif self.path == "/api/perplexity":
            self._json(self.pipeline.lm.score_sentences(preprocess(text)))
        else:
            self._json({"error": "Not found"}, HTTPStatus.NOT_FOUND)


def serve(pipeline, port):
    Handler.pipeline = pipeline
    handler = partial(Handler, directory=str(ROOT / "web"))
    with ThreadingHTTPServer(("127.0.0.1", port), handler) as httpd:
        print(f"Open http://localhost:{port}  (Ctrl+C to stop)")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped.")
