#!/usr/bin/python3
"""Stand-in for aladin.cds.unistra.fr while CDS is offline (Nov 2026).

Hipsgen fetches its index.html template from
http://aladin.cds.unistra.fr/hips-templates/hips-landing-page-template.html and,
when that fails, crashes (NPE in MyInputStream.close) and aborts the whole run.
Run with java -Dhttp.proxyHost=127.0.0.1 -Dhttp.proxyPort=<port>: this answers
the template request from a local copy and 404s everything else (logged).
Prints the port it bound on stdout, then serves until killed."""
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

TEMPLATE = sys.argv[1]

class H(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.rstrip('/').endswith('/hips-landing-page-template.html'):
            body = open(TEMPLATE, 'rb').read()
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(404)
    do_HEAD = do_GET

    def log_message(self, fmt, *args):
        sys.stderr.write('hips-template-proxy: ' + fmt % args + '\n')

srv = ThreadingHTTPServer(('127.0.0.1', 0), H)
print(srv.server_address[1], flush=True)
srv.serve_forever()
