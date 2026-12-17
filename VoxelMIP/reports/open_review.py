"""Stream one review file over an SSH loopback forward, with no directory access."""
import argparse
from datetime import datetime
from http.server import BaseHTTPRequestHandler,HTTPServer
from pathlib import Path
import shutil
import time


def serve(arm,port):
    assert arm in ('C4','C5') and 1024<=port<65536
    path = Path('VoxelMIP/runs')/(arm.lower()+'_261217_v1')/'review_3d'/(arm+'_review.html')
    assert path.is_file() and not path.is_symlink()
    class Handler(BaseHTTPRequestHandler):
        def do_HEAD(self):
            self.send_page(False)

        def do_GET(self):
            self.send_page(True)

        def send_page(self,body):
            if self.path!='/'+path.name or self.headers.get('Host','').split(':')[0] not in ('127.0.0.1','localhost'):
                self.send_error(404)
                return
            with path.open('rb') as f:
                self.send_response(200)
                self.send_header('Content-Type','text/html; charset=utf-8')
                self.send_header('X-Content-Type-Options','nosniff')
                self.send_header('X-Frame-Options','DENY')
                self.send_header('Cross-Origin-Resource-Policy','same-origin')
                self.send_header('Cache-Control','no-store')
                self.send_header('Content-Length',str(f.seek(0,2)))
                self.end_headers()
                if body:
                    f.seek(0)
                    shutil.copyfileobj(f,self.wfile)
    with HTTPServer(('127.0.0.1',port),Handler) as server:
        server.timeout = 10
        end = datetime.fromisoformat('2026-12-21T07:00:00+09:00').timestamp()
        print('Ready',arm,port,flush=True)
        while time.time()<end:
            server.handle_request()


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('arm',choices=['C4','C5'])
    parser.add_argument('port',type=int)
    args = parser.parse_args()
    serve(args.arm,args.port)
