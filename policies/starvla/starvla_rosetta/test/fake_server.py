# Copyright 2026 Isaac Blankenau
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""An in-process stand-in for starVLA's policy server, speaking its protocol."""

import threading

import numpy as np
from websockets.sync.server import serve

from starvla_rosetta.wire import packb, unpackb

METADATA = {"action_chunk_size": 4, "ckpt_path": "/ckpt/libero", "training_obs_image_size": [224, 224]}


class FakeServer:
    """Sends ``metadata`` on connect, records each request, and answers with ``reply(request)``.

    A text answer (a traceback) closes the connection after it, as starVLA's server does.
    """

    def __init__(self, reply=None, port=0, metadata=None):
        self.requests = []
        self.metadata = dict(METADATA if metadata is None else metadata)
        self.connections = 0
        self.reply = reply or (lambda request: {"status": "ok", "data": {"actions": np.ones((1, 4, 2))}})
        self._server = serve(self._handle, "127.0.0.1", port)
        self.port = self._server.socket.getsockname()[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def _handle(self, ws):
        self.connections += 1
        ws.send(packb(self.metadata))
        for frame in ws:
            request = unpackb(frame)
            self.requests.append(request)
            answer = self.reply(request)
            ws.send(answer if isinstance(answer, str) else packb(answer))
            if isinstance(answer, str):
                ws.close()
                return

    def close(self):
        self._server.shutdown()
        self._thread.join(timeout=5)
