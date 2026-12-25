"""Tiny tetnic door client: python door.py '<json request without id>'  (ZMQ DEALER, msgpack frames)."""
import json, sys, uuid
import msgspec, zmq

req = json.loads(sys.argv[1])
req["id"] = uuid.uuid4().hex[:8]
s = zmq.Context().socket(zmq.DEALER)
s.setsockopt(zmq.RCVTIMEO, 15000)
s.connect(sys.argv[2] if len(sys.argv) > 2 else "tcp://127.0.0.1:8112")
s.send(msgspec.msgpack.encode(req))
print(json.dumps(msgspec.msgpack.decode(s.recv()), default=str, indent=1)[:3000])
