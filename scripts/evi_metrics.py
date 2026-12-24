#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 Levi Pereira. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prometheus metrics from the bus messages of nvdsevigate.

The element posts "nvdsevi-stats" (whole element) and, with source-stats=1,
"nvdsevi-source-stats" (one per source) every stats-interval seconds. This
module keeps the last values and serves them as Prometheus text. It needs
only the Python standard library; the application passes it the messages.

In an application:

    from evi_metrics import EviMetrics
    metrics = EviMetrics()
    metrics.serve(9108)            # http://host:9108/metrics
    metrics.attach(pipeline.get_bus())
    # or, where the bus is already watched: metrics.handle_message(message)

Standalone, for a pipeline description (needs the GStreamer Python bindings):

    scripts/evi_metrics.py --port 9108 -- nvstreammux name=m ... ! \\
        nvdsevigate stats-interval=5 source-stats=1 ! ...

The label names (source_id) are those of the DeepStream metrics, so that a
dashboard can join the two.
"""

import argparse
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

REASONS = ("warmup", "motion", "hold", "heartbeat", "global-change",
           "failsafe", "no-change", "disabled", "object", "static-object")
WAKE_REASONS = ("motion", "object", "global-change", "failsafe")
STATES = ("warmup", "active", "idle")

# Element counters: field of "nvdsevi-stats" -> (metric, type, help).
ELEMENT_METRICS = (
    ("batches", "evi_batches_total", "counter", "Batches seen by the gate"),
    ("batches-compacted", "evi_batches_compacted_total", "counter",
     "Batches from which frames were hidden"),
    ("batches-shared", "evi_batches_shared_total", "counter",
     "Batches left alone because another branch held the buffer"),
    ("frames", "evi_element_frames_total", "counter",
     "Frames seen by the gate"),
    ("frames-gated", "evi_element_frames_gated_total", "counter",
     "Frames hidden from the inference element"),
    ("reports", "evi_reports_total", "counter",
     "Inference reports received from nvdseviungate"),
    ("config-reloads", "evi_config_reloads_total", "counter",
     "Configuration reloads applied"),
    ("linked", "evi_linked", "gauge",
     "1 if an nvdseviungate element is linked"),
    ("gate-us-avg", "evi_gate_microseconds_avg", "gauge",
     "Mean time per batch in the gate, in microseconds"),
    ("gate-us-max", "evi_gate_microseconds_max", "gauge",
     "Longest time of a batch in the gate, in microseconds"),
    ("infer-latency-ms-avg", "evi_element_infer_latency_milliseconds_avg",
     "gauge", "Mean time of an inferred frame from the gate to nvdseviungate, "
     "in milliseconds; 0 while none was measured"),
    ("infer-latency-ms-max", "evi_element_infer_latency_milliseconds_max",
     "gauge", "Longest time of an inferred frame from the gate to "
     "nvdseviungate, in milliseconds"),
)


def structure_to_dict(structure):
    """Fields of a GstStructure as a dict (numbers and booleans only)."""
    fields = {}
    for i in range(structure.n_fields()):
        name = structure.nth_field_name(i)
        value = structure.get_value(name)
        if isinstance(value, bool):
            fields[name] = int(value)
        elif isinstance(value, (int, float)):
            fields[name] = value
    return fields


class EviMetrics:
    """Last values of the nvdsevigate statistics, as Prometheus text."""

    def __init__(self):
        self._lock = threading.Lock()
        self._elements = {}   # unique-id -> fields
        self._sources = {}    # (unique-id, source-id) -> fields
        self._server = None

    def handle_message(self, message):
        """Takes a Gst.Message; returns True if it was one of ours."""
        structure = message.get_structure()
        if structure is None:
            return False
        return self.handle_fields(structure.get_name(),
                                  structure_to_dict(structure))

    def handle_fields(self, name, fields):
        """Takes the name and the fields of a message structure."""
        if name == "nvdsevi-stats":
            with self._lock:
                self._elements[fields.get("unique-id", 0)] = dict(fields)
            return True
        if name == "nvdsevi-source-stats":
            key = (fields.get("unique-id", 0), fields.get("source-id", 0))
            with self._lock:
                self._sources[key] = dict(fields)
            return True
        return False

    def attach(self, bus):
        """Connects to a bus that has a signal watch (GLib main loop)."""
        bus.add_signal_watch()
        bus.connect("message::element", lambda _bus, msg:
                    self.handle_message(msg))

    def render(self):
        """The metrics in the Prometheus text format."""
        with self._lock:
            elements = dict(self._elements)
            sources = dict(self._sources)
        out = []

        def family(name, kind, text, samples):
            samples = list(samples)
            if not samples:
                return
            out.append("# HELP %s %s" % (name, text))
            out.append("# TYPE %s %s" % (name, kind))
            for labels, value in samples:
                label_text = ",".join('%s="%s"' % kv for kv in labels)
                out.append("%s{%s} %s" % (name, label_text, value))

        for field, name, kind, text in ELEMENT_METRICS:
            family(name, kind, text,
                   (((("unique_id", uid),), f[field])
                    for uid, f in sorted(elements.items()) if field in f))

        def per_source(field):
            for (uid, sid), f in sorted(sources.items()):
                if field in f:
                    yield (("unique_id", uid), ("source_id", sid)), f, f[field]

        family("evi_frames_total", "counter",
               "Frames of the source by reason of the decision",
               ((labels + (("reason", r),), value)
                for r in REASONS
                for labels, _f, value in per_source("frames-" + r)))
        family("evi_frames_infer_total", "counter",
               "Frames of the source marked for inference",
               ((labels, v) for labels, _f, v in per_source("frames-infer")))
        family("evi_frames_skip_total", "counter",
               "Frames of the source that did not need inference",
               ((labels, v) for labels, _f, v in per_source("frames-skip")))
        family("evi_frames_gated_total", "counter",
               "Frames of the source hidden from the inference element",
               ((labels, v) for labels, _f, v in per_source("frames-gated")))
        family("evi_state_seconds_total", "counter",
               "Stream time of the source in each state",
               ((labels + (("state", s),), value / 1000.0)
                for s in STATES
                for labels, _f, value in per_source(s + "-ms")))
        family("evi_wake_events_total", "counter",
               "Times the source left the idle state, by reason",
               ((labels + (("reason", r),), value)
                for r in WAKE_REASONS
                for labels, _f, value in per_source("wakes-" + r)))
        family("evi_active_periods_total", "counter",
               "Periods of activity of the source that ended",
               ((labels, v) for labels, _f, v in per_source("active-periods")))
        family("evi_active_periods_empty_total", "counter",
               "Periods of activity that ended with no object detected",
               ((labels, v)
                for labels, _f, v in per_source("active-periods-empty")))
        family("evi_frames_infer_empty_total", "counter",
               "Frames inferred in periods that ended with no object",
               ((labels, v)
                for labels, _f, v in per_source("frames-infer-empty")))
        family("evi_infer_latency_milliseconds_avg", "gauge",
               "Mean time of an inferred frame of the source from the gate "
               "to nvdseviungate; 0 while none was measured",
               ((labels, v)
                for labels, _f, v in per_source("infer-latency-ms-avg")))
        family("evi_infer_latency_milliseconds_max", "gauge",
               "Longest time of an inferred frame of the source from the "
               "gate to nvdseviungate",
               ((labels, v)
                for labels, _f, v in per_source("infer-latency-ms-max")))
        family("evi_brightness", "gauge",
               "Mean luma of the analysed part of the last frame, 0 to 255",
               ((labels, v) for labels, _f, v in per_source("brightness")))
        family("evi_heartbeat_seconds", "gauge",
               "Heartbeat interval in effect for the source",
               ((labels, v / 1000.0)
                for labels, _f, v in per_source("heartbeat-ms")))
        family("evi_state", "gauge",
               "State of the source: 0 warm-up, 1 active, 2 idle",
               ((labels, v) for labels, _f, v in per_source("state")))
        return "\n".join(out) + "\n"

    def serve(self, port, address=""):
        """Serves /metrics on a background thread."""
        metrics = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path.split("?")[0] not in ("/metrics", "/"):
                    self.send_error(404)
                    return
                body = metrics.render().encode()
                self.send_response(200)
                self.send_header("Content-Type",
                                 "text/plain; version=0.0.4; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_args):
                pass

        self._server = ThreadingHTTPServer((address, port), Handler)
        thread = threading.Thread(target=self._server.serve_forever,
                                  daemon=True)
        thread.start()
        return self._server

    def stop(self):
        if self._server:
            self._server.shutdown()
            self._server.server_close()
            self._server = None


def main():
    parser = argparse.ArgumentParser(
        description="Runs a pipeline and serves the nvdsevigate statistics "
        "as Prometheus metrics.")
    parser.add_argument("--port", type=int, default=9108)
    parser.add_argument("--address", default="",
                        help="address to listen on (default: all)")
    parser.add_argument("pipeline", nargs="+",
                        help="pipeline description, as for gst-launch-1.0")
    args = parser.parse_args()

    import gi
    gi.require_version("Gst", "1.0")
    from gi.repository import GLib, Gst

    Gst.init(None)
    pipeline = Gst.parse_launch(" ".join(args.pipeline))
    metrics = EviMetrics()
    metrics.serve(args.port, args.address)
    loop = GLib.MainLoop()
    bus = pipeline.get_bus()
    metrics.attach(bus)

    def on_end(_bus, message):
        if message.type == Gst.MessageType.ERROR:
            error, debug = message.parse_error()
            print("error: %s (%s)" % (error.message, debug), file=sys.stderr)
        loop.quit()

    bus.connect("message::eos", on_end)
    bus.connect("message::error", on_end)
    pipeline.set_state(Gst.State.PLAYING)
    try:
        loop.run()
    except KeyboardInterrupt:
        pass
    pipeline.set_state(Gst.State.NULL)
    print(metrics.render(), end="")
    metrics.stop()


if __name__ == "__main__":
    main()
